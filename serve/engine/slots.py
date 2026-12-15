"""First-come admission to the batch slots among eligible requests, interactive requests before background ones."""
from __future__ import annotations

import itertools
import os
import threading
import time
from collections.abc import Set

# The request the current handler thread serves: .priority is the body's "priority" (llama.cpp / OpenAI style lane
# number), .arrived its arrival time. The handler sets both for every request.
REQUEST = threading.local()

try:
    INTERACTIVE_SLOTS = max(0, int(os.environ.get("BASALT_INTERACTIVE_SLOTS", "0")))
except ValueError:
    INTERACTIVE_SLOTS = 0


def priority_class(priority=None) -> int:
    """0 = interactive, 1 = background. A number >= 2 (or none given) is interactive; 0 and 1 are background, the way
    Ghost's llama-server stand-in numbers its lanes (chat lane 2) and its background jobs send 0."""
    p = getattr(REQUEST, "priority", None) if priority is None else priority
    if isinstance(p, str):
        p = {"interactive": 2, "high": 2, "background": 0, "low": 0}.get(p.strip().lower(), p)
    try:
        return 0 if p is None or float(p) >= 2 else 1
    except (TypeError, ValueError):
        return 0


class PriorityLock:
    """A lock whose waiters get it interactive first, then by arrival; otherwise threading.Lock's interface. A waiter
    that times out and asks again from the same request keeps its place (its key is the request's arrival)."""

    def __init__(self):
        self._cv = threading.Condition(threading.Lock())
        self._held = False
        self._queue: list[tuple] = []
        self._ids = itertools.count()

    def _key(self) -> tuple:
        arrived = getattr(REQUEST, "arrived", None)
        return (priority_class(), arrived if arrived is not None else time.time(), threading.get_ident(), next(self._ids))

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
        with self._cv:
            if not self._held and not self._queue:
                self._held = True
                return True
            if not blocking:
                return False
            me = self._key()
            self._queue.append(me)
            self._queue.sort()
            deadline = None if timeout is None or timeout < 0 else time.monotonic() + timeout
            try:
                while self._held or self._queue[0] != me:
                    left = None if deadline is None else deadline - time.monotonic()
                    if left is not None and left <= 0:
                        return False
                    self._cv.wait(left)
                self._held = True
                return True
            finally:
                self._queue.remove(me)
                self._cv.notify_all()

    def release(self) -> None:
        with self._cv:
            if not self._held:
                raise RuntimeError("release unlocked lock")
            self._held = False
            self._cv.notify_all()

    def locked(self) -> bool:
        return self._held

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *exc) -> None:
        self.release()

class Waiter:
    __slots__ = ("ticket", "pinned_session", "cls")

    def __init__(self, ticket: int, pinned_session: str | None, cls: int = 0):
        self.ticket = ticket
        self.pinned_session = pinned_session
        self.cls = cls


class RoomWaiter:
    """A request's place in the line for KV room: (`cls`, `arrival`) orders it, `ends` is the slot-end count when it
    last asked."""
    __slots__ = ("arrival", "ends", "cls")

    def __init__(self, arrival: int, cls: int = 0):
        self.arrival, self.ends, self.cls = arrival, None, cls


class AdmissionQueue:
    """The oldest eligible interactive request takes the next free slot, then the oldest background one. All calls are
    made under the caller's lock."""

    def __init__(self):
        self.waiters, self._tickets = [], itertools.count()
        self.room, self._arrivals = [], itertools.count()

    def join(self, pinned_session: str | None = None) -> Waiter:
        w = Waiter(next(self._tickets), pinned_session, priority_class())
        self.waiters.append(w)
        self.waiters.sort(key=lambda x: (x.cls, x.ticket))
        return w

    def leave(self, w: Waiter) -> None:
        if w in self.waiters:
            self.waiters.remove(w)

    def may_go(self, w: Waiter, busy_sessions: Set[str] = frozenset(), free: int | None = None,
               total: int | None = None) -> bool:
        """Waiters pinned to a busy session keep their place without blocking free slots. With
        BASALT_INTERACTIVE_SLOTS=N (and more than N slots) a background request never takes one of the last N free
        slots, so an interactive request finds a slot at once instead of waiting for a background reply to end."""
        if w.cls == 1 and free is not None and total is not None and 0 < INTERACTIVE_SLOTS < total \
                and free <= INTERACTIVE_SLOTS:
            return False
        if not self.waiters:
            return True
        first = next((waiter for waiter in self.waiters if waiter.pinned_session not in busy_sessions), None)
        return first is w

    def arrive(self) -> RoomWaiter:
        """A request's place for KV room, fixed for its life: older requests are served first."""
        return RoomWaiter(next(self._arrivals), priority_class())

    def _room_enter(self, w: RoomWaiter) -> None:
        if w not in self.room:
            self.room.append(w)
            self.room.sort(key=lambda x: (x.cls, x.arrival))

    def room_may_ask(self, w: RoomWaiter, ends: int, idle: bool) -> bool:
        """Whether `w` may ask the engine for room now. With nobody waiting for room any request may; once one waits,
        only the oldest asks, and only after a slot ended since its last ask (or when no slot runs)."""
        if not self.room:
            return True
        self._room_enter(w)
        return self.room[0] is w and (w.ends is None or w.ends != ends or idle)

    def room_refused(self, w: RoomWaiter, ends: int) -> None:
        """The engine had no room for `w`: it keeps its place and asks again after the next slot end."""
        self._room_enter(w)
        w.ends = ends

    def room_leave(self, w: RoomWaiter) -> None:
        """`w` was admitted, or gave up; the next oldest asks at once."""
        if w not in self.room:
            return
        head = self.room[0] is w
        self.room.remove(w)
        if head and self.room:
            self.room[0].ends = None

    def __len__(self) -> int:
        return len(self.waiters)
