"""Queue order by the request's "priority": interactive (>= 2 or none) before background (0, 1), then arrival."""
import threading
import time
import unittest

from serve.engine import slots
from serve.engine.slots import AdmissionQueue, PriorityLock, priority_class


def as_request(priority, arrived):
    slots.REQUEST.priority, slots.REQUEST.arrived = priority, arrived


class PriorityClassTest(unittest.TestCase):
    def test_classes(self):
        self.assertEqual([priority_class(p) for p in (2, 3, "2", "interactive", "high")], [0] * 5)
        self.assertEqual([priority_class(p) for p in (0, 1, "0", "background", "low", -1)], [1] * 6)
        as_request(None, None)
        self.assertEqual(priority_class(), 0)            # no priority: interactive
        self.assertEqual(priority_class("junk"), 0)


class PriorityLockTest(unittest.TestCase):
    def test_interactive_overtakes_queued_background(self):
        lock, order = PriorityLock(), []
        self.assertTrue(lock.acquire())                  # a running background request holds the turn
        def waiter(name, prio, arrived, delay):
            time.sleep(delay)
            as_request(prio, arrived)
            got = False
            while not got:                               # the service asks again every QUEUE_BEAT_S
                got = lock.acquire(timeout=0.05)
            order.append(name)
            time.sleep(0.01)
            lock.release()
        ts = [threading.Thread(target=waiter, args=a) for a in
              (("bg1", 0, 1.0, 0.0), ("bg2", 0, 2.0, 0.02), ("chat", 2, 3.0, 0.04), ("plain", None, 4.0, 0.06))]
        for t in ts:
            t.start()
        time.sleep(0.2)
        lock.release()
        for t in ts:
            t.join(5)
        self.assertEqual(order, ["chat", "plain", "bg1", "bg2"])

    def test_lock_interface(self):
        lock = PriorityLock()
        with lock:
            self.assertTrue(lock.locked())
            self.assertFalse(lock.acquire(blocking=False))
            self.assertFalse(lock.acquire(timeout=0.01))
        self.assertFalse(lock.locked())
        self.assertRaises(RuntimeError, lock.release)


class AdmissionOrderTest(unittest.TestCase):
    def test_slot_and_room_lines(self):
        q = AdmissionQueue()
        as_request(0, 1.0); bg = q.join(); bg_room = q.arrive()
        as_request(2, 2.0); chat = q.join(); chat_room = q.arrive()
        self.assertTrue(q.may_go(chat))
        self.assertFalse(q.may_go(bg))
        self.assertTrue(q.room_may_ask(bg_room, 0, False))   # nobody waits for room: it may ask
        q.room_refused(bg_room, 0)                             # no room: it waits at the head of the line
        self.assertTrue(q.room_may_ask(chat_room, 0, False))  # an interactive request goes before it
        self.assertFalse(q.room_may_ask(bg_room, 0, False))
        q.room_leave(chat_room)
        self.assertTrue(q.room_may_ask(bg_room, 0, False))
        q.leave(chat)
        self.assertTrue(q.may_go(bg))


class RouterOrderTest(unittest.TestCase):
    """The router's queue: interactive turns before background ones, then arrival; a turn waits only behind those."""

    def setUp(self):
        from pathlib import Path
        from serve.frontend import ChatTemplate
        from serve.router import Router
        from serve.service import Service
        from serve.tests.test_router import SwapEngine
        from serve.util.text import ByteTokenizer
        tok, template = ByteTokenizer(), Path(__file__).resolve().parents[1] / "chat_template.jinja"
        self.svcs = {n: Service(SwapEngine(tok, n, []), tok, ChatTemplate.from_file(template), model_name=n)
                     for n in "ABC"}
        self.router = Router(list(self.svcs.values()))
        self.router._start_worker = lambda: None        # no swaps run: the test reads the queue
        self.router.active[self.svcs["A"]] = None       # A is loaded

    def tearDown(self):
        self.router.stop()

    def join(self, name, priority, arrived):
        as_request(priority, arrived)
        return self.router.join(self.svcs[name])

    def test_interactive_goes_ahead(self):
        from serve.router import GRANTED, WAITING
        bg_b = self.join("B", 0, 1.0)                   # needs A gone: queued
        bg_a = self.join("A", 0, 2.0)                   # behind a turn that needs A gone: queued
        self.assertEqual((bg_b.state, bg_a.state), (WAITING, WAITING))
        chat_a = self.join("A", 2, 3.0)                 # no interactive turn ahead of it: A goes at once
        self.assertEqual(chat_a.state, GRANTED)
        chat_c = self.join("C", None, 4.0)              # no priority: interactive, queued ahead of the background turns
        self.assertEqual(list(self.router.queue), [chat_c, bg_b, bg_a])
        self.router.leave(chat_a)
        with self.router.cv:
            head, victims = self.router._next_swap()    # the interactive turn decides the next swap
        self.assertIs(head, self.svcs["C"])
        self.assertEqual(victims, [self.svcs["A"]])

    def test_preload_queues_as_interactive(self):
        bg_b = self.join("B", 1, 1.0)
        self.router.preload(self.svcs["C"])
        self.assertIs(self.router.queue[-1], bg_b)


class InteractiveSlotsTest(unittest.TestCase):
    def test_background_leaves_the_last_slot(self):
        q = AdmissionQueue()
        old = slots.INTERACTIVE_SLOTS
        try:
            slots.INTERACTIVE_SLOTS = 1
            as_request(0, 1.0)
            bg = q.join()
            self.assertTrue(q.may_go(bg, free=2, total=3))      # two free: background may take one
            self.assertFalse(q.may_go(bg, free=1, total=3))     # the last free slot is kept for interactive
            self.assertTrue(q.may_go(bg, free=1, total=1))      # one slot in all: no reservation
            as_request(2, 2.0)
            chat = q.join()
            self.assertTrue(q.may_go(chat, free=1, total=3))    # interactive takes the kept slot
            slots.INTERACTIVE_SLOTS = 0
            q.leave(chat)
            self.assertTrue(q.may_go(bg, free=1, total=3))      # off: as before
        finally:
            slots.INTERACTIVE_SLOTS = old


if __name__ == "__main__":
    unittest.main()
