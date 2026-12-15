#include "run.hpp"
#include "session_model.hpp"
#include "../cli/gpu.hpp"
#include "../cli/startup.hpp"

#include "basalt/log.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/models/builtin.hpp"
#include "basalt/program/gpu_select.hpp"
#include "basalt/program/options.hpp"

#include <cuda_runtime.h>

#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <vector>

namespace basalt::program::generate {

namespace cli = basalt::program::cli;

namespace {
// How a host thread waits for the GPU (cudaStreamSynchronize, cudaEventSynchronize, ...). The driver's default (auto)
// spins when the process has fewer contexts than the machine has cores, which is always here: the engine thread then
// holds one core at 100% through every decode window. On a small box (Ryzen 9600X beside a 70 W card) that keeps the
// core boosted, the CPU near 92 C and the fans loud. Blocking sync lets the thread sleep until the GPU's interrupt.
// BASALT_CUDA_SCHED=spin|yield|auto restores the old behaviour. Set before any context exists: cudaInitDevice with
// cudaInitDeviceFlagsAreValid creates each primary context with the flag (later cudaInitDevice calls without that bit
// keep it).
void apply_cuda_sched() {
    unsigned flag = cudaDeviceScheduleBlockingSync;
    const char* name = "blocking";
    if (const char* env = std::getenv("BASALT_CUDA_SCHED"); env != nullptr && *env != 0) {
        if (!std::strcmp(env, "auto") || !std::strcmp(env, "default")) return;
        if (!std::strcmp(env, "spin")) flag = cudaDeviceScheduleSpin, name = "spin";
        else if (!std::strcmp(env, "yield")) flag = cudaDeviceScheduleYield, name = "yield";
    }
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess) {
        (void) cudaGetLastError();
        return;
    }
    for (int d = 0; d < n; ++d) {
        if (cudaInitDevice(d, flag | cudaDeviceMapHost, cudaInitDeviceFlagsAreValid) != cudaSuccess) {
            basalt::log::warn("basalt", "CUDA%d: could not set the %s sync schedule; the driver default stays", d, name);
            (void) cudaGetLastError();
        }
    }
}
}  // namespace

int run(int argc, char** argv) {
    basalt::models::register_builtin_models();
    std::unique_ptr<basalt::program::CommonOptions> options;
    const basalt::model::ModelAdapter* adapter = nullptr;
    if (const auto code = cli::start(argc, argv, options, adapter)) return *code;
    basalt::program::CommonOptions& common = *options;
    // ---- the GPUs: chosen before any CUDA call, which then sees only them, the main card as device 0
    std::vector<basalt::program::GpuCard> chosen_cards;
    if (const auto code = cli::select_gpus(common, chosen_cards, adapter)) return *code;
    apply_cuda_sched();
    // ---- where every loader reads from: the sections of the .basalt file
    if (const auto code = cli::prepare_model_process(common)) return *code;
    if (adapter == nullptr) {
        basalt::log::error("basalt generate", "--model FILE.basalt is required");
        return 2;
    }
    if (const std::optional<int> code = adapter->run(common, chosen_cards)) return *code;
    return run_session_model(common, *adapter);
}

}
