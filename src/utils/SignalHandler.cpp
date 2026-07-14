#include "utils/SignalHandler.h"

#include <algorithm>
#include <csignal>
#include <thread>

namespace video_pipeline::utils {

namespace {

volatile std::sig_atomic_t g_termination_signal = 0;

extern "C" void terminationSignalHandler(int signal) {
    if (g_termination_signal == 0) {
        g_termination_signal = signal;
    }
}

}  // namespace

void installTerminationSignalHandlers() {
    struct sigaction action {};
    action.sa_handler = terminationSignalHandler;
    sigemptyset(&action.sa_mask);
    action.sa_flags = 0;
    sigaction(SIGINT, &action, nullptr);
    sigaction(SIGTERM, &action, nullptr);
}

bool terminationRequested() {
    return g_termination_signal != 0;
}

int terminationSignal() {
    return g_termination_signal;
}

bool waitForTerminationSignalFor(std::chrono::milliseconds timeout) {
    auto deadline = std::chrono::steady_clock::now() + timeout;
    while (!terminationRequested()) {
        auto now = std::chrono::steady_clock::now();
        if (now >= deadline) {
            return false;
        }
        auto remaining = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now);
        std::this_thread::sleep_for(std::min(remaining, std::chrono::milliseconds(100)));
    }
    return true;
}

int waitForTerminationSignal() {
    while (!terminationRequested()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    return terminationSignal();
}

}  // namespace video_pipeline::utils
