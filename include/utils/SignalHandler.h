#pragma once

#include <chrono>

namespace video_pipeline::utils {

void installTerminationSignalHandlers();
bool terminationRequested();
int  terminationSignal();
bool waitForTerminationSignalFor(std::chrono::milliseconds timeout);
int  waitForTerminationSignal();

}  // namespace video_pipeline::utils
