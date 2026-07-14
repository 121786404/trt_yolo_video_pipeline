#pragma once

#include "Encoder.h"

#ifdef ENABLE_NVENC
#if defined(__ILUVATAR__)
#include "IxEncoder.h"
#else
#include "NvEncoder.h"
#endif
#endif

namespace video_pipeline::codec {

#ifdef ENABLE_NVENC
#if defined(__ILUVATAR__)
using HardwareEncoder = IxEncoder;
#else
using HardwareEncoder = NvEncoder;
#endif
#else
using HardwareEncoder = Encoder;
#endif

}  // namespace video_pipeline::codec
