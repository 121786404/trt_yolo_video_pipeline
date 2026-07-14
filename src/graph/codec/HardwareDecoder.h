#pragma once

#if defined(__ILUVATAR__)
#include "IxDecoder.h"
#else
#include "NvDecoder.h"
#endif

namespace video_pipeline::codec {

#if defined(__ILUVATAR__)
using HardwareDecoder = IxDecoder;
#else
using HardwareDecoder = NvDecoder;
#endif

}  // namespace video_pipeline::codec
