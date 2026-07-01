# NVIDIA Video Codec SDK 13.1.15 (vendored)

本目录为原生 NVENC/NVDEC 头与链接桩，**不依赖 ffnvcodec**。

| 组件 | 使用头 | 版本 |
|------|--------|------|
| NVDEC（cuvid） | `Interface/cuviddec.h`, `Interface/nvcuvid.h` | 13.1 |
| NVENC | `Interface/nvEncodeAPI.h` | **12.2**（见下） |

## 为什么 NVENC 用 12.2 而不是 13.1（重要，实测结论）

NVENC 对 API 版本严格校验：`nvEncOpenEncodeSessionEx` 版本不匹配会返回
`NV_ENC_ERR_INVALID_VERSION (=15)`。各 SDK 的最低 Linux 驱动（按官方文档）：

- SDK 12.2 (NVENC 12.2) → R535+
- SDK 13.0 (NVENC 13.0) → R570+
- SDK 13.1 (NVENC 13.1) → R575+

**实测**：本机驱动 `580.126.09`（R580 **数据中心**分支，A40/A10）虽然 ≥ R575，
但其 NVENC **仍拒绝 API 13.1**（`INVALID_VERSION`）—— 数据中心驱动分支的 NVENC
API 支持滞后于游戏/SDK 分支。`test_yolo_detect` 等用 13.1 头编译后全部
`nvEncOpenEncodeSessionEx failed (NVENCSTATUS=15)`。

换回官方 **12.2** 头后，NVENC 在 R580 上正常工作（`NvEncoder opened`，输出 mp4
有效、画框正确）。12.2 向后兼容，R535+ 通用。

> 注意：13.1 头改 12.2 头后必须**强制重编** `NvEncoder.o`（`touch NvEncoder.cpp`
> 再 make），否则只换头不改 .cpp，make 可能不重编该 object，造成"换了头其实没生效"
> 的假象（本工程踩过这个坑）。

NVDEC/cuvid 对驱动版本宽容，13.1 在 R580 上正常，无需降级。

## 切回 13.1（仅当将来换成支持 NVENC 13.1 的驱动时）

`Interface/nvEncodeAPI.h.sdk131` 为 13.1 NVENC 头备份：

```bash
cp Interface/nvEncodeAPI.h.sdk131 Interface/nvEncodeAPI.h
# 然后强制重编：touch src/ffmpeg/core/NvEncoder.cpp && make cpp_lib
```
