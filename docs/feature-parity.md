# FaceFusionMac 功能范围

## 已实现并验证

- 图片/视频换脸：YuNet、ArcFace、HyperSwap、遮罩、色彩转移、多脸选择
- Pixel Boost：RealESRGANx2，图片与视频逐帧处理
- DeOldify、MODNet、GFPGAN、BiSeNet、RealESRGAN：图片和视频扩展任务
- 背景虚化、纯色和透明背景
- Wav2Lip：音频解码、真实 FPS、Mel 同步、MP4 输出
- LivePortrait：图片/视频驱动及 Pitch、Yaw、Roll、Smile、Mouth、Eyebrow、Gaze 参数
- FRAN：官方 `fran.onnx`、native ONNX bridge、图片/视频年龄修改
- NSFWGuard：图片前置检查和视频逐帧检查
- 任务级自动矩阵：`scripts/integration_task_matrix.py`

## 明确范围边界

- 实时摄像头：不纳入 WindowsRust 文件处理目标；输入契约是图片和视频文件。
- `styleganex_age` 已接入独立 adapter，支持 `target [1,3,256,256]`、`target_with_background [1,3,384,384]`、scalar `direction` 和 `[1,3,1536,1536]` 输出。
- FaceFusionMac 的 CoreML 专属后端：WindowsRust 已提供 ONNX Runtime CPU/DirectML；DirectML 在 Windows 上按设备编号选择，macOS 测试环境回退 CPU。
- 交互式调试面板：提供 YuNet 关键点图片叠加模式，不复制 macOS CoreML 调试 UI。

## Ignored 测试说明

剩余 ignored 测试是低层真实模型测试，要求调用者显式提供模型目录和 ONNX Runtime；它们不代表任务入口未实现。真实任务入口由 `scripts/integration_task_matrix.py` 覆盖，权重不提交仓库。

需要逐项执行低层模型回归时，可使用统一入口：

```bash
python3 scripts/run_real_model_tests.py \
  --ort runtime/onnxruntime-osx-arm64-1.24.4/lib/libonnxruntime.dylib \
  --models "$FACEFUSION_TEMP_MODELS"
```

## 真实模型矩阵

先构建诊断入口，再使用临时模型目录运行完整任务矩阵：

```bash
cargo build --locked --manifest-path src-tauri/Cargo.toml --no-default-features
python3 scripts/integration_task_matrix.py \
  --ort runtime/onnxruntime-osx-arm64-1.24.4/lib/libonnxruntime.dylib \
  --models src-tauri/resources/models \
  --optional-models "$FACEFUSION_TEMP_MODELS" \
  --backend cpu \
  --fran-runtime "$FACEFUSION_FRAN_RUNTIME"
```

`--optional-models` 可以指向包含临时 ONNX 权重的任意目录树，也可以省略；脚本只创建软链接，完成后自动删除测试素材和临时模型目录。`--fran-runtime` 未提供时，年龄任务会被跳过，其他任务仍会执行。

矩阵还会分别运行普通换脸、图片 Pixel Boost、视频 Pixel Boost 和 Wav2Lip；NSFWGuard 由换脸、扩展处理和年龄视频管线的前置/逐帧检查统一覆盖。

在 Windows + DirectML ONNX Runtime 环境中，将 `--backend cpu` 改为 `--backend directml` 即可运行同一套图片/视频矩阵；`auto` 用于验证运行时自动选择后端。当前 macOS 环境无法提供 DirectML 实测结果。
