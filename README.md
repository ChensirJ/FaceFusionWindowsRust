# FaceFusion Studio Windows Rust

**FaceFusion Studio** is a native Windows image/video face-processing studio built with **Rust + Tauri + Vue 3 + ONNX Runtime**.

> 中文：这是一个面向 Windows 的本地 AI 影像工作台，支持换脸、年龄修改、视频处理、DirectML/CPU 推理和首次启动自动准备运行环境。

## Features / 功能

- Face swap with YuNet, ArcFace and HyperSwap
- Image and video workflows with progress, cancellation and output protection
- Multi-face selection, all-face mode, masks, feathering and color transfer
- Age modification with FRAN and StyleGANEX
- LivePortrait face editing: pitch, yaw, roll, smile, mouth, eyebrow and gaze
- Wav2Lip video pipeline
- MODNet background removal, DeOldify, GFPGAN, BiSeNet and RealESRGAN
- Pixel Boost and NSFWGuard protection
- CPU and Windows DirectML ONNX Runtime backends
- Chinese/English interface and JSON presets
- No Python or Node.js installation required for the normal Windows runtime

## 功能简介（中文）

- 普通换脸：YuNet 人脸检测、ArcFace 特征、HyperSwap 生成
- 图片和视频：逐帧处理、进度显示、取消任务、H.264/HEVC 输出
- 年龄修改：FRAN 与 StyleGANEX
- 脸部编辑：Pitch、Yaw、Roll、Smile、Mouth、Eyebrow、Gaze
- 背景、增强、上色、语义遮罩、超分辨率和唇形同步
- CPU 与 Windows DirectML 推理
- 首次启动自动下载模型、FFmpeg、ONNX Runtime 和 Python worker 依赖

## First launch / 首次启动

The Windows application stores downloaded resources under its user application-data directory. On first launch it prepares the model directory, FFmpeg/FFprobe, ONNX Runtime and the Python worker dependencies. Downloads use temporary files and resume interrupted transfers.

Windows 应用会把运行环境保存到用户应用数据目录。首次启动时自动准备模型、FFmpeg/FFprobe、ONNX Runtime 和 Python worker 依赖；中断下载会使用临时文件和断点续传。

## Build on Windows / Windows 构建

GitHub Actions builds the Windows application and uploads an installer artifact:

```text
GitHub → Actions → Windows build → Run workflow
```

Local build:

```powershell
npm ci
cargo install tauri-cli --version "^2" --locked
cargo tauri build --manifest-path src-tauri/Cargo.toml
```

本地构建需要 Windows、Rust stable、Node.js 20+、Visual Studio C++ Build Tools 和 Windows SDK。

## Development / 开发验证

```bash
npm test
npm run build
cargo test --locked --manifest-path src-tauri/Cargo.toml --no-default-features
cargo check --locked --manifest-path src-tauri/Cargo.toml
```

## Scope / 范围说明

- The current target is local image/video processing; real-time camera input is intentionally excluded.
- Windows uses ONNX Runtime CPU/DirectML rather than macOS CoreML.
- Head replacement and FLUX HeadRuntime were removed to keep the Windows application lightweight and automatically installable.

当前目标是本地图片/视频处理，实时摄像头按范围排除；Windows 使用 ONNX Runtime CPU/DirectML；换头和 FLUX HeadRuntime 已移除，以降低安装复杂度。

## About / 关于

FaceFusion Studio is designed for creators, privacy-conscious users and local-first AI workflows. Your media stays on your machine unless you explicitly choose to download runtime resources. Contributions, issue reports, performance data and Windows hardware feedback are welcome.

FaceFusion Studio 面向内容创作者、隐私敏感用户和本地 AI 工作流。素材默认只在本机处理；只有首次准备运行环境时才会联网下载依赖。欢迎提交 Issue、性能数据、显卡兼容性反馈和功能建议。

如果这个项目帮助你完成了本地换脸、视频处理或 AI 影像实验，欢迎 Star、分享项目并反馈你的 Windows 配置。

License: see [LICENSE](LICENSE). Model weights and third-party runtimes are subject to their own licenses.
