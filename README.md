# FaceFusion Studio Windows Rust

<p align="center">
  <strong>简体中文</strong> | <a href="README.en.md">English</a>
</p>

> **专为 Windows 打造的本地 AI 图片 / 视频影像工作台**，基于 **Rust + Tauri + Vue 3 + ONNX Runtime** 构建，支持 CPU 与 DirectML 推理、中文/英文界面，以及首次启动自动准备运行环境。

## 📦 下载与安装

[下载最新 Windows Release](https://github.com/ChensirJ/FaceFusionWindowsRust/releases) · [查看构建状态](https://github.com/ChensirJ/FaceFusionWindowsRust/actions)

下载 zip 后解压并运行 `FaceFusion Studio Rust_*_x64-setup.exe`。首次启动会在用户应用数据目录中自动准备模型、FFmpeg、ONNX Runtime 和 Python worker 依赖。

## ✨ 核心特性

- **图片工坊 / 视频工坊**：进度显示、任务取消、输出保护、H.264/HEVC 导出。
- **普通换脸**：YuNet 五点检测、ArcFace 特征、HyperSwap 生成，多参考脸融合与多脸选择。
- **遮罩与合成**：Oval / Box 遮罩、羽化、四边 Padding、色彩迁移和全部人脸模式。
- **年龄修改**：FRAN 与 StyleGANEX，支持图片和视频逐帧处理。
- **LivePortrait 脸部编辑**：Pitch、Yaw、Roll、Smile、Mouth、Eyebrow、Gaze。
- **扩展能力**：MODNet、DeOldify、GFPGAN、BiSeNet、RealESRGAN、Wav2Lip、Pixel Boost。
- **安全防护**：NSFWGuard 在图片处理前和视频逐帧执行本地检查。
- **硬件后端**：CPU 与 Windows DirectML ONNX Runtime。
- **本地优先**：素材默认留在本机；联网仅用于首次下载运行资源。

## 🚀 首次启动

应用会自动下载并安装：

- 核心 ONNX 模型
- FFmpeg / FFprobe
- ONNX Runtime
- Windows Python worker、pip、NumPy、OpenCV 和 onnxruntime

下载支持断点续传、临时文件和失败重试。资源保存在用户应用数据目录，不需要手动配置 Python、Node.js 或 Rust。

## 🛠️ 从源码构建

Windows 需要 Rust stable、Node.js 20+、Visual Studio C++ Build Tools 和 Windows SDK：

```powershell
npm ci
cargo install tauri-cli --version "^2" --locked
cargo tauri build --manifest-path src-tauri/Cargo.toml
```

GitHub Actions 也会自动构建 Windows x64 安装包：

```text
GitHub → Actions → Windows build → Run workflow
```

## 🧪 开发验证

```bash
npm test
npm run build
cargo test --locked --manifest-path src-tauri/Cargo.toml --no-default-features
cargo check --locked --manifest-path src-tauri/Cargo.toml
```

## ⚠️ 使用范围

- 当前目标是本地图片和视频处理，实时摄像头功能不纳入 WindowsRust 版本。
- Windows 使用 ONNX Runtime CPU / DirectML，不使用 macOS CoreML。
- 换头和 FLUX HeadRuntime 已移除，以降低安装体积和首次启动复杂度。

## ☕ 关于项目

FaceFusion Studio 面向内容创作者、隐私敏感用户和本地 AI 影像工作流。欢迎提交 Issue、分享 Windows 硬件性能、反馈模型兼容性，并帮助项目完善更多本地处理能力。

如果项目对你的图片换脸、视频创作或 AI 影像实验有帮助，欢迎 **Star、分享项目、提交反馈**。

源码采用 [MIT License](LICENSE)。模型权重和第三方运行库遵循各自许可证。
