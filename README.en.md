# FaceFusion Studio Windows Rust

<p align="center">
  <a href="README.md">简体中文</a> | <strong>English</strong>
</p>

> **A local AI image and video studio for Windows**, built with **Rust, Tauri, Vue 3 and ONNX Runtime**. It supports CPU and DirectML inference, bilingual UI, and automatic runtime setup on first launch.

## 📦 Download

[Download the latest Windows Release](https://github.com/ChensirJ/FaceFusionWindowsRust/releases) · [View build status](https://github.com/ChensirJ/FaceFusionWindowsRust/actions)

Download the zip, extract it, and run `FaceFusion Studio Rust_*_x64-setup.exe`. On first launch, the application prepares models, FFmpeg, ONNX Runtime and Python worker dependencies in the user application-data directory.

## ✨ Features

- **Photo Studio and Video Studio** with progress, cancellation and safe output handling.
- **Face swap** powered by YuNet, ArcFace and HyperSwap, with multi-reference fusion and multi-face selection.
- **Masks and compositing** including oval/box masks, feathering, padding, color transfer and all-face mode.
- **Age modification** with FRAN and StyleGANEX for images and videos.
- **LivePortrait face editing** for pitch, yaw, roll, smile, mouth, eyebrow and gaze controls.
- **Enhancement tools** including MODNet, DeOldify, GFPGAN, BiSeNet, RealESRGAN, Wav2Lip and Pixel Boost.
- **Local NSFWGuard** checks before image processing and frame by frame for videos.
- **CPU and Windows DirectML** ONNX Runtime backends.
- **Local-first workflow**: media stays on your machine; network access is used for first-run resources.

## 🚀 First launch setup

The application automatically downloads and installs:

- Core ONNX models
- FFmpeg and FFprobe
- ONNX Runtime
- Windows Python worker, pip, NumPy, OpenCV and onnxruntime

Downloads support resume, temporary files and retries. You do not need to install Python, Node.js or Rust manually.

## 🛠️ Build from source

Windows requires Rust stable, Node.js 20+, Visual Studio C++ Build Tools and the Windows SDK:

```powershell
npm ci
cargo install tauri-cli --version "^2" --locked
cargo tauri build --manifest-path src-tauri/Cargo.toml
```

GitHub Actions also builds the Windows x64 installer:

```text
GitHub → Actions → Windows build → Run workflow
```

## 🧪 Development checks

```bash
npm test
npm run build
cargo test --locked --manifest-path src-tauri/Cargo.toml --no-default-features
cargo check --locked --manifest-path src-tauri/Cargo.toml
```

## ⚠️ Scope

- The WindowsRust target focuses on local image and video processing; real-time camera input is excluded.
- Windows uses ONNX Runtime CPU / DirectML instead of macOS CoreML.
- Head replacement and FLUX HeadRuntime were removed to keep installation and first-run setup lightweight.

## ☕ About

FaceFusion Studio is built for creators, privacy-conscious users and local-first AI workflows. Contributions, issue reports, Windows hardware benchmarks and compatibility feedback are welcome.

If this project helps with your face-swap work, video creation or local AI experiments, please **star the project, share it and send feedback**.

Source code is released under the [MIT License](LICENSE). Model weights and third-party runtimes are covered by their own licenses.
