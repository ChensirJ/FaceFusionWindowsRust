# FaceFusion Studio · Windows Rust 版

独立重写版（0.1.0），专注 Windows 原生 Rust/Tauri 工作台。

## 现在能做什么

- Vue 3 + Tauri 2：图片工坊与视频工坊分开，支持图片前后对比、本机视频预览、进度、取消、中英文切换、JSON 参数预设。
- 原生 Rust 推理：YuNet 五点检测 → ArcFace 参考人脸特征（最多 8 张，归一化后融合）→ HyperSwap 1A 256 → 仿射回贴、脸部羽化。可按最大脸、左右或上下顺序选择目标人脸，也可逐张替换检测到的全部人脸；提供检测阈值、椭圆/矩形遮罩、可调色彩转移和可选 MODNet/RMBG 背景抠图；带本地内容检查，预设里不会保存素材或路径。
- Windows 自动模式先尝试 DirectML，会话初始化失败时退回 CPU。也可显式选 CPU，或指定 DirectML 设备编号；强制 DirectML 失败会给出错误。GPU 会话仍可能在 CPU 上执行部分算子。DirectML 与视频硬件编码是两套不同的路径。
- 视频管道逐帧处理，不生成大量临时图片；无脸帧保留，输出 MP4，支持 H.264/HEVC、10–100 质量档位、1080p/720p/480p 输出限制和可选原音轨（不兼容时可转 AAC）。硬件编码会按所选编码试 NVENC / AMF / QSV，最后回退对应的 libx264/libx265。不覆盖输入或已有输出文件，失败和取消不提交成品。
- 默认 4 个 CPU 推理线程、一次一个任务，视频只处理当前帧。按 4 核 8 GB 的使用条件设计；尚无 Windows 下的内存实测或 GTX 1060 性能数据。低内存机器建议先用 720p 短片，虚拟机优先选择 CPU。

**当前未实现**：整头替换、FLUX/LivePortrait 扩展、BiSeNet 遮挡分割、Pixel Boost、GFPGAN、CUDA 专用后端。DeOldify 已支持在提供对应 ONNX 权重时启用。MODNet/RMBG 已支持在提供对应 ONNX 权重时启用。保留现有 Windows 版供需要这些功能时使用。此版换的是脸，不会替换整头；羽化不是语义遮挡识别。视频当前按固定帧率导出，VFR 输入会重采样；不保留字幕和附加视频流。

## GitHub Actions：自动生成 Windows EXE

`.github/workflows/windows-rust-build.yml` 会在推送到 `main` 或 `v*` 标签时，在 `windows-2022` 上执行前端/Rust 测试并生成 x64 NSIS 安装程序，上传为 `FaceFusionWindows-Rust-x64` artifact；标签构建还会把安装程序附加到 GitHub Release。也可以在 Actions 页面手动选择 `x64`、`arm64` 或 `both`（ARM64 需要仓库可用的 `windows-11-arm` runner）。

工作流不下载或提交 ONNX/ORT/FFmpeg 大文件；这些资源按下节说明由构建者在需要可运行推理的分发构建中单独暂存。仅凭工作流 artifact 可验证 EXE 编译和安装器打包，不能代替带匹配模型和运行库的实机验收。

## Windows：生成免装 Python 的测试安装包

本目录是已实现的源码，**不包含已验证的 Windows 安装包**。x64 和 ARM64 是两个独立的目标，模型相同，运行时二进制不能混用。

1. **构建电脑**准备 Windows 11、Visual Studio 2022 C++ Build Tools（加装对应的 x64 / ARM64 MSVC 工具与 Windows SDK）、Rust stable（本机测试 1.100.1）、Node.js 22。安装 Tauri CLI：`cargo install tauri-cli --version "^2" --locked`。
2. 准备以下离线资源：
   - `scripts/models.sha256` 中列出的 4 个本地 ONNX 文件。当前工作区已按清单暂存到 `src-tauri/resources/models`，源码归档不含这些模型。
   - 与目标架构匹配的 ONNX Runtime **1.24.x** 原生运行库。启用 DirectML 时提供 ONNX Runtime DirectML 构建和同架构 `DirectML.dll`，依赖 DLL 按需与它们放在同一目录；使用 CPU 运行库时加 `-CpuOnly`。不能将 x64 DLL 靠仿真加载到原生 ARM64 程序里。
   - 与目标架构匹配的静态 `ffmpeg.exe`、`ffprobe.exe`，且支持 `libx264` 与 `libx265`。这些二进制、模型、第三方许可和通知由构建者提供；脚本不下载权重。若分发安装包，需核对每项资源的再分发权利。
3. 在仓库根目录执行（目录均换成实际绝对路径）：

```powershell
.\scripts\build-windows.ps1 -Architecture x64 -ModelDir 'D:\Assets\models' -OrtDir 'D:\Assets\ort-x64' -FfmpegDir 'D:\Assets\ffmpeg-x64'
```

   Windows 11 ARM VM 用 `-Architecture arm64` 和 ARM64 资源。VM 没有可用 D3D12 设备时，使用 ARM64 CPU 运行库与 `-CpuOnly`。更换架构时使用独立源码副本，避免混入另一架构的资源。

4. 脚本检查模型 SHA-256 和 PE 架构，先测试再打 NSIS 安装程序，结果在 `src-tauri/target/<目标>/release/bundle/nsis/`，同时写入 SHA-256。Tauri 配置让安装程序包含 WebView2 离线安装程序；最终用户不需要装 Python、Node、Rust 或联网下载模型。未做代码签名或干净 Windows VM 安装验证。
5. 安装后打开 **FaceFusion Studio Rust**，看状态是否就绪，添加参考图，选择目标图/视频和新输出路径，点击开始。

[ONNX Runtime DirectML 说明](https://onnxruntime.ai/docs/execution-providers/DirectML-ExecutionProvider) · [Tauri Windows 分发](https://v2.tauri.app/distribute/windows-installer/) · [Tauri 资源打包](https://v2.tauri.app/develop/resources/)

## 在 Mac 上开发与复测

```bash
npm ci
npm test && npm run build
cargo test --locked --manifest-path src-tauri/Cargo.toml --no-default-features -- --include-ignored
cargo check --locked --manifest-path src-tauri/Cargo.toml
```

FFmpeg 集成测试需要本机 `ffmpeg` 和 `ffprobe`。运行桌面版前设 `FACEFUSION_RUST_ORT` 到本机 ONNX Runtime dylib 的绝对路径，可设置 `FACEFUSION_RUST_MODELS`、`FACEFUSION_RUST_FFMPEG`、`FACEFUSION_RUST_FFPROBE`。这些覆盖仅在 Debug 桌面构建读取；Release 从安装资源寻找文件。

```bash
cargo tauri dev
```

无 GUI 调试用 `ff-swap`，其参数是 ORT 库、模型目录、FFmpeg、FFprobe、任务 JSON。示例在 [request.example.json](docs/request.example.json)。[前端用法及预览](docs/FRONTEND.md) · [验证记录](docs/VALIDATION.md)

## 架构与下一阶段

`src-tauri/src/engine` 管模型和合成；`pipeline/video.rs` 管 FFmpeg；`jobs.rs` 用同一引擎处理图片和视频。相较指南的示例，首个可执行版本复用了现有、经本机验证的 YuNet/HyperSwap 模型，未把不同模型的预处理和推理接口混用。DirectML 按文档设置顺序执行且禁用内存模式。

下一步先完成 x64/ARM64 Windows 实机回归与离线安装，再补语义遮挡。整头替换按指南单独做扩展进程，避免轻量主程序依赖整套扩散环境。CI 配置在 `.github/workflows/`，会编译并上传 NSIS 安装器 artifact；不会自动上传模型或运行库。

基于已有 FaceFusion 派生工程；代码许可见 [LICENSE](LICENSE)，模型和运行库适用其各自的授权。
