# FaceFusion Studio · Windows Rust 版

独立重写版（0.1.0），专注 Windows 原生 Rust/Tauri 工作台。

## 现在能做什么

- Vue 3 + Tauri 2：图片工坊与视频工坊分开，支持图片前后对比、本机视频预览、进度、取消、中英文切换、JSON 参数预设。
- 原生 Rust 推理：YuNet 五点检测 → ArcFace 参考人脸特征（最多 8 张，归一化后融合）→ HyperSwap 1A 256 → 仿射回贴、脸部羽化。可按最大脸、左右或上下顺序选择目标人脸，也可逐张替换检测到的全部人脸；提供检测阈值、椭圆/矩形遮罩、可调色彩转移和可选 MODNet/RMBG 背景抠图；带本地内容检查，预设里不会保存素材或路径。
- 可选原生 ONNX 扩展：DeOldify 黑白上色、MODNet/RMBG 背景抠图（模糊/黑/白/绿幕填充）、LivePortrait 表情/头部编辑。启用前请按“模型与运行环境准备”放置对应权重；缺少权重时任务会明确报错。
- Windows 自动模式先尝试 DirectML，会话初始化失败时退回 CPU。也可显式选 CPU，或指定 DirectML 设备编号；强制 DirectML 失败会给出错误。GPU 会话仍可能在 CPU 上执行部分算子。DirectML 与视频硬件编码是两套不同的路径。
- 视频管道逐帧处理，不生成大量临时图片；无脸帧保留，输出 MP4，支持 H.264/HEVC、10–100 质量档位、1080p/720p/480p 输出限制和可选原音轨（不兼容时可转 AAC）。硬件编码会按所选编码试 NVENC / AMF / QSV，最后回退对应的 libx264/libx265。不覆盖输入或已有输出文件，失败和取消不提交成品。
- 默认 4 个 CPU 推理线程、一次一个任务，视频只处理当前帧。按 4 核 8 GB 的使用条件设计；尚无 Windows 下的内存实测或 GTX 1060 性能数据。低内存机器建议先用 720p 短片，虚拟机优先选择 CPU。

**仍有限制**：Wav2Lip、FLUX 逐帧生成、整头替换和 CUDA 专用后端尚未接入主 Rust 管线；BiSeNet 语义区域遮罩也尚未提供。LivePortrait 这里指 ONNX 表情/头部编辑，不是 FLUX 整头替换。此版换的是脸，不会替换整头；视频按固定帧率导出，VFR 输入会重采样；不保留字幕和附加视频流。

## GitHub Actions：自动生成 Windows EXE

`.github/workflows/windows-rust-build.yml` 会在推送到 `main` 或 `v*` 标签时，在 `windows-2022` 上执行前端/Rust 测试并生成 x64 NSIS 安装程序，上传为 `FaceFusionWindows-Rust-x64` artifact；标签构建还会把安装程序附加到 GitHub Release。也可以在 Actions 页面手动选择 `x64`、`arm64` 或 `both`（ARM64 需要仓库可用的 `windows-11-arm` runner）。

工作流不下载或提交 ONNX/ORT/FFmpeg 大文件；这些资源按下节说明由构建者在需要可运行推理的分发构建中单独暂存。仅凭工作流 artifact 可验证 EXE 编译和安装器打包，不能代替带匹配模型和运行库的实机验收。

## 模型与运行环境准备

应用和构建脚本都**不自动下载模型**，因此不会因为网络源变化而偷偷替换权重。建议在可控机器上下载、核对 SHA-256 后，把资源复制到本地资产目录；不要把未授权权重或运行库提交到 GitHub。

### 必需模型

`scripts/models.sha256` 列出的 4 个文件是核心换脸所需模型：`yunet_2023_mar.onnx`、`arcface_w600k_r50.onnx`、`hyperswap_1a_256.onnx`、`NSFWGuard.onnx`。文件名必须保持不变。

### 可选模型

`stage-assets.ps1` 会在存在时一并暂存：

- `DeOldify.onnx`：黑白上色；
- `MODNet.onnx` 或 `RMBG14.onnx`：背景抠图；
- `LivePortrait/live_portrait_feature_extractor.onnx`、`live_portrait_motion_extractor.onnx`、`live_portrait_generator.onnx`、`live_portrait_stitcher.onnx`：表情/头部编辑；
- `gfpgan_1.4.onnx`：脸部增强；
- `RealESRGANx2.onnx`：全画面增强（视频中会保持输出尺寸）。

Wav2Lip、FLUX 逐帧生成、整头替换和 BiSeNet 语义区域遮罩仍未接入主 Rust 任务管线。

### 运行库

- 与目标架构匹配的 ONNX Runtime **1.24.x** 原生运行库。启用 DirectML 时提供同架构 `DirectML.dll`；使用 CPU 运行库时加 `-CpuOnly`。不能将 x64 DLL 靠仿真加载到原生 ARM64 程序里。
- 与目标架构匹配的静态 `ffmpeg.exe`、`ffprobe.exe`，支持 `libx264` 与 `libx265`。模型、运行库、FFmpeg 和第三方许可由构建者自行提供并核对再分发权利。

### 中国大陆网络环境 / 国内镜像

可以使用国内镜像或企业对象存储，但本项目不绑定某个第三方下载站，也不会把镜像内容视为可信权重。推荐流程是：从官方发布页或你信任的国内镜像下载 → 对照官方 SHA-256（核心模型还要对照 `scripts/models.sha256`）→ 再执行暂存脚本。

- Hugging Face 兼容下载器可临时设置 `HF_ENDPOINT=https://hf-mirror.com`；镜像可用性、文件完整性和授权仍需自行核验，不能把该环境变量当成项目硬依赖。
- ModelScope、公司 OSS、NAS 或局域网 HTTP 服务也可以使用：只要最终文件复制到 `D:\Assets\models` 并保持上面的文件名即可。不要在公共仓库写入带密钥的下载 URL。
- Rust/Node/工具链依赖默认仍走 crates.io/npm。大陆构建机可按组织策略配置 Cargo sparse 镜像（例如 rsproxy.cn）和 npm 私有/镜像 registry，但 CI 工作流不会读取个人机器的镜像配置；构建日志应保留依赖锁文件和校验记录。

## Windows：生成免装 Python 的测试安装包

x64 和 ARM64 是两个独立目标，运行时二进制不能混用。构建电脑准备 Windows 11、Visual Studio 2022 C++ Build Tools（对应架构的 MSVC 工具与 Windows SDK）、Rust stable、Node.js 22，并安装 Tauri CLI：`cargo install tauri-cli --version "^2" --locked`。

1. 准备模型、ONNX Runtime 和 FFmpeg 目录（可来自官方源、国内镜像或企业内网；先完成校验）。
2. 在仓库根目录执行（目录均换成实际绝对路径）：

```powershell
.\scripts\build-windows.ps1 -Architecture x64 -ModelDir 'D:\Assets\models' -OrtDir 'D:\Assets\ort-x64' -FfmpegDir 'D:\Assets\ffmpeg-x64'
```

Windows 11 ARM VM 用 `-Architecture arm64` 和 ARM64 资源；没有可用 D3D12 设备时使用 ARM64 CPU 运行库与 `-CpuOnly`。脚本检查模型 SHA-256 和 PE 架构，先测试再打 NSIS 安装程序。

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

无 GUI 调试用 `ff-swap`，其参数是 ORT 库、模型目录、FFmpeg、FFprobe、任务 JSON。示例在 [request.example.json](docs/request.example.json)。[前端用法及预览](docs/FRONTEND.md) · [中国大陆镜像说明](docs/DOMESTIC_MIRRORS.md) · [验证记录](docs/VALIDATION.md)

## 架构与下一阶段

`src-tauri/src/engine` 管模型和合成；`pipeline/video.rs` 管 FFmpeg；`jobs.rs` 用同一引擎处理图片和视频。相较指南的示例，首个可执行版本复用了现有、经本机验证的 YuNet/HyperSwap 模型，未把不同模型的预处理和推理接口混用。DirectML 按文档设置顺序执行且禁用内存模式。

下一步先完成 x64/ARM64 Windows 实机回归与离线安装，再补语义遮挡。整头替换按指南单独做扩展进程，避免轻量主程序依赖整套扩散环境。CI 配置在 `.github/workflows/`，会编译并上传 NSIS 安装器 artifact；不会自动上传模型或运行库。

基于已有 FaceFusion 派生工程；代码许可见 [LICENSE](LICENSE)，模型和运行库适用其各自的授权。
