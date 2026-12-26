# 0.1.0 · 本机验证与未测项

测试机器：macOS Apple Silicon（arm64），Rust 1.100.1。CLI 最终集成测试使用微软原生 ONNX Runtime 1.24.4 dylib、2 个 CPU 推理线程、4 个清单模型，不调用 Python 推理进程。没有上传输入素材。

| 检查 | 结果 |
| --- | --- |
| 附件方案 | 作为架构参考，实际以构建工具、模型接口和本机测试为准 |
| Vue 构建、设置单元测试 | Vite 生产构建成功，3/3 通过 |
| 前端交互 | 本机 Chrome 模拟 IPC；图片/视频、素材选择、保存路径、进度、取消通过，非 Windows WebView2 |
| Rust 核心 | 6/6 通过；覆盖几何退化、旋转/姿态对齐、遮罩合成、视频完整帧、截断帧、取消/失败/不覆盖 |
| 真模型图片 | 两组 608×608 短/长发素材推理成功；保持原尺寸、像素确实变化，空白帧保持原样 |
| 真模型视频 | CPU 版导出 416×738、6 fps、6 帧 H.264。与只转码（融合强度 0）输出对照，6 帧均有明确像素变化；样片无音轨 |
| 最终版本峰值 RSS | 该图片约 1.97 GB，6 帧视频约 2.19 GB（macOS 主进程数据，不代表 Windows 或长视频） |
| Tauri | 在 Mac 上成功编译；带本机模型和 ORT 库短时启动，未退出。未用此窗口手工完成整条导出操作 |
| Windows x64 / ARM64 安装、DirectML 及硬件编码 | **未实测**；没有产出 Windows EXE/MSI。CI 与安装脚本已提供，未运行在 Windows |
| 有音轨视频、低配性能、长视频 | 未实测；不能以本机 6 帧样片代替 |

项目工作区保留开发记录：`.verify/core-test-final.log`、`.verify/desktop-build.log`、`.verify/engine-smoke/`、`.verify/video-smoke/`、`.verify/final/`，以及模型清单 `scripts/models.sha256`。测试素材、模型、构建缓存、运行库不进源码包。

## Windows 验收清单

- x64 与原生 ARM64 分别构建；在不安装 Python 的干净 Windows 环境启动，确认模型就绪。
- CPU 基线：4 核 8 GB，选 2 线程，完成 JPEG/PNG 和有、无音轨视频；检查帧率、音画同步、内存与取消清理。
- DirectML：以 GTX 1060 或其他 D3D12 设备实跑，核对 CPU/DirectML 日志与结果；无显卡的 VM 检查自动回退。
- 尝试从同一输入创建一个新输出，再用相同路径运行以确认不会覆盖。离线安装另验 WebView2；公开分发前处理代码签名和第三方授权。

此改动为独立目录和一份 Windows CI 文件，未将现有 Mac/Windows 代码迁移或覆盖。可继续启动现有版本。

## 0.1.0 parity 增补（本次）

- `npm test --prefix WindowsRust`：10/10 通过，覆盖参数边界、预设往返、全部人脸请求映射和路径默认名。
- `cargo fmt --manifest-path WindowsRust/src-tauri/Cargo.toml -- --check`：通过。
- `npm run build --prefix WindowsRust`：Vite 生产构建成功（1564 modules，输出 `dist/assets/index-CX5bFSZf.js`）。构建使用本机已有的 Node 依赖副本；未联网下载依赖。
- Rust `cargo check/test`：本次未完成；环境无法解析 `index.crates.io`，且工作区没有完整 Cargo registry 缓存。
- 新增的多脸模式、检测阈值、排序/序号、色彩转移、视频编码质量映射与椭圆/矩形遮罩尚未在 Windows x64/ARM64 真机和真实多脸样片上验收。
