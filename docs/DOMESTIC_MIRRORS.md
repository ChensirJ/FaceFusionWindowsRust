# 中国大陆网络环境：模型与构建依赖

可以使用中国大陆镜像、企业 OSS、NAS 或局域网文件服务器，但镜像不是项目的信任根。建议流程：

1. 从官方发布页或可信镜像下载；
2. 对照官方 SHA-256（核心模型还要对照 `scripts/models.sha256`）；
3. 确认模型/运行库许可证；
4. 再执行 `scripts/stage-assets.ps1`，不要把权重、密钥或带签名的下载 URL 提交到 GitHub。

## Hugging Face / ModelScope

Hugging Face 兼容下载器可以临时设置：

```powershell
$env:HF_ENDPOINT = 'https://hf-mirror.com'
```

也可以使用 ModelScope、企业 OSS、NAS 或局域网 HTTP 服务。项目只要求最终文件进入本地模型目录并保留固定文件名；核心模型文件名见 `scripts/models.sha256`。不要假设镜像一定同步最新版本，也不要跳过 SHA-256 校验。

## Cargo 与 npm

个人 Windows 构建机可以按组织策略配置镜像；这些配置不会自动进入 GitHub Actions：

```powershell
# npm：当前用户配置
npm config set registry https://registry.npmmirror.com
npm config get registry
```

Cargo 可在用户级 `$HOME/.cargo/config.toml` 配置 sparse 镜像（示例为 rsproxy，使用前请核对组织策略和服务状态）：

```toml
[source.crates-io]
replace-with = "rsproxy-sparse"

[source.rsproxy-sparse]
registry = "sparse+https://rsproxy.cn/index/"

[net]
git-fetch-with-cli = true
```

CI 使用 `Cargo.lock` 和 `npm ci`，不会读取你本机的私有镜像、代理或凭据。若企业 CI 需要镜像，应在 GitHub Actions 的受控环境变量/配置中显式设置，并保留构建日志与锁文件。
