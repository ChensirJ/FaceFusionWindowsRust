use anyhow::{bail, Context, Result};
use ort::{
    ep::CPU,
    session::{builder::GraphOptimizationLevel, Session},
};
use std::path::Path;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Backend {
    Cpu,
    Auto,
    DirectMl(i32),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ActiveBackend {
    Cpu,
    DirectMl(i32),
}

thread_local! {
    static THREAD_LIMIT: std::cell::Cell<usize> = const { std::cell::Cell::new(2) };
}

// Sessions are initialized on the job thread. Keep memory and CPU use modest by default.
pub fn set_threads(threads: usize) {
    THREAD_LIMIT.with(|x| x.set(threads.clamp(1, 4)));
}

pub fn init_library(path: &Path) -> Result<()> {
    if !path.is_absolute() || !path.is_file() {
        bail!("找不到 ONNX Runtime：{}", path.display());
    }
    // Load the selected DLL with a safe search restricted to its own folder
    // and standard system directories. This also resolves sibling DirectML.dll.
    #[cfg(windows)]
    {
        use libloading::os::windows::{
            Library, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR,
        };
        static PRELOADED: std::sync::OnceLock<Library> = std::sync::OnceLock::new();
        if PRELOADED.get().is_none() {
            // SAFETY: only called on the packaged ORT library (or explicit CLI path).
            // Keep the module alive for ORT sessions for the life of the process.
            let module = unsafe {
                Library::load_with_flags(
                    path,
                    LOAD_LIBRARY_SEARCH_DEFAULT_DIRS | LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR,
                )
            }
            .with_context(|| {
                format!(
                    "无法加载 {} 或同目录的运行库。请确认 x64 / ARM64 架构匹配。",
                    path.display()
                )
            })?;
            let _ = PRELOADED.set(module);
        }
    }
    ort::init_from(path)
        .with_context(|| format!("无法载入 ONNX Runtime：{}", path.display()))?
        .with_name("facefusion-windows")
        .commit();
    Ok(())
}

pub fn directml_available() -> bool {
    #[cfg(windows)]
    {
        use ort::ep::ExecutionProvider;
        ort::ep::DirectML::default().is_available().unwrap_or(false)
    }
    #[cfg(not(windows))]
    false
}

fn builder_error<T>(e: ort::Error<T>) -> anyhow::Error {
    anyhow::anyhow!(e.to_string())
}

pub fn create(path: &Path, backend: Backend) -> Result<(Session, ActiveBackend)> {
    #[cfg(windows)]
    if backend != Backend::Cpu {
        let device = if let Backend::DirectMl(n) = backend {
            n
        } else {
            0
        };
        let result = (|| -> Result<_> {
            let b = Session::builder()
                .map_err(builder_error)?
                .with_intra_threads(THREAD_LIMIT.with(|x| x.get()))
                .map_err(builder_error)?
                .with_parallel_execution(false)
                .map_err(builder_error)?
                .with_memory_pattern(false)
                .map_err(builder_error)?
                .with_optimization_level(GraphOptimizationLevel::Level3)
                .map_err(builder_error)?;
            let session = b
                .with_execution_providers([
                    ort::ep::DirectML::default()
                        .with_device_id(device)
                        .build()
                        .error_on_failure(),
                    CPU::default().build(),
                ])
                .map_err(builder_error)?
                .commit_from_file(path)
                .map_err(builder_error)?;
            Ok((session, ActiveBackend::DirectMl(device)))
        })();
        match (backend, result) {
            (_, Ok(session)) => return Ok(session),
            (Backend::DirectMl(_), Err(e)) => {
                return Err(e).context("DirectML 初始化失败；请选择自动或 CPU，或检查显卡驱动")
            }
            (Backend::Auto, Err(e)) => {
                eprintln!("DirectML unavailable on this model; using CPU: {e:#}")
            }
            _ => unreachable!(),
        }
    }
    #[cfg(not(windows))]
    if matches!(backend, Backend::DirectMl(_)) {
        bail!("DirectML 仅支持 Windows");
    }

    let session = Session::builder()
        .map_err(builder_error)?
        .with_intra_threads(THREAD_LIMIT.with(|x| x.get()))
        .map_err(builder_error)?
        .with_parallel_execution(false)
        .map_err(builder_error)?
        .with_optimization_level(GraphOptimizationLevel::Level1)
        .map_err(builder_error)?
        .with_execution_providers([CPU::default().build().error_on_failure()])
        .map_err(builder_error)?
        .commit_from_file(path)
        .map_err(builder_error)
        .with_context(|| format!("无法加载模型 {}", path.display()))?;
    Ok((session, ActiveBackend::Cpu))
}
