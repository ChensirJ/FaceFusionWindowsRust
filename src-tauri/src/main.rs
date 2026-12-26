#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]
use facefusion_win::{
    engine::{session, REQUIRED_MODELS},
    environment,
    jobs::{self, Kind, Report, Request, Resources},
};
use serde::Serialize;
use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
};
use tauri::{AppHandle, Emitter, Manager, State};
use tauri_plugin_dialog::DialogExt;

type UiResult<T> = Result<T, String>;
#[derive(Clone, Copy, PartialEq, Eq)]
enum Grant {
    Reference,
    ImageIn,
    VideoIn,
    ImageOut,
    VideoOut,
}
struct AppState {
    resources: Resources,
    runtime: Mutex<UiResult<()>>,
    selection: Mutex<HashMap<PathBuf, Vec<Grant>>>,
    task: Mutex<Option<(String, Arc<AtomicBool>)>>,
}
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct Status {
    models_ready: bool,
    dml_available: bool,
    video_ready: bool,
    models_dir: PathBuf,
    details: String,
    optional_features: Vec<String>,
}

#[tauri::command]
fn get_status(state: State<AppState>) -> Status {
    let runtime = state.runtime.lock().map(|value| value.clone()).unwrap_or_else(|_| Err("运行时状态读取失败".into()));
    let missing = REQUIRED_MODELS
        .iter()
        .copied()
        .filter(|name| !state.resources.models.join(name).is_file())
        .collect::<Vec<_>>();
    let video_ready = state.resources.ffmpeg.is_file() && state.resources.ffprobe.is_file();
    let optional_features = [
        ("deoldify", "DeOldify.onnx", "DeOldify 老照片上色"),
        ("background", "MODNet.onnx", "MODNet 背景抠图"),
        ("background", "RMBG14.onnx", "RMBG 背景抠图"),
        ("gfpgan", "gfpgan_1.4.onnx", "GFPGAN 人脸增强"),
        ("realesrgan", "RealESRGANx2.onnx", "RealESRGAN 超分辨率"),
    ]
    .iter()
    .filter(|(_, file, _)| state.resources.models.join(file).is_file())
    .map(|(key, _, _)| (*key).to_string())
    .collect::<Vec<_>>();
    let mut messages = vec![];
    if let Err(msg) = &runtime {
        messages.push(msg.clone());
    }
    if !missing.is_empty() {
        messages.push(format!("缺少模型：{}", missing.join(", ")));
    }
    if !video_ready {
        messages.push("缺少 FFmpeg / FFprobe；只能使用图片工坊。".into());
    }
    if messages.is_empty() {
        messages.push("本地环境就绪。".into());
    }
    Status {
        models_ready: runtime.is_ok() && missing.is_empty(),
        dml_available: runtime.is_ok() && session::directml_available(),
        video_ready,
        models_dir: state.resources.models.clone(),
        details: messages.join(" "),
        optional_features,
    }
}

#[tauri::command]
fn prepare_environment(app: AppHandle) -> UiResult<Vec<String>> {
    let state = app.state::<AppState>();
    let data = app.path().app_data_dir().map_err(|e| e.to_string())?;
    let bin = data.join("bin");
    let python_root = data.join("python");
    environment::download_windows_runtime(&bin).map_err(|e| format!("运行时下载失败：{e:#}"))?;
    environment::download_python_runtime(&python_root).map_err(|e| format!("Python 运行时下载失败：{e:#}"))?;
    let worker = python_root.join("native_onnx_bridge.py");
    if !worker.is_file() { std::fs::write(&worker, include_str!("../../scripts/native_onnx_bridge.py")).map_err(|e| e.to_string())?; }
    std::env::set_var("FACEFUSION_PYTHON", python_root.join("python.exe"));
    let ort = if cfg!(windows) { "onnxruntime.dll" } else if cfg!(target_os = "macos") { "libonnxruntime.dylib" } else { "libonnxruntime.so" };
    let runtime = session::init_library(&bin.join(ort)).map_err(|e| format!("ONNX Runtime 初始化失败：{e:#}"));
    *state.runtime.lock().map_err(|e| e.to_string())? = runtime;
    environment::download_models(&state.resources.models).map_err(|e| format!("环境下载失败：{e:#}"))
}

#[tauri::command]
async fn pick_files(
    app: AppHandle,
    kind: String,
    suggested_name: Option<String>,
) -> UiResult<Vec<String>> {
    let (grant, ext) = match kind.as_str() {
        "reference" => (Grant::Reference, &["png", "jpg", "jpeg", "webp"][..]),
        "image" => (Grant::ImageIn, &["png", "jpg", "jpeg", "webp"][..]),
        "video" => (
            Grant::VideoIn,
            &["mp4", "mov", "mkv", "avi", "webm", "m4v"][..],
        ),
        "image-output" => (Grant::ImageOut, &["png", "jpg", "jpeg"][..]),
        "video-output" => (Grant::VideoOut, &["mp4"][..]),
        _ => return Err("未知文件类型".into()),
    };
    let writing = matches!(grant, Grant::ImageOut | Grant::VideoOut);
    let mut dialog = app.dialog().file().add_filter("FaceFusion", ext);
    if let Some(name) = suggested_name
        .as_ref()
        .and_then(|s| Path::new(s).file_name())
        .filter(|_| writing)
    {
        dialog = dialog.set_file_name(name.to_string_lossy().into_owned());
    }
    let raw = tauri::async_runtime::spawn_blocking(move || {
        if writing {
            dialog.blocking_save_file().into_iter().collect::<Vec<_>>()
        } else if grant == Grant::Reference {
            dialog
                .blocking_pick_files()
                .unwrap_or_default()
                .into_iter()
                .take(8)
                .collect()
        } else {
            dialog.blocking_pick_file().into_iter().collect()
        }
    })
    .await
    .map_err(|e| e.to_string())?;
    let mut paths = vec![];
    let state = app.state::<AppState>();
    let mut selection = state.selection.lock().map_err(|e| e.to_string())?;
    for selected in raw {
        let mut p = selected.into_path().map_err(|e| e.to_string())?;
        if writing && p.extension().is_none() {
            p.set_extension(ext[0]);
        }
        let suffix = p
            .extension()
            .and_then(|x| x.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if !ext.contains(&suffix.as_str()) {
            return Err("文件扩展名不受支持".into());
        }
        if writing && p.exists() {
            return Err("请选择新的输出文件；不会覆盖已有文件。".into());
        }
        if !writing {
            app.asset_protocol_scope()
                .allow_file(&p)
                .map_err(|e| e.to_string())?;
        }
        paths.push(p.to_str().ok_or("文件路径无法用 Unicode 表示")?.to_owned());
        let grants = selection.entry(p).or_default();
        if !grants.contains(&grant) {
            grants.push(grant);
        }
    }
    Ok(paths)
}

struct Running(AppHandle);
impl Drop for Running {
    fn drop(&mut self) {
        if let Ok(mut task) = self.0.state::<AppState>().task.lock() {
            *task = None;
        }
    }
}

#[tauri::command]
async fn start_job(app: AppHandle, request: Request) -> UiResult<Report> {
    let state = app.state::<AppState>();
    state.runtime.lock().map_err(|e| e.to_string())?.clone()?;
    let (input, output) = match request.kind {
        Kind::Image => (Grant::ImageIn, Grant::ImageOut),
        Kind::Video => (Grant::VideoIn, Grant::VideoOut),
    };
    {
        let selected = state.selection.lock().map_err(|e| e.to_string())?;
        let granted = |p: &Path, g| selected.get(p).is_some_and(|v| v.contains(&g));
        if !granted(&request.target, input)
            || !granted(&request.output, output)
            || !request
                .references
                .iter()
                .all(|p| granted(p, Grant::Reference))
        {
            return Err("请先用文件选择器选择输入和输出".into());
        }
    }
    if request.job_id.is_empty() || request.job_id.len() > 128 {
        return Err("任务编号无效".into());
    }
    let cancel = Arc::new(AtomicBool::new(false));
    {
        let mut task = state.task.lock().map_err(|e| e.to_string())?;
        if task.is_some() {
            return Err("已有任务运行中".into());
        }
        *task = Some((request.job_id.clone(), cancel.clone()));
    }
    let resources = state.resources.clone();
    let guard = Running(app.clone());
    tauri::async_runtime::spawn_blocking(move || {
        let _release = guard;
        let report = jobs::run(request, resources, cancel, |value| {
            let _ = app.emit("job-progress", value);
        })
        .map_err(|e| format!("{e:#}"))?;
        let _ = app.asset_protocol_scope().allow_file(&report.output);
        Ok(report)
    })
    .await
    .map_err(|e| format!("任务线程异常：{e}"))?
}

#[tauri::command]
fn cancel_job(state: State<AppState>, job_id: String) -> UiResult<()> {
    if let Some((current, cancel)) = state.task.lock().map_err(|e| e.to_string())?.as_ref() {
        if current == &job_id {
            cancel.store(true, Ordering::Relaxed);
        }
    }
    Ok(())
}

fn main() {
    let result = tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .setup(|app| {
            let local = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("resources");
            let installed = app.path().resource_dir()?.join("resources");
            let base = if cfg!(debug_assertions) && !installed.join("models").is_dir() {
                local
            } else {
                installed
            };
            let data_models = app.path().app_data_dir()?.join("models");
            std::fs::create_dir_all(&data_models).map_err(|e| format!("无法创建模型目录：{e}"))?;
            let bin = if cfg!(windows) { app.path().app_data_dir()?.join("bin") } else { base.join("bin") };
            let (ffmpeg, ffprobe, ort) = if cfg!(windows) {
                ("ffmpeg.exe", "ffprobe.exe", "onnxruntime.dll")
            } else if cfg!(target_os = "macos") {
                ("ffmpeg", "ffprobe", "libonnxruntime.dylib")
            } else {
                ("ffmpeg", "ffprobe", "libonnxruntime.so")
            };
            let dev = |name, default: PathBuf| {
                if cfg!(debug_assertions) {
                    if let Some(path) = std::env::var_os(name) {
                        return PathBuf::from(path);
                    }
                }
                default
            };
            let resources = Resources {
                models: dev("FACEFUSION_RUST_MODELS", data_models),
                ffmpeg: dev("FACEFUSION_RUST_FFMPEG", bin.join(ffmpeg)),
                ffprobe: dev("FACEFUSION_RUST_FFPROBE", bin.join(ffprobe)),
            };
            let runtime = session::init_library(&dev("FACEFUSION_RUST_ORT", bin.join(ort)))
                .map_err(|e| format!("{e:#}"));
            app.manage(AppState {
                resources,
                runtime: Mutex::new(runtime),
                selection: Mutex::default(),
                task: Mutex::default(),
            });
            Ok(())
        })
        .on_window_event(|window, event| {
            if let tauri::WindowEvent::CloseRequested { api, .. } = event {
                if let Some(state) = window.try_state::<AppState>() {
                    if let Ok(task) = state.task.lock() {
                        if let Some((_, cancel)) = task.as_ref() {
                            cancel.store(true, Ordering::Relaxed);
                            // Let FFmpeg children and unfinished output clean up before exiting.
                            api.prevent_close();
                        }
                    }
                }
            }
        })
        .invoke_handler(tauri::generate_handler![
            get_status, prepare_environment, pick_files, start_job, cancel_job
        ])
        .run(tauri::generate_context!());
    if let Err(e) = result {
        eprintln!("FaceFusion Studio: {e}");
    }
}
