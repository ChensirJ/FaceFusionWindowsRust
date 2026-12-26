use anyhow::{bail, ensure, Context, Result};
use image::{ImageFormat, ImageReader, Limits, RgbImage};
use serde::{Deserialize, Serialize};
use std::{
    io::{BufWriter, Write},
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
};

use crate::{
    engine::{
        colorizer::Colorizer,
        session::{self, ActiveBackend, Backend},
        FaceOrder, FaceSwapper, MaskMode, NoFace, SwapOptions,
    },
    pipeline::video::{input_fps, process_video, VideoCodec, VideoOptions},
};

#[derive(Clone, Copy, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    Image,
    Video,
}

#[derive(Clone, Copy, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Device {
    Auto,
    Cpu,
    DirectMl,
}

#[derive(Clone, Copy, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Operation {
    Swap,
    Colorize,
    Background,
    Upscale,
    Enhance,
    Semantic,
    Liveportrait,
    Wav2lip,
    Debugger,
    Age,
}

fn default_confidence() -> f32 {
    SwapOptions::default().confidence
}

fn default_color_transfer_strength() -> f32 {
    SwapOptions::default().color_transfer_strength
}

fn default_video_quality() -> u8 {
    80
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Request {
    pub job_id: String,
    pub kind: Kind,
    pub references: Vec<PathBuf>,
    pub target: PathBuf,
    pub output: PathBuf,
    #[serde(default = "default_operation")]
    pub operation: Operation,
    #[serde(default = "default_background_fill")]
    pub background_fill: String,
    pub backend: Device,
    pub device_id: i32,
    pub threads: usize,
    /// YuNet face score threshold (0.2–1.0). Defaults for older request JSON.
    #[serde(default = "default_confidence")]
    pub confidence: f32,
    #[serde(default)]
    pub face_index: usize,
    #[serde(default)]
    pub all_faces: bool,
    #[serde(default)]
    pub face_order: FaceOrder,
    #[serde(default)]
    pub mask_mode: MaskMode,
    #[serde(default)]
    pub color_transfer: bool,
    #[serde(default = "default_color_transfer_strength")]
    pub color_transfer_strength: f32,
    #[serde(default = "default_mask_scale")] pub mask_scale: f32,
    #[serde(default)] pub mask_padding: [f32; 4],
    #[serde(default)]
    pub video_codec: VideoCodec,
    #[serde(default = "default_video_quality")]
    pub video_quality: u8,
    pub blend: f32,
    pub feather: f32,
    #[serde(default)]
    pub hardware_encode: bool,
    #[serde(default)]
    pub pixel_boost: bool,
    #[serde(default)] pub live_portrait_pitch: f32,
    #[serde(default)] pub live_portrait_yaw: f32,
    #[serde(default)] pub live_portrait_roll: f32,
    #[serde(default)] pub live_portrait_smile: f32,
    #[serde(default)] pub live_portrait_mouth_open: f32,
    #[serde(default)] pub live_portrait_eyebrow: f32,
    #[serde(default)] pub live_portrait_gaze_h: f32,
    #[serde(default)] pub live_portrait_gaze_v: f32,
    #[serde(default)] pub age_direction: f32,
    #[serde(default)]
    pub trim_start: f64,
    #[serde(default)]
    pub trim_end: f64,
}

fn default_operation() -> Operation { Operation::Swap }
fn default_background_fill() -> String { "black".into() }
fn default_mask_scale() -> f32 { 1.0 }

#[derive(Clone)]
pub struct Resources {
    pub models: PathBuf,
    pub ffmpeg: PathBuf,
    pub ffprobe: PathBuf,
}

#[derive(Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Progress {
    pub job_id: String,
    pub phase: &'static str,
    pub done: Option<u64>,
    pub total: Option<u64>,
    pub message: String,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Report {
    pub output: PathBuf,
    pub backend: String,
    pub processed_frames: u64,
    pub encoder: Option<String>,
}

/// Validate all request fields that can be checked without loading ONNX
/// sessions.  Keeping these checks up front gives the desktop UI (and the
/// `ff-swap` diagnostic binary) a deterministic, cheap error instead of
/// spending time loading a model only to reject an invalid destination.
fn validate_request(request: &Request) -> Result<()> {
    if request.operation != Operation::Swap {
        ensure!(matches!(request.operation, Operation::Wav2lip | Operation::Liveportrait | Operation::Debugger | Operation::Age | Operation::Colorize | Operation::Background | Operation::Upscale | Operation::Enhance | Operation::Semantic), "不支持的扩展模式");
        ensure!(matches!(request.operation, Operation::Liveportrait) || request.references.is_empty(), "当前扩展模式不需要参考人脸");
    }
    if matches!(request.operation, Operation::Swap | Operation::Liveportrait) {
        ensure!((1..=8).contains(&request.references.len()), "请选择 1 到 8 张参考图");
    }
    ensure!(
        (0.0..=1.0).contains(&request.blend) && (0.0..=1.0).contains(&request.feather),
        "参数超出范围"
    );
    ensure!(
        (0.2..=1.0).contains(&request.confidence),
        "检测置信度应为 0.2～1.0"
    );
    ensure!((1..=4).contains(&request.threads), "CPU 线程数应为 1～4");
    ensure!(request.face_index <= 63, "人脸序号超出范围");
    ensure!((0..=63).contains(&request.device_id), "GPU 编号超出范围");
    ensure!(
        (0.0..=1.0).contains(&request.color_transfer_strength),
        "色彩转移强度应为 0～1"
    );
    ensure!(
        (10..=100).contains(&request.video_quality),
        "视频质量应为 10～100"
    );
    ensure!(request.trim_start.is_finite() && request.trim_start >= 0.0, "视频开始时间无效");
    ensure!(request.trim_end.is_finite() && request.trim_end >= 0.0, "视频结束时间无效");
    ensure!(request.trim_end == 0.0 || request.trim_end > request.trim_start, "视频结束时间必须大于开始时间");
    ensure!(
        !request.job_id.is_empty() && request.job_id.len() <= 128,
        "任务编号无效"
    );
    ensure!(request.target.is_file(), "找不到目标文件");
    for (index, reference) in request.references.iter().enumerate() {
        ensure!(
            reference.is_file(),
            "找不到参考图 {}：{}",
            index + 1,
            reference.display()
        );
    }

    // The image writer and video pipeline intentionally support a small,
    // explicit set of formats.  Rejecting a typo here is preferable to a
    // late model inference failure, and keeps the CLI contract in sync with
    // the native file picker.
    let output_ext = request
        .output
        .extension()
        .and_then(|value| value.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    match request.kind {
        Kind::Image => ensure!(
            matches!(output_ext.as_str(), "png" | "jpg" | "jpeg"),
            "图片输出须为 PNG 或 JPEG"
        ),
        Kind::Video => ensure!(output_ext == "mp4", "视频输出须为 MP4"),
    }
    let parent = request
        .output
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    ensure!(parent.is_dir(), "输出目录不存在：{}", parent.display());
    ensure!(
        request.output.file_name().is_some(),
        "请选择有效的输出文件名"
    );
    ensure!(!request.output.exists(), "请选择不存在的输出文件");
    Ok(())
}

fn load_image(p: &Path) -> Result<RgbImage> {
    let mut reader = ImageReader::open(p)
        .with_context(|| format!("无法读取 {}", p.display()))?
        .with_guessed_format()?;
    let mut limits = Limits::default();
    limits.max_image_width = Some(8192);
    limits.max_image_height = Some(8192);
    limits.max_alloc = Some(256 * 1024 * 1024);
    reader.limits(limits);
    use image::ImageDecoder;
    let mut decoder = reader.into_decoder()?;
    let orientation = decoder.orientation()?;
    let mut image = image::DynamicImage::from_decoder(decoder)?;
    image.apply_orientation(orientation);
    Ok(image.into_rgb8())
}

fn cancelled(cancel: &AtomicBool) -> Result<()> {
    ensure!(!cancel.load(Ordering::Relaxed), "任务已取消");
    Ok(())
}

fn save_image(p: &Path, result: RgbImage, cancel: &AtomicBool) -> Result<()> {
    let dir = p
        .parent()
        .filter(|x| !x.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let mut temp = tempfile::NamedTempFile::new_in(dir).context("无法创建导出临时文件")?;
    let ext = p
        .extension()
        .and_then(|x| x.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let format = match ext.as_str() {
        "png" => ImageFormat::Png,
        "jpg" | "jpeg" => ImageFormat::Jpeg,
        _ => bail!("图片输出须为 PNG 或 JPEG"),
    };
    {
        let mut writer = BufWriter::new(temp.as_file_mut());
        image::DynamicImage::ImageRgb8(result).write_to(&mut writer, format)?;
        writer.flush()?;
    }
    cancelled(cancel)?;
    temp.persist_noclobber(p)
        .context("写入失败，目标文件可能已存在")?;
    Ok(())
}

pub fn run(
    request: Request,
    resources: Resources,
    cancel: Arc<AtomicBool>,
    progress: impl Fn(Progress),
) -> Result<Report> {
    validate_request(&request)?;
    cancelled(&cancel)?;

    let mut pixel_upscaler = if request.pixel_boost && request.kind == Kind::Video {
        let boost_backend = match request.backend { Device::Auto => Backend::Auto, Device::Cpu => Backend::Cpu, Device::DirectMl => Backend::DirectMl(request.device_id) };
        Some(crate::engine::upscaler::Upscaler::load(&resources.models, boost_backend)
            .context("Pixel Boost 需要 RealESRGANx2.onnx")?)
    } else { None };
    let emit = |phase, done, total, message| {
        progress(Progress {
            job_id: request.job_id.clone(),
            phase,
            done,
            total,
            message,
        })
    };
    if request.operation == Operation::Debugger {
        ensure!(request.kind == Kind::Image, "Face debugger 当前支持图片");
        let model = resources.models.join("yunet_2023_mar.onnx");
        ensure!(model.is_file(), "缺少模型：yunet_2023_mar.onnx");
        let (mut detector, _) = session::create(&model, Backend::Cpu)?;
        let source = load_image(&request.target)?;
        let points = crate::engine::detector::landmarks(&mut detector, &source, &SwapOptions::default())?;
        let mut result = source;
        for point in points { let (cx, cy) = (point[0].round() as i32, point[1].round() as i32); for dy in -4..=4 { for dx in -4..=4 { if dx * dx + dy * dy <= 16 { let x = cx + dx; let y = cy + dy; if x >= 0 && y >= 0 && (x as u32) < result.width() && (y as u32) < result.height() { result.put_pixel(x as u32, y as u32, image::Rgb([255, 64, 64])); } } } } }
        save_image(&request.output, result, &cancel)?;
        return Ok(Report { output: request.output, backend: "YuNet debugger".into(), processed_frames: 1, encoder: None });
    }
    if request.operation == Operation::Age {
        let runtime = crate::engine::age::FranRuntime::resolve()?;
        let mut session = crate::engine::age::FranSession::new(&runtime)?;
        let detector_path = resources.models.join("yunet_2023_mar.onnx");
        let (mut detector, _) = session::create(&detector_path, Backend::Cpu)?;
        if request.kind == Kind::Image {
            let source = load_image(&request.target)?;
            let points = crate::engine::detector::landmarks(&mut detector, &source, &SwapOptions::default())?;
            let result = session.apply(&source, vec![points], request.age_direction)?;
            save_image(&request.output, result, &cancel)?;
            return Ok(Report { output: request.output, backend: format!("FRAN ({})", runtime.root.display()), processed_frames: 1, encoder: None });
        }
        let guard_path = resources.models.join("NSFWGuard.onnx");
        ensure!(guard_path.is_file(), "缺少模型：NSFWGuard.onnx");
        let (mut guard, _) = session::create(&guard_path, Backend::Cpu)?;
        let report = process_video(&VideoOptions { ffmpeg: resources.ffmpeg, ffprobe: resources.ffprobe, input: request.target, output: request.output.clone(), hardware_encode: request.hardware_encode, codec: request.video_codec, quality: request.video_quality, trim_start: request.trim_start, trim_end: request.trim_end }, &cancel, |frame| {
            crate::engine::check_content(&mut guard, frame)?;
            let points = crate::engine::detector::landmarks(&mut detector, frame, &SwapOptions::default())?;
            *frame = session.apply(frame, vec![points], request.age_direction)?;
            Ok(())
        }, |p| emit("processing", Some(p.processed), p.estimated_total, format!("FRAN · {}", p.encoder)))?;
        return Ok(Report { output: request.output, backend: format!("FRAN ({})", runtime.root.display()), processed_frames: report.frames, encoder: Some(report.encoder.to_owned()) });
    }
    if request.operation == Operation::Wav2lip && request.kind == Kind::Video {
        let backend = match request.backend { Device::Auto => Backend::Auto, Device::Cpu => Backend::Cpu, Device::DirectMl => Backend::DirectMl(0) };
        let mut lips = crate::engine::wav2lip::Wav2Lip::load(&resources.models, backend)?;
        let guard_path = resources.models.join("NSFWGuard.onnx");
        anyhow::ensure!(guard_path.is_file(), "缺少模型：NSFWGuard.onnx");
        let (mut nsfw_guard, _) = session::create(&guard_path, Backend::Cpu)?;
        let samples = crate::pipeline::audio::decode_pcm16(&resources.ffmpeg, &request.target)?;
        let fps = input_fps(&resources.ffprobe, &request.target)?;
        let windows = crate::pipeline::audio::mel_windows(&samples, fps);
        let mut frame_number = 0u64;
        let report = process_video(&VideoOptions { ffmpeg: resources.ffmpeg, ffprobe: resources.ffprobe, input: request.target, output: request.output.clone(), hardware_encode: request.hardware_encode, codec: request.video_codec, quality: request.video_quality, trim_start: request.trim_start, trim_end: request.trim_end }, &cancel, |frame| {
            crate::engine::check_content(&mut nsfw_guard, frame)?;
            let mel = crate::engine::wav2lip::mel_for_video_frame(&windows, frame_number, fps)?;
            let generated = lips.drive_frame(frame, mel)?;
            crate::engine::wav2lip::composite_mouth(frame, &generated);
            frame_number += 1;
            Ok(())
        }, |p| emit("processing", Some(p.processed), p.estimated_total, format!("Wav2Lip · {}", p.encoder)))?;
        return Ok(Report { output: request.output, backend: "Wav2Lip".into(), processed_frames: report.frames, encoder: Some(report.encoder.to_owned()) });
    }
    if request.kind == Kind::Video && matches!(request.operation, Operation::Colorize | Operation::Background | Operation::Upscale | Operation::Enhance | Operation::Semantic) {
        let backend = match request.backend { Device::Auto => Backend::Auto, Device::Cpu => Backend::Cpu, Device::DirectMl => Backend::DirectMl(0) };
        let guard_path = resources.models.join("NSFWGuard.onnx");
        ensure!(guard_path.is_file(), "缺少模型：NSFWGuard.onnx");
        let (mut guard, _) = session::create(&guard_path, Backend::Cpu)?;
        let mut pixel_upscaler = if request.pixel_boost {
            Some(crate::engine::upscaler::Upscaler::load(&resources.models, backend)
                .context("Pixel Boost 需要 RealESRGANx2.onnx")?)
        } else { None };
        let mut processor: Box<dyn FnMut(&mut RgbImage) -> Result<()>> = match request.operation {
            Operation::Colorize => { let mut model = Colorizer::load(&resources.models, backend)?; Box::new(move |frame| { *frame = model.apply(frame)?; Ok(()) }) }
            Operation::Background => { let mut model = crate::engine::background::BackgroundRemover::load(&resources.models, backend)?; let fill = match request.background_fill.as_str() { "white" => crate::engine::background::Fill::White, "green" => crate::engine::background::Fill::Green, "transparent" => crate::engine::background::Fill::Transparent, "blur" => crate::engine::background::Fill::Blur, _ => crate::engine::background::Fill::Black }; Box::new(move |frame| { *frame = model.apply(frame, fill)?; Ok(()) }) }
            Operation::Upscale => { let mut model = crate::engine::upscaler::Upscaler::load(&resources.models, backend)?; Box::new(move |frame| { let size = frame.dimensions(); let enhanced = model.apply(frame)?; *frame = image::imageops::resize(&enhanced, size.0, size.1, image::imageops::FilterType::Lanczos3); Ok(()) }) }
            Operation::Enhance => { let mut model = crate::engine::enhancer::Enhancer::load(&resources.models, backend)?; Box::new(move |frame| { *frame = model.apply(frame)?; Ok(()) }) }
            Operation::Semantic => { let mut model = crate::engine::semantic::SemanticMask::load(&resources.models, backend)?; Box::new(move |frame| { *frame = model.apply(frame, [0, 0, 0])?; Ok(()) }) }
            _ => unreachable!(),
        };
        let report = process_video(&VideoOptions { ffmpeg: resources.ffmpeg, ffprobe: resources.ffprobe, input: request.target, output: request.output.clone(), hardware_encode: request.hardware_encode, codec: request.video_codec, quality: request.video_quality, trim_start: request.trim_start, trim_end: request.trim_end }, &cancel, |frame| {
            crate::engine::check_content(&mut guard, frame)?;
            processor(frame)?;
            if let Some(upscaler) = pixel_upscaler.as_mut() {
                let size = frame.dimensions();
                let enhanced = upscaler.apply(frame)?;
                *frame = image::imageops::resize(&enhanced, size.0, size.1, image::imageops::FilterType::Lanczos3);
            }
            Ok(())
        }, |p| emit("processing", Some(p.processed), p.estimated_total, format!("扩展处理 · {}", p.encoder)))?;
        return Ok(Report { output: request.output, backend: "Video extension".into(), processed_frames: report.frames, encoder: Some(report.encoder.to_owned()) });
    }
    if request.operation == Operation::Colorize {
        let backend = match request.backend { Device::Auto => Backend::Auto, Device::Cpu => Backend::Cpu, Device::DirectMl => Backend::DirectMl(0) };
        let mut colorizer = Colorizer::load(&resources.models, backend)?;
        let source = load_image(&request.target)?;
        crate::engine::check_image_content(&resources.models, &source)?;
        emit("processing", Some(0), Some(1), "正在执行 DeOldify 上色".into());
        let result = colorizer.apply(&source)?;
        save_image(&request.output, result, &cancel)?;
        return Ok(Report { output: request.output, backend: "DeOldify".into(), processed_frames: 1, encoder: None });
    }
    if request.operation == Operation::Background {
        let backend = match request.backend { Device::Auto => Backend::Auto, Device::Cpu => Backend::Cpu, Device::DirectMl => Backend::DirectMl(0) };
        let mut remover = crate::engine::background::BackgroundRemover::load(&resources.models, backend)?;
        let source = load_image(&request.target)?;
        crate::engine::check_image_content(&resources.models, &source)?;
        let fill = match request.background_fill.as_str() { "white" => crate::engine::background::Fill::White, "green" => crate::engine::background::Fill::Green, "transparent" => crate::engine::background::Fill::Transparent, "blur" => crate::engine::background::Fill::Blur, _ => crate::engine::background::Fill::Black };
        emit("processing", Some(0), Some(1), "正在执行背景抠图".into());
        let result = remover.apply(&source, fill)?;
        save_image(&request.output, result, &cancel)?;
        return Ok(Report { output: request.output, backend: "MODNet/RMBG".into(), processed_frames: 1, encoder: None });
    }
    if request.operation == Operation::Upscale {
        let backend = match request.backend { Device::Auto => Backend::Auto, Device::Cpu => Backend::Cpu, Device::DirectMl => Backend::DirectMl(0) };
        let mut upscaler = crate::engine::upscaler::Upscaler::load(&resources.models, backend)?;
        let source = load_image(&request.target)?;
        crate::engine::check_image_content(&resources.models, &source)?;
        emit("processing", Some(0), Some(1), "正在执行 RealESRGAN 超分".into());
        let result = upscaler.apply(&source)?;
        save_image(&request.output, result, &cancel)?;
        return Ok(Report { output: request.output, backend: "RealESRGAN".into(), processed_frames: 1, encoder: None });
    }
    if request.operation == Operation::Enhance {
        let backend = match request.backend { Device::Auto => Backend::Auto, Device::Cpu => Backend::Cpu, Device::DirectMl => Backend::DirectMl(0) };
        let mut enhancer = crate::engine::enhancer::Enhancer::load(&resources.models, backend)?;
        let source = load_image(&request.target)?;
        crate::engine::check_image_content(&resources.models, &source)?;
        emit("processing", Some(0), Some(1), "正在执行 GFPGAN 人脸增强".into());
        let result = enhancer.apply(&source)?;
        save_image(&request.output, result, &cancel)?;
        return Ok(Report { output: request.output, backend: "GFPGAN".into(), processed_frames: 1, encoder: None });
    }
    if request.operation == Operation::Semantic {
        let backend = match request.backend { Device::Auto => Backend::Auto, Device::Cpu => Backend::Cpu, Device::DirectMl => Backend::DirectMl(0) };
        let mut mask = crate::engine::semantic::SemanticMask::load(&resources.models, backend)?;
        let source = load_image(&request.target)?;
        crate::engine::check_image_content(&resources.models, &source)?;
        emit("processing", Some(0), Some(1), "正在执行 BiSeNet 语义遮罩".into());
        let result = mask.apply(&source, [0, 0, 0])?;
        save_image(&request.output, result, &cancel)?;
        return Ok(Report { output: request.output, backend: "BiSeNet".into(), processed_frames: 1, encoder: None });
    }
    if request.operation == Operation::Liveportrait {
        let backend = match request.backend { Device::Auto => Backend::Auto, Device::Cpu => Backend::Cpu, Device::DirectMl => Backend::DirectMl(0) };
        let mut runner = crate::engine::liveportrait::LivePortrait::load(&resources.models, backend)?;
        let reference = load_image(request.references.first().context("LivePortrait 需要参考图")?)?;
        crate::engine::check_image_content(&resources.models, &reference)?;
        if request.kind == Kind::Image {
            let target = load_image(&request.target)?;
            crate::engine::check_image_content(&resources.models, &target)?;
            emit("processing", Some(0), Some(1), "正在执行 LivePortrait 驱动".into());
            let result = runner.drive_frame_with_edits(&reference, &target, [request.live_portrait_pitch, request.live_portrait_yaw, request.live_portrait_roll], request.live_portrait_smile, [request.live_portrait_mouth_open, request.live_portrait_eyebrow, request.live_portrait_gaze_h, request.live_portrait_gaze_v])?;
            save_image(&request.output, result, &cancel)?;
            return Ok(Report { output: request.output, backend: "LivePortrait".into(), processed_frames: 1, encoder: None });
        }
        let guard_path = resources.models.join("NSFWGuard.onnx");
        ensure!(guard_path.is_file(), "缺少模型：NSFWGuard.onnx");
        let (mut nsfw_guard, _) = session::create(&guard_path, Backend::Cpu)?;
        let report = process_video(&VideoOptions { ffmpeg: resources.ffmpeg, ffprobe: resources.ffprobe, input: request.target, output: request.output.clone(), hardware_encode: request.hardware_encode, codec: request.video_codec, quality: request.video_quality, trim_start: request.trim_start, trim_end: request.trim_end }, &cancel, |frame| {
            crate::engine::check_content(&mut nsfw_guard, frame)?;
            let generated = runner.drive_frame_with_edits(&reference, frame, [request.live_portrait_pitch, request.live_portrait_yaw, request.live_portrait_roll], request.live_portrait_smile, [request.live_portrait_mouth_open, request.live_portrait_eyebrow, request.live_portrait_gaze_h, request.live_portrait_gaze_v])?;
            *frame = image::imageops::resize(&generated, frame.width(), frame.height(), image::imageops::FilterType::Lanczos3);
            Ok(())
        }, |p| emit("processing", Some(p.processed), p.estimated_total, format!("LivePortrait · {}", p.encoder)))?;
        return Ok(Report { output: request.output, backend: "LivePortrait".into(), processed_frames: report.frames, encoder: Some(report.encoder.to_owned()) });
    }
    if request.operation == Operation::Wav2lip {
        let backend = match request.backend { Device::Auto => Backend::Auto, Device::Cpu => Backend::Cpu, Device::DirectMl => Backend::DirectMl(0) };
        let _model = crate::engine::wav2lip::Wav2Lip::load(&resources.models, backend)?;
        bail!("Wav2Lip 模型已加载，但当前任务尚未接入音频 mel 提取与视频帧对齐");
    }
    emit("loading", None, None, "正在读取参考图并载入模型".into());
    session::set_threads(request.threads);
    let backend = match request.backend {
        Device::Auto => Backend::Auto,
        Device::Cpu => Backend::Cpu,
        Device::DirectMl => Backend::DirectMl(request.device_id),
    };
    let mut refs = Vec::with_capacity(request.references.len());
    for p in &request.references {
        cancelled(&cancel)?;
        let img = load_image(p)?;
        let max_edge = img.width().max(img.height());
        let img = if max_edge > 1600 {
            let w = (u64::from(img.width()) * 1600 / u64::from(max_edge)).max(1) as u32;
            let h = (u64::from(img.height()) * 1600 / u64::from(max_edge)).max(1) as u32;
            image::imageops::resize(&img, w, h, image::imageops::FilterType::Triangle)
        } else {
            img
        };
        refs.push(img);
    }
    let options = SwapOptions {
        confidence: request.confidence,
        feather: request.feather * 0.08,
        blend: request.blend,
        face_index: request.face_index,
        all_faces: request.all_faces,
        face_order: request.face_order,
        mask_mode: request.mask_mode,
        color_transfer: request.color_transfer,
        color_transfer_strength: request.color_transfer_strength,
        mask_scale: request.mask_scale,
        mask_padding: request.mask_padding,
        ..SwapOptions::default()
    };
    let mut processor = FaceSwapper::prepare(&refs, &resources.models, backend, options)?;
    drop(refs);
    let backends = processor.backends();
    let backend = if backends.iter().all(|b| *b == ActiveBackend::Cpu) {
        "CPU"
    } else {
        "DirectML + CPU"
    }
    .to_string();
    cancelled(&cancel)?;

    let (processed_frames, encoder) = match request.kind {
        Kind::Image => {
            emit(
                "processing",
                Some(0),
                Some(1),
                format!("正在换脸 · {backend}"),
            );
            let mut result = load_image(&request.target)?;
            processor.apply_in_place(&mut result)?;
            if request.pixel_boost {
                let original = result.dimensions();
                let boost_backend = match request.backend { Device::Auto => Backend::Auto, Device::Cpu => Backend::Cpu, Device::DirectMl => Backend::DirectMl(request.device_id) };
                let mut upscaler = crate::engine::upscaler::Upscaler::load(&resources.models, boost_backend)
                    .context("Pixel Boost 需要 RealESRGANx2.onnx")?;
                result = upscaler.apply(&result)?;
                result = image::imageops::resize(&result, original.0, original.1, image::imageops::FilterType::Lanczos3);
            }
            save_image(&request.output, result, &cancel)?;
            (1, None)
        }
        Kind::Video => {
            emit(
                "processing",
                None,
                None,
                format!("正在打开视频 · {backend}"),
            );
            let report = process_video(
                &VideoOptions {
                    ffmpeg: resources.ffmpeg,
                    ffprobe: resources.ffprobe,
                    input: request.target,
                    output: request.output.clone(),
                    hardware_encode: request.hardware_encode,
                    codec: request.video_codec,
                    quality: request.video_quality,
                    trim_start: request.trim_start,
                    trim_end: request.trim_end,
                },
                &cancel,
                |frame| {
                    match processor.apply_in_place(frame) {
                        Ok(()) => {}
                        Err(e) if e.is::<NoFace>() => {}
                    Err(e) => return Err(e),
                    }
                    if let Some(upscaler) = pixel_upscaler.as_mut() {
                        let original = frame.dimensions();
                        let enhanced = upscaler.apply(frame)?;
                        *frame = image::imageops::resize(&enhanced, original.0, original.1, image::imageops::FilterType::Lanczos3);
                    }
                    Ok(())
                },
                |p| {
                    emit(
                        "processing",
                        Some(p.processed),
                        p.estimated_total,
                        format!("{backend} · {}", p.encoder),
                    )
                },
            )?;
            (report.frames, Some(report.encoder.to_owned()))
        }
    };
    emit(
        "done",
        Some(processed_frames),
        Some(processed_frames),
        "已导出".into(),
    );
    Ok(Report {
        output: request.output,
        backend,
        processed_frames,
        encoder,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request(dir: &Path, kind: Kind, output_name: &str) -> Request {
        let reference = dir.join("reference.jpg");
        let target = dir.join("target.jpg");
        std::fs::write(&reference, b"reference").unwrap();
        std::fs::write(&target, b"target").unwrap();
        Request {
            job_id: "validation-test".into(),
            kind,
            references: vec![reference],
            target,
            output: dir.join(output_name),
            operation: Operation::Swap,
            background_fill: "black".into(),
            backend: Device::Cpu,
            device_id: 0,
            threads: 2,
            confidence: 0.75,
            face_index: 0,
            all_faces: false,
            face_order: FaceOrder::Largest,
            mask_mode: MaskMode::Oval,
            color_transfer: false,
            color_transfer_strength: 0.65,
            mask_scale: 1.0,
            mask_padding: [0.0; 4],
            video_codec: VideoCodec::H264,
            video_quality: 80,
            blend: 1.0,
            feather: 0.28,
            hardware_encode: false,
            pixel_boost: false,
            live_portrait_pitch: 0.0,
            live_portrait_yaw: 0.0,
            live_portrait_roll: 0.0,
            live_portrait_smile: 0.0,
            live_portrait_mouth_open: 0.0,
            live_portrait_eyebrow: 0.0,
            live_portrait_gaze_h: 0.0,
            live_portrait_gaze_v: 0.0,
            age_direction: 0.0,
            trim_start: 0.0,
            trim_end: 0.0,
        }
    }

    #[test]
    fn validation_rejects_format_mismatch_before_model_loading() {
        let dir = tempfile::tempdir().unwrap();
        let image = request(dir.path(), Kind::Image, "result.mp4");
        let error = validate_request(&image).unwrap_err().to_string();
        assert!(error.contains("图片输出须为 PNG 或 JPEG"));

        let video = request(dir.path(), Kind::Video, "result.png");
        let error = validate_request(&video).unwrap_err().to_string();
        assert!(error.contains("视频输出须为 MP4"));
    }

    #[test]
    fn validation_rejects_missing_output_directory() {
        let dir = tempfile::tempdir().unwrap();
        let mut job = request(dir.path(), Kind::Image, "result.png");
        job.output = dir.path().join("missing").join("result.png");
        let error = validate_request(&job).unwrap_err().to_string();
        assert!(error.contains("输出目录不存在"));
    }

    #[test]
    fn validation_rejects_missing_reference() {
        let dir = tempfile::tempdir().unwrap();
        let mut job = request(dir.path(), Kind::Image, "result.png");
        job.references[0] = dir.path().join("does-not-exist.jpg");
        let error = validate_request(&job).unwrap_err().to_string();
        assert!(error.contains("找不到参考图 1"));
    }

    #[test]
    fn validation_rejects_unbounded_thread_count() {
        let dir = tempfile::tempdir().unwrap();
        let mut job = request(dir.path(), Kind::Image, "result.png");
        job.threads = 0;
        assert!(validate_request(&job)
            .unwrap_err()
            .to_string()
            .contains("CPU 线程数"));
        job.threads = 5;
        assert!(validate_request(&job)
            .unwrap_err()
            .to_string()
            .contains("CPU 线程数"));
    }

    #[test]
    fn validation_rejects_invalid_video_quality() {
        let dir = tempfile::tempdir().unwrap();
        let mut job = request(dir.path(), Kind::Video, "result.mp4");
        job.video_quality = 0;
        assert!(validate_request(&job)
            .unwrap_err()
            .to_string()
            .contains("视频质量"));
        job.video_quality = 101;
        assert!(validate_request(&job)
            .unwrap_err()
            .to_string()
            .contains("视频质量"));
    }

    #[test]
    fn request_json_without_new_selector_fields_keeps_legacy_defaults() {
        let value = serde_json::json!({
            "jobId": "legacy",
            "kind": "image",
            "references": ["reference.jpg"],
            "target": "target.jpg",
            "output": "result.png",
            "backend": "cpu",
            "deviceId": 0,
            "threads": 2,
            "blend": 1.0,
            "feather": 0.28
        });
        let request: Request = serde_json::from_value(value).unwrap();
        assert_eq!(request.confidence, 0.75);
        assert_eq!(request.face_index, 0);
        assert!(!request.all_faces);
        assert!(!request.color_transfer);
        assert_eq!(request.color_transfer_strength, 0.65);
        assert!(matches!(request.video_codec, VideoCodec::H264));
        assert_eq!(request.video_quality, 80);
        assert!(matches!(request.face_order, FaceOrder::Largest));
        assert!(matches!(request.mask_mode, MaskMode::Oval));
        assert!(!request.hardware_encode);
    }
}
