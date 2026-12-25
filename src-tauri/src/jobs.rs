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
        session::{self, ActiveBackend, Backend},
        BackgroundFill, ColorizerModel, FaceEditParams, FaceEnhancerModel, FaceOrder, FaceSwapper,
        FrameEnhancerModel, LivePortraitModel, MaskMode, MattingModel, NoFace, SwapOptions,
    },
    pipeline::video::{process_video, VideoCodec, VideoOptions, VideoResolution},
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

fn default_confidence() -> f32 {
    SwapOptions::default().confidence
}

fn default_color_transfer_strength() -> f32 {
    SwapOptions::default().color_transfer_strength
}

fn default_video_quality() -> u8 {
    80
}

fn default_keep_audio() -> bool {
    true
}

fn default_background_fill() -> BackgroundFill {
    BackgroundFill::Blur
}
fn default_colorizer_blend() -> f32 {
    1.0
}
fn default_enhancer_blend() -> f32 {
    0.8
}
fn default_frame_enhancer_blend() -> f32 {
    0.85
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Request {
    pub job_id: String,
    pub kind: Kind,
    pub references: Vec<PathBuf>,
    pub target: PathBuf,
    pub output: PathBuf,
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
    #[serde(default)]
    pub video_codec: VideoCodec,
    #[serde(default = "default_video_quality")]
    pub video_quality: u8,
    #[serde(default)]
    pub video_resolution: VideoResolution,
    #[serde(default = "default_keep_audio")]
    pub keep_audio: bool,
    #[serde(default)]
    pub matting_model: MattingModel,
    #[serde(default = "default_background_fill")]
    pub background_fill: BackgroundFill,
    #[serde(default)]
    pub colorizer_model: ColorizerModel,
    #[serde(default = "default_colorizer_blend")]
    pub colorizer_blend: f32,
    #[serde(default)]
    pub liveportrait_model: LivePortraitModel,
    #[serde(default)]
    pub face_editor_enabled: bool,
    #[serde(default)]
    pub face_editor: FaceEditParams,
    #[serde(default)]
    pub face_enhancer_model: FaceEnhancerModel,
    #[serde(default = "default_enhancer_blend")]
    pub enhancer_blend: f32,
    #[serde(default)]
    pub frame_enhancer_model: FrameEnhancerModel,
    #[serde(default = "default_frame_enhancer_blend")]
    pub frame_enhancer_blend: f32,
    pub blend: f32,
    pub feather: f32,
    #[serde(default)]
    pub hardware_encode: bool,
}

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
    ensure!(
        (1..=8).contains(&request.references.len()),
        "请选择 1 到 8 张参考图"
    );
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
    let emit = |phase, done, total, message| {
        progress(Progress {
            job_id: request.job_id.clone(),
            phase,
            done,
            total,
            message,
        })
    };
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
        matting_model: request.matting_model,
        background_fill: request.background_fill,
        colorizer_model: request.colorizer_model,
        colorizer_blend: request.colorizer_blend,
        face_enhancer_model: request.face_enhancer_model,
        enhancer_blend: request.enhancer_blend,
        frame_enhancer_model: request.frame_enhancer_model,
        frame_enhancer_blend: request.frame_enhancer_blend,
        liveportrait_model: request.liveportrait_model,
        face_editor_enabled: request.face_editor_enabled,
        face_editor: request.face_editor,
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
                    resolution: request.video_resolution,
                    keep_audio: request.keep_audio,
                },
                &cancel,
                |frame| {
                    match processor.apply_in_place(frame) {
                        Ok(()) => {}
                        Err(e) if e.is::<NoFace>() => {}
                        Err(e) => return Err(e),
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
            video_codec: VideoCodec::H264,
            video_quality: 80,
            video_resolution: VideoResolution::Original,
            keep_audio: true,
            matting_model: MattingModel::None,
            background_fill: BackgroundFill::Blur,
            colorizer_model: ColorizerModel::None,
            colorizer_blend: 1.0,
            liveportrait_model: LivePortraitModel::None,
            face_editor_enabled: false,
            face_editor: FaceEditParams::default(),
            face_enhancer_model: FaceEnhancerModel::None,
            enhancer_blend: 0.8,
            frame_enhancer_model: FrameEnhancerModel::None,
            frame_enhancer_blend: 0.85,
            blend: 1.0,
            feather: 0.28,
            hardware_encode: false,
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
        assert!(matches!(
            request.video_resolution,
            VideoResolution::Original
        ));
        assert!(request.keep_audio);
        assert!(matches!(request.face_order, FaceOrder::Largest));
        assert!(matches!(request.mask_mode, MaskMode::Oval));
        assert!(!request.hardware_encode);
    }
}
