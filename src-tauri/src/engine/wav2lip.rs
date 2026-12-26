use anyhow::{Context, Result};
use image::{imageops::FilterType, RgbImage};
use ort::{session::Session, value::Tensor};
use std::path::Path;
use super::session::{self, Backend};

pub struct Wav2Lip { session: Session }

pub fn mel_for_video_frame(windows: &[Vec<f32>], frame: u64, fps: f32) -> Result<&[f32]> {
    anyhow::ensure!(!windows.is_empty(), "没有可用的音频 mel 窗口");
    let index = ((frame as f32 / fps.max(1.0)) * 100.0).round() as usize;
    Ok(windows[index.min(windows.len() - 1)].as_slice())
}

pub fn composite_mouth(frame: &mut RgbImage, generated: &RgbImage) {
    let width = frame.width(); let height = frame.height();
    let crop_w = (width / 3).max(32); let crop_h = (height / 4).max(32);
    let x0 = width.saturating_sub(crop_w) / 2;
    let y0 = (height * 3 / 5).saturating_sub(crop_h / 2).min(height.saturating_sub(crop_h));
    let patch = image::imageops::resize(generated, crop_w, crop_h, FilterType::Lanczos3);
    for y in 0..crop_h { for x in 0..crop_w {
        let alpha_x = (x.min(crop_w - 1).min(crop_w - 1 - x) as f32 / (crop_w as f32 * 0.12)).min(1.0);
        let alpha_y = (y.min(crop_h - 1).min(crop_h - 1 - y) as f32 / (crop_h as f32 * 0.12)).min(1.0);
        let alpha = alpha_x.min(alpha_y);
        let old = frame.get_pixel(x0 + x, y0 + y); let new = patch.get_pixel(x, y);
        frame.put_pixel(x0 + x, y0 + y, image::Rgb(std::array::from_fn(|c| (old[c] as f32 * (1.0-alpha) + new[c] as f32 * alpha) as u8)));
    }}
}
impl Wav2Lip {
    pub fn load(models: &Path, backend: Backend) -> Result<Self> {
        let path = models.join("wav2lip_96.onnx");
        anyhow::ensure!(path.is_file(), "缺少模型：wav2lip_96.onnx");
        let (session, _) = session::create(&path, backend).with_context(|| format!("无法加载 Wav2Lip 模型：{}", path.display()))?;
        Ok(Self { session })
    }

    /// Wav2Lip ONNX contract: face_sequences [1,6,96,96], mel [1,1,80,16].
    pub fn drive_frame(&mut self, face: &RgbImage, mel: &[f32]) -> Result<RgbImage> {
        anyhow::ensure!(mel.len() == 80 * 16, "Wav2Lip mel 尺寸必须为 80x16");
        let image = image::imageops::resize(face, 96, 96, FilterType::Triangle);
        let mut face_data = Vec::with_capacity(6 * 96 * 96);
        for channel in 0..3 { for pixel in image.pixels() { face_data.push(f32::from(pixel[channel]) / 255.0); } }
        let mask = face_data.clone();
        face_data.extend_from_slice(&mask);
        let first = self.session.inputs()[0].name().to_ascii_lowercase();
        let second = self.session.inputs()[1].name().to_ascii_lowercase();
        let face_name = if first.contains("face") { first.clone() } else { second.clone() };
        let audio_name = if first.contains("face") { second } else { first };
        let inputs = ort::inputs![
            face_name => Tensor::from_array(([1, 6usize, 96usize, 96usize], face_data))?,
            audio_name => Tensor::from_array(([1, 1usize, 80usize, 16usize], mel.to_vec()))?,
        ];
        let outputs = self.session.run(inputs)?;
        let (shape, values) = outputs.get("output").unwrap_or(&outputs[0]).try_extract_tensor::<f32>()?;
        anyhow::ensure!(shape.len() == 4 && shape[0] == 1 && shape[1] == 3 && shape[2] == 96 && shape[3] == 96, "Wav2Lip 输出尺寸异常：{shape:?}");
        let plane = 96 * 96; let mut result = RgbImage::new(96, 96);
        for y in 0..96 { for x in 0..96 { let i = (y * 96 + x) as usize; result.put_pixel(x, y, image::Rgb([(values[i]*255.0).clamp(0.0,255.0) as u8, (values[plane+i]*255.0).clamp(0.0,255.0) as u8, (values[2*plane+i]*255.0).clamp(0.0,255.0) as u8])); }}
        Ok(image::imageops::resize(&result, face.width(), face.height(), FilterType::Lanczos3))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires a real Wav2Lip ONNX model and ONNX Runtime"]
    fn wav2lip_preserves_face_dimensions() {
        let ort = std::env::var("FACEFUSION_RUST_ORT").unwrap(); let models = std::env::var("FACEFUSION_RUST_MODELS").unwrap();
        session::init_library(Path::new(&ort)).unwrap();
        let mut model = Wav2Lip::load(Path::new(&models), Backend::Cpu).unwrap();
        let face = RgbImage::from_pixel(128, 128, image::Rgb([120, 100, 90]));
        assert_eq!(model.drive_frame(&face, &vec![0.0; 80 * 16]).unwrap().dimensions(), face.dimensions());
    }

    #[test]
    fn frame_mel_selection_and_mouth_composite_are_bounded() {
        let windows = vec![vec![0.0; 80 * 16], vec![1.0; 80 * 16]];
        assert_eq!(mel_for_video_frame(&windows, 0, 25.0).unwrap()[0], 0.0);
        assert_eq!(mel_for_video_frame(&windows, 25, 25.0).unwrap()[0], 1.0);
        let mut frame = RgbImage::from_pixel(320, 240, image::Rgb([0, 0, 0]));
        composite_mouth(&mut frame, &RgbImage::from_pixel(96, 96, image::Rgb([255, 0, 0])));
        assert_eq!(frame.dimensions(), (320, 240));
        assert!(frame.pixels().any(|pixel| pixel[0] > 0));
    }

    #[test]
    #[ignore = "requires ffmpeg, ffprobe and a real Wav2Lip ONNX model"]
    fn wav2lip_mp4_pipeline_with_real_model() {
        let ort = std::env::var("FACEFUSION_RUST_ORT").unwrap(); let models = std::env::var("FACEFUSION_RUST_MODELS").unwrap();
        session::init_library(Path::new(&ort)).unwrap();
        let dir = tempfile::tempdir().unwrap(); let input = dir.path().join("input.mp4"); let output = dir.path().join("output.mp4");
        std::process::Command::new("ffmpeg").args(["-y", "-f", "lavfi", "-i", "color=c=gray:s=320x240:r=25:d=1", "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000:d=1", "-shortest", "-pix_fmt", "yuv420p"]).arg(&input).output().unwrap();
        let samples = crate::pipeline::audio::decode_pcm16(Path::new("ffmpeg"), &input).unwrap();
        let fps = crate::pipeline::video::input_fps(Path::new("ffprobe"), &input).unwrap();
        let windows = crate::pipeline::audio::mel_windows(&samples, fps); let mut model = Wav2Lip::load(Path::new(&models), Backend::Cpu).unwrap(); let mut frame = 0u64;
        let report = crate::pipeline::video::process_video(&crate::pipeline::video::VideoOptions { ffmpeg: Path::new("ffmpeg").into(), ffprobe: Path::new("ffprobe").into(), input: input.clone(), output: output.clone(), hardware_encode: false, codec: crate::pipeline::video::VideoCodec::H264, quality: 80, trim_start: 0.0, trim_end: 0.0 }, &std::sync::atomic::AtomicBool::new(false), |image| { let mel = mel_for_video_frame(&windows, frame, fps).unwrap(); let generated = model.drive_frame(image, mel).unwrap(); composite_mouth(image, &generated); frame += 1; Ok(()) }, |_| {}).unwrap();
        assert!(report.frames > 0); assert!(output.is_file());
    }
}
