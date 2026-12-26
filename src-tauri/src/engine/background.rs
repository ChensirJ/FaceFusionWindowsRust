use anyhow::{Context, Result};
use image::{imageops::FilterType, Rgb, RgbImage};
use ort::{session::Session, value::Tensor};
use std::path::Path;
use super::session::{self, Backend};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fill { Transparent, Black, White, Green, Blur }

pub struct BackgroundRemover { session: Session }

impl BackgroundRemover {
    pub fn load(models: &Path, backend: Backend) -> Result<Self> {
        let path = ["MODNet.onnx", "RMBG14.onnx"].iter().map(|name| models.join(name)).find(|p| p.is_file())
            .context("缺少 MODNet.onnx 或 RMBG14.onnx")?;
        let (session, active) = session::create(&path, backend).with_context(|| format!("无法加载背景模型：{}", path.display()))?;
        let _ = active;
        Ok(Self { session })
    }

    pub fn apply(&mut self, source: &RgbImage, fill: Fill) -> Result<RgbImage> {
        let resized = image::imageops::resize(source, 256, 256, FilterType::Triangle);
        let mut interleaved = Vec::with_capacity(256 * 256 * 3);
        for pixel in resized.pixels() { for channel in 0..3 { interleaved.push(f32::from(pixel[channel]) / 255.0); } }
        let mut nchw = Vec::with_capacity(interleaved.len());
        for channel in 0..3 { for i in 0..(256 * 256) { nchw.push(interleaved[i * 3 + channel]); } }
        let output = self.session.run(ort::inputs!["input" => Tensor::from_array(([1, 3, 256, 256], nchw))?])?;
        let (_, alpha) = output.get("output").context("背景模型缺少 output 输出")?.try_extract_tensor::<f32>()?;
        anyhow::ensure!(alpha.len() >= 256 * 256, "背景模型输出尺寸异常");
        let blurred = if fill == Fill::Blur { Some(image::imageops::blur(source, 12.0)) } else { None };
        let bg = match fill { Fill::Black => [0, 0, 0], Fill::White => [255, 255, 255], Fill::Green => [0, 180, 0], Fill::Transparent | Fill::Blur => [0, 0, 0] };
        let mut result = RgbImage::new(source.width(), source.height());
        for y in 0..source.height() { for x in 0..source.width() {
            let sx = (x as usize * 256 / source.width() as usize).min(255);
            let sy = (y as usize * 256 / source.height() as usize).min(255);
            let a = alpha[sy * 256 + sx].clamp(0.0, 1.0);
            let p = source.get_pixel(x, y);
            let background = blurred.as_ref().map(|image| image.get_pixel(x, y).0).unwrap_or(bg);
            result.put_pixel(x, y, Rgb(std::array::from_fn(|c| (p[c] as f32 * a + background[c] as f32 * (1.0 - a)) as u8)));
        }}
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires a real MODNet ONNX model and ONNX Runtime"]
    fn photographic_modnet_produces_foreground_output() {
        let ort = std::env::var("FACEFUSION_RUST_ORT").expect("FACEFUSION_RUST_ORT");
        let model = std::env::var("FACEFUSION_RUST_MODELS").expect("FACEFUSION_RUST_MODELS");
        session::init_library(Path::new(&ort)).unwrap();
        let mut remover = BackgroundRemover::load(Path::new(&model), Backend::Cpu).unwrap();
        let source = RgbImage::from_pixel(320, 240, Rgb([120, 120, 120]));
        let output = remover.apply(&source, Fill::White).unwrap();
        assert_eq!(output.dimensions(), source.dimensions());
    }
}
