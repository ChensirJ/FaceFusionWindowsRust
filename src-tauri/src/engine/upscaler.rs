use anyhow::{Context, Result};
use image::{imageops::FilterType, RgbImage};
use ort::{session::Session, value::Tensor};
use std::path::Path;
use super::session::{self, Backend};

pub struct Upscaler { session: Session }

impl Upscaler {
    pub fn load(models: &Path, backend: Backend) -> Result<Self> {
        let path = models.join("RealESRGANx2.onnx");
        anyhow::ensure!(path.is_file(), "缺少模型：RealESRGANx2.onnx");
        let (session, _) = session::create(&path, backend).with_context(|| format!("无法加载超分模型：{}", path.display()))?;
        Ok(Self { session })
    }

    pub fn apply(&mut self, source: &RgbImage) -> Result<RgbImage> {
        let max_edge = source.width().max(source.height());
        let scale = if max_edge > 1024 { 1024.0 / max_edge as f32 } else { 1.0 };
        // RealESRGAN's convolution/reshape graph requires even spatial
        // dimensions. Pixel Boost must also accept portrait inputs with an
        // odd edge, so round the inference canvas up and restore the caller's
        // requested size in the job pipeline afterward.
        let width = (((source.width() as f32 * scale) as u32).max(1) + 1) & !1;
        let height = (((source.height() as f32 * scale) as u32).max(1) + 1) & !1;
        let input_image = image::imageops::resize(source, width, height, FilterType::Triangle);
        let mut interleaved = Vec::with_capacity((width * height * 3) as usize);
        for p in input_image.pixels() { for c in 0..3 { interleaved.push(f32::from(p[c]) / 255.0); } }
        let plane = (width * height) as usize;
        let mut nchw = Vec::with_capacity(interleaved.len());
        for c in 0..3 { for i in 0..plane { nchw.push(interleaved[i * 3 + c]); } }
        let input = Tensor::from_array(([1, 3, height as usize, width as usize], nchw))?;
        let outputs = self.session.run(ort::inputs!["input" => input])?;
        let (shape, values) = outputs.get("output").context("RealESRGAN 模型缺少 output 输出")?.try_extract_tensor::<f32>()?;
        anyhow::ensure!(shape.len() == 4 && shape[0] == 1 && shape[1] == 3, "RealESRGAN 输出通道异常");
        let out_h = shape[2] as u32; let out_w = shape[3] as u32;
        anyhow::ensure!(out_w >= width && out_h >= height, "RealESRGAN 输出尺寸异常");
        let out_plane = (out_w * out_h) as usize;
        let mut result = RgbImage::new(out_w, out_h);
        for y in 0..out_h { for x in 0..out_w { let i = (y * out_w + x) as usize;
            result.put_pixel(x, y, image::Rgb([(values[i] * 255.0).clamp(0.0,255.0) as u8, (values[out_plane+i] * 255.0).clamp(0.0,255.0) as u8, (values[2*out_plane+i] * 255.0).clamp(0.0,255.0) as u8]));
        }}
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires a real RealESRGANx2 ONNX model and ONNX Runtime"]
    fn realesrgan_x2_doubles_image_dimensions() {
        let ort = std::env::var("FACEFUSION_RUST_ORT").expect("FACEFUSION_RUST_ORT");
        let models = std::env::var("FACEFUSION_RUST_MODELS").expect("FACEFUSION_RUST_MODELS");
        session::init_library(Path::new(&ort)).unwrap();
        let mut upscaler = Upscaler::load(Path::new(&models), Backend::Cpu).unwrap();
        let source = RgbImage::from_pixel(32, 24, image::Rgb([100, 120, 140]));
        let result = upscaler.apply(&source).unwrap();
        assert_eq!(result.dimensions(), (64, 48));
    }
}
