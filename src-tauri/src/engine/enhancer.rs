use anyhow::{Context, Result};
use image::{imageops::FilterType, RgbImage};
use ort::{session::Session, value::Tensor};
use std::path::Path;
use super::session::{self, Backend};

pub struct Enhancer { session: Session }
impl Enhancer {
    pub fn load(models: &Path, backend: Backend) -> Result<Self> {
        let path = models.join("gfpgan_1.4.onnx");
        anyhow::ensure!(path.is_file(), "缺少模型：gfpgan_1.4.onnx");
        let (session, _) = session::create(&path, backend).with_context(|| format!("无法加载 GFPGAN 模型：{}", path.display()))?;
        Ok(Self { session })
    }
    pub fn apply(&mut self, source: &RgbImage) -> Result<RgbImage> {
        let side = 512u32;
        let input_image = image::imageops::resize(source, side, side, FilterType::Triangle);
        let mut pixels = Vec::with_capacity((side * side * 3) as usize);
        for p in input_image.pixels() { for c in 0..3 { pixels.push(f32::from(p[c]) / 127.5 - 1.0); } }
        let plane = (side * side) as usize;
        let mut nchw = Vec::with_capacity(pixels.len());
        for c in 0..3 { for i in 0..plane { nchw.push(pixels[i * 3 + c]); } }
        let outputs = self.session.run(ort::inputs!["input" => Tensor::from_array(([1, 3, side as usize, side as usize], nchw))?])?;
        let (shape, values) = outputs.get("output").context("GFPGAN 模型缺少 output 输出")?.try_extract_tensor::<f32>()?;
        anyhow::ensure!(shape.len() == 4 && shape[0] == 1 && shape[1] == 3, "GFPGAN 输出通道异常");
        let h = shape[2] as u32; let w = shape[3] as u32; let plane = (w * h) as usize;
        let mut result = RgbImage::new(w, h);
        for y in 0..h { for x in 0..w { let i = (y * w + x) as usize;
            result.put_pixel(x, y, image::Rgb([((values[i]+1.0)*127.5).clamp(0.0,255.0) as u8, ((values[plane+i]+1.0)*127.5).clamp(0.0,255.0) as u8, ((values[2*plane+i]+1.0)*127.5).clamp(0.0,255.0) as u8]));
        }}
        Ok(image::imageops::resize(&result, source.width(), source.height(), FilterType::Lanczos3))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires a real GFPGAN ONNX model and ONNX Runtime"]
    fn gfpgan_preserves_image_dimensions() {
        let ort = std::env::var("FACEFUSION_RUST_ORT").unwrap(); let models = std::env::var("FACEFUSION_RUST_MODELS").unwrap();
        session::init_library(Path::new(&ort)).unwrap();
        let mut enhancer = Enhancer::load(Path::new(&models), Backend::Cpu).unwrap();
        let source = RgbImage::from_pixel(80, 60, image::Rgb([120, 100, 90]));
        assert_eq!(enhancer.apply(&source).unwrap().dimensions(), source.dimensions());
    }
}
