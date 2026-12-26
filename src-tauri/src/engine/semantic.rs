use anyhow::{Context, Result};
use image::{imageops::FilterType, Rgb, RgbImage};
use ort::{session::Session, value::Tensor};
use std::path::Path;
use super::session::{self, Backend};

pub struct SemanticMask { session: Session }
impl SemanticMask {
    pub fn load(models: &Path, backend: Backend) -> Result<Self> {
        let path = models.join("BiSeNet.onnx");
        anyhow::ensure!(path.is_file(), "缺少模型：BiSeNet.onnx");
        let (session, _) = session::create(&path, backend).with_context(|| format!("无法加载语义遮罩模型：{}", path.display()))?;
        Ok(Self { session })
    }
    pub fn apply(&mut self, source: &RgbImage, fill: [u8; 3]) -> Result<RgbImage> {
        let side = 512u32;
        let image = image::imageops::resize(source, side, side, FilterType::Triangle);
        let mut rgb = Vec::with_capacity((side * side * 3) as usize);
        for p in image.pixels() { for c in 0..3 { rgb.push(f32::from(p[c]) / 127.5 - 1.0); } }
        let plane = (side * side) as usize;
        let mut nchw = Vec::with_capacity(rgb.len());
        for c in 0..3 { for i in 0..plane { nchw.push(rgb[i * 3 + c]); } }
        let outputs = self.session.run(ort::inputs!["input" => Tensor::from_array(([1, 3, side as usize, side as usize], nchw))?])?;
        let (shape, values) = outputs.get("output").context("BiSeNet 模型缺少 output 输出")?.try_extract_tensor::<f32>()?;
        anyhow::ensure!(shape.len() == 4 && shape[0] == 1 && shape[1] >= 2, "BiSeNet 输出类别异常");
        let classes = shape[1] as usize;
        let mut result = RgbImage::new(side, side);
        for y in 0..side { for x in 0..side { let i = (y * side + x) as usize; let mut best = 0; let mut score = f32::NEG_INFINITY;
            for c in 0..classes { if values[c * plane + i] > score { score = values[c * plane + i]; best = c; } }
            let p = image.get_pixel(x, y); let keep = best == 1 || best == 2 || best == 3 || best == 4 || best == 5 || best == 6 || best == 7 || best == 8 || best == 9 || best == 10 || best == 11 || best == 12;
            result.put_pixel(x, y, if keep { *p } else { Rgb(fill) });
        }}
        Ok(image::imageops::resize(&result, source.width(), source.height(), FilterType::Lanczos3))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires a real BiSeNet ONNX model and ONNX Runtime"]
    fn bisenet_preserves_image_dimensions() {
        let ort = std::env::var("FACEFUSION_RUST_ORT").unwrap(); let models = std::env::var("FACEFUSION_RUST_MODELS").unwrap();
        session::init_library(Path::new(&ort)).unwrap();
        let mut mask = SemanticMask::load(Path::new(&models), Backend::Cpu).unwrap();
        let source = RgbImage::from_pixel(80, 60, Rgb([120, 100, 90]));
        assert_eq!(mask.apply(&source, [0, 0, 0]).unwrap().dimensions(), source.dimensions());
    }
}
