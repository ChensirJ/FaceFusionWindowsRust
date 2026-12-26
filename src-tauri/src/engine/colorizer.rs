use anyhow::{Context, Result};
use image::{imageops::FilterType, RgbImage};
use ort::{session::Session, value::Tensor};
use std::path::Path;

use super::session::{self, ActiveBackend, Backend};

pub struct Colorizer {
    session: Session,
    backend: ActiveBackend,
}

impl Colorizer {
    pub fn load(models: &Path, backend: Backend) -> Result<Self> {
        let path = models.join("DeOldify.onnx");
        anyhow::ensure!(path.is_file(), "缺少模型：DeOldify.onnx");
        let (session, active) = session::create(&path, backend)
            .with_context(|| format!("无法加载 DeOldify 模型：{}", path.display()))?;
        Ok(Self { session, backend: active })
    }

    pub fn backend(&self) -> ActiveBackend { self.backend }

    /// DeOldify export contract: RGB NCHW input/output in [0, 1], 256 square.
    pub fn apply(&mut self, source: &RgbImage) -> Result<RgbImage> {
        let resized = image::imageops::resize(source, 256, 256, FilterType::Triangle);
        let values = resized
            .pixels()
            .flat_map(|pixel| (0..3).map(move |channel| f32::from(pixel[channel]) / 255.0))
            .collect::<Vec<_>>();
        let input = Tensor::from_array(([1, 3, 256, 256], nchw(values)))?;
        let outputs = self.session.run(ort::inputs!["input" => input])?;
        let tensor = outputs.get("out").or_else(|| outputs.get("output"))
            .context("DeOldify 模型缺少 out/output 输出")?;
        let (shape, values) = tensor
            .try_extract_tensor::<f32>()?;
        anyhow::ensure!(&**shape == &[1, 3, 256, 256], "DeOldify 输出尺寸必须为 [1,3,256,256]");
        anyhow::ensure!(values.iter().all(|value| value.is_finite()), "DeOldify 输出包含无效数值");
        let mut output = RgbImage::new(256, 256);
        let plane = 256 * 256;
        for y in 0..256 { for x in 0..256 {
            let index = (y * 256 + x) as usize;
            output.put_pixel(x, y, image::Rgb([
                (values[index] * 255.0).clamp(0.0, 255.0) as u8,
                (values[plane + index] * 255.0).clamp(0.0, 255.0) as u8,
                (values[2 * plane + index] * 255.0).clamp(0.0, 255.0) as u8,
            ]));
        }}
        Ok(image::imageops::resize(&output, source.width(), source.height(), FilterType::Lanczos3))
    }
}

fn nchw(values: Vec<f32>) -> Vec<f32> {
    let plane = values.len() / 3;
    let mut output = Vec::with_capacity(values.len());
    for channel in 0..3 { for index in 0..plane { output.push(values[index * 3 + channel]); } }
    output
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires a real DeOldify ONNX model and ONNX Runtime"]
    fn deoldify_returns_same_image_dimensions() {
        let ort = std::env::var("FACEFUSION_RUST_ORT").expect("FACEFUSION_RUST_ORT");
        let models = std::env::var("FACEFUSION_RUST_MODELS").expect("FACEFUSION_RUST_MODELS");
        session::init_library(Path::new(&ort)).unwrap();
        let mut colorizer = Colorizer::load(Path::new(&models), Backend::Cpu).unwrap();
        let source = RgbImage::from_pixel(64, 48, image::Rgb([100, 100, 100]));
        let result = colorizer.apply(&source).unwrap();
        assert_eq!(result.dimensions(), source.dimensions());
    }
}
