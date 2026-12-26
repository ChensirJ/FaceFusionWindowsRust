use anyhow::{Context, Result};
use image::{imageops::FilterType, RgbImage};
use ort::{session::Session, value::Tensor};
use std::path::Path;
use super::session::{self, Backend};

const MODELS: [&str; 4] = [
    "live_portrait_feature_extractor.onnx",
    "live_portrait_motion_extractor.onnx",
    "live_portrait_generator.onnx",
    "live_portrait_stitcher.onnx",
];

pub struct LivePortrait {
    feature_extractor: Session,
    motion_extractor: Session,
    generator: Session,
    stitcher: Session,
}

#[derive(Clone, Debug)]
pub struct Motion {
    pub pitch: Vec<f32>,
    pub yaw: Vec<f32>,
    pub roll: Vec<f32>,
    pub scale: Vec<f32>,
    pub translation: Vec<f32>,
    pub expression: Vec<f32>,
    pub motion_points: Vec<f32>,
}

impl LivePortrait {
    pub fn load(models: &Path, backend: Backend) -> Result<Self> {
        let missing = MODELS.iter().filter(|name| !models.join(name).is_file()).copied().collect::<Vec<_>>();
        anyhow::ensure!(missing.is_empty(), "缺少 LivePortrait 模型：{}", missing.join(", "));
        let open = |name: &str| -> Result<Session> {
            session::create(&models.join(name), backend).map(|(session, _)| session)
                .with_context(|| format!("无法加载 LivePortrait 模型：{}", name))
        };
        Ok(Self {
            feature_extractor: open(MODELS[0])?,
            motion_extractor: open(MODELS[1])?,
            generator: open(MODELS[2])?,
            stitcher: open(MODELS[3])?,
        })
    }

    pub fn model_count(&self) -> usize { let _ = (&self.feature_extractor, &self.motion_extractor, &self.generator, &self.stitcher); 4 }

    pub fn preprocess(source: &RgbImage) -> Vec<f32> {
        let image = image::imageops::resize(source, 256, 256, FilterType::Triangle);
        let mut interleaved = Vec::with_capacity(256 * 256 * 3);
        for pixel in image.pixels() { for channel in 0..3 { interleaved.push(f32::from(pixel[channel]) / 127.5 - 1.0); } }
        let mut nchw = Vec::with_capacity(interleaved.len());
        for channel in 0..3 { for index in 0..(256 * 256) { nchw.push(interleaved[index * 3 + channel]); } }
        nchw
    }

    /// Runs the appearance encoder with the FaceFusion LivePortrait contract.
    /// The remaining motion/generator tensors are intentionally kept separate
    /// because their output names differ between upstream model exports.
    pub fn extract_feature(&mut self, source: &RgbImage) -> Result<Vec<f32>> {
        let input = Tensor::from_array(([1, 3, 256usize, 256usize], Self::preprocess(source)))?;
        let input_name = self.feature_extractor.inputs()[0].name().to_string();
        let outputs = self.feature_extractor.run(ort::inputs![input_name => input])?;
        let value = outputs.get("output").or_else(|| outputs.get("feature_volume")).unwrap_or(&outputs[0]);
        let (_, values) = value.try_extract_tensor::<f32>()?;
        Ok(values.to_vec())
    }

    pub fn extract_motion(&mut self, source: &RgbImage) -> Result<Motion> {
        let input = Tensor::from_array(([1, 3, 256usize, 256usize], Self::preprocess(source)))?;
        let input_name = self.motion_extractor.inputs()[0].name().to_string();
        let outputs = self.motion_extractor.run(ort::inputs![input_name => input])?;
        let read = |name: &str, index: usize| -> Result<Vec<f32>> {
            Ok(outputs.get(name).unwrap_or(&outputs[index]).try_extract_tensor::<f32>()?.1.to_vec())
        };
        Ok(Motion {
            pitch: read("pitch", 0)?, yaw: read("yaw", 1)?, roll: read("roll", 2)?, scale: read("scale", 3)?,
            translation: read("translation", 4)?, expression: read("expression", 5)?, motion_points: read("motion_points", 6)?,
        })
    }

    pub fn drive_frame(&mut self, source: &RgbImage, driving: &RgbImage) -> Result<RgbImage> {
        self.drive_frame_with_edits(source, driving, [0.0; 3], 0.0, [0.0; 4])
    }

    pub fn drive_frame_with_edits(&mut self, source: &RgbImage, driving: &RgbImage, rotation: [f32; 3], smile: f32, expression: [f32; 4]) -> Result<RgbImage> {
        let feature = self.extract_feature(source)?;
        let source_motion = self.extract_motion(source)?.motion_points;
        let mut driving_motion = self.extract_motion(driving)?.motion_points;
        if driving_motion.len() >= 63 {
            driving_motion[0] += rotation[0] * 0.15;
            driving_motion[1] += rotation[1] * 0.15;
            driving_motion[2] += rotation[2] * 0.15;
            for index in (42..63).step_by(3) { driving_motion[index] += smile * 0.08; }
            driving_motion[3] += expression[0] * 0.05;
            driving_motion[4] += expression[1] * 0.05;
            driving_motion[5] += expression[2] * 0.05;
            driving_motion[6] += expression[3] * 0.05;
        }
        anyhow::ensure!(feature.len() == 32 * 16 * 64 * 64, "LivePortrait feature_volume 尺寸异常");
        anyhow::ensure!(source_motion.len() == 63 && driving_motion.len() == 63, "LivePortrait motion_points 尺寸异常");
        let source_name = self.stitcher.inputs()[0].name().to_string();
        let target_name = self.stitcher.inputs()[1].name().to_string();
        let stitched = self.stitcher.run(ort::inputs![source_name => Tensor::from_array(([1, 21usize, 3usize], source_motion.clone()))?, target_name => Tensor::from_array(([1, 21usize, 3usize], driving_motion.clone()))?])?;
        let (_, delta) = stitched.get("output").unwrap_or(&stitched[0]).try_extract_tensor::<f32>()?;
        anyhow::ensure!(delta.len() >= 63, "LivePortrait stitcher 输出尺寸异常");
        let target: Vec<f32> = driving_motion.iter().zip(delta.iter()).map(|(value, adjustment)| value + adjustment).collect();
        let generated = self.generator.run(ort::inputs![
            "feature_volume" => Tensor::from_array(([1, 32usize, 16usize, 64usize, 64usize], feature))?,
            "source" => Tensor::from_array(([1, 21usize, 3usize], source_motion))?,
            "target" => Tensor::from_array(([1, 21usize, 3usize], target))?,
        ])?;
        let (shape, pixels) = generated.get("output").unwrap_or(&generated[0]).try_extract_tensor::<f32>()?;
        anyhow::ensure!(shape.len() == 4 && shape[0] == 1 && shape[1] == 3, "LivePortrait generator 输出尺寸异常：{shape:?}");
        let height = shape[2] as u32; let width = shape[3] as u32; let plane = (height * width) as usize; let mut result = RgbImage::new(width, height);
        for y in 0..height { for x in 0..width { let i = (y * width + x) as usize; result.put_pixel(x, y, image::Rgb([
            ((pixels[i] + 1.0) * 127.5).clamp(0.0, 255.0) as u8,
            ((pixels[plane + i] + 1.0) * 127.5).clamp(0.0, 255.0) as u8,
            ((pixels[2 * plane + i] + 1.0) * 127.5).clamp(0.0, 255.0) as u8,
        ])); }}
        Ok(image::imageops::resize(&result, source.width(), source.height(), FilterType::Lanczos3))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires four real LivePortrait ONNX models and ONNX Runtime"]
    fn loads_all_liveportrait_sessions() {
        let ort = std::env::var("FACEFUSION_RUST_ORT").unwrap();
        let models = std::env::var("FACEFUSION_RUST_MODELS").unwrap();
        session::init_library(Path::new(&ort)).unwrap();
        let mut portrait = LivePortrait::load(Path::new(&models), Backend::Cpu).unwrap();
        assert_eq!(portrait.model_count(), 4);
        let source = RgbImage::from_pixel(256, 256, image::Rgb([120, 100, 90]));
        let result = portrait.drive_frame(&source, &source).unwrap();
        assert_eq!(result.dimensions(), source.dimensions());
    }
}
