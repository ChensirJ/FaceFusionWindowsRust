//! Optional native ONNX foreground matting for MODNet and RMBG 1.4.
//!
//! The models are intentionally optional: Windows builds can ship only the
//! face-swap core, while a staged model directory can enable background
//! removal without Python.  Input/output conventions match the existing
//! Windows Python adapters (RGB [0,1], square resize, one-channel alpha).
use anyhow::{bail, ensure, Context, Result};
use image::{imageops, GrayImage, Rgb, RgbImage};
use ort::{session::Session, value::Tensor};
use serde::{Deserialize, Serialize};
use std::path::Path;

use super::{
    nchw,
    session::{self, ActiveBackend, Backend},
};

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum MattingModel {
    #[default]
    None,
    Modnet,
    Rmbg,
}

impl MattingModel {
    pub fn file_name(self) -> Option<&'static str> {
        match self {
            Self::None => None,
            Self::Modnet => Some("MODNet.onnx"),
            Self::Rmbg => Some("RMBG14.onnx"),
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::None => "off",
            Self::Modnet => "MODNet",
            Self::Rmbg => "RMBG14",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum BackgroundFill {
    #[default]
    Blur,
    Black,
    White,
    Green,
}

/// A loaded matting model. The session is reused across video frames.
pub struct MattingProcessor {
    session: Session,
    model: MattingModel,
    input_size: u32,
    backend: ActiveBackend,
}

impl MattingProcessor {
    pub fn load(models: &Path, model: MattingModel, backend: Backend) -> Result<Option<Self>> {
        let Some(file_name) = model.file_name() else {
            return Ok(None);
        };
        let path = models.join(file_name);
        ensure!(path.is_file(), "缺少背景抠图模型：{}", path.display());
        // MODNet's common ONNX export is 512²; RMBG 1.4 is 1024².
        let input_size = if model == MattingModel::Rmbg {
            1024
        } else {
            512
        };
        let (session, active) = session::create(&path, backend)
            .with_context(|| format!("无法加载 {} 模型", model.label()))?;
        Ok(Some(Self {
            session,
            model,
            input_size,
            backend: active,
        }))
    }

    pub fn model(&self) -> MattingModel {
        self.model
    }
    pub fn backend(&self) -> ActiveBackend {
        self.backend
    }

    /// Return a full-resolution alpha matte in row-major order, [0,1].
    pub fn matte(&mut self, image: &RgbImage) -> Result<Vec<f32>> {
        ensure!(image.width() > 0 && image.height() > 0, "图像尺寸无效");
        let square = imageops::resize(
            image,
            self.input_size,
            self.input_size,
            imageops::FilterType::Triangle,
        );
        let tensor = Tensor::from_array((
            [1, 3, self.input_size as usize, self.input_size as usize],
            nchw(&square, false, 1.0 / 255.0, 0.0),
        ))?;
        // The official MODNet and RMBG exports both use the stable `input`
        // tensor name; keeping it explicit avoids depending on ORT metadata
        // APIs that differ between ort crate releases.
        let outputs = self.session.run(ort::inputs!["input" => tensor])?;
        let (shape, values) = outputs
            .get("output")
            .context("背景抠图模型缺少 output 输出")?
            .try_extract_tensor::<f32>()?;
        ensure!(!values.is_empty(), "背景抠图输出为空");
        // Both supported exports have [1,1,H,W] output, but dynamic shape
        // metadata varies. Use the last two dimensions when available.

        let dims = &**shape;
        let (h, w) = if dims.len() >= 2 {
            (
                dims[dims.len() - 2].max(1) as u32,
                dims[dims.len() - 1].max(1) as u32,
            )
        } else {
            (self.input_size, self.input_size)
        };
        let expected = (w as usize).saturating_mul(h as usize);
        let source = &values[values.len().saturating_sub(expected)..];
        let mut small = GrayImage::new(w, h);
        for (index, value) in source.iter().enumerate() {
            let alpha = (value.clamp(0.0, 1.0) * 255.0).round() as u8;
            small.put_pixel((index as u32) % w, (index as u32) / w, image::Luma([alpha]));
        }
        let full = imageops::resize(
            &small,
            image.width(),
            image.height(),
            imageops::FilterType::Triangle,
        );
        Ok(full.pixels().map(|p| p[0] as f32 / 255.0).collect())
    }
}

/// Composite an image against a simple background using an alpha matte.
/// Pixels with alpha=1 remain unchanged; alpha=0 becomes the selected fill.
pub fn composite_background(
    image: &mut RgbImage,
    alpha: &[f32],
    fill: BackgroundFill,
) -> Result<()> {
    let count = image.width() as usize * image.height() as usize;
    ensure!(alpha.len() == count, "背景遮罩尺寸与图像不匹配");
    let background = match fill {
        BackgroundFill::Blur => imageops::blur(image, 12.0),
        BackgroundFill::Black => {
            RgbImage::from_pixel(image.width(), image.height(), Rgb([0, 0, 0]))
        }
        BackgroundFill::White => {
            RgbImage::from_pixel(image.width(), image.height(), Rgb([255, 255, 255]))
        }
        BackgroundFill::Green => {
            RgbImage::from_pixel(image.width(), image.height(), Rgb([0, 177, 64]))
        }
    };
    for (index, pixel) in image.pixels_mut().enumerate() {
        let a = alpha[index].clamp(0.0, 1.0);
        let bg = background.get_pixel(
            (index as u32) % image.width(),
            (index as u32) / image.width(),
        );
        for channel in 0..3 {
            pixel[channel] = (pixel[channel] as f32 * a + bg[channel] as f32 * (1.0 - a))
                .round()
                .clamp(0.0, 255.0) as u8;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_matte_size_mismatch_without_mutating() {
        let mut image = RgbImage::from_pixel(2, 2, Rgb([10, 20, 30]));
        let before = image.clone();
        assert!(composite_background(&mut image, &[1.0], BackgroundFill::Black).is_err());
        assert_eq!(image, before);
    }

    #[test]
    fn fills_transparent_pixels_and_preserves_foreground() {
        let mut image = RgbImage::from_pixel(2, 1, Rgb([100, 100, 100]));
        composite_background(&mut image, &[1.0, 0.0], BackgroundFill::Green).unwrap();
        assert_eq!(image.get_pixel(0, 0), &Rgb([100, 100, 100]));
        assert_eq!(image.get_pixel(1, 0), &Rgb([0, 177, 64]));
    }
}
