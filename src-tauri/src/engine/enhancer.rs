//! Optional native ONNX enhancement processors.
use anyhow::{ensure, Context, Result};
use image::{imageops, RgbImage};
use ort::{session::Session, value::Tensor};
use serde::{Deserialize, Serialize};
use std::path::Path;

use super::{
    nchw,
    session::{self, ActiveBackend, Backend},
};

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum FaceEnhancerModel {
    #[default]
    None,
    Gfpgan,
}
impl FaceEnhancerModel {
    pub fn file_name(self) -> Option<&'static str> {
        match self {
            Self::None => None,
            Self::Gfpgan => Some("gfpgan_1.4.onnx"),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum FrameEnhancerModel {
    #[default]
    None,
    Realesrgan,
}
impl FrameEnhancerModel {
    pub fn file_name(self) -> Option<&'static str> {
        match self {
            Self::None => None,
            Self::Realesrgan => Some("RealESRGANx2.onnx"),
        }
    }
}

pub struct EnhancerProcessor {
    session: Session,
    backend: ActiveBackend,
}
impl EnhancerProcessor {
    fn load_file(models: &Path, file: &str, backend: Backend) -> Result<Self> {
        let path = models.join(file);
        ensure!(path.is_file(), "缺少增强模型：{}", path.display());
        let (session, active) = session::create(&path, backend)
            .with_context(|| format!("无法加载增强模型 {}", path.display()))?;
        Ok(Self {
            session,
            backend: active,
        })
    }
    pub fn load_face(
        models: &Path,
        model: FaceEnhancerModel,
        backend: Backend,
    ) -> Result<Option<Self>> {
        let Some(file) = model.file_name() else {
            return Ok(None);
        };
        Ok(Some(Self::load_file(models, file, backend)?))
    }
    pub fn load_frame(
        models: &Path,
        model: FrameEnhancerModel,
        backend: Backend,
    ) -> Result<Option<Self>> {
        let Some(file) = model.file_name() else {
            return Ok(None);
        };
        Ok(Some(Self::load_file(models, file, backend)?))
    }
    pub fn backend(&self) -> ActiveBackend {
        self.backend
    }
    pub fn apply(&mut self, image: &RgbImage) -> Result<RgbImage> {
        let (w, h) = image.dimensions();
        let input = Tensor::from_array((
            [1, 3, h as usize, w as usize],
            nchw(image, false, 1.0 / 255.0, 0.0),
        ))?;
        let output = self.session.run(ort::inputs!["input" => input])?;
        let (shape, values) = output
            .get("output")
            .context("增强模型缺少输出 output")?
            .try_extract_tensor::<f32>()?;
        ensure!(
            shape.len() == 4 && shape[1] == 3,
            "增强模型输出必须为 NCHW 三通道：{shape:?}"
        );
        let oh = shape[2] as u32;
        let ow = shape[3] as u32;
        ensure!(
            ow > 0 && oh > 0 && values.len() >= 3 * (ow as usize) * (oh as usize),
            "增强模型输出尺寸异常"
        );
        let plane = (ow * oh) as usize;
        let mut out = RgbImage::new(ow, oh);
        for y in 0..oh {
            for x in 0..ow {
                let i = (y * ow + x) as usize;
                out.put_pixel(
                    x,
                    y,
                    image::Rgb([
                        (values[i] * 255.0).clamp(0.0, 255.0) as u8,
                        (values[plane + i] * 255.0).clamp(0.0, 255.0) as u8,
                        (values[2 * plane + i] * 255.0).clamp(0.0, 255.0) as u8,
                    ]),
                );
            }
        }
        Ok(out)
    }
}

pub fn blend_same_size(base: &RgbImage, enhanced: &RgbImage, amount: f32) -> RgbImage {
    let resized = if enhanced.dimensions() == base.dimensions() {
        enhanced.clone()
    } else {
        imageops::resize(
            enhanced,
            base.width(),
            base.height(),
            imageops::FilterType::Lanczos3,
        )
    };
    let a = amount.clamp(0.0, 1.0);
    let mut out = base.clone();
    for (dst, src) in out.pixels_mut().zip(resized.pixels()) {
        for c in 0..3 {
            dst[c] = (dst[c] as f32 * (1.0 - a) + src[c] as f32 * a)
                .round()
                .clamp(0.0, 255.0) as u8;
        }
    }
    out
}
