//! Optional native DeOldify frame colorizer.
use anyhow::{ensure, Context, Result};
use image::RgbImage;
use ort::{session::Session, value::Tensor};
use serde::{Deserialize, Serialize};
use std::path::Path;

use super::{
    nchw,
    session::{self, ActiveBackend, Backend},
};

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum ColorizerModel {
    #[default]
    None,
    Deoldify,
}
impl ColorizerModel {
    pub fn file_name(self) -> Option<&'static str> {
        match self {
            Self::None => None,
            Self::Deoldify => Some("DeOldify.onnx"),
        }
    }
}

pub struct ColorizerProcessor {
    session: Session,
    backend: ActiveBackend,
}
impl ColorizerProcessor {
    pub fn load(models: &Path, model: ColorizerModel, backend: Backend) -> Result<Option<Self>> {
        let Some(file) = model.file_name() else {
            return Ok(None);
        };
        let path = models.join(file);
        ensure!(path.is_file(), "缺少上色模型：{}", path.display());
        let (session, active) = session::create(&path, backend)
            .with_context(|| format!("无法加载上色模型 {}", path.display()))?;
        Ok(Some(Self {
            session,
            backend: active,
        }))
    }
    pub fn backend(&self) -> ActiveBackend {
        self.backend
    }
    pub fn apply(&mut self, image: &mut RgbImage, blend: f32) -> Result<()> {
        let (w, h) = image.dimensions();
        let input = Tensor::from_array((
            [1, 3, h as usize, w as usize],
            nchw(image, false, 1.0 / 255.0, 0.0),
        ))?;
        let output = self.session.run(ort::inputs!["input" => input])?;
        let (shape, values) = output
            .get("output")
            .context("DeOldify 缺少输出 output")?
            .try_extract_tensor::<f32>()?;
        ensure!(
            &**shape == &[1, 3, h as i64, w as i64],
            "DeOldify 输出尺寸异常：{shape:?}"
        );
        let plane = (w * h) as usize;
        let amount = blend.clamp(0.0, 1.0);
        for (index, pixel) in image.pixels_mut().enumerate() {
            for c in 0..3 {
                let colored = (values[c * plane + index] * 255.0).clamp(0.0, 255.0);
                pixel[c] = (pixel[c] as f32 * (1.0 - amount) + colored * amount).round() as u8;
            }
        }
        Ok(())
    }
}
