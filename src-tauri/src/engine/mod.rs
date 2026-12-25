//! The still and streaming workers share one face-swap engine. Models are opened
//! only from a locally supplied model directory; no downloads, Python, or shell.
mod colorizer;
mod detector;
mod enhancer;
mod geometry;
mod liveportrait;
mod mask;
mod matting;
pub mod session;

use anyhow::{bail, ensure, Context, Result};
use image::{Rgb, RgbImage};
use ort::{session::Session, value::Tensor};
use serde::{Deserialize, Serialize};
use std::path::Path;

pub use colorizer::{ColorizerModel, ColorizerProcessor};
pub use detector::{FaceOrder, NoFace};
pub use enhancer::{blend_same_size, EnhancerProcessor, FaceEnhancerModel, FrameEnhancerModel};
pub use liveportrait::{FaceEditParams, LivePortraitModel, LivePortraitProcessor};
pub use mask::MaskMode;
pub use matting::{composite_background, BackgroundFill, MattingModel, MattingProcessor};
use session::{ActiveBackend, Backend};

pub const REQUIRED_MODELS: [&str; 4] = [
    "yunet_2023_mar.onnx",
    "arcface_w600k_r50.onnx",
    "hyperswap_1a_256.onnx",
    "NSFWGuard.onnx",
];

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct SwapOptions {
    pub confidence: f32,
    pub feather: f32,
    pub blend: f32,
    pub face_index: usize,
    pub face_order: FaceOrder,
    pub mask_mode: MaskMode,
    /// Apply the same reference identity to every detected face instead of
    /// only the selected face. Detection order and face_index remain useful
    /// when this is false.
    pub all_faces: bool,
    /// Match the generated patch's channel statistics to the aligned target
    /// crop (Reinhard-style transfer) before feathered compositing.
    pub color_transfer: bool,
    pub color_transfer_strength: f32,
    pub matting_model: MattingModel,
    pub background_fill: BackgroundFill,
    pub colorizer_model: ColorizerModel,
    pub colorizer_blend: f32,
    pub liveportrait_model: LivePortraitModel,
    pub face_editor_enabled: bool,
    pub face_editor: FaceEditParams,
    pub face_enhancer_model: FaceEnhancerModel,
    pub enhancer_blend: f32,
    pub frame_enhancer_model: FrameEnhancerModel,
    pub frame_enhancer_blend: f32,
}

impl Default for SwapOptions {
    fn default() -> Self {
        Self {
            confidence: 0.75,
            feather: 0.028,
            blend: 1.0,
            face_index: 0,
            face_order: FaceOrder::Largest,
            mask_mode: MaskMode::Oval,
            all_faces: false,
            color_transfer: false,
            color_transfer_strength: 0.65,
            matting_model: MattingModel::None,
            background_fill: BackgroundFill::Blur,
            colorizer_model: ColorizerModel::None,
            colorizer_blend: 1.0,
            liveportrait_model: LivePortraitModel::None,
            face_editor_enabled: false,
            face_editor: FaceEditParams::default(),
            face_enhancer_model: FaceEnhancerModel::None,
            enhancer_blend: 0.8,
            frame_enhancer_model: FrameEnhancerModel::None,
            frame_enhancer_blend: 0.85,
        }
    }
}

impl SwapOptions {
    pub fn validate(self) -> Result<()> {
        ensure!(
            (0.2..=1.0).contains(&self.confidence),
            "检测置信度应为 0.2～1.0"
        );
        ensure!((0.0..=0.2).contains(&self.feather), "遮罩羽化应为 0～0.2");
        ensure!((0.0..=1.0).contains(&self.blend), "融合强度应为 0～1");
        ensure!(
            (0.0..=1.0).contains(&self.color_transfer_strength),
            "色彩转移强度应为 0～1"
        );
        ensure!(
            (0.0..=1.0).contains(&self.colorizer_blend),
            "上色强度应为 0～1"
        );
        Ok(())
    }
}

pub struct FaceSwapper {
    detector: Session,
    generator: Session,
    guard: Session,
    identity: [f32; 512],
    alpha: Vec<f32>,
    opts: SwapOptions,
    backends: [ActiveBackend; 2],
    matting: Option<MattingProcessor>,
    colorizer: Option<ColorizerProcessor>,
    liveportrait: Option<LivePortraitProcessor>,
    face_enhancer: Option<EnhancerProcessor>,
    frame_enhancer: Option<EnhancerProcessor>,
}

impl FaceSwapper {
    pub fn prepare(
        references: &[RgbImage],
        models: &Path,
        backend: Backend,
        opts: SwapOptions,
    ) -> Result<Self> {
        opts.validate()?;
        ensure!((1..=8).contains(&references.len()), "请选择 1～8 张参考图");
        let [detector_path, encoder_path, generator_path, guard_path] =
            REQUIRED_MODELS.map(|name| models.join(name));
        let missing: Vec<_> = REQUIRED_MODELS
            .iter()
            .filter(|name| !models.join(name).is_file())
            .copied()
            .collect();
        ensure!(missing.is_empty(), "缺少模型：{}", missing.join(", "));

        let (mut detector, _) = session::create(&detector_path, Backend::Cpu)?;
        let (mut guard, _) = session::create(&guard_path, Backend::Cpu)?;
        let mut identity = [0.0f32; 512];

        // Drop the ArcFace embedding session before loading HyperSwap weights.
        // Reference work is independent of the number of target video frames.
        let encoder_backend = {
            let (mut encoder, active) = session::create(&encoder_path, backend)?;
            for (i, img) in references.iter().enumerate() {
                let features = (|| -> Result<[f32; 512]> {
                    check_content(&mut guard, img)?;
                    let points = detector::landmarks(&mut detector, img, &opts)?;
                    let (crop, _) = geometry::align(img, points, geometry::ARC, 112)?;
                    let inputs = Tensor::from_array((
                        [1, 3, 112, 112],
                        nchw(&crop, false, 1.0 / 127.5, -1.0),
                    ))?;
                    let outputs = encoder.run(ort::inputs!["input" => inputs])?;
                    let (shape, values) = outputs
                        .get("output")
                        .context("ArcFace 缺少输出 output")?
                        .try_extract_tensor::<f32>()?;
                    ensure!(&**shape == &[1, 512], "ArcFace 输出尺寸异常：{shape:?}");
                    let mut features: [f32; 512] =
                        values.try_into().context("ArcFace 输出应包含 512 个值")?;
                    normalize(&mut features)?;
                    Ok(features)
                })()
                .with_context(|| format!("参考图 {} 处理失败", i + 1))?;
                for (sum, v) in identity.iter_mut().zip(features) {
                    *sum += v;
                }
            }
            active
        };
        normalize(&mut identity)?;
        let (generator, generator_backend) = session::create(&generator_path, backend)?;
        let matting = MattingProcessor::load(models, opts.matting_model, backend)?;
        let colorizer = ColorizerProcessor::load(models, opts.colorizer_model, backend)?;
        let liveportrait = if opts.face_editor_enabled {
            LivePortraitProcessor::load(models, opts.liveportrait_model, backend)?
        } else {
            None
        };
        let face_enhancer =
            EnhancerProcessor::load_face(models, opts.face_enhancer_model, backend)?;
        let frame_enhancer =
            EnhancerProcessor::load_frame(models, opts.frame_enhancer_model, backend)?;
        Ok(Self {
            detector,
            generator,
            guard,
            identity,
            alpha: mask::alpha(256, opts.feather, opts.mask_mode)
                .into_iter()
                .map(|a| a * opts.blend)
                .collect(),
            opts,
            backends: [encoder_backend, generator_backend],
            matting,
            colorizer,
            liveportrait,
            face_enhancer,
            frame_enhancer,
        })
    }

    /// ArcFace and HyperSwap session providers in order. Detection and content
    /// checking are always on CPU; provider selection is not a claim every op ran on GPU.
    pub fn backends(&self) -> Vec<ActiveBackend> {
        self.backends.to_vec()
    }

    pub fn apply(&mut self, target: &RgbImage) -> Result<RgbImage> {
        let mut output = target.clone();
        self.apply_in_place(&mut output)?;
        Ok(output)
    }

    /// Reuse the decoded RGB frame for video jobs. All fallible operations finish
    /// before pixels are modified, so a NoFace result leaves the input intact.
    pub fn apply_in_place(&mut self, target: &mut RgbImage) -> Result<()> {
        check_content(&mut self.guard, target)?;
        // Detect once per frame. For group mode this avoids re-running YuNet
        // after each composite and keeps the ordering stable for overlapping
        // or closely spaced faces.
        let faces = if self.opts.all_faces {
            detector::landmarks_all(&mut self.detector, target, &self.opts)?
        } else {
            vec![detector::landmarks(&mut self.detector, target, &self.opts)?]
        };
        let plane = 256 * 256;
        for points in &faces {
            let (crop, forward) = geometry::align(target, *points, geometry::SWAP, 256)?;
            let image_input =
                Tensor::from_array(([1, 3, 256, 256], nchw(&crop, false, 1.0 / 127.5, -1.0)))?;
            let identity = Tensor::from_array(([1, 512], self.identity.to_vec()))?;
            let outputs = self.generator.run(ort::inputs![
                "source" => identity,
                "target" => image_input,
            ])?;
            let (shape, output) = outputs
                .get("output")
                .context("HyperSwap 缺少输出 output")?
                .try_extract_tensor::<f32>()?;
            ensure!(
                &**shape == &[1, 3, 256, 256],
                "HyperSwap 输出尺寸异常：{shape:?}"
            );
            ensure!(
                output.iter().all(|v| v.is_finite()),
                "HyperSwap 输出存在无效数值"
            );
            let mut patch: Vec<[f32; 3]> = (0..plane)
                .map(|p| {
                    std::array::from_fn(|c| {
                        ((output[p + c * plane] + 1.0) * 127.5).clamp(0.0, 255.0)
                    })
                })
                .collect();
            if self.opts.color_transfer {
                color_transfer(&crop, &mut patch, self.opts.color_transfer_strength);
            }
            mask::composite(target, &patch, &self.alpha, forward, 256);
        }
        if let Some(editor) = self.liveportrait.as_mut() {
            for points in &faces {
                let edited = editor.apply(target, *points, self.opts.face_editor)?;
                *target = edited;
            }
        }
        if let Some(face_enhancer) = self.face_enhancer.as_mut() {
            for points in &faces {
                let (crop, forward) = geometry::align(target, *points, geometry::SWAP, 512)?;
                let enhanced = face_enhancer.apply(&crop)?;
                let patch: Vec<[f32; 3]> = enhanced
                    .pixels()
                    .map(|p| [p[0] as f32, p[1] as f32, p[2] as f32])
                    .collect();
                let alpha: Vec<f32> = mask::alpha(512, self.opts.feather, MaskMode::Oval)
                    .into_iter()
                    .map(|v| v * self.opts.enhancer_blend)
                    .collect();
                mask::composite(target, &patch, &alpha, forward, 512);
            }
        }
        if let Some(frame_enhancer) = self.frame_enhancer.as_mut() {
            let enhanced = frame_enhancer.apply(target)?;
            *target = blend_same_size(target, &enhanced, self.opts.frame_enhancer_blend);
        }
        if let Some(colorizer) = self.colorizer.as_mut() {
            colorizer.apply(target, self.opts.colorizer_blend)?;
        }
        if let Some(matting) = self.matting.as_mut() {
            let alpha = matting.matte(target)?;
            composite_background(target, &alpha, self.opts.background_fill)?;
        }
        Ok(())
    }
}

/// Transfer per-channel mean/std from the aligned target crop to the generated
/// patch. This keeps the model's identity details while reducing obvious
/// lighting and skin-tone seams. The strength is blended rather than applied
/// as a hard correction, so values remain stable for low-light frames.
fn color_transfer(target: &RgbImage, patch: &mut [[f32; 3]], strength: f32) {
    if patch.is_empty() || target.width() == 0 || target.height() == 0 {
        return;
    }
    let n = (target.width() as usize * target.height() as usize).min(patch.len());
    if n == 0 {
        return;
    }
    let mut target_mean = [0.0f32; 3];
    let mut patch_mean = [0.0f32; 3];
    for (pixel, generated) in target.pixels().take(n).zip(patch.iter().take(n)) {
        for c in 0..3 {
            target_mean[c] += pixel[c] as f32;
            patch_mean[c] += generated[c];
        }
    }
    for c in 0..3 {
        target_mean[c] /= n as f32;
        patch_mean[c] /= n as f32;
    }
    let mut target_var = [0.0f32; 3];
    let mut patch_var = [0.0f32; 3];
    for (pixel, generated) in target.pixels().take(n).zip(patch.iter().take(n)) {
        for c in 0..3 {
            target_var[c] += (pixel[c] as f32 - target_mean[c]).powi(2);
            patch_var[c] += (generated[c] - patch_mean[c]).powi(2);
        }
    }
    for c in 0..3 {
        target_var[c] = (target_var[c] / n as f32).sqrt().max(1.0);
        patch_var[c] = (patch_var[c] / n as f32).sqrt().max(1.0);
    }
    let amount = strength.clamp(0.0, 1.0);
    for generated in patch.iter_mut().take(n) {
        for c in 0..3 {
            let mapped =
                (generated[c] - patch_mean[c]) * (target_var[c] / patch_var[c]) + target_mean[c];
            generated[c] = (generated[c] * (1.0 - amount) + mapped * amount).clamp(0.0, 255.0);
        }
    }
}

fn normalize(values: &mut [f32; 512]) -> Result<()> {
    let mag = values
        .iter()
        .map(|v| (*v as f64).powi(2))
        .sum::<f64>()
        .sqrt();
    ensure!(mag.is_finite() && mag > 1e-8, "ArcFace 特征向量异常");
    values
        .iter_mut()
        .for_each(|v| *v = (*v as f64 / mag) as f32);
    Ok(())
}

fn nchw(img: &RgbImage, bgr: bool, scale: f32, bias: f32) -> Vec<f32> {
    let plane = img.width() as usize * img.height() as usize;
    let mut result = vec![0.0; 3 * plane];
    for (i, pixel) in img.pixels().enumerate() {
        for c in 0..3 {
            result[c * plane + i] = (pixel[if bgr { 2 - c } else { c }] as f32) * scale + bias;
        }
    }
    result
}

fn check_content(guard: &mut Session, img: &RgbImage) -> Result<()> {
    ensure!(img.width() > 0 && img.height() > 0, "图像尺寸无效");
    // Marqo nsfw_2: preserve aspect ratio, letterbox with black, normalize RGB
    // to [-1, 1]. Model order is [NSFW logit, safe logit].
    let (w, h) = geometry::contain(img, 384);
    let sample = image::imageops::resize(img, w, h, image::imageops::FilterType::Triangle);
    let mut canvas = RgbImage::from_pixel(384, 384, Rgb([0, 0, 0]));
    image::imageops::replace(
        &mut canvas,
        &sample,
        ((384 - w) / 2).into(),
        ((384 - h) / 2).into(),
    );
    let input = Tensor::from_array(([1, 3, 384, 384], nchw(&canvas, false, 1.0 / 127.5, -1.0)))?;
    let outputs = guard.run(ort::inputs!["input" => input])?;
    let (shape, values) = outputs
        .get("output")
        .context("内容检测模型缺少输出")?
        .try_extract_tensor::<f32>()?;
    ensure!(&**shape == &[1, 2], "内容检测输出尺寸异常：{shape:?}");
    let [nsfw, safe] = values else {
        bail!("内容检测输出格式有误")
    };
    ensure!(nsfw.is_finite() && safe.is_finite(), "内容检测输出无效");
    ensure!(nsfw - safe <= 2.2, "本地内容检测未通过，已停止处理");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn color_transfer_strength_zero_keeps_generated_patch() {
        let target = RgbImage::from_pixel(2, 2, Rgb([200, 120, 80]));
        let mut patch = vec![[10.0, 20.0, 30.0]; 4];
        let before = patch.clone();
        color_transfer(&target, &mut patch, 0.0);
        assert_eq!(patch, before);
    }

    #[test]
    fn color_transfer_full_strength_matches_target_mean() {
        let target = RgbImage::from_fn(2, 2, |x, y| {
            Rgb([100 + (x * 20) as u8, 80 + (y * 30) as u8, 60])
        });
        let mut patch = vec![[240.0, 220.0, 200.0]; 4];
        color_transfer(&target, &mut patch, 1.0);
        // A constant generated patch has zero variance; the guarded transfer
        // maps it to the target mean without producing NaN or out-of-range data.
        assert_eq!(patch[0], [110.0, 95.0, 60.0]);
        assert!(patch.iter().flatten().all(|v| (0.0..=255.0).contains(v)));
    }
}
