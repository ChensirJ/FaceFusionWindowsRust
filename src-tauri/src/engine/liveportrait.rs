//! Optional native LivePortrait face editor using the four supplied ONNX models.
use super::{
    geometry, mask, nchw,
    session::{self, ActiveBackend, Backend},
};
use anyhow::{ensure, Context, Result};
use image::{imageops, RgbImage};
use ort::{session::Session, value::Tensor};
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum LivePortraitModel {
    #[default]
    None,
    Onnx,
}
impl LivePortraitModel {
    pub fn enabled(self) -> bool {
        !matches!(self, Self::None)
    }
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct FaceEditParams {
    pub smile: f32,
    pub mouth_open: f32,
    pub eyebrow: f32,
    pub gaze_h: f32,
    pub gaze_v: f32,
    pub head_pitch: f32,
    pub head_yaw: f32,
    pub head_roll: f32,
}

pub struct LivePortraitProcessor {
    feature: Session,
    motion: Session,
    generator: Session,
    stitcher: Session,
    backend: ActiveBackend,
}
impl LivePortraitProcessor {
    pub fn load(models: &Path, model: LivePortraitModel, backend: Backend) -> Result<Option<Self>> {
        if !model.enabled() {
            return Ok(None);
        }
        let root = models.join("LivePortrait");
        let names = [
            "live_portrait_feature_extractor.onnx",
            "live_portrait_motion_extractor.onnx",
            "live_portrait_generator.onnx",
            "live_portrait_stitcher.onnx",
        ];
        for name in names {
            ensure!(
                root.join(name).is_file(),
                "缺少 LivePortrait 模型：{}",
                root.join(name).display()
            );
        }
        let (feature, active) = session::create(&root.join(names[0]), backend)?;
        let (motion, _) = session::create(&root.join(names[1]), backend)?;
        let (generator, _) = session::create(&root.join(names[2]), backend)?;
        let (stitcher, _) = session::create(&root.join(names[3]), backend)?;
        Ok(Some(Self {
            feature,
            motion,
            generator,
            stitcher,
            backend: active,
        }))
    }
    pub fn backend(&self) -> ActiveBackend {
        self.backend
    }
    pub fn apply(
        &mut self,
        image: &RgbImage,
        points: [[f32; 2]; 5],
        params: FaceEditParams,
    ) -> Result<RgbImage> {
        let (crop512, forward) = geometry::align(image, points, geometry::SWAP, 512)?;
        let crop256 = imageops::resize(&crop512, 256, 256, imageops::FilterType::Triangle);
        let input =
            Tensor::from_array(([1, 3, 256, 256], nchw(&crop256, false, 1.0 / 255.0, 0.0)))?;
        let fv = self.feature.run(ort::inputs!["input" => input])?;
        let input2 =
            Tensor::from_array(([1, 3, 256, 256], nchw(&crop256, false, 1.0 / 255.0, 0.0)))?;
        let motion = self.motion.run(ort::inputs!["input" => input2])?;
        let feature = fv
            .get("feature_volume")
            .context("LivePortrait feature output missing")?
            .try_extract_tensor::<f32>()?
            .1
            .to_vec();
        let pitch = scalar(&motion, "pitch")?;
        let yaw = scalar(&motion, "yaw")?;
        let roll = scalar(&motion, "roll")?;
        let scale = scalar(&motion, "scale")?;
        let translation = values(&motion, "translation", 3)?;
        let expression = values(&motion, "expression", 63)?;
        let motion_points = values(&motion, "motion_points", 63)?;
        let rot_orig = rotation(pitch, yaw, roll);
        let kp_target = keypoints(&motion_points, &expression, &translation, scale, rot_orig);
        let mut expr = expression;
        edit_expression(&mut expr, params);
        let rot_edit = rotation(
            pitch + params.head_pitch * -20.0,
            yaw + params.head_yaw * -45.0,
            roll + params.head_roll * 15.0,
        );
        let kp_source = keypoints(&motion_points, &expr, &translation, scale, rot_edit);
        let target = Tensor::from_array(([1, 21, 3], kp_target.clone()))?;
        let source = Tensor::from_array(([1, 21, 3], kp_source))?;
        let stitched = self
            .stitcher
            .run(ort::inputs!["target" => target, "source" => source])?;
        let kp = stitched
            .get("output")
            .context("LivePortrait stitcher output missing")?
            .try_extract_tensor::<f32>()?
            .1
            .to_vec();
        let fv_tensor = Tensor::from_array(([1, 32, 16, 64, 64], feature))?;
        let src_tensor = Tensor::from_array(([1, 21, 3], kp))?;
        let tgt_tensor = Tensor::from_array(([1, 21, 3], kp_target))?;
        let generated = self.generator.run(ort::inputs!["feature_volume" => fv_tensor, "source" => src_tensor, "target" => tgt_tensor])?;
        let vals = generated
            .get("output")
            .context("LivePortrait generator output missing")?
            .try_extract_tensor::<f32>()?
            .1;
        ensure!(vals.len() == 3 * 512 * 512, "LivePortrait 输出尺寸异常");
        let mut patch = RgbImage::new(512, 512);
        let plane = 512 * 512;
        for y in 0..512 {
            for x in 0..512 {
                let i = (y * 512 + x) as usize;
                patch.put_pixel(
                    x,
                    y,
                    image::Rgb([
                        (vals[i] * 255.0).clamp(0.0, 255.0) as u8,
                        (vals[plane + i] * 255.0).clamp(0.0, 255.0) as u8,
                        (vals[2 * plane + i] * 255.0).clamp(0.0, 255.0) as u8,
                    ]),
                );
            }
        }
        let alpha = mask::alpha(512, 0.25, mask::MaskMode::Oval);
        let patch_values: Vec<[f32; 3]> = patch
            .pixels()
            .map(|p| [p[0] as f32, p[1] as f32, p[2] as f32])
            .collect();
        let mut out = image.clone();
        mask::composite(&mut out, &patch_values, &alpha, forward, 512);
        Ok(out)
    }
}
fn scalar(out: &ort::session::SessionOutputs<'_>, name: &str) -> Result<f32> {
    values(out, name, 1).map(|v| v[0])
}
fn values(out: &ort::session::SessionOutputs<'_>, name: &str, n: usize) -> Result<Vec<f32>> {
    let v = out
        .get(name)
        .with_context(|| format!("LivePortrait output missing {name}"))?
        .try_extract_tensor::<f32>()?
        .1;
    ensure!(v.len() >= n, "LivePortrait output {name} size invalid");
    Ok(v[..n].to_vec())
}
fn rotation(pitch: f32, yaw: f32, roll: f32) -> [[f32; 3]; 3] {
    let (p, y, r) = (pitch.to_radians(), yaw.to_radians(), roll.to_radians());
    let (sp, cp) = (p.sin(), p.cos());
    let (sy, cy) = (y.sin(), y.cos());
    let (sr, cr) = (r.sin(), r.cos());
    let rx = [[1., 0., 0.], [0., cp, -sp], [0., sp, cp]];
    let ry = [[cy, 0., sy], [0., 1., 0.], [-sy, 0., cy]];
    let rz = [[cr, -sr, 0.], [sr, cr, 0.], [0., 0., 1.]];
    mul(mul(rz, ry), rx)
}
fn mul(a: [[f32; 3]; 3], b: [[f32; 3]; 3]) -> [[f32; 3]; 3] {
    let mut o = [[0.; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            for k in 0..3 {
                o[i][j] += a[i][k] * b[k][j];
            }
        }
    }
    o
}
fn keypoints(points: &[f32], expr: &[f32], tr: &[f32], scale: f32, rot: [[f32; 3]; 3]) -> Vec<f32> {
    let mut out = vec![0.; 63];
    for i in 0..21 {
        for c in 0..3 {
            let mut v = 0.;
            for k in 0..3 {
                v += points[i * 3 + k] * rot[c][k];
            }
            out[i * 3 + c] = scale * (v + expr[i * 3 + c]) + tr[c];
        }
    }
    out
}
fn edit_expression(e: &mut [f32], p: FaceEditParams) {
    let s = p.smile;
    if s > 0. {
        e[20 * 3 + 1] -= s * 0.015;
        e[14 * 3 + 1] -= s * 0.025;
        e[17 * 3 + 1] += s * 0.010;
        e[17 * 3 + 2] += s * 0.004;
        e[3 * 3 + 1] -= s * 0.0045;
        e[7 * 3 + 1] -= s * 0.0045
    } else if s < 0. {
        e[14 * 3 + 1] -= s * 0.020;
        e[17 * 3 + 1] += s * 0.003;
        e[19 * 3 + 1] += s * 0.020;
        e[19 * 3 + 2] -= s * 0.005;
        e[20 * 3 + 2] += s * 0.010;
        e[3 * 3 + 1] += s * 0.0045;
        e[7 * 3 + 1] += s * 0.0045
    };
    let b = p.eyebrow;
    if b > 0. {
        e[1 * 3 + 1] += b * 0.015;
        e[2 * 3 + 1] -= b * 0.020
    } else if b < 0. {
        e[1 * 3] -= b * 0.015;
        e[2 * 3] += b * 0.020;
        e[1 * 3 + 1] += b * 0.005;
        e[2 * 3 + 1] -= b * 0.005
    };
    let gh = p.gaze_h;
    if gh != 0. {
        e[11 * 3] += gh * if gh > 0. { 0.015 } else { 0.020 };
        e[15 * 3] += gh * if gh > 0. { 0.020 } else { 0.015 }
    };
    let gv = p.gaze_v;
    if gv != 0. {
        e[1 * 3 + 1] += gv * 0.0025;
        e[2 * 3 + 1] -= gv * 0.0025;
        e[11 * 3 + 1] -= gv * 0.010;
        e[13 * 3 + 1] -= gv * 0.005;
        e[15 * 3 + 1] -= gv * 0.010;
        e[16 * 3 + 1] -= gv * 0.005
    };
    let mo = p.mouth_open;
    if mo != 0. {
        e[19 * 3 + 1] += mo * 0.045;
        e[20 * 3 + 1] += mo * 0.025
    }
}
