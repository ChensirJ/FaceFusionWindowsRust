use anyhow::{ensure, Context, Result};
use image::{
    imageops::{self, FilterType},
    RgbImage,
};
use ort::{session::Session, value::Tensor};
use serde::{Deserialize, Serialize};
use std::fmt::{self, Display};

use super::{
    geometry::{self, Points},
    nchw, SwapOptions,
};

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum FaceOrder {
    #[default]
    Largest,
    LeftToRight,
    TopToBottom,
}

#[derive(Debug)]
pub struct NoFace;
impl Display for NoFace {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("未检测到人脸")
    }
}
impl std::error::Error for NoFace {}

struct Candidate {
    // x0,y0,x1,y1
    rect: [f32; 4],
    score: f32,
    points: Points,
}
impl Candidate {
    fn area(&self) -> f32 {
        (self.rect[2] - self.rect[0]) * (self.rect[3] - self.rect[1])
    }

    fn iou(&self, other: &Self) -> f32 {
        let a = self.rect;
        let b = other.rect;
        let i =
            (a[2].min(b[2]) - a[0].max(b[0])).max(0.0) * (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
        i / (self.area() + other.area() - i).max(1e-6)
    }
}

pub(super) fn landmarks(
    detector: &mut Session,
    image: &RgbImage,
    opts: &SwapOptions,
) -> Result<Points> {
    let mut all = landmarks_all(detector, image, opts)?;
    let index = opts.face_index.min(all.len() - 1);
    Ok(all.remove(index))
}

/// Detect and order all faces in the image. The returned points use the same
/// top-left pixel coordinate system as [`landmarks`]. Keeping detection and
/// ordering in one pass lets the engine apply the same reference identity to
/// every selected face without running YuNet repeatedly.
pub(super) fn landmarks_all(
    detector: &mut Session,
    image: &RgbImage,
    opts: &SwapOptions,
) -> Result<Vec<Points>> {
    ensure!(image.width() > 0 && image.height() > 0, "图像尺寸无效");
    let (w, h) = geometry::contain(image, 640);
    let small = imageops::resize(image, w, h, FilterType::Triangle);
    let mut canvas = RgbImage::new(640, 640);
    imageops::replace(&mut canvas, &small, 0, 0);
    // The YuNet export consumes unnormalized BGR even though ArcFace and
    // HyperSwap use normalized RGB.
    let input = Tensor::from_array(([1, 3, 640, 640], nchw(&canvas, true, 1.0, 0.0)))?;
    let outputs = detector.run(ort::inputs!["input" => input])?;
    let mut candidates = Vec::new();
    for (i, stride) in [8usize, 16, 32].into_iter().enumerate() {
        let cells = 640 / stride;
        let need = |index: usize, channels: i64| -> Result<&[f32]> {
            let name = index.to_string();
            let (shape, values) = outputs
                .get(&name)
                .with_context(|| format!("YuNet 缺少输出 {index}"))?
                .try_extract_tensor::<f32>()?;
            ensure!(
                &**shape == &[1, (cells * cells) as i64, channels],
                "不兼容的 YuNet 模型：输出 {index} 的尺寸为 {shape:?}"
            );
            Ok(values)
        };
        let classes = need(i, 1)?;
        let obj = need(i + 3, 1)?;
        let boxes = need(i + 6, 4)?;
        let pts = need(i + 9, 10)?;
        for j in 0..cells * cells {
            let score = (classes[j].clamp(0.0, 1.0) * obj[j].clamp(0.0, 1.0)).sqrt();
            if !score.is_finite() || score < opts.confidence {
                continue;
            }
            let col = (j % cells) as f32;
            let row = (j / cells) as f32;
            let stride = stride as f32;
            let b = &boxes[j * 4..j * 4 + 4];
            let cx = (b[0] + col) * stride;
            let cy = (b[1] + row) * stride;
            if !(0.0..w as f32).contains(&cx) || !(0.0..h as f32).contains(&cy) {
                continue;
            }
            let half_w = b[2].clamp(-12.0, 8.0).exp() * stride * 0.5;
            let half_h = b[3].clamp(-12.0, 8.0).exp() * stride * 0.5;
            let points: Points = std::array::from_fn(|k| {
                let p = j * 10 + k * 2;
                [(pts[p] + col) * stride, (pts[p + 1] + row) * stride]
            });
            if half_w.is_finite()
                && half_h.is_finite()
                && points.iter().flatten().all(|v| v.is_finite())
            {
                candidates.push(Candidate {
                    rect: [cx - half_w, cy - half_h, cx + half_w, cy + half_h],
                    score,
                    points,
                });
            }
        }
    }

    candidates.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut kept: Vec<Candidate> = Vec::new();
    for candidate in candidates.into_iter().take(500) {
        if kept.iter().all(|keep| keep.iou(&candidate) <= 0.4) {
            kept.push(candidate);
        }
    }
    if kept.is_empty() {
        return Err(NoFace.into());
    }
    kept.sort_by(|a, b| match opts.face_order {
        FaceOrder::Largest => b.area().total_cmp(&a.area()),
        FaceOrder::LeftToRight => a.rect[0].total_cmp(&b.rect[0]),
        FaceOrder::TopToBottom => a.rect[1].total_cmp(&b.rect[1]),
    });
    let mut result = Vec::with_capacity(kept.len());
    for candidate in kept {
        let mut points = candidate.points;
        if points[0][0] > points[1][0] {
            points.swap(0, 1);
        }
        if points[3][0] > points[4][0] {
            points.swap(3, 4);
        }
        for p in &mut points {
            p[0] *= image.width() as f32 / w as f32;
            p[1] *= image.height() as f32 / h as f32;
        }
        result.push(points);
    }
    Ok(result)
}
