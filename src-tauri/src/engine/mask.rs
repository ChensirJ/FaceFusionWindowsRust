use image::{Rgb, RgbImage};
use serde::{Deserialize, Serialize};

use super::geometry::Transform;

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum MaskMode {
    #[default]
    Oval,
    Box,
}

/// Feather inward (do not leak past the selected face region).
pub(super) fn alpha(size: usize, feather: f32, mode: MaskMode, scale: f32, padding: [f32; 4]) -> Vec<f32> {
    let s = size as f32;
    let mut hard = vec![0.0; size * size];
    for y in 0..size {
        for x in 0..size {
            let (x, y) = (x as f32, y as f32);
            let pad_x = (padding[1] - padding[3]) * s * 0.25;
            let pad_y = (padding[2] - padding[0]) * s * 0.25;
            let scale = scale.clamp(0.5, 1.5);
            let x = ((x - s * 0.5 - pad_x) / scale + s * 0.5).clamp(0.0, s - 1.0);
            let y = ((y - s * 0.55 - pad_y) / scale + s * 0.55).clamp(0.0, s - 1.0);
            let inside = match mode {
                MaskMode::Oval => {
                    let dx = (x - (s * 0.50).round()) / (s * 0.25).round();
                    let dy = (y - (s * 0.55).round()) / (s * 0.33).round();
                    dx * dx + dy * dy <= 1.0
                }
                MaskMode::Box => {
                    ((s * 0.18).round()..=(s * 0.82).round()).contains(&x)
                        && ((s * 0.16).round()..=(s * 0.90).round()).contains(&y)
                }
            };
            hard[y as usize * size + x as usize] = if inside { 1.0 } else { 0.0 };
        }
    }
    let sigma = s * feather;
    if sigma <= 0.01 {
        return hard;
    }
    let radius = (3.5 * sigma).ceil() as isize;
    let weights: Vec<_> = (-radius..=radius)
        .map(|i| (-0.5 * (i as f32 / sigma).powi(2)).exp())
        .collect();
    let sum = weights.iter().sum::<f32>();
    let mut pass_x = vec![0.0; size * size];
    let mut result = pass_x.clone();
    let sample_idx =
        |p: usize, offset: isize| (p as isize + offset).clamp(0, size as isize - 1) as usize;
    for y in 0..size {
        for x in 0..size {
            pass_x[y * size + x] = weights
                .iter()
                .enumerate()
                .map(|(i, w)| *w * hard[y * size + sample_idx(x, i as isize - radius)])
                .sum::<f32>()
                / sum;
        }
    }
    for y in 0..size {
        for x in 0..size {
            let p = y * size + x;
            if hard[p] > 0.0 {
                result[p] = (weights
                    .iter()
                    .enumerate()
                    .map(|(i, w)| *w * pass_x[sample_idx(y, i as isize - radius) * size + x])
                    .sum::<f32>()
                    / sum)
                    .clamp(0.0, 1.0);
            }
        }
    }
    result
}

pub(super) fn composite(
    target: &mut RgbImage,
    patch: &[[f32; 3]],
    alpha: &[f32],
    t: Transform,
    size: usize,
) {
    let Some(inv) = t.inverse() else {
        return;
    };
    // Iterate just the ROI where the aligned patch could contribute. Pixels
    // outside of the feathered mask remain byte-identical before encoding.
    let edge = size as f32 - 1.0;
    let corners =
        [(0.0, 0.0), (edge, 0.0), (0.0, edge), (edge, edge)].map(|(x, y)| inv.point(x, y));
    let x0 = corners
        .iter()
        .map(|c| c.0)
        .fold(f32::INFINITY, f32::min)
        .floor() as u32;
    let y0 = corners
        .iter()
        .map(|c| c.1)
        .fold(f32::INFINITY, f32::min)
        .floor() as u32;
    let x1 = (corners
        .iter()
        .map(|c| c.0)
        .fold(f32::NEG_INFINITY, f32::max)
        .ceil() as u32)
        .saturating_add(1)
        .min(target.width());
    let y1 = (corners
        .iter()
        .map(|c| c.1)
        .fold(f32::NEG_INFINITY, f32::max)
        .ceil() as u32)
        .saturating_add(1)
        .min(target.height());
    for y in y0..y1 {
        for x in x0..x1 {
            let (px, py) = t.point(x as f32, y as f32);
            if !(0.0..edge).contains(&px) || !(0.0..edge).contains(&py) {
                continue;
            }
            let (ix, iy) = (px as usize, py as usize);
            let (dx, dy) = (px - ix as f32, py - iy as f32);
            let at = iy * size + ix;
            let indices = [at, at + 1, at + size, at + size + 1];
            let weights = [
                (1.0 - dx) * (1.0 - dy),
                dx * (1.0 - dy),
                (1.0 - dx) * dy,
                dx * dy,
            ];
            // Bilinear warp of premultiplied color, not unmasked patch RGB.
            let a = weights
                .iter()
                .zip(indices)
                .map(|(w, i)| *w * alpha[i])
                .sum::<f32>();
            if a <= 1e-6 {
                continue;
            }
            let orig = *target.get_pixel(x, y);
            target.put_pixel(
                x,
                y,
                Rgb(std::array::from_fn(|c| {
                    let premul = weights
                        .iter()
                        .zip(indices)
                        .map(|(w, i)| *w * alpha[i] * patch[i][c])
                        .sum::<f32>();
                    (orig[c] as f32 * (1.0 - a) + premul)
                        .round()
                        .clamp(0.0, 255.0) as u8
                })),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn changes_face_but_not_pixels_outside_mask() {
        let a = alpha(256, 0.028, MaskMode::Oval, 1.0, [0.0; 4]);
        let input = RgbImage::from_pixel(256, 256, Rgb([12, 35, 69]));
        let patch = vec![[255.0, 26.0, 149.0]; 256 * 256];
        let mut output = input.clone();
        composite(
            &mut output,
            &patch,
            &a,
            Transform {
                a: 1.0,
                b: 0.0,
                dx: 0.0,
                dy: 0.0,
            },
            256,
        );
        assert_eq!(output.dimensions(), input.dimensions());
        assert_ne!(output[(128, 126)], input[(128, 126)]);
        for ((p, q), a) in input.pixels().zip(output.pixels()).zip(a) {
            if a <= 1e-6 {
                assert_eq!(p, q);
            }
        }
    }

    #[test]
    fn mask_scale_and_padding_change_alpha_geometry() {
        let base = alpha(256, 0.0, MaskMode::Oval, 1.0, [0.0; 4]);
        let enlarged = alpha(256, 0.0, MaskMode::Oval, 1.25, [0.0; 4]);
        let shifted = alpha(256, 0.0, MaskMode::Oval, 1.0, [0.0, 0.0, 0.0, 0.8]);
        assert!(enlarged.iter().filter(|value| **value > 0.5).count() > base.iter().filter(|value| **value > 0.5).count());
        assert_ne!(base, shifted);
    }
}
