use anyhow::{ensure, Context, Result};
use image::{Rgb, RgbImage};

pub(super) type Points = [[f32; 2]; 5];

// Normalized landmarks consumed by the existing ArcFace and HyperSwap weights.
// HyperSwap's FFHQ crop differs from the ArcFace 112x112 crop.
pub(super) const ARC: Points = [
    [0.34191607, 0.46157411],
    [0.65653393, 0.45983393],
    [0.500225, 0.64050536],
    [0.37097589, 0.82469196],
    [0.63151696, 0.82325089],
];
pub(super) const SWAP: Points = [
    [0.36167656, 0.40387734],
    [0.63696719, 0.40235469],
    [0.50019687, 0.56044219],
    [0.38710391, 0.72160547],
    [0.61507734, 0.72034453],
];

pub(super) fn contain(img: &RgbImage, edge: u32) -> (u32, u32) {
    let scale = edge as f32 / img.width().max(img.height()) as f32;
    (
        (img.width() as f32 * scale).round().clamp(1.0, edge as f32) as u32,
        (img.height() as f32 * scale)
            .round()
            .clamp(1.0, edge as f32) as u32,
    )
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Transform {
    pub a: f32,
    pub b: f32,
    pub dx: f32,
    pub dy: f32,
}
impl Transform {
    pub fn point(self, x: f32, y: f32) -> (f32, f32) {
        (
            self.a * x - self.b * y + self.dx,
            self.b * x + self.a * y + self.dy,
        )
    }
    pub fn inverse(self) -> Option<Self> {
        let det = self.a * self.a + self.b * self.b;
        if det < 1e-8 || !det.is_finite() {
            return None;
        }
        let a = self.a / det;
        let b = -self.b / det;
        Some(Self {
            a,
            b,
            dx: -a * self.dx + b * self.dy,
            dy: -b * self.dx - a * self.dy,
        })
    }
}
fn fit(src: Points, dst: Points, use_point: [bool; 5]) -> Option<Transform> {
    let mut sm = [0.0f64; 2];
    let mut dm = sm;
    let mut n = 0.0;
    for i in 0..5 {
        if use_point[i] {
            for c in 0..2 {
                sm[c] += src[i][c] as f64;
                dm[c] += dst[i][c] as f64;
            }
            n += 1.0;
        }
    }
    if n < 2.0 {
        return None;
    }
    for c in 0..2 {
        sm[c] /= n;
        dm[c] /= n;
    }
    let (mut a, mut b, mut energy) = (0.0, 0.0, 0.0);
    for i in 0..5 {
        if use_point[i] {
            let sx = src[i][0] as f64 - sm[0];
            let sy = src[i][1] as f64 - sm[1];
            let dx = dst[i][0] as f64 - dm[0];
            let dy = dst[i][1] as f64 - dm[1];
            a += sx * dx + sy * dy;
            b += sx * dy - sy * dx;
            energy += sx * sx + sy * sy;
        }
    }
    if energy < 1e-8 {
        return None;
    }
    a /= energy;
    b /= energy;
    let t = Transform {
        a: a as f32,
        b: b as f32,
        dx: (dm[0] - a * sm[0] + b * sm[1]) as f32,
        dy: (dm[1] - b * sm[0] - a * sm[1]) as f32,
    };
    t.inverse().map(|_| t)
}
fn robust_fit(src: Points, dst: Points) -> Option<Transform> {
    if !src.iter().flatten().all(|v| v.is_finite()) {
        return None;
    }
    let residual = |m: Transform, i: usize| {
        let (x, y) = m.point(src[i][0], src[i][1]);
        (x - dst[i][0]).hypot(y - dst[i][1])
    };
    // Least median of squares: all ten pairs instead of randomized samples.
    let mut best: Option<(f32, Transform)> = None;
    for i in 0..5 {
        for j in (i + 1)..5 {
            let set = std::array::from_fn(|k| k == i || k == j);
            if let Some(m) = fit(src, dst, set) {
                let mut residuals: [f32; 5] = std::array::from_fn(|k| residual(m, k));
                residuals.sort_by(f32::total_cmp);
                if best.is_none_or(|(median, _)| residuals[2] < median) {
                    best = Some((residuals[2], m));
                }
            }
        }
    }
    let (median, m) = best?;
    let threshold = (3.5 * median).max(2.0);
    let inlier = std::array::from_fn(|i| residual(m, i) <= threshold);
    fit(src, dst, inlier).or(Some(m))
}

pub(super) fn align(
    image: &RgbImage,
    points: Points,
    template: Points,
    side: u32,
) -> Result<(RgbImage, Transform)> {
    ensure!(image.width() > 0 && image.height() > 0, "图像尺寸无效");
    let dst = template.map(|p| [p[0] * side as f32, p[1] * side as f32]);
    let t = robust_fit(points, dst).context("人脸关键点无法对齐")?;
    let inv = t.inverse().context("人脸变换矩阵不可逆")?;
    let crop = RgbImage::from_fn(side, side, |x, y| {
        let (sx, sy) = inv.point(x as f32, y as f32);
        let sx = sx.clamp(0.0, (image.width() - 1) as f32);
        let sy = sy.clamp(0.0, (image.height() - 1) as f32);
        let (x0, y0) = (sx as u32, sy as u32);
        let (x1, y1) = (
            (x0 + 1).min(image.width() - 1),
            (y0 + 1).min(image.height() - 1),
        );
        let (dx, dy) = (sx - x0 as f32, sy - y0 as f32);
        let (a, b, c, d) = (
            image.get_pixel(x0, y0),
            image.get_pixel(x1, y0),
            image.get_pixel(x0, y1),
            image.get_pixel(x1, y1),
        );
        Rgb(std::array::from_fn(|k| {
            let v0 = a[k] as f32 * (1.0 - dx) + b[k] as f32 * dx;
            let v1 = c[k] as f32 * (1.0 - dx) + d[k] as f32 * dx;
            (v0 * (1.0 - dy) + v1 * dy).round() as u8
        }))
    });
    Ok((crop, t))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn robust_fit_handles_rotation_and_a_bad_landmark() {
        let dst = ARC.map(|p| [p[0] * 112.0, p[1] * 112.0]);
        let m = Transform {
            a: 1.5,
            b: 0.37,
            dx: 14.0,
            dy: -31.0,
        };
        let inv = m.inverse().unwrap();
        let mut src = dst.map(|p| {
            let (x, y) = inv.point(p[0], p[1]);
            [x, y]
        });
        src[2] = [500.0, 500.0];
        let fit = robust_fit(src, dst).unwrap();
        for i in [0, 1, 3, 4] {
            let (x, y) = fit.point(src[i][0], src[i][1]);
            assert!((x - dst[i][0]).abs() < 1e-3);
            assert!((y - dst[i][1]).abs() < 1e-3);
        }
    }

    #[test]
    fn rejects_collapsed_landmarks() {
        assert!(robust_fit([[6.0, 6.0]; 5], SWAP).is_none());
    }
}
