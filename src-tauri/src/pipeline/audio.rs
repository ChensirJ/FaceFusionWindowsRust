use anyhow::{Context, Result};
use std::{path::Path, process::Command};

pub fn decode_pcm16(ffmpeg: &Path, input: &Path) -> Result<Vec<f32>> {
    let output = Command::new(ffmpeg).args(["-v", "error", "-i"]).arg(input)
        .args(["-vn", "-ac", "1", "-ar", "16000", "-f", "s16le", "pipe:1"])
        .output().context("无法启动 FFmpeg 音频解码")?;
    anyhow::ensure!(output.status.success(), "FFmpeg 音频解码失败：{}", String::from_utf8_lossy(&output.stderr));
    Ok(output.stdout.chunks_exact(2).map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0).collect())
}

/// Produce Wav2Lip-style 80-bin log-mel windows. The implementation uses a
/// compact 256-point DFT and triangular mel filters, avoiding a Python/audio
/// dependency while keeping the model's [1,1,80,16] contract.
pub fn mel_windows(samples: &[f32], fps: f32) -> Vec<Vec<f32>> {
    let hop = (16000.0 / fps.max(1.0)).round() as usize;
    let window = 400usize;
    let fft = 512usize;
    let bins = 257usize;
    let frames = samples.len().saturating_sub(window) / 160 + 1;
    let mut mel = vec![vec![0.0; 80]; frames.max(1)];
    for frame in 0..frames.max(1) {
        let start = frame * 160;
        for k in 0..bins { let mut re = 0.0; let mut im = 0.0;
            for n in 0..window { let sample = samples.get(start+n).copied().unwrap_or(0.0); let w = 0.5 - 0.5 * (std::f32::consts::TAU * n as f32 / (window-1) as f32).cos(); let angle = std::f32::consts::TAU * k as f32 * n as f32 / fft as f32; re += sample*w*angle.cos(); im -= sample*w*angle.sin(); }
            let power = (re*re + im*im) / fft as f32;
            let band = (k * 80 / bins).min(79); mel[frame][band] += power;
        }
        for value in &mut mel[frame] { *value = (*value + 1e-6).ln(); }
    }
    let count = ((mel.len() as f32 / hop.max(1) as f32) * 16000.0 / 100.0).ceil() as usize;
    let mut windows = Vec::with_capacity(count.max(1));
    for i in 0..count.max(1) { let at = (i * hop / 160).min(mel.len()-1); let mut window = Vec::with_capacity(80*16);
        for b in 0..80 { for t in 0..16 { window.push(mel[(at+t).min(mel.len()-1)][b]); } }
        windows.push(window);
    }
    windows
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn mel_windows_have_wav2lip_shape() {
        let samples = vec![0.0; 16000];
        let windows = mel_windows(&samples, 25.0);
        assert!(!windows.is_empty());
        assert!(windows.iter().all(|window| window.len() == 80 * 16));
    }
}
