//! Offline video pipeline: one reusable RGB frame, two supervised FFmpeg pipes.
//! FFmpeg owns decode/encode; the caller owns the reusable face-swap session.
use anyhow::{anyhow, bail, ensure, Context, Result};
use image::RgbImage;
use serde::{Deserialize, Serialize};
use std::{
    collections::VecDeque,
    ffi::OsStr,
    io::{self, Read, Write},
    path::{Path, PathBuf},
    process::{Child, Command, ExitStatus, Stdio},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
    thread,
    time::{Duration, Instant},
};

const MAX_PIXELS: u32 = 4096 * 2160;
const MAX_STDERR: usize = 16 * 1024;
const MAX_PROBE: u64 = 128 * 1024;
#[derive(Debug, Clone, Copy, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum VideoCodec {
    #[default]
    H264,
    Hevc,
}

#[derive(Debug, Clone, Copy, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum VideoResolution {
    #[default]
    Original,
    P1080,
    P720,
    P480,
}

impl VideoResolution {
    fn max_edge(self) -> Option<u32> {
        match self {
            Self::Original => None,
            Self::P1080 => Some(1920),
            Self::P720 => Some(1280),
            Self::P480 => Some(854),
        }
    }
}

impl VideoCodec {
    pub fn cpu_encoder(self) -> &'static str {
        match self {
            Self::H264 => "libx264",
            Self::Hevc => "libx265",
        }
    }

    fn hardware_encoders(self) -> [&'static str; 3] {
        match self {
            Self::H264 => ["h264_nvenc", "h264_amf", "h264_qsv"],
            Self::Hevc => ["hevc_nvenc", "hevc_amf", "hevc_qsv"],
        }
    }
}

pub struct VideoOptions {
    pub ffmpeg: PathBuf,
    pub ffprobe: PathBuf,
    pub input: PathBuf,
    pub output: PathBuf,
    pub hardware_encode: bool,
    pub codec: VideoCodec,
    /// User-facing quality (10 worst … 100 best), mapped to encoder CRF for
    /// software encoders. Hardware encoders keep their driver defaults.
    pub quality: u8,
    pub resolution: VideoResolution,
    pub keep_audio: bool,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct VideoProgress {
    pub processed: u64,
    pub estimated_total: Option<u64>,
    pub encoder: &'static str,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct VideoReport {
    pub frames: u64,
    pub width: u32,
    pub height: u32,
    pub encoder: &'static str,
}

/// Export the first video stream and source audio only. MP4 output is published
/// only after both children succeed. The RGB pipe is CFR at the source's average
/// frame rate (nominal rate if unavailable), so variable-frame-rate inputs are resampled.
/// `transform` must not change dimensions; an encoder failure may replay frames.
pub fn process_video(
    options: &VideoOptions,
    cancel: &AtomicBool,
    mut transform: impl FnMut(&mut RgbImage) -> Result<()>,
    mut on_progress: impl FnMut(VideoProgress),
) -> Result<VideoReport> {
    cancelled(cancel)?;
    ensure!(
        (10..=100).contains(&options.quality),
        "Video quality must be 10-100"
    );
    // An explicit local executable path is selected by the host, never by a video
    // path or a frame's metadata.
    let input = options
        .input
        .canonicalize()
        .context("Cannot open input video")?;
    ensure!(input.is_file(), "Input video is not a file");
    let demuxer = match extension(&options.input).as_str() {
        "mp4" | "mov" | "m4v" => "mov",
        "mkv" | "webm" => "matroska",
        "avi" => "avi",
        _ => bail!("Supported inputs: MP4, MOV, M4V, MKV, WebM and AVI"),
    };
    ensure!(extension(&options.output) == "mp4", "Choose an .mp4 output");
    ensure!(
        !options.output.exists(),
        "Output already exists; choose another filename"
    );
    let parent = options
        .output
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let output_parent = parent
        .canonicalize()
        .context("Output directory does not exist")?;
    let output = output_parent.join(
        options
            .output
            .file_name()
            .context("Missing output filename")?,
    );
    ensure!(
        input != output && !output.exists(),
        "Input and output must be different files, and output must not exist"
    );
    let media = probe(
        &options.ffprobe,
        &input,
        demuxer,
        options.resolution,
        cancel,
    )?;

    let mut encoder = pick_encoder(options, &media, cancel)?;
    loop {
        let staging = tempfile::Builder::new()
            .prefix(".facefusion-")
            .suffix(".mp4")
            .tempfile_in(&output_parent)
            .context("Cannot create temporary export beside output")?
            .into_temp_path();
        on_progress(VideoProgress {
            processed: 0,
            estimated_total: media.frames,
            encoder,
        });
        let attempt = encoding_attempt(
            &options.ffmpeg,
            &input,
            demuxer,
            &staging,
            &media,
            encoder,
            options.quality,
            options.keep_audio,
            cancel,
            &mut transform,
            &mut on_progress,
        );
        cancelled(cancel)?;
        match attempt {
            Ok(frames) => {
                staging
                    .persist_noclobber(&output)
                    .context("Cannot publish completed MP4 (output may already exist)")?;
                return Ok(VideoReport {
                    frames,
                    width: media.width,
                    height: media.height,
                    encoder,
                });
            }
            Err(AttemptError {
                encoder_failed: true,
                ..
            }) if encoder != options.codec.cpu_encoder() => {
                // A one-frame probe is not proof that a hardware encoder stays
                // healthy for a whole file. Drop the partial MP4 and retry CPU.
                encoder = options.codec.cpu_encoder();
            }
            Err(error) => return Err(error.error),
        }
    }
}

fn cancelled(cancel: &AtomicBool) -> Result<()> {
    ensure!(
        !cancel.load(Ordering::Relaxed),
        "Video processing cancelled"
    );
    Ok(())
}

fn extension(path: &Path) -> String {
    path.extension()
        .and_then(OsStr::to_str)
        .unwrap_or_default()
        .to_ascii_lowercase()
}

fn command(binary: &Path) -> Command {
    let mut cmd = Command::new(binary);
    // Would otherwise flash a console for every FFmpeg sidecar command in Tauri.
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    cmd.stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    cmd
}

#[derive(Deserialize)]
struct Probe {
    streams: Vec<Stream>,
    format: Option<Format>,
}
#[derive(Deserialize)]
struct Format {
    duration: Option<String>,
}
#[derive(Deserialize)]
struct Stream {
    codec_type: String,
    codec_name: Option<String>,
    width: Option<u32>,
    height: Option<u32>,
    sample_aspect_ratio: Option<String>,
    avg_frame_rate: Option<String>,
    r_frame_rate: Option<String>,
    nb_frames: Option<String>,
    duration: Option<String>,
    disposition: Option<Disposition>,
    #[serde(default)]
    side_data_list: Vec<SideData>,
}
#[derive(Deserialize)]
struct Disposition {
    attached_pic: Option<u32>,
    timed_thumbnails: Option<u32>,
}
#[derive(Deserialize)]
struct SideData {
    rotation: Option<i32>,
}

struct Media {
    width: u32,
    height: u32,
    visible_width: u32,
    visible_height: u32,
    fps: String,
    frames: Option<u64>,
    passthrough_audio: bool,
}

fn ratio(value: &str, separator: char) -> Option<(u32, u32)> {
    let (num, den) = value.split_once(separator)?;
    let (num, den) = (num.parse().ok()?, den.parse().ok()?);
    (num > 0 && den > 0).then_some((num, den))
}

fn probe(
    ffprobe: &Path,
    input: &Path,
    demuxer: &str,
    resolution: VideoResolution,
    cancel: &AtomicBool,
) -> Result<Media> {
    let mut proc = Process::spawn(command(ffprobe).args([
            "-v", "error", "-protocol_whitelist", "file", "-f", demuxer,
            "-show_entries",
            "stream=codec_type,codec_name,width,height,sample_aspect_ratio,avg_frame_rate,r_frame_rate,nb_frames,duration:stream_disposition=attached_pic,timed_thumbnails:stream_side_data=rotation:format=duration",
            "-of", "json",
            "-i",
        ]).arg(input).stdout(Stdio::piped())).context("Cannot start ffprobe")?;
    let mut out = proc
        .stdout
        .take()
        .context("Missing ffprobe output")?
        .take(MAX_PROBE + 1);
    let data = supervise(
        cancel,
        [proc.child.clone()],
        Some(Duration::from_secs(20)),
        || -> Result<_> {
            let mut data = Vec::new();
            out.read_to_end(&mut data)
                .context("Cannot read ffprobe result")?;
            ensure!(
                data.len() as u64 <= MAX_PROBE,
                "ffprobe returned too much metadata"
            );
            proc.finish("ffprobe", cancel)?;
            Ok(data)
        },
    )?;
    let decoded: Probe = serde_json::from_slice(&data).context("Cannot parse ffprobe result")?;
    let video = decoded
        .streams
        .iter()
        .find(|s| {
            s.codec_type == "video"
                && !s.disposition.as_ref().is_some_and(|d| {
                    d.attached_pic.unwrap_or(0) != 0 || d.timed_thumbnails.unwrap_or(0) != 0
                })
        })
        .context("Input contains no ordinary video stream")?;
    let w = video.width.context("Missing video width")?;
    let h = video.height.context("Missing video height")?;
    ensure!(
        w > 0 && h > 0 && w.checked_mul(h).is_some_and(|p| p <= MAX_PIXELS),
        "Video too large; use 4K or smaller"
    );
    let (sar_n, sar_d) = video
        .sample_aspect_ratio
        .as_deref()
        .and_then(|s| ratio(s, ':'))
        .unwrap_or((1, 1));
    let display_w = (w as f64 * sar_n as f64 / sar_d as f64).round();
    ensure!(
        (1.0..=4096.0).contains(&display_w),
        "Unsupported display aspect ratio"
    );
    let rotation = video
        .side_data_list
        .iter()
        .find_map(|d| d.rotation)
        .unwrap_or(0)
        .rem_euclid(360);
    let (vw, vh) = match rotation {
        0 | 180 => (display_w as u32, h),
        90 | 270 => (h, display_w as u32),
        _ => bail!("Only right-angle video rotation metadata is supported"),
    };
    let (mut width, mut height) = (vw.div_ceil(2) * 2, vh.div_ceil(2) * 2);
    if let Some(max_edge) = resolution.max_edge() {
        let edge = width.max(height);
        if edge > max_edge {
            let scale = max_edge as f64 / edge as f64;
            width = ((width as f64 * scale).round() as u32).max(2).div_ceil(2) * 2;
            height = ((height as f64 * scale).round() as u32).max(2).div_ceil(2) * 2;
        }
    }
    let visible_width = width;
    let visible_height = height;
    ensure!(
        width <= 4096 && height <= 4096 && width * height <= MAX_PIXELS,
        "Video too large after rotation/aspect normalization"
    );
    let (num, den) = [
        video.avg_frame_rate.as_deref(),
        video.r_frame_rate.as_deref(),
    ]
    .into_iter()
    .flatten()
    .find_map(|s| {
        let (n, d) = ratio(s, '/')?;
        (1.0..=240.0)
            .contains(&(n as f64 / d as f64))
            .then_some((n, d))
    })
    .context("Unsupported or missing source frame rate (1–240 fps)")?;
    let frames = video
        .nb_frames
        .as_deref()
        .and_then(|s| s.parse::<u64>().ok())
        .filter(|n| *n > 0)
        .or_else(|| {
            video
                .duration
                .as_deref()
                .or(decoded.format.as_ref().and_then(|f| f.duration.as_deref()))
                .and_then(|d| d.parse::<f64>().ok())
                .filter(|d| d.is_finite() && *d > 0.0)
                .map(|d| (d * num as f64 / den as f64).round() as u64)
                .filter(|n| *n > 0)
        });
    let passthrough_audio = decoded
        .streams
        .iter()
        .filter(|s| s.codec_type == "audio")
        .all(|a| {
            matches!(
                a.codec_name.as_deref(),
                Some("aac" | "mp3" | "alac" | "ac3" | "eac3")
            )
        });
    Ok(Media {
        width,
        height,
        visible_width,
        visible_height,
        fps: format!("{num}/{den}"),
        frames,
        passthrough_audio,
    })
}

fn quality_to_crf(quality: u8) -> u8 {
    // Keep the historic default (quality 80 ≈ CRF 19) while exposing a
    // predictable 10–100 scale to the UI and CLI.
    let quality = quality.clamp(10, 100) as f32;
    (13.0 + (100.0 - quality) * 0.30).round() as u8
}

fn pick_encoder(
    options: &VideoOptions,
    media: &Media,
    cancel: &AtomicBool,
) -> Result<&'static str> {
    if !cfg!(windows) || !options.hardware_encode {
        return Ok(options.codec.cpu_encoder());
    }
    let color = format!(
        "color=black:s={}x{}:r={}",
        media.width, media.height, media.fps
    );
    for enc in options.codec.hardware_encoders() {
        cancelled(cancel)?;
        let mut proc = Process::spawn(command(&options.ffmpeg).args([
            "-hide_banner",
            "-v",
            "error",
            "-nostdin",
            "-f",
            "lavfi",
            "-i",
            &color,
            "-frames:v",
            "1",
            "-c:v",
            enc,
            "-pix_fmt",
            "yuv420p",
            "-an",
            "-f",
            "null",
            "-",
        ]))
        .context("Cannot start hardware encoder probe")?;
        if supervise(
            cancel,
            [proc.child.clone()],
            Some(Duration::from_secs(10)),
            || proc.finish("hardware encoder probe", cancel),
        )
        .is_ok()
        {
            return Ok(enc);
        }
    }
    cancelled(cancel)?;
    Ok(options.codec.cpu_encoder())
}

struct AttemptError {
    encoder_failed: bool,
    error: anyhow::Error,
}
impl From<anyhow::Error> for AttemptError {
    fn from(error: anyhow::Error) -> Self {
        Self {
            encoder_failed: false,
            error,
        }
    }
}
fn encoder_failure(error: anyhow::Error) -> AttemptError {
    AttemptError {
        encoder_failed: true,
        error,
    }
}

#[allow(clippy::too_many_arguments)]
fn encoding_attempt(
    ffmpeg: &Path,
    input: &Path,
    demuxer: &str,
    output: &Path,
    media: &Media,
    encoder: &'static str,
    quality: u8,
    keep_audio: bool,
    cancel: &AtomicBool,
    transform: &mut impl FnMut(&mut RgbImage) -> Result<()>,
    on_progress: &mut impl FnMut(VideoProgress),
) -> std::result::Result<u64, AttemptError> {
    let size = format!("{}x{}", media.width, media.height);
    // FFmpeg autorotates before user filters. Scale to square display pixels and
    // pad odd dimensions for H.264 (do not stretch to achieve even dimensions).
    // Start at the same origin as the audio demuxer, padding initial video ticks
    // when the source contains a delayed video stream (rawvideo has no PTS).
    let filter = format!(
        "fps={}:start_time=0,scale={}:{},pad={}:{},setsar=1",
        media.fps, media.visible_width, media.visible_height, media.width, media.height
    );
    let mut decoder = Process::spawn(
        command(ffmpeg)
            .args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-nostdin",
                "-xerror",
                "-threads",
                "2",
                "-filter_threads",
                "1",
                "-protocol_whitelist",
                "file",
                "-f",
                demuxer,
                "-i",
            ])
            .arg(input)
            .args([
                "-map", "0:V:0", "-an", "-sn", "-dn", "-vf", &filter, "-f", "rawvideo", "-threads",
                "1", "-pix_fmt", "rgb24", "pipe:1",
            ])
            .stdout(Stdio::piped()),
    )
    .context("Cannot start video decoder")?;

    let mut builder = command(ffmpeg);
    builder
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-y",
            "-xerror",
            "-filter_threads",
            "1",
            "-protocol_whitelist",
            "pipe",
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgb24",
            "-video_size",
            &size,
            "-framerate",
            &media.fps,
            "-i",
            "pipe:0",
            "-protocol_whitelist",
            "file",
            "-f",
            demuxer,
            "-i",
        ])
        .arg(input)
        .args([
            "-map",
            "0:v:0",
            "-map_metadata",
            "-1",
            "-map_chapters",
            "-1",
            "-c:v",
            encoder,
            "-pix_fmt",
            "yuv420p",
        ]);
    if keep_audio {
        builder.args([
            "-map",
            "1:a?",
            "-c:a",
            if media.passthrough_audio {
                "copy"
            } else {
                "aac"
            },
        ]);
    } else {
        builder.arg("-an");
    }
    if encoder == "libx264" || encoder == "libx265" {
        let crf = quality_to_crf(quality).to_string();
        builder.args([
            "-threads:v",
            "2",
            "-preset",
            "veryfast",
            "-crf",
            crf.as_str(),
        ]);
    }
    let mut writer = Process::spawn(
        builder
            .args(["-movflags", "+faststart", "-f", "mp4"])
            .arg(output)
            .stdin(Stdio::piped()),
    )
    .context("Cannot start video encoder")
    .map_err(encoder_failure)?;

    supervise(
        cancel,
        [decoder.child.clone(), writer.child.clone()],
        None,
        || {
            let mut reader = decoder
                .stdout
                .take()
                .context("Missing decoder frame pipe")?;
            let mut sink = writer.stdin.take().context("Missing encoder frame pipe")?;
            let mut frame = RgbImage::new(media.width, media.height);
            let mut frames = 0;
            let mut last_update = Instant::now();
            loop {
                cancelled(cancel)?;
                if !read_frame(&mut reader, frame.as_mut())
                    .context("Cannot read complete RGB video frame")?
                {
                    break;
                }
                transform(&mut frame)
                    .with_context(|| format!("Face swap failed at video frame {}", frames + 1))?;
                ensure_dimensions(&frame, media).map_err(AttemptError::from)?;
                if let Err(e) = sink.write_all(frame.as_raw()) {
                    drop(sink);
                    // Let FFmpeg finish reporting why the input pipe closed.
                    return Err(encoder_failure(
                        writer
                            .finish("video encoder", cancel)
                            .err()
                            .unwrap_or_else(|| {
                                anyhow!(e).context("Cannot send frame to video encoder")
                            }),
                    ));
                }
                frames += 1;
                if frames == 1 || last_update.elapsed() >= Duration::from_millis(100) {
                    last_update = Instant::now();
                    on_progress(VideoProgress {
                        processed: frames,
                        estimated_total: media.frames,
                        encoder,
                    });
                }
            }
            drop(sink);
            drop(reader);
            decoder.finish("video decoder", cancel)?;
            writer
                .finish("video encoder", cancel)
                .map_err(encoder_failure)?;
            cancelled(cancel)?;
            if frames == 0 {
                return Err(anyhow!("Decoder produced zero video frames").into());
            }
            on_progress(VideoProgress {
                processed: frames,
                estimated_total: Some(frames),
                encoder,
            });
            Ok(frames)
        },
    )
}

fn ensure_dimensions(frame: &RgbImage, media: &Media) -> Result<()> {
    ensure!(
        frame.dimensions() == (media.width, media.height),
        "Frame processor changed video dimensions"
    );
    Ok(())
}

fn read_frame(mut reader: impl Read, bytes: &mut [u8]) -> io::Result<bool> {
    // A clean EOF before a new frame is expected; EOF halfway through is not.
    let first = loop {
        match reader.read(&mut bytes[..1]) {
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            result => break result?,
        }
    };
    if first == 0 {
        return Ok(false);
    }
    reader.read_exact(&mut bytes[1..])?;
    Ok(true)
}

struct Process {
    child: Arc<Mutex<Child>>,
    stdout: Option<std::process::ChildStdout>,
    stdin: Option<std::process::ChildStdin>,
    stderr: Option<thread::JoinHandle<Vec<u8>>>,
}

impl Process {
    fn spawn(command: &mut Command) -> io::Result<Self> {
        let mut child = command.spawn()?;
        let stdout = child.stdout.take();
        let stdin = child.stdin.take();
        let stderr = child.stderr.take().map(|mut err| {
            thread::spawn(move || {
                let mut tail = VecDeque::with_capacity(MAX_STDERR + 4096);
                let mut bytes = [0u8; 4096];
                loop {
                    match err.read(&mut bytes) {
                        Ok(0) => break,
                        Ok(n) => {
                            tail.extend(&bytes[..n]);
                            tail.drain(..tail.len().saturating_sub(MAX_STDERR));
                        }
                        Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                        Err(_) => break,
                    }
                }
                tail.into()
            })
        });
        Ok(Self {
            child: Arc::new(Mutex::new(child)),
            stdout,
            stdin,
            stderr,
        })
    }

    fn finish(&mut self, label: &str, cancel: &AtomicBool) -> Result<()> {
        let status: ExitStatus = loop {
            cancelled(cancel)?;
            let status = self.child.lock().unwrap().try_wait()?;
            if let Some(s) = status {
                break s;
            }
            thread::sleep(Duration::from_millis(20));
        };
        let stderr = self
            .stderr
            .take()
            .and_then(|t| t.join().ok())
            .unwrap_or_default();
        ensure!(
            status.success(),
            "{label} failed ({status}): {}",
            String::from_utf8_lossy(&stderr).trim()
        );
        Ok(())
    }
}

impl Drop for Process {
    fn drop(&mut self) {
        self.stdout.take();
        self.stdin.take();
        if let Ok(mut child) = self.child.lock() {
            let _ = child.kill();
            let _ = child.wait();
        }
        if let Some(log) = self.stderr.take() {
            let _ = log.join();
        }
    }
}

/// Killing both children closes the pipe endpoints and wakes a controller
/// blocked on read/write. Does not interrupt the inference call in progress.
fn supervise<R, E: From<anyhow::Error>, const N: usize>(
    cancel: &AtomicBool,
    children: [Arc<Mutex<Child>>; N],
    timeout: Option<Duration>,
    operation: impl FnOnce() -> std::result::Result<R, E>,
) -> std::result::Result<R, E> {
    let done = AtomicBool::new(false);
    let timed_out = AtomicBool::new(false);
    struct Done<'a>(&'a AtomicBool, thread::Thread);
    impl Drop for Done<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Relaxed);
            self.1.unpark();
        }
    }
    thread::scope(|scope| {
        let watcher = scope.spawn(|| {
            let start = Instant::now();
            while !done.load(Ordering::Relaxed) {
                let expired = timeout.is_some_and(|limit| start.elapsed() >= limit);
                if cancel.load(Ordering::Relaxed) || expired {
                    timed_out.store(expired, Ordering::Relaxed);
                    for child in &children {
                        if let Ok(mut child) = child.lock() {
                            let _ = child.kill();
                        }
                    }
                    break;
                }
                thread::park_timeout(Duration::from_millis(30));
            }
        });
        // Stop the watcher on both normal return and panic.
        let done_guard = Done(&done, watcher.thread().clone());
        let result = operation();
        drop(done_guard);
        watcher
            .join()
            .map_err(|_| anyhow!("FFmpeg supervisor stopped unexpectedly"))?;
        cancelled(cancel)?;
        if timed_out.load(Ordering::Relaxed) {
            return Err(anyhow!("FFmpeg probe timed out").into());
        }
        result
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quality_maps_to_bounded_crf_values() {
        assert_eq!(quality_to_crf(100), 13);
        assert_eq!(quality_to_crf(80), 19);
        assert_eq!(quality_to_crf(10), 40);
        assert_eq!(VideoCodec::H264.cpu_encoder(), "libx264");
        assert_eq!(VideoCodec::Hevc.cpu_encoder(), "libx265");
        assert_eq!(VideoResolution::P720.max_edge(), Some(1280));
    }

    #[test]
    fn rgb_frame_eof_is_distinguished_from_truncation() {
        let mut dst = [0; 3];
        assert!(!read_frame(&[][..], &mut dst).unwrap());
        assert!(read_frame(&[1, 2, 3][..], &mut dst).unwrap());
        assert_eq!(dst, [1, 2, 3]);
        assert_eq!(
            read_frame(&[1, 2][..], &mut dst).unwrap_err().kind(),
            io::ErrorKind::UnexpectedEof
        );
    }

    fn synth(dir: &Path) -> VideoOptions {
        let input = dir.join("target 测试.mp4");
        let result = Command::new("ffmpeg")
            .args([
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=s=64x48:r=5",
                "-frames:v",
                "6",
                "-an",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
            ])
            .arg(&input)
            .output()
            .expect("install ffmpeg to run this integration test");
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        VideoOptions {
            ffmpeg: PathBuf::from("ffmpeg"),
            ffprobe: PathBuf::from("ffprobe"),
            input,
            output: dir.join("result 结果.mp4"),
            hardware_encode: false,
            codec: VideoCodec::H264,
            quality: 80,
            resolution: VideoResolution::Original,
            keep_audio: true,
        }
    }

    #[test]
    #[ignore = "requires ffmpeg / ffprobe on PATH"]
    fn exports_rgb_video_and_reports_completed_frames() {
        let temp = tempfile::tempdir().unwrap();
        let opts = synth(temp.path());
        let mut updates = Vec::new();
        let result = process_video(
            &opts,
            &AtomicBool::new(false),
            |frame| {
                assert_eq!(frame.dimensions(), (64, 48));
                for pixel in frame.pixels_mut() {
                    pixel[0] = 255 - pixel[0];
                }
                Ok(())
            },
            |p| updates.push(p),
        )
        .unwrap();
        assert_eq!(
            (result.frames, result.width, result.height, result.encoder),
            (6, 64, 48, "libx264")
        );
        assert_eq!(updates[0].processed, 0);
        assert_eq!(updates.last().unwrap().processed, 6);
        let output = Command::new(&opts.ffprobe)
            .args([
                "-v",
                "error",
                "-show_entries",
                "stream=codec_type,nb_frames",
                "-of",
                "json",
            ])
            .arg(&opts.output)
            .output()
            .unwrap();
        let p: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(p["streams"].as_array().unwrap().len(), 1);
        assert_eq!(p["streams"][0]["nb_frames"], "6");
        assert!(temp.path().read_dir().unwrap().count() == 2);
    }

    #[test]
    #[ignore = "requires ffmpeg / ffprobe on PATH"]
    fn cancel_failure_and_existing_destination_leave_no_partial_export() {
        let temp = tempfile::tempdir().unwrap();
        let opts = synth(temp.path());
        let flag = AtomicBool::new(false);
        let failure = process_video(
            &opts,
            &flag,
            |_| {
                flag.store(true, Ordering::Relaxed);
                Ok(())
            },
            |_| {},
        )
        .unwrap_err();
        assert!(failure.to_string().contains("cancelled"));
        assert!(!opts.output.exists());
        assert!(temp.path().read_dir().unwrap().count() == 1);
        flag.store(false, Ordering::Relaxed);
        let failure =
            process_video(&opts, &flag, |_| bail!("test processor failed"), |_| {}).unwrap_err();
        assert!(format!("{failure:#}").contains("test processor failed"));
        assert!(!opts.output.exists());
        assert!(temp.path().read_dir().unwrap().count() == 1);
        std::fs::write(&opts.output, b"original").unwrap();
        assert!(process_video(&opts, &flag, |_| Ok(()), |_| {}).is_err());
        assert_eq!(std::fs::read(opts.output).unwrap(), b"original");
    }
}
