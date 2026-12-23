//! Local file/RTSP capture with a native GStreamer worker and optional FFmpeg fallback.
use crate::span03::vp9::{parse_vp9_header, MAX_VP9_FRAME_BYTES};
use std::io::{self, ErrorKind};
use std::process::Stdio;
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, BufReader};
use tokio::process::{Child, ChildStdout, Command};

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Vp9Backend {
    #[default]
    Auto,
    Gstreamer,
    Ffmpeg,
}

#[derive(Clone, Copy, Debug)]
pub struct Vp9SourceOptions {
    pub backend: Vp9Backend,
    pub fps: u32,
    pub res: u32,
    /// Defaults to two seconds.
    pub keyint: Option<u32>,
}

impl Default for Vp9SourceOptions {
    fn default() -> Self {
        Self {
            backend: Vp9Backend::Auto,
            fps: 5,
            res: 640,
            keyint: None,
        }
    }
}

/// Read frames in order. Dropping the source stops its worker.
pub struct Vp9Source {
    child: Child,
    reader: BufReader<ChildStdout>,
    backend: Vp9Backend,
    first: Option<Vec<u8>>,
    finished: bool,
    pub(crate) codec: &'static str,
    pub(crate) pts: u64,
}

impl Vp9Source {
    /// Probe the initial keyframe. A later error never switches encoders or restarts a file.
    pub async fn open(source: &str, options: Vp9SourceOptions) -> io::Result<Self> {
        let Vp9SourceOptions {
            backend,
            fps,
            res,
            keyint,
        } = options;
        let keyint = keyint.unwrap_or_else(|| fps.saturating_mul(2));
        if source.is_empty()
            || source.contains('\0')
            || !(1..=240).contains(&fps)
            || !(64..=8192).contains(&res)
            || !(1..=65535).contains(&keyint)
        {
            return Err(io::Error::new(
                ErrorKind::InvalidInput,
                "invalid VP9 source or capture settings",
            ));
        }
        if backend != Vp9Backend::Ffmpeg {
            let result = async {
                let mut command = Command::new(crate::span03::media_runtime::worker().await?);
                command
                    .args([&fps.to_string(), &res.to_string(), &keyint.to_string()])
                    .arg(source);
                Self::start(command, Vp9Backend::Gstreamer, false).await
            }
            .await;
            if result.is_ok() || backend == Vp9Backend::Gstreamer {
                return result;
            }
        }
        let mut command = Command::new("ffmpeg");
        command.args(["-nostdin", "-v", "error"]);
        if source.starts_with("rtsp://") || source.starts_with("rtsps://") {
            command.args([
                "-rtsp_transport",
                "tcp",
                "-timeout",
                "15000000",
                "-i",
                source,
            ]);
        } else {
            command.arg("-i").arg(format!("file:{source}"));
        }
        let scale = format!("fps={fps},scale='min({res},iw)':'min({res},ih)':force_original_aspect_ratio=decrease:force_divisible_by=2");
        command.args([
            "-an",
            "-vf",
            &scale,
            "-pix_fmt",
            "yuv420p",
            "-c:v",
            "libvpx-vp9",
            "-g",
            &keyint.to_string(),
            "-deadline",
            "realtime",
            "-cpu-used",
            "8",
            "-lag-in-frames",
            "0",
            "-auto-alt-ref",
            "0",
            "-flush_packets",
            "1",
            "-f",
            "ivf",
            "pipe:1",
        ]);
        Self::start(command, Vp9Backend::Ffmpeg, false).await
    }

    pub(crate) async fn camera(input: &str) -> io::Result<Self> {
        let mut command = Command::new(crate::span03::media_runtime::worker().await?);
        command.args(["copy", "0", "0", input]);
        Self::start(command, Vp9Backend::Gstreamer, true).await
    }

    async fn start(mut command: Command, backend: Vp9Backend, copy: bool) -> io::Result<Self> {
        let mut child = command
            .kill_on_drop(true)
            .stdin(Stdio::null())
            .stderr(Stdio::null())
            .stdout(Stdio::piped())
            .spawn()?;
        let mut reader = BufReader::new(child.stdout.take().expect("piped stdout"));
        let (codec, first, pts) = tokio::time::timeout(Duration::from_secs(20), async {
            let mut header = [0; 32];
            reader.read_exact(&mut header).await?;
            if &header[..8] != b"DKIF\0\0 \0" {
                return Err(invalid("invalid media header"));
            }
            let codec = match (&header[8..12], copy) {
                (b"VP90", false) => "vp9",
                (b"H264", true) => "h264",
                (b"H265", true) => "h265",
                (b"MJPG", true) => "mjpg",
                _ => return Err(invalid("unexpected media codec")),
            };
            let (first, pts) = Self::read(&mut reader, !copy, copy).await?;
            Ok((codec, first, pts))
        })
        .await??;
        Ok(Self {
            child,
            reader,
            backend,
            first: Some(first),
            finished: false,
            codec,
            pts,
        })
    }

    async fn read(
        reader: &mut BufReader<ChildStdout>,
        first: bool,
        copy: bool,
    ) -> io::Result<(Vec<u8>, u64)> {
        let size = reader.read_u32_le().await? as usize;
        let pts = reader.read_u64_le().await?;
        let limit = if copy { 16 << 20 } else { MAX_VP9_FRAME_BYTES };
        if !(1..=limit).contains(&size) {
            return Err(invalid("invalid IVF frame size"));
        }
        let mut frame = vec![0; size];
        reader.read_exact(&mut frame).await?;
        if first
            && !parse_vp9_header(&frame)
                .map_err(|e| io::Error::new(ErrorKind::InvalidData, e))?
                .is_keyframe
        {
            return Err(invalid("expected initial VP9 keyframe"));
        }
        Ok((frame, pts))
    }

    pub fn backend(&self) -> Vp9Backend {
        self.backend
    }

    /// Returns None on clean EOF. Drop the source if the read future is cancelled.
    pub async fn next_frame(&mut self) -> io::Result<Option<Vec<u8>>> {
        if self.finished {
            return Ok(None);
        }
        if let Some(frame) = self.first.take() {
            return Ok(Some(frame));
        }
        let result = tokio::time::timeout(Duration::from_secs(20), async {
            if self.reader.fill_buf().await?.is_empty() {
                if !self.child.wait().await?.success() {
                    return Err(invalid("VP9 capture failed"));
                }
                return Ok(None);
            }
            let (frame, pts) = Self::read(&mut self.reader, false, self.codec != "vp9").await?;
            self.pts = pts;
            Ok(Some(frame))
        })
        .await
        .unwrap_or_else(|_| Err(io::Error::new(ErrorKind::TimedOut, "VP9 capture timeout")));
        if !matches!(result, Ok(Some(_))) {
            self.finished = true;
            if result.is_err() {
                let _ = self.child.kill().await;
            }
        }
        result
    }
}

fn invalid(reason: &str) -> io::Error {
    io::Error::new(ErrorKind::InvalidData, reason.to_owned())
}
