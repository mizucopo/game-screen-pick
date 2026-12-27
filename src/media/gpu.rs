//! Optional hardware decoding for batches of initial candidates only.
use super::*;
use std::collections::BTreeSet;
use std::time::Instant;

// Use the first three real requests as the CPU reference. Require at least
// two more groups of that size to amortize the comparison and driver setup.
const SAMPLE: usize = 3;
const MAX_TIME_RATIO: f64 = 0.85;
pub(crate) const BATCH: usize = 12;
const BATCH_BYTES: usize = 192 * 1024 * 1024;
const CHECK_LIMIT: Duration = Duration::from_secs(5);

#[derive(Clone, Copy)]
struct Accelerator {
    name: &'static str,
    method: &'static str,
    format: &'static str,
}

const VIDEOTOOLBOX: Accelerator = Accelerator {
    name: "VideoToolbox",
    method: "videotoolbox",
    format: "videotoolbox_vld",
};
const NVDEC: Accelerator = Accelerator {
    name: "NVDEC",
    method: "cuda",
    format: "cuda",
};
const VAAPI: Accelerator = Accelerator {
    name: "VA-API",
    method: "vaapi",
    format: "vaapi",
};
const D3D11: Accelerator = Accelerator {
    name: "D3D11VA",
    method: "d3d11va",
    format: "d3d11",
};

fn accelerators() -> &'static [Accelerator] {
    if cfg!(target_os = "macos") {
        &[VIDEOTOOLBOX]
    } else if cfg!(windows) {
        &[NVDEC, D3D11]
    } else {
        &[NVDEC, VAAPI]
    }
}

#[derive(Serialize)]
pub struct Availability {
    pub available: bool,
    pub reason: &'static str,
}

/// Exercise decode, mandatory hardware download and RGB PNG encoding. A list
/// of compiled-in backends doesn't imply a working driver. No user media or
/// selection cache is accessed here.
pub(crate) fn detect(tools: &MediaTools, cancelled: &AtomicBool) -> Result<Availability> {
    check_cancelled(cancelled)?;
    let workspace = tempfile::tempdir()?;
    let source = workspace.path().join("probe.mp4");
    fs::write(&source, include_bytes!("../../assets/gpu-probe.mp4"))?;
    let video = Video {
        source,
        stream_index: 0,
        start_seconds: 0.0,
        duration_seconds: 0.1,
        width: 320,
        height: 180,
        frames: (0..3)
            .map(|i| FrameTime {
                decode_index: i,
                seconds: probe_seconds(i as f64 / 30.0),
                duration_seconds: 1.0 / 30.0,
            })
            .collect(),
    };
    let frames = video.frames.iter().collect::<Vec<_>>();
    let reference = decode(tools, &video, &frames, None, cancelled, CHECK_LIMIT)?;
    for &device in accelerators() {
        if let Ok(images) = decode(tools, &video, &frames, Some(device), cancelled, CHECK_LIMIT)
            && images == reference
        {
            return Ok(Availability {
                available: true,
                reason: device.name,
            });
        }
    }
    check_cancelled(cancelled)?;
    Ok(Availability {
        available: false,
        reason: "ffmpeg で GPU 抽出を確認できませんでした。",
    })
}

#[derive(Default)]
pub(crate) struct CandidateDecoder {
    pub enabled: bool,
    methods: BTreeSet<&'static str>,
}

impl CandidateDecoder {
    pub fn status(&self) -> String {
        let methods = if self.enabled {
            self.methods.iter().copied().collect::<Vec<_>>().join("、")
        } else {
            "CPU（GPU 支援オフ）".to_owned()
        };
        format!("候補画像の抽出　{methods}")
    }

    /// Return a prefix of completed artifacts in plan order. Unfilled entries
    /// are processed by the original CPU path, one at a time. Never publish
    /// part of a failed hardware batch.
    pub fn prefetch(
        &mut self,
        tools: &MediaTools,
        video: &Video,
        requests: &[f64],
        cancelled: &AtomicBool,
    ) -> Result<Vec<FrameArtifact>> {
        self.prefetch_with_timing(
            tools,
            video,
            requests,
            cancelled,
            Instant::elapsed,
            Instant::elapsed,
        )
    }

    fn prefetch_with_timing(
        &mut self,
        tools: &MediaTools,
        video: &Video,
        requests: &[f64],
        cancelled: &AtomicBool,
        cpu_elapsed: impl FnOnce(&Instant) -> Duration,
        gpu_elapsed: impl Fn(&Instant) -> Duration,
    ) -> Result<Vec<FrameArtifact>> {
        check_cancelled(cancelled)?;
        if requests.len() < 3 * SAMPLE {
            self.methods.insert("CPU（少数の候補）");
            return Ok(vec![]);
        }
        let supported = match supported(tools, video, cancelled) {
            Ok(value) => value,
            Err(_) => {
                check_cancelled(cancelled)?;
                self.methods.insert("CPU（映像形式を確認できず）");
                return Ok(vec![]);
            }
        };
        if !supported {
            check_cancelled(cancelled)?;
            self.methods.insert("CPU（非対応の形式・表示変換）");
            return Ok(vec![]);
        }
        let start = Instant::now();
        let mut output = requests[..SAMPLE]
            .iter()
            .map(|&seconds| tools.extract(video, seconds, cancelled))
            .collect::<Result<Vec<_>>>()?;
        let cpu_time = cpu_elapsed(&start);
        let mut reason = "CPU（GPU での抽出に失敗）";
        for &device in accelerators() {
            check_cancelled(cancelled)?;
            let started = Instant::now();
            let sample = match batch(
                tools,
                video,
                &requests[..SAMPLE],
                device,
                cancelled,
                cpu_time,
            ) {
                Ok(sample) => sample,
                Err(error) => {
                    check_cancelled(cancelled)?;
                    if error.is::<TimedOut>() {
                        reason = "CPU（GPU の処理時間が長いため）";
                    }
                    continue;
                }
            };
            if gpu_elapsed(&started) >= cpu_time.mul_f64(MAX_TIME_RATIO) {
                reason = "CPU（GPU の速度優位を確認できず）";
                break;
            }
            let mut matches = true;
            for (cpu, gpu) in output.iter().zip(sample) {
                check_cancelled(cancelled)?;
                if crate::storage::read_regular(&cpu.path(), crate::quality::MAX_IMAGE_BYTES)?
                    != gpu
                {
                    matches = false;
                    break;
                }
            }
            if !matches {
                reason = "CPU（GPU の抽出結果が不一致）";
                continue;
            }
            // Bound a driver stall after calibration too. The CPU cost scales
            // with PNG count and frames decoded from the start per request.
            let decoded = |times: &[f64]| {
                times
                    .iter()
                    .map(|&s| frame_at(video, s).map(|frame| frame.decode_index as f64 + 1.))
                    .sum::<Result<f64>>()
            };
            let ratio = (decoded(&requests[SAMPLE..])? / decoded(&requests[..SAMPLE])?)
                .max((requests.len() - SAMPLE) as f64 / SAMPLE as f64);
            let images = match batch(
                tools,
                video,
                &requests[SAMPLE..],
                device,
                cancelled,
                cpu_time.mul_f64(ratio),
            ) {
                Ok(images) => images,
                Err(_) => {
                    check_cancelled(cancelled)?;
                    reason = "CPU（GPU での一括抽出に失敗）";
                    break;
                }
            };
            // File creation and writes are deliberately outside the GPU retry
            // boundary. A full disk or permission error must end the run.
            for (&seconds, bytes) in requests[SAMPLE..].iter().zip(images) {
                check_cancelled(cancelled)?;
                let frame = FrameArtifact::new(video, seconds, frame_at(video, seconds)?)?;
                fs::write(frame.path(), bytes).context("cannot save private candidate frame")?;
                output.push(frame);
            }
            self.methods.insert(device.name);
            self.methods.insert("CPU（比較用の候補）");
            return Ok(output);
        }
        self.methods.insert(reason);
        Ok(output)
    }
}

// Keep probe cache and Video compatible. Only consult this extra stream
// metadata on a cold candidate batch after the ordinary run checks.
fn supported(tools: &MediaTools, video: &Video, cancelled: &AtomicBool) -> Result<bool> {
    let mut command = Command::new(&tools.ffprobe);
    command
        .args([
            "-v",
            "error",
            "-select_streams",
            &video.stream_index.to_string(),
            "-show_entries",
            "stream=codec_name,pix_fmt,color_range,field_order:stream_side_data=side_data_type",
            "-of",
            "json",
        ])
        .arg(&video.source);
    let (bytes, _) = capture(
        command,
        cancelled,
        STREAM_LIMIT,
        "GPU stream metadata",
        CHECK_LIMIT,
    )?;
    let metadata: Value = serde_json::from_slice(&bytes)?;
    let stream = &metadata["streams"][0];
    Ok(
        matches!(stream["codec_name"].as_str(), Some("h264" | "hevc" | "av1"))
            && stream["pix_fmt"] == "yuv420p"
            && stream["field_order"] == "progressive"
            && stream["color_range"] != "pc"
            && stream["side_data_list"].as_array().is_none_or(|items| {
                items
                    .iter()
                    .all(|item| item["side_data_type"] != "Display Matrix")
            }),
    )
}

fn batch(
    tools: &MediaTools,
    video: &Video,
    requests: &[f64],
    device: Accelerator,
    cancelled: &AtomicBool,
    timeout: Duration,
) -> Result<Vec<Vec<u8>>> {
    let mut frames = requests
        .iter()
        .enumerate()
        .map(|(i, &s)| Ok((i, frame_at(video, s)?)))
        .collect::<Result<Vec<_>>>()?;
    frames.sort_unstable_by_key(|(_, f)| f.decode_index);
    let ordered = frames.iter().map(|(_, f)| *f).collect::<Vec<_>>();
    let images = decode(tools, video, &ordered, Some(device), cancelled, timeout)?;
    let mut results = vec![Vec::new(); images.len()];
    for ((i, _), image) in frames.into_iter().zip(images) {
        results[i] = image;
    }
    Ok(results)
}

fn decode(
    tools: &MediaTools,
    video: &Video,
    frames: &[&FrameTime],
    device: Option<Accelerator>,
    cancelled: &AtomicBool,
    timeout: Duration,
) -> Result<Vec<Vec<u8>>> {
    let mut command = Command::new(&tools.ffmpeg);
    command.args([
        "-hide_banner",
        "-v",
        "error",
        "-nostdin",
        "-xerror",
        "-copyts",
    ]);
    let mut filter = format!(
        "select={}",
        frames
            .iter()
            .map(|f| format!("eq(n\\,{})", f.decode_index))
            .collect::<Vec<_>>()
            .join("+")
    );
    if let Some(device) = device {
        command.args([
            "-hwaccel",
            device.method,
            "-hwaccel_output_format",
            device.format,
        ]);
        // A silent fallback to software cannot satisfy hwdownload. Restore
        // planar 4:2:0 before using the same RGB conversion as the CPU path.
        filter.push_str(",hwdownload,format=nv12,format=yuv420p");
    }
    command.arg("-i").arg(&video.source).args([
        "-map",
        &format!("0:{}", video.stream_index),
        "-an",
        "-sn",
        "-dn",
        "-vf",
        &filter,
        "-frames:v",
        &frames.len().to_string(),
        "-fps_mode",
        "passthrough",
        "-c:v",
        "png",
        "-pix_fmt",
        "rgb24",
        "-enc_time_base",
        "1:1000000",
        "-f",
        "tee",
        "[f=image2pipe]pipe:1|[f=framehash]pipe:2",
    ]);
    let (images, manifest) = capture(
        command,
        cancelled,
        BATCH_BYTES,
        "FFmpeg batch extraction",
        timeout,
    )?;
    verify(video, frames, &images, &manifest, cancelled)
}

fn verify(
    video: &Video,
    frames: &[&FrameTime],
    mut images: &[u8],
    manifest: &[u8],
    cancelled: &AtomicBool,
) -> Result<Vec<Vec<u8>>> {
    let manifest = std::str::from_utf8(manifest)?;
    ensure!(
        manifest.lines().any(|line| line == "#tb 0: 1/1000000"),
        "unexpected PNG time base"
    );
    let mut entries = manifest.lines().filter(|line| !line.starts_with('#'));
    let mut output = Vec::with_capacity(frames.len());
    for frame in frames {
        check_cancelled(cancelled)?;
        let fields = entries
            .next()
            .context("missing candidate packet")?
            .split(',')
            .map(str::trim)
            .collect::<Vec<_>>();
        ensure!(
            fields.len() == 6 && fields[0] == "0",
            "unexpected candidate packet"
        );
        let pts = fields[2].parse::<i64>()?;
        let expected = ((video.start_seconds + frame.seconds) * 1_000_000.0).round() as i64;
        ensure!(pts == expected, "candidate PTS mismatch");
        let size = fields[4].parse::<usize>()?;
        ensure!(
            size as u64 <= crate::quality::MAX_IMAGE_BYTES && size <= images.len(),
            "invalid candidate length"
        );
        let (image, rest) = images.split_at(size);
        ensure!(
            image.len() >= 33
                && image.starts_with(b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR")
                && image[16..20] == video.width.to_be_bytes()
                && image[20..24] == video.height.to_be_bytes()
                && image[24..26] == [8, 2]
                && image.ends_with(b"\0\0\0\0IEND\xaeB\x60\x82")
                && crate::storage::sha256(image) == fields[5],
            "invalid candidate PNG"
        );
        output.push(image.to_vec());
        images = rest;
    }
    ensure!(
        images.is_empty() && entries.next().is_none(),
        "unexpected extra candidate data"
    );
    Ok(output)
}

#[cfg(test)]
mod tests;
