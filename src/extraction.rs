//! Local, AI-free extraction with exclusively owned output.
use std::{
    fs, io,
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, Ordering},
};

use anyhow::{Context, Result, bail, ensure};
use serde::Serialize;

use crate::{
    media::MediaTools,
    storage::{checked_path, digest_file_cancelled},
};

#[derive(Debug, Serialize)]
pub struct ExtractionRecord {
    pub source: String,
    pub stream_index: usize,
    pub frames: Vec<ExtractionFrame>,
}

#[derive(Debug, Serialize)]
pub struct ExtractionFrame {
    pub file: String,
    pub requested_seconds: f64,
    pub actual_seconds: f64,
    pub width: u32,
    pub height: u32,
    #[serde(skip)]
    pub(crate) sha256: String,
}

struct NewOutput {
    directory: PathBuf,
    files: Vec<PathBuf>,
    committed: bool,
}

impl Drop for NewOutput {
    fn drop(&mut self) {
        if !self.committed {
            for path in &self.files {
                let _ = fs::remove_file(path);
            }
            let _ = fs::remove_dir(&self.directory);
        }
    }
}

#[derive(Debug)]
pub(crate) struct InvalidRequest(anyhow::Error);

impl std::fmt::Display for InvalidRequest {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.fmt(formatter)
    }
}

impl std::error::Error for InvalidRequest {}

fn validate_paths(input: &Path, output: &Path) -> Result<(PathBuf, PathBuf)> {
    let input = checked_path(input)?;
    let output = checked_path(output)?;
    ensure!(
        input.is_file() && input.file_name().and_then(|name| name.to_str()).is_some(),
        "extract requires an existing regular video with a UTF-8 filename"
    );
    ensure!(
        !output.exists() && output.parent().is_some_and(Path::is_dir),
        "extract requires a new output directory with an existing parent"
    );
    Ok((input, output))
}

pub fn extract(
    input: &Path,
    output: &Path,
    at: f64,
    context_seconds: Option<f64>,
    tools: &MediaTools,
    cancelled: &AtomicBool,
) -> Result<ExtractionRecord> {
    let (input, output) = validate_paths(input, output).map_err(InvalidRequest)?;
    ensure!(at.is_finite() && at >= 0.0, "invalid extraction time");
    ensure!(
        context_seconds.is_none_or(|seconds| seconds.is_finite() && seconds > 0.0),
        "invalid extraction context interval"
    );
    let video = tools.probe(&input, cancelled)?;
    if at > video.duration_seconds {
        return Err(InvalidRequest(anyhow::anyhow!(
            "requested extraction time exceeds the video's valid duration"
        ))
        .into());
    }
    let frames = match context_seconds {
        Some(interval) => tools
            .extract_context(&video, at, interval, cancelled)?
            .into_iter()
            .collect::<Vec<_>>(),
        None => vec![tools.extract(&video, at, cancelled)?],
    };
    if cancelled.load(Ordering::Relaxed) {
        bail!("extraction interrupted");
    }
    fs::create_dir(&output).context("cannot exclusively create extraction output directory")?;
    let mut owned = NewOutput {
        directory: output.clone(),
        files: Vec::new(),
        committed: false,
    };
    let names = if frames.len() == 3 {
        vec!["before.png", "frame.png", "after.png"]
    } else {
        vec!["frame.png"]
    };
    let mut record = ExtractionRecord {
        source: input
            .file_name()
            .and_then(|n| n.to_str())
            .context("UTF-8 video filename required")?
            .to_owned(),
        stream_index: video.stream_index as usize,
        frames: Vec::new(),
    };
    for (frame, name) in frames.iter().zip(names) {
        if cancelled.load(Ordering::Relaxed) {
            bail!("extraction interrupted");
        }
        let path = output.join(name);
        let mut file = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)?;
        owned.files.push(path);
        let source = frame.path();
        io::copy(&mut fs::File::open(&source)?, &mut file)?;
        let (_, sha256) = digest_file_cancelled(&source, cancelled, |_| {})?;
        record.frames.push(ExtractionFrame {
            file: name.to_owned(),
            requested_seconds: frame.requested_seconds,
            actual_seconds: frame.actual_seconds,
            width: frame.width,
            height: frame.height,
            sha256,
        });
    }
    let path = output.join("extraction.json");
    let file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&path)?;
    owned.files.push(path);
    serde_json::to_writer_pretty(file, &record)?;
    if cancelled.load(Ordering::Relaxed) {
        bail!("extraction interrupted");
    }
    owned.committed = true;
    Ok(record)
}
