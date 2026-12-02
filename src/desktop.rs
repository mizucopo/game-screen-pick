//! Typed desktop requests, read-only preflight, and results for the Tauri app.
use std::{
    collections::BTreeMap,
    io::Cursor,
    path::{Path, PathBuf},
    sync::atomic::AtomicBool,
};

use anyhow::{Context, Result, anyhow, ensure};
use base64::{Engine as _, engine::general_purpose::STANDARD};
use image::{DynamicImage, ImageDecoder, ImageFormat, ImageReader};
use serde::{Deserialize, Serialize};

use crate::{
    config::{Config, ConnectionSettings, InferenceLevel, ProtocolConfig, SelectionConfig},
    domain::{GameInput, SelectionMethod},
    extraction,
    media::{MediaTools, discover_inputs},
    output::{Output, RecoveryPending},
    run::{RunPaths, Session, validate_inputs},
    storage::{checked_path, read_regular, sha256},
    workflow::{self, Progress, Stage},
};

#[derive(Serialize)]
pub struct Profile {
    method: String,
    backend: String,
    base_url: String,
    model: String,
    inference_level: InferenceLevel,
    timeout_seconds: u64,
    cache_revision: String,
    samples_per_video: usize,
    context_delta_seconds: f64,
    semantic_chunk_seconds: f64,
    protocol: Option<ProtocolConfig>,
    has_api_key: bool,
    has_brave: bool,
    has_runtime: bool,
}

impl Profile {
    pub fn load(path: &Path) -> Result<Self> {
        let config = load_config(path)?;
        let has_api_key = config.ai.has_configured_key();
        Ok(Self {
            method: config.selection.method.to_string(),
            backend: config.ai.backend.to_string(),
            base_url: config.ai.base_url.to_string(),
            model: config.ai.model,
            inference_level: config.ai.inference_level,
            timeout_seconds: config.ai.timeout_seconds,
            cache_revision: config.ai.cache_revision,
            samples_per_video: config.selection.samples_per_video,
            context_delta_seconds: config.selection.context_delta_seconds,
            semantic_chunk_seconds: config.selection.semantic_chunk_seconds,
            protocol: config.ai.protocol,
            has_api_key,
            has_brave: config.brave.is_some(),
            has_runtime: config.runtime.is_some_and(|runtime| runtime.is_managed()),
        })
    }
}

fn load_config(path: &Path) -> Result<Config> {
    let path = absolute_path(path)?;
    let bytes = read_regular(&path, 1024 * 1024).context("cannot read TOML profile")?;
    Config::parse(std::str::from_utf8(&bytes).context("TOML profile must be UTF-8")?)
}

fn absolute_path(path: &Path) -> Result<PathBuf> {
    ensure!(path.is_absolute(), "please select an absolute path");
    checked_path(path)
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum GameMode {
    Context,
    Title,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SelectionRequest {
    input_directory: PathBuf,
    output_directory: PathBuf,
    cache_directory: Option<PathBuf>,
    config_path: Option<PathBuf>,
    count: usize,
    method: SelectionMethod,
    game_mode: GameMode,
    game_text: String,
    cache_only: bool,
    ffmpeg_directory: Option<PathBuf>,
    samples_per_video: Option<usize>,
    context_delta_seconds: Option<f64>,
    semantic_chunk_seconds: Option<f64>,
    connection: ConnectionSettings,
    brave: Option<crate::brave::BraveConfig>,
}

#[derive(Serialize)]
pub struct Transfer {
    destination: String,
    data: &'static str,
}

#[derive(Serialize)]
pub struct Preflight {
    pub input_count: usize,
    input_files: Vec<String>,
    output_directory: PathBuf,
    transfers: Vec<Transfer>,
    managed_runtime: bool,
    recovery_pending: bool,
}

pub struct PreparedSelection {
    config: Config,
    inputs: Vec<PathBuf>,
    paths: RunPaths,
    game: GameInput,
    count: usize,
    cache_only: bool,
    tools: MediaTools,
}

impl SelectionRequest {
    /// Checks configuration and owned paths without starting external processes,
    /// resolving transport, creating locks, or writing output or checkpoints.
    pub fn prepare(self) -> Result<(PreparedSelection, Preflight)> {
        let config_path = self.config_path.as_deref().map(absolute_path).transpose()?;
        let profile = config_path.as_deref().map(load_config).transpose()?;
        let ai = self
            .connection
            .validate(profile.as_ref().map(|config| &config.ai))?;
        let previous = profile
            .as_ref()
            .map(|config| config.selection.clone())
            .unwrap_or_default();
        let config = Config {
            selection: SelectionConfig {
                method: self.method,
                samples_per_video: self.samples_per_video.unwrap_or(previous.samples_per_video),
                context_delta_seconds: self
                    .context_delta_seconds
                    .unwrap_or(previous.context_delta_seconds),
                semantic_chunk_seconds: self
                    .semantic_chunk_seconds
                    .unwrap_or(previous.semantic_chunk_seconds),
            },
            // Runtime wrappers are scoped to the complete legacy service URL.
            runtime: profile
                .as_ref()
                .filter(|c| c.ai.base_url == ai.base_url && c.ai.backend == ai.backend)
                .and_then(|c| c.runtime.clone()),
            brave: self.brave.or_else(|| profile.and_then(|c| c.brave)),
            ai,
        };
        config.selection.validate()?;
        if let Some(brave) = &config.brave {
            brave.validate()?;
        }
        let (protocol, media) = workflow::validate_selection_contract(&config, self.count)?;
        crate::contact_sheet::validate_candidate_sheet_limits(
            media.max_image_edge,
            media.max_image_pixels,
        )?;
        let semantic = self.method == SelectionMethod::SemanticVideo;
        let game_text = self.game_text.trim().to_owned();
        ensure!(
            !game_text.is_empty(),
            "ゲームの文脈またはゲーム名を入力してください。"
        );
        let game = match self.game_mode {
            GameMode::Context => {
                crate::inference::preflight_selection(
                    &game_text,
                    semantic,
                    protocol.max_request_bytes,
                )
                .context("selection request exceeds configured byte limit")?;
                GameInput::Context(game_text)
            }
            GameMode::Title => {
                crate::brave::validate_title(&game_text)?;
                config
                    .brave
                    .as_ref()
                    .context("ゲーム名検索には、接続設定・詳細設定で確認済みの Brave 契約を指定してください。")?
                    .validate_search_contract()?;
                crate::inference::preflight_selection("", semantic, protocol.max_request_bytes)
                    .context("selection request exceeds configured byte limit")?;
                GameInput::Title(game_text)
            }
        };

        let input_directory = absolute_path(&self.input_directory).context("入力フォルダ")?;
        let output_directory = absolute_path(&self.output_directory).context("出力フォルダ")?;
        let output_parent = output_directory
            .parent()
            .context("出力先の親フォルダが必要です。")?;
        let cache_directory = absolute_path(
            &self
                .cache_directory
                .unwrap_or_else(|| output_parent.join(".game-screen-pick-cache")),
        )
        .context("キャッシュフォルダ")?;
        ensure!(
            !cache_directory.starts_with(&input_directory)
                && !input_directory.starts_with(&cache_directory)
                && config_path
                    .as_ref()
                    .is_none_or(|path| !path.starts_with(&cache_directory)),
            "入力、キャッシュ、設定ファイルの場所が重複しています。"
        );
        ensure!(
            !cache_directory.exists() || cache_directory.is_dir(),
            "キャッシュにはフォルダを指定してください。"
        );

        let mut protected = vec![input_directory.as_path(), cache_directory.as_path()];
        protected.extend(config_path.iter().map(PathBuf::as_path));
        let recovery_pending =
            match Output::validate(&output_directory, &protected, &AtomicBool::new(false)) {
                Ok(_) => false,
                Err(error) if error.is::<RecoveryPending>() => true,
                Err(error) => return Err(error.context("出力フォルダ")),
            };
        let inputs = discover_inputs(&input_directory)?;
        validate_inputs(&inputs)?;
        let tools = media_tools(self.ffmpeg_directory.as_deref())?;
        let input_count = inputs.len();
        let input_files = inputs
            .iter()
            .map(|path| {
                path.file_name()
                    .and_then(|name| name.to_str())
                    .expect("validated video name")
                    .to_owned()
            })
            .collect();
        let transfers = transfer_plan(&config, &game, self.cache_only);
        let managed_runtime = !self.cache_only
            && config
                .runtime
                .as_ref()
                .is_some_and(|runtime| runtime.is_managed());
        Ok((
            PreparedSelection {
                config,
                inputs,
                paths: RunPaths {
                    input_directory,
                    output_directory: output_directory.clone(),
                    cache_directory,
                    config: config_path,
                },
                game,
                count: self.count,
                cache_only: self.cache_only,
                tools,
            },
            Preflight {
                input_count,
                input_files,
                output_directory,
                transfers,
                managed_runtime,
                recovery_pending,
            },
        ))
    }
}

fn transfer_plan(config: &Config, game: &GameInput, cache_only: bool) -> Vec<Transfer> {
    if cache_only {
        return vec![];
    }
    let mut transfers = Vec::new();
    if let GameInput::Title(_) = game
        && let Some(brave) = &config.brave
    {
        transfers.push(Transfer {
            destination: brave.endpoint.clone(),
            data: "ゲーム名を含む検索語",
        });
    }
    transfers.push(Transfer {
        destination: config.ai.base_url.to_string(),
        data: match (config.selection.method, game) {
            (SelectionMethod::SampledFrames, GameInput::Context(_)) => {
                "候補画像と前後の画像、一覧画像、ゲームの文脈"
            }
            (SelectionMethod::SampledFrames, GameInput::Title(_)) => {
                "候補画像と前後の画像、一覧画像、ゲーム名と検索結果"
            }
            (SelectionMethod::SemanticVideo, GameInput::Context(_)) => {
                "録画から作成した動画の区間、候補画像と前後の画像、一覧画像、ゲームの文脈"
            }
            (SelectionMethod::SemanticVideo, GameInput::Title(_)) => {
                "録画から作成した動画の区間、候補画像と前後の画像、一覧画像、ゲーム名と検索結果"
            }
        },
    });
    transfers
}

impl PreparedSelection {
    pub fn run(self, cancelled: &AtomicBool, progress: &dyn Fn(Progress)) -> Result<DesktopResult> {
        progress(Stage::Preparing.into());
        let mut session =
            Session::prepare_with_expected_inputs(&self.paths, Some(&self.inputs), cancelled)?;
        let completion = workflow::run_with_progress(
            &mut session,
            &self.config,
            &workflow::Request {
                game: &self.game,
                count: self.count,
                cache_only: self.cache_only,
            },
            &self.tools,
            cancelled,
            progress,
        )?;
        let outcome = match (completion.result, completion.cleanup_error) {
            (Ok(outcome), None) => outcome,
            (Err(error), None) => return Err(error),
            (Ok(_), Some(cleanup)) => {
                return Err(cleanup
                    .context("選定は完了しましたが、起動したランタイムを停止できませんでした。"));
            }
            (Err(error), Some(cleanup)) => {
                return Err(anyhow!(
                    "{error:#}\n起動したランタイムも停止できませんでした。{cleanup:#}"
                ));
            }
        };
        let report: SelectionReport =
            serde_json::from_value(outcome.report).context("cannot read selection results")?;
        let frames = report
            .selected
            .into_iter()
            .map(|frame| {
                let sha256 = report
                    .publication
                    .files
                    .get(&frame.image)
                    .context("selection results lack image verification")?
                    .sha256
                    .clone();
                Ok(ResultFrame {
                    file: frame.image,
                    source: frame.source,
                    seconds: frame.actual_seconds,
                    reason: frame.assessment.reason,
                    sha256,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        progress(Stage::Complete.into());
        Ok(DesktopResult {
            output_directory: self.paths.output_directory,
            frames,
        })
    }
}

#[derive(Deserialize)]
struct SelectionReport {
    selected: Vec<PublishedFrame>,
    publication: PublishedFiles,
}

#[derive(Deserialize)]
struct PublishedFiles {
    files: BTreeMap<String, PublishedDigest>,
}

#[derive(Deserialize)]
struct PublishedDigest {
    sha256: String,
}

#[derive(Clone, Serialize)]
pub struct ResultFrame {
    file: String,
    source: String,
    seconds: f64,
    reason: String,
    #[serde(skip)]
    sha256: String,
}

#[derive(Deserialize)]
struct PublishedFrame {
    image: String,
    source: String,
    actual_seconds: f64,
    assessment: crate::selection::Assessment,
}

#[derive(Clone, Serialize)]
pub struct DesktopResult {
    pub output_directory: PathBuf,
    frames: Vec<ResultFrame>,
}

impl DesktopResult {
    pub fn preview(&self, file: &str, max_edge: u32) -> Result<String> {
        ensure!((1..=1600).contains(&max_edge), "invalid preview size");
        let frame = self
            .frames
            .iter()
            .find(|frame| frame.file == file)
            .context("image is not in the current result")?;
        let directory = checked_path(&self.output_directory)?;
        // Both normal 32 MP PNGs and quality-95 JPEGs can exceed 64 MiB.
        let image = read_regular(
            &directory.join(file),
            crate::quality::MAX_SELECTED_JPEG_BYTES,
        )?;
        ensure!(
            sha256(&image) == frame.sha256,
            "結果の画像が変更されました。"
        );
        let mut reader = ImageReader::new(Cursor::new(image)).with_guessed_format()?;
        ensure!(
            matches!(reader.format(), Some(ImageFormat::Png | ImageFormat::Jpeg)),
            "unsupported result image"
        );
        let mut limits = image::Limits::default();
        limits.max_image_width = Some(crate::quality::MAX_IMAGE_EDGE);
        limits.max_image_height = Some(crate::quality::MAX_IMAGE_EDGE);
        limits.max_alloc = Some(192 * 1024 * 1024);
        reader.limits(limits);
        let decoder = reader.into_decoder()?;
        let (width, height) = decoder.dimensions();
        ensure!(
            u64::from(width) * u64::from(height) <= crate::quality::MAX_IMAGE_PIXELS,
            "result image exceeds the pixel limit"
        );
        let preview = DynamicImage::from_decoder(decoder)?;
        let preview = if width.max(height) > max_edge {
            preview.thumbnail(max_edge, max_edge)
        } else {
            preview
        };
        let mut encoded = Cursor::new(Vec::new());
        preview
            .to_rgb8()
            .write_to(&mut encoded, ImageFormat::Jpeg)?;
        Ok(format!(
            "data:image/jpeg;base64,{}",
            STANDARD.encode(encoded.into_inner())
        ))
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExtractRequest {
    input_video: PathBuf,
    output_directory: PathBuf,
    at: f64,
    context_seconds: Option<f64>,
    ffmpeg_directory: Option<PathBuf>,
}

impl ExtractRequest {
    pub fn run(self, cancelled: &AtomicBool, progress: &dyn Fn(Progress)) -> Result<DesktopResult> {
        let input = absolute_path(&self.input_video)?;
        let output_directory = absolute_path(&self.output_directory)?;
        let tools = media_tools(self.ffmpeg_directory.as_deref())?;
        progress(Stage::Extracting.into());
        let record = extraction::extract(
            &input,
            &output_directory,
            self.at,
            self.context_seconds,
            &tools,
            cancelled,
        )?;
        let frames = record
            .frames
            .into_iter()
            .map(|frame| ResultFrame {
                source: record.source.clone(),
                reason: format!(
                    "{}（要求時刻 {:.3} 秒）",
                    match frame.file.as_str() {
                        "before.png" => "前の位置",
                        "after.png" => "後の位置",
                        _ => "指定位置",
                    },
                    frame.requested_seconds
                ),
                sha256: frame.sha256,
                file: frame.file,
                seconds: frame.actual_seconds,
            })
            .collect();
        progress(Stage::Complete.into());
        Ok(DesktopResult {
            output_directory,
            frames,
        })
    }
}

fn media_tools(directory: Option<&Path>) -> Result<MediaTools> {
    let exe = |name: &str| format!("{name}{}", std::env::consts::EXE_SUFFIX);
    let from_directory = |path: &Path| MediaTools {
        ffmpeg: path.join(exe("ffmpeg")),
        ffprobe: path.join(exe("ffprobe")),
    };
    if let Some(directory) = directory {
        let tools = from_directory(&absolute_path(directory).context("FFmpeg フォルダ")?);
        ensure!(
            tools.ffmpeg.is_file() && tools.ffprobe.is_file(),
            "FFmpeg フォルダ内に ffmpeg と ffprobe が必要です。"
        );
        return Ok(tools);
    }
    let paths = std::env::var_os("PATH").unwrap_or_default();
    let directories = std::env::split_paths(&paths);
    #[cfg(target_os = "macos")]
    let directories = directories.chain(["/opt/homebrew/bin", "/usr/local/bin"].map(PathBuf::from));
    Ok(directories
        .filter(|path| path.is_absolute())
        .map(|path| from_directory(&path))
        .find(|tools| tools.ffmpeg.is_file() && tools.ffprobe.is_file())
        .unwrap_or_default())
}
