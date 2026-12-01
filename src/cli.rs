use std::{path::PathBuf, sync::atomic::AtomicBool};

use anyhow::{Context, Result, bail};
use clap::{Args, ColorChoice, Parser, Subcommand};

use crate::{
    config::Config,
    media::{MediaTools, discover_inputs},
    run::{RunPaths, Session},
    storage::{OperationalError, checked_path},
};

#[derive(Parser)]
#[command(version, bin_name = "game-screen-pick", about = "Pick blog images from game recordings", color = ColorChoice::Never,
    subcommand_negates_reqs = true, args_conflicts_with_subcommands = true,
    after_help = "Selection requires an explicitly configured vision model. --game-title also requires a verified Brave contract. Use --cache-only to forbid search, inference and runtime operations.")]
pub struct Cli {
    #[command(subcommand)]
    command: Option<Command>,
    #[command(flatten)]
    request: Request,
}

#[derive(Subcommand)]
enum Command {
    /// Validate arguments, configuration and paths without external commands or writes
    Validate(Request),
    /// Extract one full-resolution PNG (and optional before/after PNGs) into a new directory
    Extract(ExtractArgs),
}

#[derive(Args)]
#[group(skip)]
struct Request {
    /// New TOML configuration file
    #[arg(long, required = true)]
    config: Option<PathBuf>,
    /// Number of selected images, 1..999
    #[arg(long, required = true, value_parser = clap::value_parser!(u16).range(1..=999))]
    count: Option<u16>,
    /// Game title for context generation
    #[arg(long, value_parser = nonblank, required_unless_present = "game_context", conflicts_with = "game_context")]
    game_title: Option<String>,
    /// Direct game context; no search is needed
    #[arg(long, value_parser = nonblank, required_unless_present = "game_title")]
    game_context: Option<String>,
    /// Directory containing regular .mp4/.mkv/.mov/.webm files
    #[arg(required = true)]
    input_directory: Option<PathBuf>,
    /// Empty, new, or verified Rust-owned output directory, separate from inputs/config/cache
    #[arg(required = true)]
    output_directory: Option<PathBuf>,
    /// Rust cache parent; defaults to .game-screen-pick-cache beside the output
    #[arg(long)]
    cache_directory: Option<PathBuf>,
    /// Fail on missing inference/context checkpoints without search or runtime operations
    #[arg(long)]
    cache_only: bool,
}

#[derive(Args)]
struct ExtractArgs {
    /// Seconds from the first valid frame PTS; chooses the first frame at or after this time
    #[arg(long, value_parser = finite_nonnegative)]
    at: f64,
    /// Also extract context at time minus/plus this positive interval, clipped to endpoints
    #[arg(long, value_parser = finite_positive)]
    context_seconds: Option<f64>,
    /// One regular input video
    input_video: PathBuf,
    /// A new directory under an existing parent; existing directories are rejected
    output_directory: PathBuf,
}

pub struct CliError {
    pub code: i32,
    pub message: String,
}

impl CliError {
    fn input(error: anyhow::Error) -> Self {
        Self {
            code: 2,
            message: safe(&error.to_string()),
        }
    }
    fn processing(error: anyhow::Error) -> Self {
        Self {
            code: 1,
            message: safe(&format!("{error:#}")),
        }
    }
    fn preparation(error: anyhow::Error) -> Self {
        if error.downcast_ref::<OperationalError>().is_some() {
            Self::processing(error)
        } else {
            Self::input(error)
        }
    }
}

impl Cli {
    pub fn run(self, cancelled: &AtomicBool) -> std::result::Result<(), CliError> {
        match self.command {
            Some(Command::Extract(args)) => extract(args, cancelled),
            Some(Command::Validate(request)) => {
                let prepared = validate(request, true, cancelled).map_err(CliError::input)?;
                eprintln!(
                    "validated: configuration, arguments and {} input video(s); no processing performed",
                    prepared.inputs.len()
                );
                Ok(())
            }
            None => {
                let prepared = validate(self.request, false, cancelled).map_err(CliError::input)?;
                let mut session =
                    Session::prepare(&prepared.paths, cancelled).map_err(CliError::preparation)?;
                eprintln!(
                    "{}: preflight complete ({} input video(s))",
                    prepared.config.selection.method,
                    prepared.inputs.len()
                );
                let completion = crate::workflow::run(
                    &mut session,
                    &prepared.config,
                    &crate::workflow::Request {
                        game: &prepared.game,
                        count: prepared.count,
                        cache_only: prepared.cache_only,
                    },
                    &MediaTools::default(),
                    cancelled,
                )
                .map_err(CliError::processing)?;
                if let Some(error) = &completion.cleanup_error {
                    eprintln!("runtime cleanup failed: {}", safe(&error.to_string()));
                }
                let outcome = completion.result.map_err(CliError::processing)?;
                if completion.cleanup_error.is_some() {
                    return Err(CliError::processing(anyhow::anyhow!(
                        "selection finished, but owned runtime cleanup failed"
                    )));
                }
                eprintln!(
                    "{}: completed; selected {} images; warm={}; inference assessments={}, semantic chunks={}, context generations={}",
                    prepared.config.selection.method,
                    outcome.report["selected_count"],
                    outcome.warm,
                    outcome.metrics.assessment_calls,
                    outcome.metrics.semantic_calls,
                    outcome.metrics.context_calls
                );
                eprintln!(
                    "metrics: {}",
                    serde_json::to_string(&outcome.metrics)
                        .map_err(|error| CliError::processing(error.into()))?
                );
                Ok(())
            }
        }
    }
}

fn nonblank(value: &str) -> std::result::Result<String, String> {
    if value.trim().is_empty() {
        Err("must be nonempty".into())
    } else {
        Ok(value.to_owned())
    }
}

fn finite_nonnegative(value: &str) -> std::result::Result<f64, String> {
    match value.parse::<f64>() {
        Ok(value) if value.is_finite() && value >= 0.0 => Ok(value),
        _ => Err("must be a finite nonnegative number of seconds".into()),
    }
}

fn finite_positive(value: &str) -> std::result::Result<f64, String> {
    let value = finite_nonnegative(value)?;
    if value > 0.0 {
        Ok(value)
    } else {
        Err("must be greater than zero".into())
    }
}

fn safe(value: &str) -> String {
    let mut text = String::new();
    for character in value.chars() {
        if character.is_control() {
            text.extend(character.escape_default());
        } else {
            text.push(character);
        }
    }
    text
}

pub fn sanitize_parse_error(error: &mut clap::Error) {
    use clap::error::ContextValue;
    // Escape dynamic contexts before Clap adds its trusted help/usage layout.
    let contexts: Vec<_> = error
        .context()
        .filter_map(|(kind, value)| {
            let escaped = match value {
                ContextValue::String(value) => ContextValue::String(safe(value)),
                ContextValue::Strings(values) => {
                    ContextValue::Strings(values.iter().map(|value| safe(value)).collect())
                }
                _ => return None,
            };
            Some((kind, escaped))
        })
        .collect();
    for (kind, value) in contexts {
        error.insert(kind, value);
    }
}

struct ValidatedRequest {
    config: Config,
    inputs: Vec<PathBuf>,
    paths: RunPaths,
    game: crate::domain::GameInput,
    count: usize,
    cache_only: bool,
}

fn validate(
    request: Request,
    diagnostic: bool,
    cancelled: &AtomicBool,
) -> Result<ValidatedRequest> {
    let game = crate::domain::GameInput::new(request.game_title, request.game_context)?;
    if let crate::domain::GameInput::Title(title) = &game {
        crate::brave::validate_title(title)?;
    }
    if !request
        .count
        .is_some_and(|count| (1..=999).contains(&count))
    {
        bail!("--count must be from 1 to 999");
    }
    let config_path = checked_path(request.config.as_deref().context("--config is required")?)?;
    let input = checked_path(
        request
            .input_directory
            .as_deref()
            .context("input directory is required")?,
    )?;
    let output = checked_path(
        request
            .output_directory
            .as_deref()
            .context("output directory is required")?,
    )?;
    let output_parent = output
        .parent()
        .context("output requires an existing parent directory")?;
    let cache = checked_path(
        &request
            .cache_directory
            .unwrap_or_else(|| output_parent.join(".game-screen-pick-cache")),
    )?;
    if cache.starts_with(&input) || input.starts_with(&cache) || config_path.starts_with(&cache) {
        bail!("input, output, cache and configuration paths must not overlap");
    }
    if cache.exists() && !cache.is_dir() {
        bail!("cache parent must be an ordinary directory");
    }
    if diagnostic {
        crate::output::Output::validate(&output, &[&input, &cache, &config_path], cancelled)?;
    }
    let config = Config::load(&config_path)?;
    let inputs = discover_inputs(&input)?;
    crate::run::validate_inputs(&inputs)?;
    // Authentication is resolved only inside cache-miss transports.
    Ok(ValidatedRequest {
        config,
        inputs,
        paths: RunPaths {
            input_directory: input,
            output_directory: output,
            cache_directory: cache,
            config: Some(config_path),
        },
        game,
        count: usize::from(request.count.expect("validated requested count")),
        cache_only: request.cache_only,
    })
}

fn extract(args: ExtractArgs, cancelled: &AtomicBool) -> std::result::Result<(), CliError> {
    let record = crate::extraction::extract(
        &args.input_video,
        &args.output_directory,
        args.at,
        args.context_seconds,
        &MediaTools::default(),
        cancelled,
    )
    .map_err(|error| {
        if error.is::<crate::extraction::InvalidRequest>() {
            CliError::input(error)
        } else {
            CliError::processing(error)
        }
    })?;
    eprintln!(
        "extract: complete {0}/{0} original frame(s); timings recorded in extraction.json",
        record.frames.len()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io;

    #[test]
    fn preparation_preserves_operational_context_through_error_chain() {
        let failure = anyhow::Error::new(io::Error::from(io::ErrorKind::PermissionDenied))
            .context(OperationalError("cannot restore previous output"))
            .context("cannot prepare output");
        assert_eq!(CliError::preparation(failure).code, 1);
        let invalid = anyhow::anyhow!("unknown output owner").context("cannot prepare output");
        assert_eq!(CliError::preparation(invalid).code, 2);
    }
}
