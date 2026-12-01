//! A private test child keeps each workflow's environment and working directory
//! isolated. The installed desktop binary has no command-line selection entry.
use std::{
    path::Path,
    process::Command,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use anyhow::Result;
use game_screen_pick::{
    config::Config,
    domain::GameInput,
    media::{MediaTools, discover_inputs},
    output::Output,
    run::{RunPaths, Session},
    workflow,
};
use serde::{Deserialize, Serialize};

const REQUEST: &str = "GAME_SCREEN_PICK_WORKFLOW_TEST_REQUEST";

#[derive(Deserialize, Serialize)]
pub struct Case {
    pub generated: bool,
    pub game: String,
    pub count: usize,
    pub cache_only: bool,
    pub preflight: bool,
}

pub fn command(root: &Path, case: Case) -> Command {
    let mut child = Command::new(std::env::current_exe().expect("current test binary"));
    child
        .current_dir(root)
        .env(REQUEST, serde_json::to_string(&case).unwrap())
        .env_remove("GAME_SCREEN_PICK_BRAVE_API_KEY")
        .env_remove("GAME_SCREEN_PICK_API_KEY")
        .args(["--exact", "workflow_process::run_child", "--nocapture"]);
    child
}

#[test]
fn run_child() {
    let Ok(raw) = std::env::var(REQUEST) else {
        return;
    };
    let case: Case = serde_json::from_str(&raw).unwrap();
    let cancelled = Arc::new(AtomicBool::new(false));
    #[cfg(unix)]
    signal_hook::flag::register(libc::SIGINT, cancelled.clone()).unwrap();
    let code = match prepare(&case) {
        Err(error) => {
            eprintln!("{error:#}");
            2
        }
        Ok((config, paths, game)) => {
            if case.preflight {
                match Output::validate(
                    &paths.output_directory,
                    &[
                        &paths.input_directory,
                        &paths.cache_directory,
                        paths.config.as_deref().unwrap(),
                    ],
                    &cancelled,
                ) {
                    Ok(_) => 0,
                    Err(error) => {
                        eprintln!("{error:#}");
                        2
                    }
                }
            } else {
                run(&config, &paths, &game, &case, &cancelled)
            }
        }
    };
    std::process::exit(if cancelled.load(Ordering::Relaxed) {
        130
    } else {
        code
    });
}

fn prepare(case: &Case) -> Result<(Config, RunPaths, GameInput)> {
    let root = std::env::current_dir()?.canonicalize()?;
    let path = root.join("config.toml");
    let config = Config::load(&path)?;
    let game = if case.generated {
        game_screen_pick::brave::validate_title(&case.game)?;
        GameInput::Title(case.game.clone())
    } else {
        GameInput::new(None, Some(case.game.clone()))?
    };
    let paths = RunPaths {
        input_directory: root.join("input"),
        output_directory: root.join("output"),
        cache_directory: root.join(".game-screen-pick-cache"),
        config: Some(path),
    };
    if case.preflight {
        discover_inputs(&paths.input_directory)?;
    }
    Ok((config, paths, game))
}

fn run(
    config: &Config,
    paths: &RunPaths,
    game: &GameInput,
    case: &Case,
    cancelled: &AtomicBool,
) -> i32 {
    let mut session = match Session::prepare(paths, cancelled) {
        Ok(session) => session,
        Err(error) => {
            eprintln!("{error:#}");
            return 2;
        }
    };
    let result = workflow::run(
        &mut session,
        config,
        &workflow::Request {
            game,
            count: case.count,
            cache_only: case.cache_only,
        },
        &MediaTools::default(),
        cancelled,
    );
    match result.and_then(|completion| {
        if let Some(error) = completion.cleanup_error {
            eprintln!("{error:#}");
        }
        completion.result
    }) {
        Ok(outcome) => {
            eprintln!("warm={}", outcome.warm);
            eprintln!(
                "metrics: {}",
                serde_json::to_string(&outcome.metrics).unwrap()
            );
            0
        }
        Err(error) => {
            eprintln!("{error:#}");
            1
        }
    }
}
