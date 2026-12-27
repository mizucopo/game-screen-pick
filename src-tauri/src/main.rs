#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod update_commands;
mod update_policy;

use std::{
    fs::OpenOptions,
    io::Write,
    path::PathBuf,
    sync::{
        Arc, Mutex, MutexGuard,
        atomic::{AtomicBool, Ordering},
    },
};

use anyhow::{Result, ensure};
use game_screen_pick::{
    brave::BraveConfig,
    config::ConnectionSettings,
    desktop::{self, DesktopResult, Preflight, PreparedSelection, SelectionRequest},
    workflow::Progress,
};
use serde::Serialize;
use tauri::{AppHandle, Manager, RunEvent, State, WebviewWindow, WindowEvent, ipc::Channel};
use tauri_plugin_dialog::DialogExt;

#[derive(Clone, Default)]
struct Desktop {
    state: Arc<Mutex<DesktopState>>,
    previews: Arc<Mutex<()>>,
}

#[derive(Default)]
struct DesktopState {
    serial: u32,
    prepared: Option<(u32, PreparedSelection)>,
    active: Option<Arc<AtomicBool>>,
    probes: Vec<Arc<AtomicBool>>,
    result: Option<Arc<DesktopResult>>,
    closing: bool,
}

impl DesktopState {
    // A probe must not occupy the foreground job slot. Superseded probes
    // still own processes and workspaces until their workers return.
    fn start_probe(&mut self) -> Result<Arc<AtomicBool>> {
        ensure!(!self.closing, "終了処理中です。");
        for previous in &self.probes {
            previous.store(true, Ordering::Relaxed);
        }
        let cancelled = Arc::new(AtomicBool::new(false));
        self.probes.push(cancelled.clone());
        Ok(cancelled)
    }

    fn request_exit(&mut self) -> bool {
        self.closing = true;
        for cancelled in self.active.iter().chain(&self.probes) {
            cancelled.store(true, Ordering::Relaxed);
        }
        self.active.is_some() || !self.probes.is_empty()
    }

    fn finish(&mut self, cancelled: &Arc<AtomicBool>) -> bool {
        if self
            .active
            .as_ref()
            .is_some_and(|active| Arc::ptr_eq(active, cancelled))
        {
            self.active = None;
        } else {
            self.probes.retain(|probe| !Arc::ptr_eq(probe, cancelled));
        }
        self.closing && self.active.is_none() && self.probes.is_empty()
    }
}

impl Desktop {
    fn lock(&self) -> MutexGuard<'_, DesktopState> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

struct Job {
    desktop: Desktop,
    app: AppHandle,
    cancelled: Arc<AtomicBool>,
}

impl Job {
    fn start(desktop: Desktop, app: AppHandle, state: &mut DesktopState) -> Result<Self> {
        ensure!(
            state.active.is_none() && !state.closing,
            "処理中です。完了を待ってください。"
        );
        let cancelled = Arc::new(AtomicBool::new(false));
        state.active = Some(cancelled.clone());
        Ok(Self {
            desktop,
            app,
            cancelled,
        })
    }
}

impl Drop for Job {
    fn drop(&mut self) {
        let close = self.desktop.lock().finish(&self.cancelled);
        if close {
            self.app.exit(0);
        }
    }
}

type CommandResult<T> = std::result::Result<T, String>;

fn message(error: impl Into<anyhow::Error>) -> String {
    format!("{:#}", error.into())
}

async fn blocking<T: Send + 'static>(
    work: impl FnOnce() -> Result<T> + Send + 'static,
) -> CommandResult<T> {
    tauri::async_runtime::spawn_blocking(work)
        .await
        .map_err(|_| "バックグラウンド処理が中断されました。".to_owned())?
        .map_err(message)
}

#[tauri::command]
async fn choose_path(window: WebviewWindow) -> CommandResult<Option<PathBuf>> {
    blocking(move || {
        window
            .dialog()
            .file()
            .set_parent(&window)
            .blocking_pick_folder()
            .map(|selection| selection.into_path().map_err(Into::into))
            .transpose()
    })
    .await
}

#[tauri::command]
async fn test_ai_connection(connection: ConnectionSettings) -> CommandResult<()> {
    blocking(move || desktop::test_ai_connection(connection)).await
}

#[tauri::command]
async fn test_brave_connection(brave: BraveConfig) -> CommandResult<()> {
    blocking(move || desktop::test_brave_connection(brave)).await
}

#[derive(Serialize)]
struct Prepared {
    id: u32,
    #[serde(flatten)]
    preview: Preflight,
}

#[tauri::command]
async fn probe_gpu_assistance(
    app: AppHandle,
    desktop: State<'_, Desktop>,
    ffmpeg_directory: Option<PathBuf>,
) -> CommandResult<desktop::GpuAvailability> {
    let cancelled = desktop.lock().start_probe().map_err(message)?;
    let job = Job {
        desktop: desktop.inner().clone(),
        app,
        cancelled,
    };
    blocking(move || desktop::probe_gpu_assistance(ffmpeg_directory.as_deref(), &job.cancelled))
        .await
}

#[tauri::command]
async fn preflight(
    desktop: State<'_, Desktop>,
    request: SelectionRequest,
) -> CommandResult<Prepared> {
    let desktop = desktop.inner().clone();
    let id = {
        let mut state = desktop.lock();
        if state.active.is_some() || state.closing {
            return Err("処理中です。完了を待ってください。".to_owned());
        }
        state.serial = state.serial.wrapping_add(1);
        state.prepared = None;
        state.serial
    };
    blocking(move || {
        let (selection, preview) = request.prepare()?;
        let mut state = desktop.lock();
        ensure!(
            state.serial == id && !state.closing,
            "設定が変更されました。もう一度「選定を開始」を押してください。"
        );
        state.prepared = Some((id, selection));
        Ok(Prepared { id, preview })
    })
    .await
}

#[tauri::command]
async fn run_selection(
    app: AppHandle,
    desktop: State<'_, Desktop>,
    id: u32,
    progress: Channel<Progress>,
) -> CommandResult<DesktopResult> {
    let desktop = desktop.inner().clone();
    let (job, request) = {
        let mut state = desktop.lock();
        if !state
            .prepared
            .as_ref()
            .is_some_and(|(prepared_id, _)| *prepared_id == id)
        {
            return Err("もう一度「選定を開始」を押してください。".to_owned());
        }
        let job = Job::start(desktop.clone(), app, &mut state).map_err(message)?;
        let (_, request) = state
            .prepared
            .take()
            .expect("prepared request with expected ID");
        (job, request)
    };
    blocking(move || {
        let result = request.run(&job.cancelled, &|update| {
            let _ = progress.send(update);
        })?;
        job.desktop.lock().result = Some(Arc::new(result.clone()));
        Ok(result)
    })
    .await
}

#[tauri::command]
fn cancel_job(desktop: State<'_, Desktop>) {
    if let Some(cancelled) = &desktop.lock().active {
        cancelled.store(true, Ordering::Relaxed);
    }
}

#[tauri::command]
async fn load_preview(
    desktop: State<'_, Desktop>,
    file: String,
    max_edge: u32,
) -> CommandResult<String> {
    let result = desktop
        .lock()
        .result
        .clone()
        .ok_or("表示できる結果がありません。")?;
    let previews = desktop.previews.clone();
    blocking(move || {
        let _permit = previews
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        result.preview(&file, max_edge)
    })
    .await
}

#[tauri::command]
fn open_output(desktop: State<'_, Desktop>) -> CommandResult<()> {
    let output = desktop
        .lock()
        .result
        .as_ref()
        .map(|result| result.output_directory.clone())
        .ok_or("表示できる結果がありません。")?;
    open_output_directory(output, open::that_detached)
}

fn open_output_directory(
    output: PathBuf,
    launch: impl FnOnce(PathBuf) -> std::io::Result<()>,
) -> CommandResult<()> {
    if !output.is_dir() {
        return Err("出力フォルダが見つかりません。".to_owned());
    }
    launch(output).map_err(|_| "出力フォルダを開けませんでした。".to_owned())
}

#[derive(Serialize)]
struct SmokePaths {
    input_directory: PathBuf,
    preflight_output: PathBuf,
    selection_output: PathBuf,
    base_url: String,
}

fn smoke_args() -> Option<(PathBuf, std::num::NonZeroU16)> {
    let mut args = std::env::args_os().skip(1);
    if args.next()? != "--gui-smoke" {
        return None;
    }
    let directory = PathBuf::from(args.next()?);
    let port = args.next()?.to_str()?.parse().ok()?;
    (directory.is_absolute() && args.next().is_none()).then_some((directory, port))
}

#[tauri::command]
fn desktop_ready() -> Option<SmokePaths> {
    let (root, port) = smoke_args()?;
    Some(SmokePaths {
        input_directory: root.join("recordings"),
        preflight_output: root.join("preflight").join("selection"),
        selection_output: root.join("selection"),
        base_url: format!("http://127.0.0.1:{port}/v1"),
    })
}

#[tauri::command]
fn finish_desktop_smoke(app: AppHandle, success: bool) -> CommandResult<()> {
    let (root, _) = smoke_args().ok_or("desktop smoke is not active")?;
    let written = success
        && OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(root.join("ready"))
            .and_then(|mut report| report.write_all(b"ready\n"))
            .is_ok();
    app.exit(i32::from(!written));
    Ok(())
}

fn delay_exit(app: &AppHandle) -> bool {
    app.state::<Desktop>().lock().request_exit()
}

fn main() {
    let app = tauri::Builder::default()
        .manage(Desktop::default())
        .plugin(tauri_plugin_dialog::init())
        .invoke_handler(tauri::generate_handler![
            update_commands::check_update,
            update_commands::skip_update,
            update_commands::download_update,
            choose_path,
            test_ai_connection,
            test_brave_connection,
            probe_gpu_assistance,
            preflight,
            run_selection,
            cancel_job,
            load_preview,
            open_output,
            desktop_ready,
            finish_desktop_smoke
        ])
        .build(tauri::generate_context!())
        .expect("cannot initialize Game Screen Pick");
    app.run(|app, event| match event {
        RunEvent::ExitRequested { api, .. } if delay_exit(app) => api.prevent_exit(),
        RunEvent::WindowEvent {
            event: WindowEvent::CloseRequested { api, .. },
            ..
        } if delay_exit(app) => api.prevent_close(),
        _ => {}
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn opens_the_output_directory_unchanged_and_reports_launcher_errors() {
        let root = tempfile::tempdir().unwrap();
        let output = root.path().join("選定 結果");
        std::fs::create_dir(&output).unwrap();
        let mut opened = None;
        open_output_directory(output.clone(), |path| {
            opened = Some(path);
            Ok(())
        })
        .unwrap();
        assert_eq!(opened.as_ref(), Some(&output));

        let error =
            open_output_directory(output, |_| Err(std::io::ErrorKind::PermissionDenied.into()));
        assert_eq!(error.unwrap_err(), "出力フォルダを開けませんでした。");
    }

    #[test]
    fn never_launches_a_missing_output_directory_or_a_regular_file() {
        let root = tempfile::tempdir().unwrap();
        let file = root.path().join("report.json");
        std::fs::write(&file, "{}").unwrap();
        for path in [root.path().join("missing"), file] {
            let error = open_output_directory(path, |_| panic!("unexpected launch"));
            assert_eq!(error.unwrap_err(), "出力フォルダが見つかりません。");
        }
    }

    #[test]
    fn shutdown_waits_for_a_probe_and_any_concurrent_selection_in_either_order() {
        let mut state = DesktopState::default();
        let probe = state.start_probe().unwrap();
        assert!(state.request_exit());
        assert!(probe.load(Ordering::Relaxed));
        assert!(state.start_probe().is_err());
        assert!(state.finish(&probe));
        assert!(!state.request_exit());

        for job_first in [false, true] {
            let mut state = DesktopState::default();
            let old = state.start_probe().unwrap();
            let probe = state.start_probe().unwrap();
            assert!(old.load(Ordering::Relaxed));
            assert!(!probe.load(Ordering::Relaxed));
            assert!(state.active.is_none());
            let job = Arc::new(AtomicBool::new(false));
            state.active = Some(job.clone());
            assert!(state.request_exit());
            assert!(probe.load(Ordering::Relaxed));
            assert!(job.load(Ordering::Relaxed));
            assert!(!state.finish(&old));
            let (first, last) = if job_first {
                (job, probe)
            } else {
                (probe, job)
            };
            assert!(!state.finish(&first));
            assert!(state.finish(&last));
        }
    }
}
