#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

#[cfg(target_os = "linux")]
mod appimage;
#[cfg(any(target_os = "macos", target_os = "linux"))]
mod update_commands;
pub mod update_policy;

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
    desktop::{DesktopResult, ExtractRequest, Preflight, PreparedSelection, SelectionRequest},
    workflow::Progress,
};
use serde::{Deserialize, Serialize};
use tauri::{AppHandle, Manager, RunEvent, State, WebviewWindow, WindowEvent, ipc::Channel};
use tauri_plugin_dialog::DialogExt;
use update_policy::UpdateGate;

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
    guard: impl Send + 'static,
    work: impl FnOnce() -> Result<T> + Send + 'static,
) -> CommandResult<T> {
    tauri::async_runtime::spawn_blocking(move || {
        let _work = guard;
        work()
    })
    .await
    .map_err(|_| "バックグラウンド処理が中断されました。".to_owned())?
    .map_err(message)
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum PathKind {
    Folder,
    Video,
}

#[tauri::command]
async fn choose_path(
    gate: State<'_, UpdateGate>,
    window: WebviewWindow,
    kind: PathKind,
) -> CommandResult<Option<PathBuf>> {
    let guard = gate.begin_work()?;
    blocking(guard, move || {
        let dialog = window.dialog().file().set_parent(&window);
        let chosen = match kind {
            PathKind::Folder => dialog.blocking_pick_folder(),
            PathKind::Video => dialog
                .add_filter("録画", &["mp4", "mkv", "mov", "webm"])
                .blocking_pick_file(),
        };
        chosen
            .map(|selection| selection.into_path().map_err(Into::into))
            .transpose()
    })
    .await
}

#[derive(Serialize)]
struct Prepared {
    id: u32,
    #[serde(flatten)]
    preview: Preflight,
}

#[tauri::command]
async fn probe_gpu_assistance(
    gate: State<'_, UpdateGate>,
    app: AppHandle,
    desktop: State<'_, Desktop>,
    ffmpeg_directory: Option<PathBuf>,
) -> CommandResult<game_screen_pick::desktop::GpuAvailability> {
    let guard = gate.begin_work()?;
    let cancelled = desktop.lock().start_probe().map_err(message)?;
    let job = Job {
        desktop: desktop.inner().clone(),
        app,
        cancelled: cancelled.clone(),
    };
    blocking((guard, job), move || {
        game_screen_pick::desktop::probe_gpu_assistance(ffmpeg_directory.as_deref(), &cancelled)
    })
    .await
}

#[tauri::command]
async fn preflight(
    gate: State<'_, UpdateGate>,
    desktop: State<'_, Desktop>,
    request: SelectionRequest,
) -> CommandResult<Prepared> {
    let guard = gate.begin_work()?;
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
    blocking(guard, move || {
        let (selection, preview) = request.prepare()?;
        let mut state = desktop.lock();
        ensure!(
            state.serial == id && !state.closing,
            "設定が変更されました。もう一度事前確認してください。"
        );
        state.prepared = Some((id, selection));
        Ok(Prepared { id, preview })
    })
    .await
}

#[tauri::command]
async fn run_selection(
    gate: State<'_, UpdateGate>,
    app: AppHandle,
    desktop: State<'_, Desktop>,
    id: u32,
    progress: Channel<Progress>,
) -> CommandResult<DesktopResult> {
    let guard = gate.begin_work()?;
    let desktop = desktop.inner().clone();
    let (job, request) = {
        let mut state = desktop.lock();
        if !state
            .prepared
            .as_ref()
            .is_some_and(|(prepared_id, _)| *prepared_id == id)
        {
            return Err("もう一度事前確認してください。".to_owned());
        }
        let job = Job::start(desktop.clone(), app, &mut state).map_err(message)?;
        let (_, request) = state
            .prepared
            .take()
            .expect("prepared request with expected ID");
        (job, request)
    };
    blocking(guard, move || {
        finish_job(job, progress, |cancelled, report| {
            request.run(cancelled, report)
        })
    })
    .await
}

#[tauri::command]
async fn extract_frames(
    gate: State<'_, UpdateGate>,
    app: AppHandle,
    desktop: State<'_, Desktop>,
    request: ExtractRequest,
    progress: Channel<Progress>,
) -> CommandResult<DesktopResult> {
    let guard = gate.begin_work()?;
    let desktop = desktop.inner().clone();
    let job = Job::start(desktop.clone(), app, &mut desktop.lock()).map_err(message)?;
    blocking(guard, move || {
        finish_job(job, progress, |cancelled, report| {
            request.run(cancelled, report)
        })
    })
    .await
}

fn finish_job(
    job: Job,
    progress: Channel<Progress>,
    run: impl FnOnce(&AtomicBool, &dyn Fn(Progress)) -> Result<DesktopResult>,
) -> Result<DesktopResult> {
    let result = run(&job.cancelled, &|update| {
        let _ = progress.send(update);
    })?;
    job.desktop.lock().result = Some(Arc::new(result.clone()));
    Ok(result)
}

#[tauri::command]
fn cancel_job(desktop: State<'_, Desktop>) {
    if let Some(cancelled) = &desktop.lock().active {
        cancelled.store(true, Ordering::Relaxed);
    }
}

#[tauri::command]
async fn load_preview(
    gate: State<'_, UpdateGate>,
    desktop: State<'_, Desktop>,
    file: String,
    max_edge: u32,
) -> CommandResult<String> {
    let guard = gate.begin_work()?;
    let result = desktop
        .lock()
        .result
        .clone()
        .ok_or("表示できる結果がありません。")?;
    let previews = desktop.previews.clone();
    blocking(guard, move || {
        let _permit = previews
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        result.preview(&file, max_edge)
    })
    .await
}

#[tauri::command]
fn open_output(desktop: State<'_, Desktop>, gate: State<'_, UpdateGate>) -> CommandResult<()> {
    let _work = gate.begin_work()?;
    let output = desktop
        .lock()
        .result
        .as_ref()
        .map(|result| result.output_directory.clone())
        .ok_or("表示できる結果がありません。")?;
    if !output.is_dir() {
        return Err("出力フォルダが見つかりません。".to_owned());
    }
    tauri_plugin_opener::open_path(output, None::<&str>)
        .map_err(|_| "出力フォルダを開けませんでした。".to_owned())
}

const SMOKE_REPORT: &str = "GAME_SCREEN_PICK_GUI_SMOKE_REPORT";

#[derive(Serialize)]
struct SmokePaths {
    input_directory: PathBuf,
    input_video: PathBuf,
    selection_output: PathBuf,
    extraction_output: PathBuf,
}

#[tauri::command]
fn desktop_ready() -> Option<SmokePaths> {
    let report = PathBuf::from(std::env::var_os(SMOKE_REPORT)?);
    let root = report.parent()?;
    let input_directory = root.join("recordings");
    Some(SmokePaths {
        input_video: input_directory.join("rotated.mov"),
        input_directory,
        selection_output: root.join("selection"),
        extraction_output: root.join("extraction"),
    })
}

#[tauri::command]
fn finish_desktop_smoke(app: AppHandle, success: bool) -> CommandResult<()> {
    let path = std::env::var_os(SMOKE_REPORT).ok_or("desktop smoke is not active")?;
    let written = success
        && OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)
            .and_then(|mut report| report.write_all(b"ready\n"))
            .is_ok();
    app.exit(i32::from(!written));
    Ok(())
}

fn delay_exit(app: &AppHandle) -> bool {
    app.state::<Desktop>().lock().request_exit()
}

fn main() {
    let builder = tauri::Builder::default()
        .manage(Desktop::default())
        .plugin(tauri_plugin_dialog::init())
        .manage(UpdateGate::default());
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    let builder = builder.plugin(tauri_plugin_updater::Builder::new().build());
    let app = builder
        .invoke_handler(tauri::generate_handler![
            #[cfg(any(target_os = "macos", target_os = "linux"))]
            update_commands::should_offer_update,
            #[cfg(any(target_os = "macos", target_os = "linux"))]
            update_commands::skip_update,
            #[cfg(any(target_os = "macos", target_os = "linux"))]
            update_commands::download_update,
            #[cfg(any(target_os = "macos", target_os = "linux"))]
            update_commands::install_update,
            choose_path,
            probe_gpu_assistance,
            preflight,
            run_selection,
            extract_frames,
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
