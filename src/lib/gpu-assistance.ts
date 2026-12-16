import { invoke } from "@tauri-apps/api/core";

const preference = "game-screen-pick.gpu-assistance";
type Probe = { available: boolean; reason: string };

export function initGpuAssistance(
  toggle: HTMLInputElement,
  reset: HTMLButtonElement,
  state: HTMLElement,
  directory: HTMLInputElement,
): void {
  let automatic = false;
  let generation = 0;

  function display(message: string, checking = false): void {
    toggle.disabled = reset.disabled = checking;
    state.textContent = message;
  }

  function manualState(): void {
    display(toggle.checked ? "手動でオン（利用できない場合は CPU で抽出）" : "手動でオフ");
  }

  function directoryChanged(): void {
    if (!automatic) return;
    generation++;
    toggle.checked = false;
    display("「初期値に戻す」で指定した FFmpeg を起動して確認します。確認までは CPU を使います。");
  }

  async function detect(): Promise<void> {
    automatic = true;
    const request = ++generation;
    toggle.checked = false;
    display("確認中は CPU を使います。", true);
    try {
      const { available, reason } = await invoke<Probe>("probe_gpu_assistance", {
        ffmpegDirectory: directory.value.trim() ? directory.value : null,
      });
      if (request !== generation) return;
      toggle.checked = available;
      display(`${available ? "利用可能・初期オン" : "利用不可・初期オフ"}　${reason}`);
    } catch {
      if (request === generation) display("確認できないため、初期値はオフです。");
    }
  }

  toggle.addEventListener("change", () => {
    automatic = false;
    generation++;
    try {
      localStorage.setItem(preference, String(toggle.checked));
      manualState();
    } catch {
      display("設定を保存できませんでした。今回だけ選択を適用します。");
    }
  });
  reset.addEventListener("click", () => {
    try {
      localStorage.removeItem(preference);
      void detect();
    } catch {
      display("保存した設定を削除できませんでした。");
    }
  });
  directory.addEventListener("input", directoryChanged);

  try {
    const saved = localStorage.getItem(preference);
    automatic = saved === null;
    if (!automatic) {
      toggle.checked = saved === "true";
      manualState();
    } else if (directory.value.trim()) {
      // Never start a user-specified executable just because the path changed.
      directoryChanged();
    } else {
      void detect();
    }
  } catch {
    toggle.checked = false;
    display("保存した設定を確認できないため、オフにしています。");
  }
}
