import { Channel, invoke as invokeTauri, isTauri } from "@tauri-apps/api/core";
import { formatFrameTime, orderedInferenceLevels, redactCredentials } from "../src/ui-logic";

const element = (id) => document.getElementById(id);
const value = (id) => element(id).value;
const number = (id) => element(id).valueAsNumber;
const optionalNumber = (id) => (value(id) === "" ? null : number(id));
const checked = (id) => element(id).checked;
const optional = (id) => (value(id).trim() ? value(id) : null);

const modeButtons = document.querySelectorAll("[data-mode]");
const selectionForm = element("selection-form");
const extractionForm = element("extraction-form");
const settingsDialog = element("settings-dialog");
const settingsForm = element("settings-form");
const confirmation = element("confirmation-dialog");
const cancelButton = element("cancel-job");
const openOutputButton = element("open-output");
const thumbnailList = element("thumbnails");
const preview = element("preview");
const previewImage = element("preview-image");
const previewEmpty = element("preview-empty");

let currentMode = "selection";
let configPath = null;
let profileConnection = null;
let loadingProfile = false;
let busy = false;
let cancelling = false;
let activeProgress = null;
let activeResult = null;
let currentThumbnail = null;
let thumbnailObserver = null;

const progressLabels = {
  preparing: "設定と入出力を確認中",
  probing: "録画の情報を取得中",
  game_context: "ゲームの文脈を準備中",
  video_analysis: "動画を解析中",
  candidate_frames: "候補画像を抽出中",
  primary_assessment: "候補画像を評価中",
  secondary_assessment: "前後の場面を含めて候補を再評価中",
  publishing: "結果を保存中",
  extracting: "フレームを抽出中",
  complete: "結果を読み込み中",
};

function invoke(command, args) {
  if (!isTauri()) throw new Error("Game Screen Pick アプリからこの画面を開いてください。");
  return invokeTauri(command, args);
}

function errorText(error) {
  const message = typeof error?.message === "string" ? error.message : String(error);
  return redactCredentials(message, [value("api-key"), value("brave-api-key")]);
}

function status(message, kind = "idle", error = "") {
  element("status").textContent = message;
  element("status-icon").dataset.kind = kind;
  element("failure").textContent = error;
  element("failure").hidden = !error;
  if (kind !== "active") element("progress").hidden = true;
}

function setBusy(next, canCancel = false) {
  busy = next;
  for (const button of modeButtons) button.disabled = busy;
  element("selection-fields").disabled = busy;
  element("extraction-fields").disabled = busy;
  openOutputButton.disabled = busy || !activeResult;
  cancelButton.hidden = !canCancel;
  cancelButton.disabled = false;
  cancelling = false;
  if (!next) activeProgress = null;
}

function updateProgress({ stage, current, total }) {
  if (cancelling) return;
  const progress = element("progress");
  const measured = Number.isFinite(current) && Number.isFinite(total) && total > 0;
  const label = progressLabels[stage] ?? "処理中";
  status(measured ? `${label}（${current} / ${total}）` : label, "active");
  if (measured) {
    progress.max = total;
    progress.value = current;
  } else {
    progress.removeAttribute("value");
  }
  progress.hidden = stage === "complete";
}

function progressChannel() {
  const channel = new Channel();
  channel.onmessage = (progress) => {
    if (activeProgress === channel) updateProgress(progress);
  };
  activeProgress = channel;
  return channel;
}

function infoFor(mode) {
  return mode === "selection"
    ? {
        heading: "選定結果",
        empty: "選定した画像をここで確認できます",
        action: "選定",
        reason: "選定理由",
      }
    : {
        heading: "抽出結果",
        empty: "抽出したフレームをここで確認できます",
        action: "抽出",
        reason: "抽出位置",
      };
}

function selectMode(mode) {
  if (mode === currentMode) return;
  currentMode = mode;
  selectionForm.hidden = mode !== "selection";
  extractionForm.hidden = mode !== "extraction";
  for (const button of modeButtons)
    button.setAttribute("aria-pressed", String(button.dataset.mode === mode));
  if (!activeResult) {
    const info = infoFor(mode);
    element("results-heading").textContent = info.heading;
    element("preview-placeholder").textContent = info.empty;
    status(`${info.action}する条件を設定してください`);
  }
}

async function choosePath(button) {
  button.disabled = true;
  if (settingsDialog.open) profileError(null);
  try {
    const path = await invoke("choose_path", { kind: button.dataset.pick });
    if (!path) return;
    const field = element(button.dataset.target);
    if ("extractionParent" in button.dataset) {
      const separator = /^(?:[A-Za-z]:|\\\\)/.test(path) ? "\\" : "/";
      const parent = /[\\/]$/.test(path) ? path : `${path}${separator}`;
      field.value = `${parent}frame-extraction`;
      field.focus();
      field.setSelectionRange(parent.length, field.value.length);
    } else {
      field.value = path;
    }
  } catch (error) {
    if (settingsDialog.open) profileError(error);
    else status("フォルダまたはファイルの選択に失敗しました", "error", errorText(error));
  } finally {
    button.disabled = false;
  }
}

function updateGameMode() {
  const useTitle = value("game-mode") === "title";
  element("context-field").hidden = useTitle;
  element("title-field").hidden = !useTitle;
  element("game-context").required = !useTitle;
  element("game-title").required = useTitle;
}

function updateProtocolFields() {
  const protocolEnabled = checked("enable-protocol");
  const mediaEnabled = protocolEnabled && checked("enable-media");
  element("protocol-fields").hidden = !protocolEnabled;
  element("protocol-fields").disabled = !protocolEnabled;
  element("media-fields").hidden = !mediaEnabled;
  element("media-fields").disabled = !mediaEnabled;
}

function updateBraveFields() {
  const enabled = checked("manual-brave");
  element("brave-fields").hidden = !enabled;
  element("brave-fields").disabled = !enabled;
  if (!enabled) element("brave-api-key").value = "";

  for (const declaration of document.querySelectorAll("[data-contract]")) {
    const reference = element(declaration.dataset.contract);
    reference.parentElement.hidden = !declaration.checked;
    reference.disabled = !declaration.checked;
  }
}

function profileError(error) {
  element("settings-error").textContent = error ? errorText(error) : "";
  element("settings-error").hidden = !error;
}

function fillSettings(source, fields) {
  for (const [key, id] of Object.entries(fields)) {
    if (source[key] !== undefined) element(id).value = source[key] ?? "";
  }
}

function applyProfile(path, profile) {
  configPath = path;
  profileConnection = profile;
  fillSettings(profile, {
    backend: "backend",
    base_url: "base-url",
    model: "model",
    inference_level: "inference-level",
    timeout_seconds: "timeout-seconds",
    cache_revision: "cache-revision",
    samples_per_video: "samples-per-video",
    context_delta_seconds: "context-delta-seconds",
    semantic_chunk_seconds: "semantic-chunk-seconds",
  });
  const method = [...document.querySelectorAll('[name="method"]')].find(
    (radio) => radio.value === profile.method,
  );
  if (method) method.checked = true;
  connectionChanged();
  element("manual-brave").checked = false;
  updateBraveFields();

  const { protocol } = profile;
  element("enable-protocol").checked = Boolean(protocol);
  element("enable-media").checked = Boolean(protocol?.media);
  if (protocol) {
    fillSettings(protocol, {
      response_model: "response-model",
      reasoning_format: "reasoning-format",
      max_output_tokens: "max-output-tokens",
      max_request_bytes: "max-request-bytes",
      max_response_bytes: "max-response-bytes",
      max_attempts: "max-attempts",
    });
    element("json-schema").checked = protocol.json_schema;
    for (const level of document.querySelectorAll('[name="supported-level"]')) {
      level.checked = protocol.supported_inference_levels.includes(level.value);
    }
    if (protocol.media) {
      fillSettings(protocol.media, {
        vision_revision: "vision-revision",
        max_images: "max-images",
        max_image_pixels: "max-image-pixels",
        max_image_edge: "max-image-edge",
        max_video_bytes: "max-video-bytes",
        max_video_seconds: "max-video-seconds",
      });
    }
  }
  updateProtocolFields();

  const enabled = [];
  if (profile.has_brave) enabled.push("Brave 検索");
  if (profile.has_runtime) enabled.push("推論サーバーの管理");
  element("profile-info").textContent = enabled.length ? `${path}（${enabled.join("・")}）` : path;
  element("profile-info").hidden = false;
  element("clear-profile").hidden = false;
}

async function loadProfile() {
  const button = element("load-profile");
  loadingProfile = true;
  button.disabled = true;
  element("close-settings").disabled = true;
  element("clear-profile").disabled = true;
  profileError(null);
  try {
    const path = await invoke("choose_path", { kind: "config" });
    if (path) applyProfile(path, await invoke("load_profile", { path }));
  } catch (error) {
    profileError(error);
  } finally {
    loadingProfile = false;
    button.disabled = false;
    element("close-settings").disabled = false;
    element("clear-profile").disabled = false;
  }
}

function connectionChanged() {
  const key = element("api-key");
  key.value = "";
  key.placeholder = "";
  if (
    profileConnection?.has_api_key &&
    value("backend") === profileConnection.backend &&
    value("base-url") === profileConnection.base_url
  )
    key.placeholder = "読み込んだ設定のキーを使用";
}

function clearProfile() {
  configPath = null;
  profileConnection = null;
  connectionChanged();
  element("profile-info").hidden = true;
  element("clear-profile").hidden = true;
  profileError(null);
}

function protocolSettings() {
  if (!checked("enable-protocol")) return null;
  const checkedLevels = [...document.querySelectorAll('[name="supported-level"]:checked')].map(
    (item) => item.value,
  );
  return {
    response_model: optional("response-model"),
    reasoning_format: value("reasoning-format"),
    supported_inference_levels: orderedInferenceLevels(
      checkedLevels,
      profileConnection?.protocol?.supported_inference_levels,
    ),
    json_schema: checked("json-schema"),
    max_output_tokens: number("max-output-tokens"),
    max_request_bytes: number("max-request-bytes"),
    max_response_bytes: number("max-response-bytes"),
    max_attempts: number("max-attempts"),
    media: checked("enable-media")
      ? {
          vision_revision: value("vision-revision"),
          max_images: number("max-images"),
          max_image_pixels: number("max-image-pixels"),
          max_image_edge: number("max-image-edge"),
          max_video_bytes: number("max-video-bytes"),
          max_video_seconds: number("max-video-seconds"),
        }
      : null,
  };
}

function braveSettings() {
  if (value("game-mode") !== "title" || !checked("manual-brave")) return null;
  const quotaConfirmed = checked("brave-quota-confirmed");
  const contextConfirmed = checked("brave-context-confirmed");
  const storageConfirmed = checked("brave-storage-confirmed");
  return {
    api_key: optional("brave-api-key"),
    country: value("brave-country"),
    search_lang: value("brave-language"),
    result_count: number("brave-result-count"),
    quota_stop_confirmed: quotaConfirmed,
    quota_contract_reference: quotaConfirmed ? optional("brave-quota-reference") : null,
    context_generation_confirmed: contextConfirmed,
    context_contract_reference: contextConfirmed ? optional("brave-context-reference") : null,
    generated_context_persistence_allowed: storageConfirmed,
    storage_contract_reference: storageConfirmed ? optional("brave-storage-reference") : null,
  };
}

function selectionRequest() {
  const gameMode = value("game-mode");
  return {
    input_directory: value("input-directory"),
    output_directory: value("output-directory"),
    cache_directory: optional("cache-directory"),
    config_path: configPath,
    count: number("count"),
    method: document.querySelector('[name="method"]:checked').value,
    game_mode: gameMode,
    game_text: value(gameMode === "context" ? "game-context" : "game-title"),
    cache_only: checked("cache-only"),
    ffmpeg_directory: optional("ffmpeg-directory"),
    samples_per_video: optionalNumber("samples-per-video"),
    context_delta_seconds: optionalNumber("context-delta-seconds"),
    semantic_chunk_seconds: optionalNumber("semantic-chunk-seconds"),
    brave: braveSettings(),
    connection: {
      backend: value("backend"),
      base_url: value("base-url"),
      model: value("model"),
      inference_level: value("inference-level"),
      timeout_seconds: number("timeout-seconds"),
      cache_revision: value("cache-revision"),
      api_key: optional("api-key"),
      protocol: protocolSettings(),
    },
  };
}

function confirmRun(plan) {
  element("confirm-input-count").textContent = `${plan.input_count} 本`;
  element("confirm-output").textContent = plan.output_directory;
  const files = plan.input_files.map((name) => {
    const item = document.createElement("li");
    item.textContent = name;
    return item;
  });
  const fileDetails = element("confirm-files");
  fileDetails.open = false;
  fileDetails.hidden = files.length === 0;
  element("input-files").replaceChildren(...files);
  element("recovery-pending").hidden = !plan.recovery_pending;
  const transfers = element("transfers");
  transfers.replaceChildren(
    ...plan.transfers.map(({ destination, data }) => {
      const item = document.createElement("li");
      const target = document.createElement("span");
      target.className = "transfer-destination";
      target.textContent = destination;
      item.append(target, data);
      return item;
    }),
  );
  transfers.hidden = plan.transfers.length === 0;
  element("no-transfer").hidden = !transfers.hidden;
  element("transfer-condition").hidden = transfers.hidden;
  element("managed-runtime").hidden = !plan.managed_runtime;
  confirmation.returnValue = "";
  return new Promise((resolve) => {
    confirmation.addEventListener("close", () => resolve(confirmation.returnValue === "run"), {
      once: true,
    });
    confirmation.showModal();
  });
}

async function selectScreens(start) {
  if (busy || !selectionForm.reportValidity()) return;
  const protocol = element("enable-protocol");
  if (!protocol.checked) {
    protocol.closest("details").open = true;
    settingsDialog.showModal();
    profileError("選定に使うモデルの対応仕様を設定してください。");
    protocol.focus();
    return;
  }
  const invalidSetting = [
    ...settingsForm.querySelectorAll("input:invalid, select:invalid, textarea:invalid"),
  ].find((field) => value("game-mode") === "title" || !field.closest("#brave-fields"));
  if (invalidSetting) {
    const section = invalidSetting.closest("details");
    if (section) section.open = true;
    settingsDialog.showModal();
    invalidSetting.reportValidity();
    return;
  }
  const request = selectionRequest();
  setBusy(true);
  status("事前確認中", "active");
  let started = false;
  try {
    const plan = await invoke("preflight", { request });
    if (plan.recovery_pending)
      status("出力の復旧が必要です。選定の開始時に復旧を試みます。", "idle");
    else status(`事前確認完了（入力動画 ${plan.input_count} 本）`, "success");
    if (!start || !(await confirmRun(plan))) return;
    started = true;
    setBusy(true, true);
    updateProgress({ stage: "preparing" });
    showResult(
      await invoke("run_selection", { id: plan.id, progress: progressChannel() }),
      "selection",
    );
    status("選定完了", "success");
  } catch (error) {
    status(
      started ? "選定を完了できませんでした" : "事前確認に失敗しました",
      "error",
      errorText(error),
    );
  } finally {
    setBusy(false);
  }
}

async function extractFrames(event) {
  event.preventDefault();
  if (busy) return;
  const context = element("context-seconds");
  if (context.value && context.valueAsNumber <= 0) {
    context.setCustomValidity("前後の間隔には 0 より大きい秒数を入力してください。");
    context.reportValidity();
    return;
  }
  const request = {
    input_video: value("input-video"),
    output_directory: value("extraction-output"),
    at: number("at"),
    context_seconds: context.value ? context.valueAsNumber : null,
    ffmpeg_directory: optional("ffmpeg-directory"),
  };
  setBusy(true, true);
  updateProgress({ stage: "extracting" });
  try {
    showResult(
      await invoke("extract_frames", { request, progress: progressChannel() }),
      "extraction",
    );
    status("抽出完了", "success");
  } catch (error) {
    status("抽出を完了できませんでした", "error", errorText(error));
  } finally {
    setBusy(false);
  }
}

async function cancelJob() {
  cancelling = true;
  cancelButton.disabled = true;
  status("中止しています", "active");
  element("progress").removeAttribute("value");
  try {
    await invoke("cancel_job");
  } catch (error) {
    if (!busy) return;
    cancelling = false;
    cancelButton.disabled = false;
    status("中止を要求できませんでした", "error", errorText(error));
  }
}

async function displayFrame(frame, button) {
  currentThumbnail?.setAttribute("aria-pressed", "false");
  currentThumbnail = button;
  button.setAttribute("aria-pressed", "true");
  element("preview-time").textContent = formatFrameTime(frame.seconds);
  element("preview-source").textContent = frame.source;
  element("preview-reason").textContent = frame.reason;
  previewImage.hidden = true;
  previewImage.removeAttribute("src");
  previewEmpty.hidden = false;
  element("preview-placeholder").textContent = "画像を読み込み中";
  preview.setAttribute("aria-busy", "true");
  try {
    const src = await invoke("load_preview", { file: frame.file, maxEdge: 1400 });
    if (currentThumbnail !== button) return;
    previewImage.alt = `${frame.source} ${formatFrameTime(frame.seconds)}`;
    previewImage.src = src;
    await previewImage.decode();
    if (currentThumbnail !== button) return;
    previewImage.hidden = false;
    previewEmpty.hidden = true;
  } catch (error) {
    if (currentThumbnail !== button) return;
    element("preview-placeholder").textContent = `画像を表示できませんでした。${errorText(error)}`;
  } finally {
    if (currentThumbnail === button) preview.setAttribute("aria-busy", "false");
  }
}

function buildThumbnail(frame) {
  const item = document.createElement("li");
  const button = document.createElement("button");
  button.type = "button";
  button.className = "thumbnail";
  button.setAttribute("aria-pressed", "false");
  const image = document.createElement("img");
  image.alt = "";
  image.hidden = true;
  const time = document.createElement("span");
  time.className = "thumbnail-time";
  time.textContent = formatFrameTime(frame.seconds);
  button.setAttribute(
    "aria-label",
    [frame.source, time.textContent, frame.reason].filter(Boolean).join("、"),
  );
  button.append(image, time);
  button.addEventListener("click", () => {
    void displayFrame(frame, button);
  });
  item.append(button);
  return { item, button, image, frame };
}

function showResult(result, mode) {
  const frames = result.frames.map(buildThumbnail);
  if (!frames.length) throw new Error("結果に画像が含まれていません。");
  activeResult = result;
  thumbnailObserver?.disconnect();
  const info = infoFor(mode);
  element("results-heading").textContent = info.heading;
  element("preview-reason-label").textContent = info.reason;
  element("result-count").textContent = `${frames.length} 枚`;
  element("result-count").hidden = false;
  element("preview-meta").hidden = false;
  thumbnailList.replaceChildren(...frames.map(({ item }) => item));
  thumbnailList.hidden = false;
  thumbnailList.scrollLeft = 0;
  const thumbnails = new Map(frames.map((frame) => [frame.item, frame]));
  const pending = new Set();
  let loading = false;
  const observer = new IntersectionObserver(
    (entries) => {
      for (const entry of entries) {
        if (entry.isIntersecting) pending.add(entry.target);
        else pending.delete(entry.target);
      }
      void loadVisible();
    },
    { root: thumbnailList },
  );
  async function loadVisible() {
    if (loading) return;
    loading = true;
    try {
      for (const item of pending) {
        pending.delete(item);
        if (activeResult !== result) return;
        observer.unobserve(item);
        const { frame, image } = thumbnails.get(item);
        try {
          const src = await invoke("load_preview", { file: frame.file, maxEdge: 300 });
          if (activeResult !== result) return;
          image.src = src;
          image.hidden = false;
        } catch {
          image.hidden = true;
        }
      }
    } finally {
      loading = false;
    }
  }
  thumbnailObserver = observer;
  for (const { item } of frames) observer.observe(item);
  void displayFrame(frames[0].frame, frames[0].button);
}

for (const button of modeButtons)
  button.addEventListener("click", () => selectMode(button.dataset.mode));
for (const button of document.querySelectorAll("[data-pick]"))
  button.addEventListener("click", () => {
    void choosePath(button);
  });
for (const button of document.querySelectorAll("[data-settings]"))
  button.addEventListener("click", () => settingsDialog.showModal());
element("load-profile").addEventListener("click", loadProfile);
element("clear-profile").addEventListener("click", clearProfile);
settingsDialog.addEventListener("cancel", (event) => {
  if (loadingProfile) event.preventDefault();
});
element("base-url").addEventListener("change", connectionChanged);
element("backend").addEventListener("change", connectionChanged);
element("game-mode").addEventListener("change", updateGameMode);
element("enable-protocol").addEventListener("change", updateProtocolFields);
element("enable-media").addEventListener("change", updateProtocolFields);
element("brave-settings").addEventListener("change", updateBraveFields);
element("context-seconds").addEventListener("input", (event) =>
  event.currentTarget.setCustomValidity(""),
);
element("validate").addEventListener("click", () => {
  void selectScreens(false);
});
selectionForm.addEventListener("submit", (event) => {
  event.preventDefault();
  void selectScreens(true);
});
extractionForm.addEventListener("submit", extractFrames);
cancelButton.addEventListener("click", cancelJob);
openOutputButton.addEventListener("click", async () => {
  try {
    await invoke("open_output");
  } catch (error) {
    status("出力フォルダを開けませんでした", "error", errorText(error));
  }
});
updateGameMode();
if (isTauri())
  void invoke("desktop_ready")
    .then(async (paths) => {
      if (paths) {
        try {
          const { verifyDesktop } = await import("./smoke");
          await verifyDesktop(paths);
          await invoke("finish_desktop_smoke", { success: true });
        } catch {
          await invoke("finish_desktop_smoke", { success: false });
        }
      }
    })
    .catch((error) => status("アプリの初期化確認に失敗しました", "error", errorText(error)));
