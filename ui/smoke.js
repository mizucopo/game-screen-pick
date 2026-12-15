import { getVersion } from "@tauri-apps/api/app";
import { Channel, invoke } from "@tauri-apps/api/core";

function luminance(color) {
  const [r, g, b] = color.match(/\d+/g).map((channel) => {
    const value = Number(channel) / 255;
    return value <= 0.04045 ? value / 12.92 : ((value + 0.055) / 1.055) ** 2.4;
  });
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

function checkSurface(selector, text = selector, light = true) {
  const background = luminance(getComputedStyle(document.querySelector(selector)).backgroundColor);
  const foreground = luminance(getComputedStyle(document.querySelector(text)).color);
  const contrast =
    (Math.max(background, foreground) + 0.05) / (Math.min(background, foreground) + 0.05);
  if ((light ? background < 0.8 : background > 0.1) || contrast < 4.5) {
    throw new Error(`Unexpected surface or text contrast for ${selector} and ${text}`);
  }
}

// The packaged smoke fixture exercises the real IPC without any remote inference.
export async function verifyDesktop(paths, { confirmRun, updateProgress, showResult }) {
  checkSurface(":root", "#results-heading");
  checkSurface(".app-bar");
  checkSurface(".settings");
  checkSurface("#input-directory");
  checkSurface("#preview", "#preview-placeholder", false);
  document.querySelector("[data-settings]").click();
  checkSurface("#settings-dialog:modal", "#api-key-help");
  const version = document.querySelector("#settings-dialog #app-version");
  if (
    !version.getClientRects().length ||
    version.textContent !== `バージョン ${await getVersion()}`
  ) {
    throw new Error("Settings did not display the running application version");
  }
  document.querySelector("#settings-dialog").close();

  const plan = await invoke("preflight", {
    request: {
      input_directory: paths.input_directory,
      output_directory: paths.selection_output,
      count: 1,
      method: "sampled_frames",
      game_mode: "context",
      game_text: "Local desktop smoke fixture",
      cache_only: true,
      connection: {
        backend: "vllm",
        base_url: "http://127.0.0.1:9/v1",
        model: "smoke-fixture",
        inference_level: "none",
        timeout_seconds: 1,
        cache_revision: "fixture",
        protocol: {
          reasoning_format: "reasoning_effort",
          supported_inference_levels: ["none"],
          json_schema: false,
          max_output_tokens: 2048,
          max_request_bytes: 16777216,
          max_response_bytes: 1048576,
          max_attempts: 1,
          media: {
            vision_revision: "fixture",
            max_images: 37,
            max_image_pixels: 32000000,
            max_image_edge: 16384,
            max_video_bytes: 0,
            max_video_seconds: 0,
          },
        },
      },
    },
  });
  if (plan.input_count !== 1 || plan.transfers.length !== 0) {
    throw new Error("Unexpected preflight result");
  }
  const confirmation = confirmRun({ ...plan, recovery_pending: true });
  checkSurface("#confirmation-dialog:modal", "#confirm-output");
  checkSurface("#recovery-pending:not([hidden])");
  document.querySelector("#confirmation-dialog").close("cancel");
  await confirmation;

  document.querySelector('[data-mode="extraction"]').click();
  checkSurface("#extraction-form:not([hidden]) #input-video");
  updateProgress({ stage: "extracting", current: 1, total: 3 });
  checkSurface(".result-footer", "#status");
  const extraction = {
    input_video: paths.input_video,
    output_directory: paths.extraction_output,
    at: 0.51,
    context_seconds: 0.25,
  };
  const result = await invoke("extract_frames", {
    request: extraction,
    progress: new Channel(),
  });
  if (result.frames.length !== 3 || result.frames[1].seconds !== 0.75) {
    throw new Error("Unexpected extraction result");
  }
  const preview = new Image();
  preview.src = await invoke("load_preview", { file: "frame.png", maxEdge: 300 });
  await preview.decode();
  if (preview.naturalWidth !== 96 || preview.naturalHeight !== 160) {
    throw new Error("Unexpected preview dimensions");
  }
  const accepted = await invoke("extract_frames", {
    request: { ...extraction, at: 0 },
    progress: new Channel(),
  }).then(
    () => true,
    () => false,
  );
  if (
    accepted ||
    (await invoke("load_preview", { file: "frame.png", maxEdge: 300 })) !== preview.src
  ) {
    throw new Error("Extraction did not preserve the existing frame");
  }
  showResult(result, "extraction");
  checkSurface("#preview-meta", "#preview-time");
  const thumbnail = document.querySelector('.thumbnail[aria-pressed="true"]');
  if (
    getComputedStyle(thumbnail).borderColor ===
    getComputedStyle(document.querySelector('.thumbnail[aria-pressed="false"]')).borderColor
  ) {
    throw new Error("Selected thumbnail is indistinguishable");
  }
}
