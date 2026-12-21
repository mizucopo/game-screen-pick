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
  checkSurface("body", "#results-heading");
  checkSurface(".app-bar");
  checkSurface(".inputs");
  checkSurface("#input-directory");
  const input = document.querySelector("#game-context").getBoundingClientRect();
  const start = document.querySelector("#selection-form [type=submit]").getBoundingClientRect();
  if (input.left !== start.left || input.right !== start.right) {
    throw new Error("Start button does not span the input panel");
  }
  document.querySelector(".app-bar .gui-icon").click();
  checkSurface(".gui-settings:modal", "#api-key-help");
  const version = document.querySelector(".gui-settings .gui-version");
  if (!version.getClientRects().length || version.textContent !== "v" + (await getVersion())) {
    throw new Error("Settings did not display the running application version");
  }
  document.querySelector(".gui-settings .gui-close").click();

  const request = {
    input_directory: paths.input_directory,
    output_directory: paths.preflight_output,
    count: 2,
    samples_per_video: 6,
    method: "sampled_frames",
    game_mode: "context",
    game_text: "Local desktop smoke fixture",
    cache_only: true,
    connection: {
      backend: "vllm",
      base_url: paths.base_url,
      model: "fixture-vision",
      inference_level: "none",
      timeout_seconds: 30,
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
  };
  const plan = await invoke("preflight", { request });
  if (plan.input_count !== 1 || plan.transfers.length !== 0) {
    throw new Error("Unexpected preflight result");
  }
  const confirmation = confirmRun({ ...plan, recovery_pending: true });
  checkSurface(".gui-confirm:modal", "#confirm-output");
  checkSurface("#recovery-pending:not([hidden])");
  document.querySelector(".gui-confirm [autofocus]").click();
  if (await confirmation) throw new Error("Cancelled a confirmation but selection started");

  updateProgress({ stage: "preparing", current: 1, total: 3 });
  checkSurface(".results", "#status");
  const selection = await invoke("preflight", {
    request: { ...request, output_directory: paths.selection_output, cache_only: false },
  });
  if (selection.transfers[0]?.destination !== paths.base_url) {
    throw new Error("Incorrect transfer destination");
  }
  const run = () => invoke("run_selection", { id: selection.id, progress: new Channel() });
  const result = await run();
  if (result.frames.length !== 2) throw new Error("Unexpected selection result");
  const preview = new Image();
  const load = () => invoke("load_preview", { file: result.frames[0].file, maxEdge: 300 });
  preview.src = await load();
  await preview.decode();
  if (preview.naturalWidth !== 96 || preview.naturalHeight !== 160) {
    throw new Error("Unexpected preview dimensions");
  }
  const accepted = await run().then(
    () => true,
    () => false,
  );
  if (accepted || (await load()) !== preview.src) {
    throw new Error("Replaying a selection did not preserve the existing result");
  }
  showResult(result);
  checkSurface("#preview", "#preview-placeholder", false);
  checkSurface("#preview-meta", "#preview-time");
  const thumbnail = document.querySelector('.thumbnail[aria-pressed="true"]');
  if (
    getComputedStyle(thumbnail).borderColor ===
    getComputedStyle(document.querySelector('.thumbnail[aria-pressed="false"]')).borderColor
  ) {
    throw new Error("Selected thumbnail is indistinguishable");
  }
}
