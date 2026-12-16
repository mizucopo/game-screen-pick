// @vitest-environment jsdom
import { readFileSync } from "node:fs";
import { afterEach, beforeEach, expect, it, vi } from "vitest";

const { probe, invoke } = vi.hoisted(() => ({ probe: vi.fn(), invoke: vi.fn() }));
vi.mock("@tauri-apps/api/app", () => ({ getVersion: async () => "3.1.0" }));
vi.mock("@tauri-apps/api/core", () => ({ invoke, isTauri: () => true, Channel: class {} }));
vi.mock("../../src/lib/updater", () => ({ startUpdater: vi.fn() }));

const element = (id) => document.getElementById(id);
const page = readFileSync("index.html", "utf8");
const supported = { available: true, reason: "VideoToolbox" };

async function start() {
  vi.resetModules();
  document.body.innerHTML = new DOMParser().parseFromString(page, "text/html").body.innerHTML;
  await import("../../ui/app.js");
  return element("gpu-assistance");
}

function fillSelection() {
  element("input-directory").value = "/input";
  element("output-directory").value = "/output";
  element("game-context").value = "game";
  element("model").value = "model";
  element("inference-level").value = "none";
  element("enable-protocol").click();
}

beforeEach(() => {
  vi.resetAllMocks();
  localStorage.clear();
  invoke.mockImplementation(async (command, args) => {
    if (command === "probe_gpu_assistance") return probe(args.ffmpegDirectory);
    if (command === "preflight") return { input_count: 1, transfers: [], input_files: [] };
    if (command === "choose_path") return "/other";
    return null;
  });
  probe.mockResolvedValue(supported);
});

afterEach(() => vi.unstubAllGlobals());

it("uses CPU during detection, and preflight never starts another probe", async () => {
  const check = Promise.withResolvers();
  probe.mockReturnValue(check.promise);
  const toggle = await start();
  fillSelection();
  element("validate").click();
  expect(invoke).toHaveBeenCalledWith("preflight", {
    request: expect.objectContaining({ gpu_assistance: false }),
  });
  check.resolve(supported);
  await vi.waitFor(() => expect(toggle.checked).toBe(true));
  expect(element("gpu-state").textContent).toContain("VideoToolbox");
  element("validate").click();
  expect(invoke).toHaveBeenLastCalledWith("preflight", {
    request: expect.objectContaining({ gpu_assistance: true }),
  });
  expect(probe).toHaveBeenCalledOnce();
});

it("keeps both manual choices across restarts and only redetects after reset", async () => {
  const initial = await start();
  expect(initial.checked).toBe(true);
  initial.click();
  const off = await start();
  expect(off.checked).toBe(false);
  off.click();
  probe.mockRejectedValueOnce(new Error("driver unavailable"));
  expect((await start()).checked).toBe(true);
  expect(probe).toHaveBeenCalledOnce();
  element("reset-gpu").click();
  await vi.waitFor(() => expect(element("gpu-state").textContent).toContain("オフ"));
  expect(element("gpu-assistance").checked).toBe(false);
  expect((await start()).checked).toBe(true);
});

it("invalidates a stale probe without auto-starting the selected FFmpeg", async () => {
  const check = Promise.withResolvers();
  probe.mockReturnValueOnce(check.promise);
  const toggle = await start();
  element("ffmpeg-directory").value = "/partial";
  element("ffmpeg-directory").dispatchEvent(new Event("input"));
  document.querySelector('[data-target="ffmpeg-directory"]').click();
  await vi.waitFor(() => expect(element("ffmpeg-directory").value).toBe("/other"));
  expect(probe).toHaveBeenCalledOnce();
  probe.mockResolvedValueOnce({ available: false, reason: "非対応" });
  element("reset-gpu").click();
  expect(probe).toHaveBeenLastCalledWith("/other");
  check.resolve(supported);
  await vi.waitFor(() => expect(element("gpu-state").textContent).toContain("非対応"));
  expect(toggle.checked).toBe(false);
});

it("shows CPU fallback without changing the saved choice or affecting time extraction", async () => {
  const toggle = await start();
  toggle.click();
  toggle.click();
  fillSelection();
  vi.stubGlobal(
    "IntersectionObserver",
    class {
      observe() {}
      disconnect() {}
    },
  );
  const dialog = element("confirmation-dialog");
  dialog.showModal = () => {
    dialog.returnValue = "run";
    dialog.dispatchEvent(new Event("close"));
  };
  const frames = [{ file: "1.jpg", source: "1.mp4", reason: "sample", seconds: 0 }];
  const gpu_status = "CPU（非対応の形式）";
  invoke.mockResolvedValueOnce({ input_count: 1, transfers: [], input_files: [] });
  invoke.mockResolvedValueOnce({ frames, gpu_status });
  element("selection-form").requestSubmit();
  await vi.waitFor(() => expect(element("gpu-status").hidden).toBe(false));
  expect(element("gpu-status").textContent).toBe(gpu_status);
  expect(toggle.checked).toBe(true);
  element("input-video").value = "/video.mp4";
  element("extraction-output").value = "/extracted";
  invoke.mockResolvedValueOnce({ frames });
  element("extraction-form").requestSubmit();
  expect(invoke.mock.lastCall[1].request).not.toHaveProperty("gpu_assistance");
  await vi.waitFor(() => expect(element("gpu-status").hidden).toBe(true));
  expect((await start()).checked).toBe(true);
  expect(probe).toHaveBeenCalledOnce();
});
