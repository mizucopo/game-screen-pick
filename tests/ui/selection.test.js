// @vitest-environment jsdom
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { element, fillSelection, start } from "./desktop";

const invoke = vi.hoisted(() => vi.fn());
vi.mock("@tauri-apps/api/app", () => ({ getVersion: async () => "3.1.0" }));
vi.mock("@tauri-apps/api/core", () => ({ invoke, isTauri: () => true, Channel: class {} }));
vi.mock("../../src/lib/updater", () => ({ startUpdater: vi.fn() }));

const gear = () => document.querySelector(".app-bar .gui-icon");
const close = () => document.querySelector(".gui-close").click();
function input(id, value) {
  const field = element(id);
  field.value = value;
  field.dispatchEvent(new Event("input", { bubbles: true }));
  field.dispatchEvent(new Event("change", { bubbles: true }));
}

let job;
beforeEach(async () => {
  localStorage.clear();
  job = Promise.withResolvers();
  invoke.mockReset().mockImplementation(async (command) => {
    if (command === "preflight")
      return {
        id: 12,
        input_count: 1,
        input_files: ["game.mov"],
        output_directory: "/output",
        transfers: [{ destination: "https://ai.example", data: "候補画像" }],
      };
    if (command === "run_selection") return job.promise;
    if (command === "probe_gpu_assistance") return { available: false, reason: "CPU" };
    if (command === "choose_path") return "/tools";
    return null;
  });
  vi.stubGlobal(
    "IntersectionObserver",
    class {
      observe() {}
      disconnect() {}
    },
  );
  await start();
});

afterEach(() => {
  window.dispatchEvent(new Event("pagehide"));
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

it("checks missing settings at start and never submits a rejected request", async () => {
  fillSelection();
  element("enable-protocol").click();
  element("selection-form").requestSubmit();
  expect(document.querySelector(".gui-settings").open).toBe(true);
  expect(document.activeElement).toBe(element("enable-protocol"));
  expect(invoke).not.toHaveBeenCalledWith("preflight", expect.anything());
  element("enable-protocol").click();
  expect(element("settings-error").hidden).toBe(true);
  close();
  invoke.mockRejectedValueOnce("入力フォルダがありません");
  element("selection-form").requestSubmit();
  await vi.waitFor(() => expect(element("failure").textContent).toContain("入力フォルダ"));
  expect(document.querySelector(".gui-confirm")).toBeNull();
  expect(invoke).not.toHaveBeenCalledWith("run_selection", expect.anything());
});

it.each(["sampled_frames", "semantic_video"])(
  "confirms %s and keeps the result and form across settings",
  async (method) => {
    fillSelection();
    document.querySelector('[value="' + method + '"]').click();
    element("selection-form").requestSubmit();
    await vi.waitFor(() => expect(document.querySelector(".gui-confirm")).toBeTruthy());
    expect(invoke).toHaveBeenCalledWith("preflight", {
      request: expect.objectContaining({ method, cache_limit_gib: 16 }),
    });
    expect(element("transfers").textContent).toContain("https://ai.example");
    expect(document.activeElement.textContent).toBe("戻る");
    document.querySelector(".gui-confirm .gui-primary").click();
    await vi.waitFor(() =>
      expect(invoke).toHaveBeenCalledWith("run_selection", { id: 12, progress: expect.anything() }),
    );
    gear().click();
    expect(document.querySelector(".gui-settings").open).toBe(true);
    close();
    element("cancel-job").click();
    expect(document.activeElement.textContent).toBe("続ける");
    document.activeElement.click();
    expect(invoke).not.toHaveBeenCalledWith("cancel_job", undefined);
    job.resolve({
      frames: [{ file: "a.jpg", source: "game.mov", reason: "first", seconds: 1.25 }],
    });
    await vi.waitFor(() => expect(element("preview-source").textContent).toBe("game.mov"));
    expect(element("cache-warning").hidden).toBe(true);
    gear().click();
    input("model", "changed");
    close();
    expect(element("game-context").value).toBe("game");
    expect(document.querySelector('[name="method"]:checked').value).toBe(method);
    expect(element("preview-time").textContent).toBe("00:00:01.250");
    expect(element("open-output").disabled).toBe(false);
    expect(document.querySelector(".thumbnail").getAttribute("aria-pressed")).toBe("true");
  },
);

it("defaults legacy settings to 16 GiB and uses the restored cache limit for cache-only runs", async () => {
  localStorage.setItem("game-screen-pick.settings.v1", JSON.stringify({ "cache-only": true }));
  await start();
  expect(element("cache-limit-gib").valueAsNumber).toBe(16);
  input("cache-limit-gib", "24");
  await start();
  fillSelection();
  element("selection-form").requestSubmit();
  await vi.waitFor(() => expect(document.querySelector(".gui-confirm")).toBeTruthy());
  expect(invoke).toHaveBeenCalledWith("preflight", {
    request: expect.objectContaining({ cache_only: true, cache_limit_gib: 24 }),
  });
  document.querySelector(".gui-confirm .gui-primary").click();
  const warning = "保護中のキャッシュが上限を超えています。";
  job.resolve({
    frames: [{ file: "a.jpg", source: "game.mov", reason: "first", seconds: 1.25 }],
    cache_warning: warning,
  });
  await vi.waitFor(() => expect(element("status").textContent).toBe("選定完了"));
  expect(element("cache-warning").hidden).toBe(false);
  expect(element("cache-warning").textContent).toBe(warning);
  expect(element("open-output").disabled).toBe(false);
});

it("rejects invalid cache limits without overwriting the last valid setting", async () => {
  localStorage.setItem("game-screen-pick.settings.v1", JSON.stringify({ "cache-limit-gib": "0" }));
  await start();
  expect(element("cache-limit-gib").valueAsNumber).toBe(16);
  fillSelection();
  input("cache-limit-gib", "1");
  for (const value of ["", "-1", "0", "1.5", "17179869184"]) {
    input("cache-limit-gib", value);
    element("selection-form").requestSubmit();
    expect(document.querySelector(".gui-settings").open).toBe(true);
    expect(element("cache-limit-gib").validity.valid).toBe(false);
    expect(element("cache-limit-error").hidden).toBe(false);
    close();
  }
  expect(invoke).not.toHaveBeenCalledWith("preflight", expect.anything());
  input("model", "other");
  await start();
  expect(element("cache-limit-gib").valueAsNumber).toBe(1);
  expect(element("cache-limit-error").hidden).toBe(true);
  expect(element("model").value).toBe("other");
});

it("restores settings and dependencies on restart, without persisting keys or URL credentials", async () => {
  gear().click();
  input("base-url", "https://private:password@example.test/?token=secret");
  input("game-mode", "title");
  input("model", "model-a");
  element("enable-protocol").click();
  element("brave-quota-confirmed").click();
  input("api-key", "session-only");
  input("brave-api-key", "temporary-key");
  document.querySelector('[data-target="ffmpeg-directory"]').click();
  await vi.waitFor(() => expect(element("ffmpeg-directory").value).toBe("/tools"));
  expect(JSON.stringify(localStorage)).not.toMatch(/session-only|temporary-key|password|secret/);
  await start();
  expect(element("game-mode").value).toBe("title");
  expect(element("game-title").required).toBe(true);
  expect(element("protocol-fields").disabled).toBe(false);
  expect(element("brave-quota-reference").disabled).toBe(false);
  expect(element("model").value).toBe("model-a");
  expect(element("ffmpeg-directory").value).toBe("/tools");
  expect(element("base-url").value).toBe("");
  expect(element("api-key").value).toBe("");
  expect(element("brave-api-key").value).toBe("");
});

it("only probes on demand and drops a late success after changing the endpoint", async () => {
  gear().click();
  const probe = Promise.withResolvers();
  input("api-key", "fixture");
  const plug = element("api-key").closest(".gui-key").querySelector(".gui-icon");
  expect(invoke).not.toHaveBeenCalledWith("test_ai_connection", expect.anything());
  invoke.mockReturnValueOnce(probe.promise);
  plug.click();
  expect(invoke).toHaveBeenCalledWith("test_ai_connection", {
    connection: expect.objectContaining({ api_key: "fixture" }),
  });
  input("base-url", "http://localhost:8081/v1");
  probe.resolve(null);
  await probe.promise;
  expect(element("api-key").value).toBe("");
  expect(element("api-key-status").dataset.state).toBe("empty");
  expect(plug.disabled).toBe(true);
});

it("keeps settings open when a storage error is dismissed", () => {
  gear().click();
  vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => {
    throw new Error("storage failure");
  });
  input("model", "new");
  const notice = document.querySelector(".gui-notice");
  expect(notice.textContent).toContain("保存できません");
  expect(document.activeElement.textContent).toBe("OK");
  document.activeElement.click();
  expect(document.querySelector(".gui-settings").open).toBe(true);
  expect(element("model").value).toBe("new");
});
