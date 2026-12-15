// @vitest-environment jsdom
import { readFileSync } from "node:fs";
import { beforeEach, expect, it, vi } from "vitest";

const { check, invoke } = vi.hoisted(() => ({ check: vi.fn(), invoke: vi.fn() }));
vi.mock("@tauri-apps/api/app", () => ({ getVersion: async () => "3.4.5-rc.1" }));
vi.mock("@tauri-apps/api/core", () => ({ invoke, isTauri: () => true }));
vi.mock("@tauri-apps/plugin-updater", () => ({ check }));

let offer;
beforeEach(async () => {
  vi.resetModules();
  vi.resetAllMocks();
  const page = readFileSync("index.html", "utf8");
  document.body.innerHTML = new DOMParser().parseFromString(page, "text/html").body.innerHTML;
  Object.defineProperty(HTMLDialogElement.prototype, "showModal", {
    configurable: true,
    value() {
      this.open = true;
    },
  });
  invoke.mockImplementation(async (command) => command === "should_offer_update" || null);
  check.mockReturnValue(
    new Promise((resolve) => {
      offer = resolve;
    }),
  );
  await import("../ui/app.js");
  expect(check).toHaveBeenCalledOnce();
});

async function finishUpdateCheck() {
  offer({ rid: 7, currentVersion: "1.0.0", version: "2.0.0" });
  await vi.waitFor(() =>
    expect(invoke).toHaveBeenCalledWith("should_offer_update", expect.anything()),
  );
  return document.querySelector("#tauri-updater-title");
}

it("shows the running version in settings before and after the update check returns", async () => {
  document.querySelector("[data-settings]").click();
  const footer = document.querySelector("#settings-dialog .dialog-footer");
  expect(footer.textContent).toContain("バージョン 3.4.5-rc.1");
  expect(await finishUpdateCheck()).toBeNull();
  expect(footer.textContent).toContain("バージョン 3.4.5-rc.1");
});

it.each(["game-context", "input-video", "model"])(
  "keeps edits to %s when a startup update arrives late",
  async (id) => {
    const field = document.getElementById(id);
    if (id === "model") document.querySelector("[data-settings]").click();
    field.value = "input in progress";
    field.dispatchEvent(new Event("input", { bubbles: true }));
    expect(await finishUpdateCheck()).toBeNull();
    if (id === "model") {
      const dialog = document.getElementById("settings-dialog");
      dialog.open = false;
      dialog.dispatchEvent(new Event("close"));
      expect(document.getElementById("tauri-updater-title")).toBeNull();
    }
    expect(field.value).toBe("input in progress");
  },
);

it.each([null, "/fixtures/video.mp4"])(
  "resumes after the picker only when no path was selected (%s)",
  async (path) => {
    invoke.mockResolvedValueOnce(path);
    const picker = document.querySelector('[data-target="input-video"]');
    picker.click();
    await vi.waitFor(() => expect(picker.disabled).toBe(false));
    expect(document.getElementById("input-video").value).toBe(path ?? "");
    expect(Boolean(await finishUpdateCheck())).toBe(path === null);
  },
);
