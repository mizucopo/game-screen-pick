// @vitest-environment jsdom
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { element, fillSelection, start } from "./ui/desktop";

const invoke = vi.hoisted(() => vi.fn());
vi.mock("@tauri-apps/api/app", () => ({ getVersion: async () => "3.4.5-rc.1" }));
vi.mock("@tauri-apps/api/core", async (importOriginal) => ({
  ...(await importOriginal()),
  invoke,
  isTauri: () => true,
  Resource: class {
    async close() {}
  },
}));

const gear = () => document.querySelector(".app-bar .gui-icon");
const settings = () => document.querySelector(".gui-settings");
const version = () => document.querySelector(".gui-version button");
const offer = { rid: 7, currentVersion: "3.4.5-rc.1", version: "4.0.0", skipped: false };
let pending;
beforeEach(async () => {
  localStorage.clear();
  pending = Promise.withResolvers();
  invoke.mockReset().mockImplementation(async (command) => {
    if (command === "check_update") return pending.promise;
    if (command === "preflight")
      return { id: 8, input_count: 1, transfers: [], input_files: ["one.mp4"] };
    return null;
  });
  await start();
});
afterEach(() => window.dispatchEvent(new Event("pagehide")));

it("checks manually from the version badge and closes only the update above settings", async () => {
  gear().click();
  expect(version().textContent).toBe("v3.4.5-rc.1");
  version().click();
  pending.resolve({ ...offer, skipped: true });
  await vi.waitFor(() => expect(document.querySelector("#app-update-dialog")?.open).toBe(true));
  expect(invoke.mock.calls.filter(([command]) => command === "check_update")).toHaveLength(1);
  expect(document.activeElement.textContent).toBe("あとで");
  document.activeElement.dispatchEvent(
    new KeyboardEvent("keydown", { key: "Escape", bubbles: true, cancelable: true }),
  );
  expect(document.querySelector("#app-update-dialog")).toBeNull();
  expect(settings().open).toBe(true);
  expect(invoke).not.toHaveBeenCalledWith("download_update", expect.anything());
});

it("defers a late offer until the selection confirmation closes and preserves inputs", async () => {
  fillSelection();
  element("selection-form").requestSubmit();
  await vi.waitFor(() => expect(document.querySelector(".gui-confirm")?.open).toBe(true));
  pending.resolve(offer);
  await new Promise((resolve) => setTimeout(resolve, 0));
  expect(document.querySelector("#app-update-dialog")).toBeNull();
  document.querySelector(".gui-confirm [autofocus]").click();
  await vi.waitFor(() => expect(document.querySelector("#app-update-dialog")?.open).toBe(true));
  expect(element("game-context").value).toBe("game");
  expect(invoke).not.toHaveBeenCalledWith("run_selection", expect.anything());
});

it("waits for the folder picker and keeps the chosen path when dismissed", async () => {
  const picked = Promise.withResolvers();
  invoke.mockReturnValueOnce(picked.promise);
  document.querySelector('[data-target="input-directory"]').click();
  pending.resolve(offer);
  await new Promise((resolve) => setTimeout(resolve, 0));
  expect(document.querySelector("#app-update-dialog")).toBeNull();
  picked.resolve("/movies");
  await vi.waitFor(() => expect(document.querySelector("#app-update-dialog")?.open).toBe(true));
  document.querySelector("#app-update-dialog [autofocus]").click();
  expect(element("input-directory").value).toBe("/movies");
});
