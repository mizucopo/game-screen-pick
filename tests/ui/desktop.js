import { readFileSync } from "node:fs";
import { vi } from "vitest";

export const element = (id) => document.getElementById(id);
const page = readFileSync("index.html", "utf8");

export async function start() {
  window.dispatchEvent(new Event("pagehide"));
  vi.resetModules();
  document.body.innerHTML = new DOMParser().parseFromString(page, "text/html").body.innerHTML;
  Object.defineProperties(HTMLDialogElement.prototype, {
    showModal: {
      configurable: true,
      value() {
        this.open = true;
        this.querySelector("[autofocus]")?.focus();
      },
    },
    close: {
      configurable: true,
      value() {
        if (!this.open) return;
        this.open = false;
        queueMicrotask(() => this.dispatchEvent(new Event("close")));
      },
    },
  });
  await import("../../ui/app.js");
  return element("gpu-assistance");
}

export function fillSelection() {
  element("input-directory").value = "/input";
  element("output-directory").value = "/output";
  element("game-context").value = "game";
  element("model").value = "model";
  element("inference-level").value = "none";
  if (!element("enable-protocol").checked) element("enable-protocol").click();
}
