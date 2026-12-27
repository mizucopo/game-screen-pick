const storageKey = "game-screen-pick.settings.v1";

function safeEndpoint(value: string): string {
  // Intermediate edits can contain credentials even before Rust validates the URL.
  try {
    const url = new URL(value);
    if (
      /^https?:$/.test(url.protocol) &&
      !url.username &&
      !url.password &&
      !url.search &&
      !url.hash
    )
      return value;
  } catch {
    // Keep the field empty on restart until the user supplies a valid endpoint.
  }
  return "";
}

export function bindSettings(settings: HTMLElement, onError: (message: string) => void) {
  // Only ordinary settings participate. API keys are session-only, and the GPU
  // switch has its own three-state preference (automatic / on / off).
  const controls = Array.from(
    settings.querySelectorAll<HTMLInputElement | HTMLSelectElement>(
      'input:not([type="password"], #gpu-assistance), select',
    ),
  );
  const name = (field: HTMLInputElement | HTMLSelectElement) =>
    field.id || field.name + "." + field.value;
  try {
    const saved = JSON.parse(localStorage.getItem(storageKey) ?? "{}") as Record<string, unknown>;
    for (const field of controls) {
      const value = saved[name(field)];
      if (field instanceof HTMLInputElement && field.type === "checkbox") {
        if (typeof value === "boolean") field.checked = value;
      } else if (typeof value === "string") {
        if (
          field instanceof HTMLSelectElement &&
          !Array.from(field.options).some((option) => option.value === value)
        )
          continue;
        field.value = field.type === "url" ? safeEndpoint(value) : value;
      }
    }
  } catch {
    onError("設定を読み込めませんでした。入力内容を確認してください。");
  }

  // Invalid intermediate edits must not replace a previously saved limit,
  // including when the user changes a different setting.
  const cacheLimit = settings.querySelector<HTMLInputElement>("#cache-limit-gib")!;
  if (!cacheLimit.validity.valid) cacheLimit.value = cacheLimit.defaultValue;
  const values: Record<string, string | boolean> = { [cacheLimit.id]: cacheLimit.value };
  settings.addEventListener("input", (event) => {
    if (!controls.some((field) => event.target === field)) return;
    for (const field of controls) {
      if (field === cacheLimit && !field.validity.valid) continue;
      values[name(field)] =
        field instanceof HTMLInputElement && field.type === "checkbox"
          ? field.checked
          : field.type === "url"
            ? safeEndpoint(field.value)
            : field.value;
    }
    try {
      localStorage.setItem(storageKey, JSON.stringify(values));
    } catch {
      onError("設定を保存できませんでした。今回だけ変更を適用します。");
    }
  });
}
