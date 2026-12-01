/** Preserve a legacy profile's inference level order for existing cache keys. */
export function orderedInferenceLevels(
  selected: Iterable<string>,
  imported: Iterable<string> = [],
): string[] {
  const chosen = new Set(selected);
  const order = new Set([...imported, ...chosen]);
  return [...order].filter((level) => chosen.has(level));
}

export function formatFrameTime(seconds: number): string {
  const milliseconds = Math.round(seconds * 1000);
  const units = [
    Math.floor(milliseconds / 3600000),
    Math.floor(milliseconds / 60000) % 60,
    Math.floor(milliseconds / 1000) % 60,
  ];
  const time = units.map((part) => String(part).padStart(2, "0")).join(":");
  const fraction = milliseconds % 1000;
  return fraction ? `${time}.${String(fraction).padStart(3, "0")}` : time;
}

export function redactCredentials(message: string, credentials: readonly string[]): string {
  const secrets = credentials
    .map((key) => key.trim())
    .sort((first, second) => second.length - first.length);
  return secrets.reduce(
    (text, secret) => (secret ? text.split(secret).join("[非表示]") : text),
    message,
  );
}
