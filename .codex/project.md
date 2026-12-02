# Project guidance

- Game Screen Pick is a Rust and Tauri desktop application. Its desktop entry
  point is in `src-tauri` and its selection and extraction library is at the
  repository root. Follow `docs/acceptance.md` and `CONTEXT.md` for product
  behavior and responsibility boundaries.
- Keep local configuration, API keys and generated runtime files out of Git.
  Never print secrets in logs or diagnostics.
- Use the shared `npm run check` for the Tauri application and
  `sh tests/check.sh` for the product's Rust library. The library checks require
  FFmpeg and FFprobe and use the actual fixture files. Fixed answers establish
  behavior against the test contract.
- Use the native project hook for the locked library gate, FFmpeg installation,
  artifact evidence and licenses. Use the shared Tauri packaging and verify
  the extracted application's WebView readiness on each selected platform.
- Keep the shared SemVer controller. Automatic versioning uses `package.json`,
  `src-tauri/Cargo.toml` and `src-tauri/tauri.conf.json`. The library stays
  usable as a path dependency. Preserve published CLI releases.
