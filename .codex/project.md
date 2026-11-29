# Project guidance

- This application is the `game-screen-pick` Rust CLI. Follow
  `docs/acceptance.md` and `CONTEXT.md` for product behavior and responsibility
  boundaries. Unimplemented selection and publication paths must fail clearly.
- Keep local configuration and generated runtime files out of Git. Configuration
  may contain API keys; never print those values in logs or diagnostics.
- Run the single quality gate with `sh tests/check.sh`. Cargo tests include the
  real input fixture checks and product extraction tests; fixture verification
  alone does not verify extraction, selection, cache, or live AI quality.
- Install FFmpeg and ffprobe before both PR and release quality gates. Tests
  that require these commands must fail when they are absent.
- The Copier-managed release controller is shared release infrastructure. Keep
  its version source at `Cargo.toml` and its package lock entry at `Cargo.lock`.
  Version numbering remains automatic; do not hand-edit a new product version.
- Select FFmpeg, the locked product quality gate and verified distribution in
  the Copier answers. The common workflows build and smoke-test all selected
  binary archives before publication; product-owned hooks keep the media,
  license and artifact evidence requirements. Keep the shared release
  controller and prerelease numbering unchanged.
