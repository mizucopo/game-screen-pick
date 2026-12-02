# Crate license supplements

Keep one complete text per byte-distinct upstream license, not per crate version
or SPDX identifier. `supplements.json` maps verified crate releases to the shared
text, SHA-256, repository and source commit. Package paths are checked when listed;
`null` preserves the original simd supplement's commit-only check. Each source is
`<repository>/blob/<commit>/LICENSE`. Git keeps these texts LF-only on every
platform so their checksums remain stable.

`Nugine-simd-MIT.txt` covers uuid-simd/vsimd; `jsonschema-MIT.txt` covers
jsonschema-regex/jsonschema-value. These published crates omit their license text.
The collector prefers bundled license/notice files and fails closed for an unknown
release, mismatched provenance or missing/changed supplement. Every dependency's
attribution and full license text remain in the distribution.

Run `sh scripts/check-license-supplements.sh` to check the locked normal and build
dependencies of every configured distribution target. It prints the crate, version
and target whenever a supplement is required and exits unsuccessfully on a mismatch.

When updating a dependency:

1. Verify the downloaded crate checksum against `Cargo.lock`, then inspect its
   `.cargo_vcs_info.json`, declared license, repository and package path.
2. Read the root LICENSE at that exact upstream commit. Reuse the existing text
   only if its bytes match, including copyright notices. Otherwise add a distinct
   complete text and record its SHA-256; never shorten or rewrite legal text.
3. Add the verified version/commit mapping to `supplements.json`. For a new text,
   use a separate record with only the releases that it covers. Keep existing
   release mappings without copying text or adding per-version prose here.
4. Add the version/commit fixture in `tests/licenses.sh` and run `sh tests/check.sh`.

## Tauri 配布の補足

Tauri アプリの各ターゲットで `src-tauri/Cargo.lock` の通常依存・ビルド依存を検査します。
クレートの配布物にライセンス本文がない場合は、`supplements.json` に列挙した公開版、
コミット、パッケージディレクトリとライセンス宣言の一致を確認します。
`document` があるときは、そのコミットの `LICENSE` 以外の出典を記録します。

- `selectors-MPL-2.0.txt` は [SPDX の MPL 2.0 本文](https://github.com/spdx/license-list-data/blob/60e0de29cbcf3e83bf9d5e299972a1969516d918/text/MPL-2.0.txt)に基づきます。行末空白1文字を除いています。パッケージの宣言は [selectors のソース](https://github.com/servo/stylo/blob/34d25f741765a0bdb894f8271852e633299352d8/selectors/lib.rs) にあります。
- `objc2-upstream.txt` には [objc2 のライセンス説明](https://github.com/madsmtm/objc2/blob/7b1abfd750a2cacaea71d6a56ecfb83cb7de560b/LICENSE.md) と、元になった [rust-objc の MIT ライセンス](https://github.com/SSheldon/rust-objc/blob/c8696b0cd1932fdf1b5b22c03af86f32a934f42f/LICENSE.txt) を収録しています。複数のライセンスから選べる objc2 のクレートには MIT の選択肢を使用します。
- `libappindicator-sys` の crate metadata に repository がないため、公開版のコミットと `sys` のパスで [tauri-apps/libappindicator-rs の MIT ライセンス](https://github.com/tauri-apps/libappindicator-rs/blob/d9cfa26a20f9f1f91869d0253acd7d5adeda9999/LICENSE-MIT) を照合します。
