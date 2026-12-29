# 開発環境と品質チェック

`npm ci` で依存を用意し、`npm run tauri -- dev` で起動します。OS ごとの開発依存は [Tauri の開発環境](https://v2.tauri.app/start/prerequisites/) を参照してください。

共通の画面・アプリの品質ゲートは `npm run check`、Rust コアの品質ゲートは `sh tests/check.sh` です。コアのテストには FFmpeg／FFprobe が必要です。合成素材と固定応答の検証範囲、および実録画・実モデルの評価手順は [検証状況](verification.md) を参照してください。

ルートの Rust ライブラリでは、[時刻を指定してフレームを抽出](technical-reference.md#時刻を指定して抽出する)できます。別プロジェクトから利用する場合は、パス依存 `game-screen-pick` に `package = "game-screen-pick-core"` を指定してください。Rust コードでは `game_screen_pick` を使います。

## 関連文書

- [言語の共通設定](language-configuration.md)
  - [TypeScript と Tauri のチェック](../.codex/languages/typescript.md)
  - [Rust のセットアップ](../.codex/languages/rust.md)
- [Tauri GUI の組み込み](tauri-gui.md)
- [認証情報の保管](tauri-credentials.md)
- [ネイティブ PR 検証](native-pr-checks.md)
  - [依存関係のセキュリティ検査](security-checks.md)
- [成果物・再開・品質の検証](verification.md)
- [配布ライセンスの生成手順](../scripts/licenses/README.md)
- [検証素材の説明](../tests/fixtures/README.md)
