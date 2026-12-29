# Game Screen Pick

ゲーム録画からブログ用の原寸 JPEG、一覧画像と選定根拠の `report.json` を作る Rust＋Tauri デスクトップアプリです。録画を等間隔に確認する「画像候補評価」と、動画の区間を解析する「動画理解」があります。

![Game Screen Pick の実装画面。左側にフォルダ・解析条件、右側に選定結果を表示します。](docs/images/main-window.png)

初期状態の実装画面をローカルのブラウザプレビューで撮影しています。

## インストール

Apple Silicon Mac（macOS 14 Sonoma 以降）は Homebrew で導入できます。

```sh
brew tap mizucopo/tap
brew install --cask mizucopo/tap/game-screen-pick
```

[GitHub Releases](https://github.com/mizucopo/game-screen-pick/releases/latest) では Windows x64／ARM64、macOS Apple Silicon、Linux x86_64 の ZIP を配布します。GUI には FFmpeg と FFprobe が必要です（Homebrew 版では同時に導入）。OS ごとの前提、展開・起動と更新の手順は OS 別の導入・更新ガイドを参照してください。

## 録画から画像を選ぶ

1. 入力・出力フォルダ、枚数、解析方式、ゲームの文脈を設定します。
2. 右上の歯車（設定）で接続先、モデル、推論レベル、モデルの対応仕様を入力します。
3. 「選定を開始」を押すと設定と入出力が検査されます。録画の一覧、送信先と送信内容を確認し、「この条件で開始」を押します。
4. 右側の結果から画像、元動画、時刻、選定理由を確認できます。

設定は自動保存されます。AI・Brave の API キーは保存せず、必要に応じて再入力してください。詳しい操作と設定の仕様は設定・抽出・選定ガイドを参照してください。

## ドキュメント

- [OS 別の導入・更新ガイド](docs/installation.md)
- [設定・抽出・選定ガイド](docs/technical-reference.md)
- [アプリの仕組み](docs/architecture.md)
- [開発環境と品質チェック](docs/development.md)
- [変更管理とリリース](docs/change-management.md)
- [MIT ライセンス](LICENSE)
