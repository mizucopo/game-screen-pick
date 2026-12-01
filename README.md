# Game Screen Pick

ゲーム録画からブログ用の原寸 JPEG を選び、一覧画像と選定根拠の `report.json` を作る Rust＋Tauri デスクトップアプリです。録画を等間隔に確認する「画像候補評価」と、動画の区間を解析する「動画理解」があります。AI を使わずに時刻指定のフレームを抽出することもできます。

## インストール

[GitHub Releases](https://github.com/mizucopo/game-screen-pick/releases) から OS と CPU に合う ZIP を選び、空のフォルダに展開します。公開前の確認には PR の GitHub Actions artifact を使います。

| OS / CPU            | ZIP の末尾          | 起動するファイル       |
| ------------------- | ------------------- | ---------------------- |
| Windows x64         | `windows-x64.zip`   | `game-screen-pick.exe` |
| Windows ARM64       | `windows-arm64.zip` | `game-screen-pick.exe` |
| macOS Apple Silicon | `macos-arm64.zip`   | `Game Screen Pick.app` |
| Linux x86_64        | `linux-x86_64.zip`  | `game-screen-pick`     |

FFmpeg／FFprobe は別途用意し、アプリから見つからない場合は「接続設定・詳細設定」で両方があるフォルダを指定します。Windows は WebView2、Linux は WebKitGTK 4.1 が必要です。FFmpeg の要件は [設定・抽出・選定](docs/technical-reference.md#デスクトップ版) を参照してください。対応環境と配布物の検証は [配布と公開](docs/release.md) と [検証状況](docs/verification.md) に記載しています。

## 録画から画像を選ぶ

1. 入力・出力フォルダ、枚数、解析方式、ゲームの文脈を設定します。
2. 「接続設定・詳細設定」で接続先、モデル、モデルの対応仕様を入力します。手元の TOML があれば読み込めます。
3. 「事前確認」を押します。設定と入出力を確認し、通信や書き込みは行いません。
4. 「選定を開始」で送信先と対象を確認して実行します。右側の結果から画像、元動画、時刻、選定理由を確認できます。

前後のフレームを含めて特定時刻を抽出するには、「時刻指定の抽出」を開きます。詳しい手順は [設定・抽出・選定](docs/technical-reference.md#デスクトップ版) を参照してください。

旧 CLI の設定、成果物、キャッシュを引き継げます。[CLI 版と Homebrew Formula からの移行](docs/technical-reference.md#cli-版から移行する)

## 開発と検証

`npm ci` で依存を用意し、`npm run tauri -- dev` で起動します。OS ごとの開発依存は [Tauri の開発環境](https://v2.tauri.app/start/prerequisites/) を参照してください。

共通の画面・アプリの品質ゲートは `npm run check`、Rust コアの品質ゲートは `sh tests/check.sh` です。コアのテストには FFmpeg／FFprobe が必要です。合成素材と固定応答の検証範囲、および実録画・実モデルの評価手順は [検証状況](docs/verification.md) を参照してください。
