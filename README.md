# Game Screen Pick

ゲーム録画からブログ用の原寸 JPEG を選び、一覧画像と選定根拠の `report.json` を作る Rust＋Tauri デスクトップアプリです。録画を等間隔に確認する「画像候補評価」と、動画の区間を解析する「動画理解」があります。

## インストール

### Homebrew（Apple Silicon Mac）

macOS 14 Sonoma 以降で、Tap に登録された GUI 版をインストールできます。初回は Tap を追加します。

```sh
brew tap mizucopo/tap
brew install --cask mizucopo/tap/game-screen-pick
```

Homebrew に信頼の設定を求められた場合は、配布元を確認し、表示された `brew trust` の案内に従ってください。

アプリケーションフォルダの `Game Screen Pick.app` を開きます。配布版はアドホック署名です。macOS が起動を止めた場合は、配布元を確認してから [Apple の案内](https://support.apple.com/ja-jp/102445)に従ってください。

FFmpeg と FFprobe は Cask の依存でインストールされます。アプリが見つけられない場合は、右上の歯車（設定）の「ffmpeg／ffprobe のフォルダ」に `brew --prefix` が返すパスの下の `bin` を指定してください。

更新する場合はアプリを終了してから実行します。

```sh
brew update
brew upgrade --cask mizucopo/tap/game-screen-pick
```

### GitHub Releases の配布ファイル

[GitHub Releases](https://github.com/mizucopo/game-screen-pick/releases) から OS と CPU に合うファイルを選びます。ZIP は空のフォルダに展開します。公開前の確認には PR の GitHub Actions artifact を使います。

| OS / CPU                    | 配布ファイルの末尾  | 起動するファイル       |
| --------------------------- | ------------------- | ---------------------- |
| Windows x64                 | `windows-x64.zip`   | `game-screen-pick.exe` |
| Windows ARM64               | `windows-arm64.zip` | `game-screen-pick.exe` |
| macOS 14 以降 Apple Silicon | `macos-arm64.zip`   | `Game Screen Pick.app` |
| Linux x86_64                | `linux-x86_64.zip`  | 展開した AppImage      |

Linux では ZIP を展開したフォルダで、中の AppImage に実行権限を付けて起動してください。FUSE のエラーで起動できない場合は、[AppImage 公式の対処手順](https://docs.appimage.org/user-guide/troubleshooting/fuse.html)を参照してください。

FFmpeg／FFprobe は別途用意し、アプリから見つからない場合は右上の歯車（設定）で両方があるフォルダを指定します。Windows は WebView2、Linux は WebKitGTK 4.1 が必要です。FFmpeg の要件は [設定・抽出・選定](docs/technical-reference.md#デスクトップ版) を参照してください。対応環境と配布物の検証は [配布と公開](docs/release.md) と [検証状況](docs/verification.md) に記載しています。

### ZIP 版の更新

起動時の通知、または設定画面の右下にあるバージョン表示から更新を確認できます。[更新画面](docs/tauri-updater.md#更新画面の操作)で「ダウンロード」を選び、ZIP の保存先を指定します。作業を保存してアプリを終了し、ZIP の展開とアプリの入れ替えは手動で行ってください。

## 録画から画像を選ぶ

1. 入力・出力フォルダ、枚数、解析方式、ゲームの文脈を設定します。
2. 右上の歯車（設定）で接続先、モデル、推論レベル、モデルの対応仕様を入力します。
3. 「選定を開始」を押すと設定と入出力が検査されます。録画の一覧、送信先と送信内容を確認し、「この条件で開始」を押します。
4. 右側の結果から画像、元動画、時刻、選定理由を確認できます。

設定は自動保存されます。AI・Brave の API キーは設定画面で入力し、アプリを閉じた後は必要に応じて再入力してください。詳しい手順は [設定・抽出・選定](docs/technical-reference.md#デスクトップ版) を参照してください。

## 開発と検証

`npm ci` で依存を用意し、`npm run tauri -- dev` で起動します。OS ごとの開発依存は [Tauri の開発環境](https://v2.tauri.app/start/prerequisites/) を参照してください。

共通の画面・アプリの品質ゲートは `npm run check`、Rust コアの品質ゲートは `sh tests/check.sh` です。コアのテストには FFmpeg／FFprobe が必要です。合成素材と固定応答の検証範囲、および実録画・実モデルの評価手順は [検証状況](docs/verification.md) を参照してください。

ルートの Rust ライブラリでは、[時刻を指定してフレームを抽出](docs/technical-reference.md#時刻を指定して抽出する)できます。別プロジェクトから利用する場合は、パス依存 `game-screen-pick` に `package = "game-screen-pick-core"` を指定してください。Rust コードでは `game_screen_pick` を使います。
