# Game Screen Pick

ゲーム録画からブログ用の原寸 JPEG を選び、一覧画像と選定根拠の `report.json` を作る Rust＋Tauri デスクトップアプリです。録画を等間隔に確認する「画像候補評価」と、動画の区間を解析する「動画理解」があります。AI を使わずに時刻指定のフレームを抽出することもできます。

## インストール

### Homebrew（Apple Silicon Mac）

macOS 14 Sonoma 以降で、Tap に登録された GUI 版をインストールできます。初回は Tap を追加します。

```sh
brew tap mizucopo/tap
brew install --cask mizucopo/tap/game-screen-pick
```

Homebrew に信頼の設定を求められた場合は、配布元を確認し、表示された `brew trust` の案内に従ってください。

アプリケーションフォルダの `Game Screen Pick.app` を開きます。配布版はアドホック署名です。macOS が起動を止めた場合は、配布元を確認してから [Apple の案内](https://support.apple.com/ja-jp/102445)に従ってください。

FFmpeg と FFprobe は Cask の依存でインストールされます。アプリが見つけられない場合は、「接続設定・詳細設定」の「FFmpeg／FFprobe のフォルダ」に `brew --prefix` が返すパスの下の `bin` を指定してください。

更新する場合はアプリを終了してから実行します。

```sh
brew update
brew upgrade --cask mizucopo/tap/game-screen-pick
```

### GitHub Releases の配布ファイル

[GitHub Releases](https://github.com/mizucopo/game-screen-pick/releases) から OS と CPU に合うファイルを選びます。ZIP は空のフォルダに展開します。公開前の確認には PR の GitHub Actions artifact を使います。

| OS / CPU                    | 配布ファイルの末尾      | 起動するファイル          |
| --------------------------- | ----------------------- | ------------------------- |
| Windows x64                 | `windows-x64.zip`       | `game-screen-pick.exe`    |
| Windows ARM64               | `windows-arm64.zip`     | `game-screen-pick.exe`    |
| macOS 14 以降 Apple Silicon | `macos-arm64.zip`       | `Game Screen Pick.app`    |
| Linux x86_64                | `linux-x86_64.AppImage` | ダウンロードした AppImage |

Linux 用の AppImage は自分が書き込めるフォルダに保存します。そのフォルダで端末を開き、次の 2 行で実行権限を付けて起動します。`3.1.0` はダウンロードしたバージョンに置き換えてください。

```sh
chmod +x game-screen-pick-3.1.0-linux-x86_64.AppImage
./game-screen-pick-3.1.0-linux-x86_64.AppImage
```

FUSE のエラーで起動できない場合は、[AppImage 公式の対処手順](https://docs.appimage.org/user-guide/troubleshooting/fuse.html)を参照してください。

Linux と macOS の対応版では、起動時に安定版の更新が見つかると通知します。更新は「更新して再起動」を選択したときにだけ適用されます。フォームへの入力やファイル・フォルダの選択後は、入力内容を失わないように次回起動まで更新の案内を保留します。Windows 版は新しい ZIP を手動で入れ替えてください。

FFmpeg／FFprobe は別途用意し、アプリから見つからない場合は「接続設定・詳細設定」で両方があるフォルダを指定します。Windows は WebView2、Linux は WebKitGTK 4.1 が必要です。FFmpeg の要件は [設定・抽出・選定](docs/technical-reference.md#デスクトップ版) を参照してください。対応環境と配布物の検証は [配布と公開](docs/release.md) と [検証状況](docs/verification.md) に記載しています。

### 旧 CLI Formula からの移行

旧 CLI を残したまま GUI 版を導入できます。接続先やモデルは「接続設定・詳細設定」で入力します。録画は元の場所で使えます。成果物やキャッシュを再利用できる条件は[CLI 版からの移行手順](docs/technical-reference.md#cli-版から移行する)を参照してください。

## 録画から画像を選ぶ

1. 入力・出力フォルダ、枚数、解析方式、ゲームの文脈を設定します。
2. 「接続設定・詳細設定」で接続先、モデル、推論レベル、モデルの対応仕様を入力します。
3. 「事前確認」を押します。設定と入出力を確認し、通信や書き込みは行いません。
4. 「選定を開始」で送信先と対象を確認して実行します。右側の結果から画像、元動画、時刻、選定理由を確認できます。

前後のフレームを含めて特定時刻を抽出するには、「時刻指定の抽出」を開きます。詳しい手順は [設定・抽出・選定](docs/technical-reference.md#デスクトップ版) を参照してください。

## 開発と検証

`npm ci` で依存を用意し、`npm run tauri -- dev` で起動します。OS ごとの開発依存は [Tauri の開発環境](https://v2.tauri.app/start/prerequisites/) を参照してください。

共通の画面・アプリの品質ゲートは `npm run check`、Rust コアの品質ゲートは `sh tests/check.sh` です。コアのテストには FFmpeg／FFprobe が必要です。合成素材と固定応答の検証範囲、および実録画・実モデルの評価手順は [検証状況](docs/verification.md) を参照してください。

ルートの Rust ライブラリを別プロジェクトから利用する場合は、既存のパス依存 `game-screen-pick` に `package = "game-screen-pick-core"` を追加してください。Rust コードの `game_screen_pick` はそのまま使えます。
