# OS 別の導入・更新ガイド

## Homebrew（Apple Silicon Mac）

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

## GitHub Releases の配布ファイル

[GitHub Releases](https://github.com/mizucopo/game-screen-pick/releases) から OS と CPU に合うファイルを選びます。ZIP は空のフォルダに展開します。公開前の確認には PR の GitHub Actions artifact を使います。

| OS / CPU                    | 配布ファイルの末尾  | 起動するファイル       |
| --------------------------- | ------------------- | ---------------------- |
| Windows x64                 | `windows-x64.zip`   | `game-screen-pick.exe` |
| Windows ARM64               | `windows-arm64.zip` | `game-screen-pick.exe` |
| macOS 14 以降 Apple Silicon | `macos-arm64.zip`   | `Game Screen Pick.app` |
| Linux x86_64                | `linux-x86_64.zip`  | 展開した AppImage      |

Linux では ZIP を展開したフォルダで、中の AppImage に実行権限を付けて起動してください。FUSE のエラーで起動できない場合は、[AppImage 公式の対処手順](https://docs.appimage.org/user-guide/troubleshooting/fuse.html)を参照してください。

FFmpeg／FFprobe は別途用意し、アプリから見つからない場合は右上の歯車（設定）で両方があるフォルダを指定します。Windows は WebView2、Linux は WebKitGTK 4.1 が必要です。FFmpeg の要件は [設定・抽出・選定](technical-reference.md#デスクトップ版) を参照してください。対応環境と配布物の検証は [配布と公開](release.md) と [検証状況](verification.md) に記載しています。

## ZIP 版の更新

起動時の通知、または設定画面の右下にあるバージョン表示から更新を確認できます。[更新画面](tauri-updater.md#更新画面の操作)で「ダウンロード」を選び、ZIP の保存先を指定します。作業を保存してアプリを終了し、ZIP の展開とアプリの入れ替えは手動で行ってください。

## 関連文書

- [配布 ZIP の更新と保存](tauri-updater.md)
