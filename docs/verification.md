# 成果物・再開・品質の検証

固定応答と合成動画で、Rust の選定処理、画像と出典の対応、障害からの再開を検証する。
実モデルの理解能力、実録画の選定品質、Brave の適用契約と実接続、Human Review は、それぞれ実施した結果を記録する。現時点では未実施である。

## 自動検証

```sh
sh tests/check.sh
```

FFmpeg、FFprobe、jq、配布検証用の Python 3.11 以降を用意する。CI も同じ Rust コアの品質ゲートで固定応答と合成動画の E2E を実行する。
デスクトップ画面と Tauri 側の品質ゲートは `npm ci` の後に `npm run check` を実行する。
独立した入力 recipe と承認 tuple を使い、通常テストで再生成しない。
`tests/workflow.rs` は型付き依頼を一時ファイルに書き、テスト子プロセスの標準入力に渡す。作業フォルダと外部ツールの検索パスを実行ごとに指定する。

| 要件                                                     | 検証                                                                                                                                                                                                                                                                                                                           |
| -------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| 両方式 × 単一／複数動画 × 直接／生成 context             | `tests/workflow.rs` の `workflow_evidence_matrix_checks_pixels_labels_events_and_zero_call_warm`。8 通りの cold／warm。生成は固定2検索の loopback mock。                                                                                                                                                                       |
| 原寸、source、実 PTS、向き、rank、理由、event            | `tests/support/evidence.rs` の独立 recipe と画素照合。画像要求の sheet・label・前後順と semantic chunk の全 frame を照合してから応答する。成果物画像は JPEG 誤差を許容し、report から再構成した sheet と照合する。renderer 自体のラベル・配置・日本語は `tests/contact_sheet.rs` が別に検証する。                              |
| 複数映像 track と回転                                    | `workflow_rotated_multitrack_artifacts_keep_full_resolution_display_orientation`。最小 index の映像が 96×160 の表示向きで画像・動画要求・成果物に対応する。入力の全 PTS は `tests/fixture_inputs.rs`、start offset／VFR は `tests/media.rs` が検証する。                                                                       |
| cold と途中再開の同一性                                  | `workflow_resume_reuses_committed_media_and_context_and_matches_clean_cold`。8通りで最初の batch／chunk 成功後に HTTP 401 を返し、完了済み媒体評価と生成 context を再利用。再開後の画像・sheet・report は同じ接続先・入力・条件の clean cold と byte 一致。これは回復可能な HTTP 失敗の再開であり、SIGINT 実験とは区別する。   |
| 全 hit の外部操作0、入力追加／移動／枚数変更、破損 cache | warm は FFmpeg／FFprobe を含まない PATH とキャッシュのみの依頼で確認。`tests/cached_run.rs`、`tests/run_workflow_reuse.rs` は必要 checkpoint のみの再計算、出力が正常なときの未使用 checkpoint 非走査、cache 全消失後の正常出力再利用を検証する。                                                                              |
| 誤画像／時刻／label、不完全出力                          | `evidence_rejects_wrong_pixels_times_labels_and_incomplete_artifacts` は前後画素交換、要求 metadata の誤時刻、report のsource／時刻／rank／scene改変、出力画像交換・欠損を拒否する。製品の所有権拒否は `tests/output.rs`、`tests/cached_run.rs` が別に確認する。                                                               |
| 不足、FFmpeg／HTTP／schema 失敗                          | `workflow_shortage_http_and_schema_failures_preserve_previous_complete_output`、`workflow_ffmpeg_failure_preserves_previous_complete_output_without_inference`。不足理由、有限attempt、以前の正常出力の byte 保持、秘密非出力を確認。                                                                                          |
| disk／公開／cleanup／中断                                | `src/output.rs` の staging・rename・journal recovery・部分 cleanup の負例、`tests/runtime.rs` の所有session・停止失敗、`tests/http_cancellation.rs` の HTTP 待ち受けの中断と、`tests/workflow.rs` の Unix テスト子プロセスへの SIGINT・終了コード 130 を確認する。                                                             |
| Windows 固有の保護と中断                                 | `tests/cache.rs`／`tests/native_validation.rs`／`src/output.rs` の File ID・変更検出・cross-process lock・case別名・junction/reparse・既存出力保持、`tests/media.rs`／`tests/runtime_windows.rs` のJob Object・子孫終了・HTTP中断・hung stop・無関係process保持を検証する。Windows x64／ARM64 のネイティブ runner で確認する。 |
| 時刻指定の抽出と未所有出力の保護                         | `extraction_matches_fixture_and_selection_keeps_unowned_output` では、合成録画から前・中央・後のフレームを抽出して、画素、元動画名、実時刻を照合する。選定で未所有ファイルの保持を確認する。                                                                                                                                   |
| 事前確認と旧版からの移行                                 | `desktop_preflight_and_cache_only_preserve_legacy_owned_output` が、設定ファイルの指定拒否、事前確認の認証情報の非出力・無通信・無書き込み、確認後に追加された録画の拒否、旧版と互換の完成成果物の再利用、プレビュー画像の差し替え検出を確認する。                                                                             |
| 台本の時間分散 guard                                     | ソース checkout の `tests/fixtures/README.md` の固定 tuple を `fixture_contract.jq` が検査。candidate・eventの同時時刻縮小、source交換、context変更、ID取り違えの負例を拒否する。                                                                                                                                              |

合成素材だけを手元へ保存するには、未作成の保存先を引数で渡す。テストごとの出力は一時フォルダに集め、検証が成功したら指定先に移動する。
配布物を検証する場合は、`BUILD-INFO.txt` に記録されたソース commit をチェックアウトする。

```sh
sh tests/check.sh /absolute/path/to/new-synthetic-qa
```

既存の名前を引き継ぐ `cli-*` ディレクトリには 8 通りの JPEG・sheet・report・cold/warm の計測を保存する。
`resume-*` には再開の計測と外部呼出数を保存する。
公開用にはこの合成証拠のみを使用する。利用者の config、録画、cache、実モデル request／response をコピーしない。
既存の `cached-*` 証拠も合成素材だけである。GUIで sheet を開いても実録画の Human Review 完了とはしない。

## 候補画像の GPU 支援

macOS 27.0 の Mac mini、FFmpeg 9.1、Rust の release ビルドで測定。両端を含む等間隔の 12 枚を原寸 RGB PNG として取得した。
FFprobe による全フレームの時刻調査後から一時ファイルの保存完了までを測り、3 回の中央値を示す。GPU 支援には素材ごとの形式確認と先頭 3 枚の CPU／GPU 比較も含む。AI 評価や最終画像の出力時間は含まない。

| 入力（3840×2160、H.264）                                                             | 従来の CPU | GPU 支援（VideoToolbox） |
| ------------------------------------------------------------------------------------ | ---------: | -----------------------: |
| 合成動画（移動するテストパターンと固定表示、30 fps、6 秒）                           |   8.726 秒 |                 2.913 秒 |
| [NASA JWST Launch 4K](https://www.testingfile.com/video/mp4)（60 fps、602 フレーム） |  15.511 秒 |                 8.472 秒 |

全試行で要求時刻・実時刻・寸法・PNG の SHA-256 が一致した。合成動画の別計測では 6 枚の一括抽出が CPU で 0.537 秒、VideoToolbox で 1.030 秒だった。従来版は 1 枚ずつ抽出するため、表の差には一括処理の効果も含まれる。
Windows の RTX 5090（NVDEC）、D3D11VA、Linux の VA-API、GPU を他のアプリと共有したときの速度は未測定。実録画の選定品質の検証も別途必要。

同じ比較を行うには、利用可能なローカル素材のパスを標準入力から 1 行で渡す。出力に表示される実際の処理方式を確認し、CPU に切り替わった試行を GPU の実測値に含めない。

```sh
printf '%s\n' '/path/to/recording.mp4' | cargo test --locked --release --lib media::gpu::tests::compare_extraction -- --ignored --nocapture
```

自動判定用の `assets/gpu-probe.mp4` は 3 フレームのカラーバー。配布時にエンコーダーを要求しないよう、次のコマンドで事前に生成して組み込んだ。

```sh
ffmpeg -f lavfi -i 'smptebars=size=320x180:rate=30' -frames:v 3 -c:v libx264 -bf 0 -pix_fmt yuv420p -bsf:v filter_units=remove_types=6 -fflags +bitexact -flags:v +bitexact -n assets/gpu-probe.mp4
```

## GUI と配布の検証

PR のネイティブ検証とリリースには共通の Tauri 配布構成を使う。macOS Apple Silicon、Windows x64／ARM64、Linux x86_64 の各ネイティブ runner が配布物と SHA-256 を生成して検証する。[repo-template #285](https://github.com/mizucopo/repo-template/pull/285)

製品フック `scripts/native-pr-hook.sh` が FFmpeg／FFprobe の準備、ライセンスの確認、`sh tests/check.sh`、Windows ARM64 の終了・中断回帰の再検証を行う。
Windows 向けプロセス試験用プログラムは、各テストバイナリで初回の使用前に一度だけビルドする。
Windows では通常の並列テストで、起動待ちとキャンセル通知後の抽出時間を分けて記録し、合計の制限も確認する。ARM64 ではさらに `runtime_windows` を単独で逐次実行し、メディア中断試験を単独で3回繰り返す。
共通ワークフローが配布 ZIP を展開し、`tests/gui-smoke.sh` に対象、起動するファイル、配布 ZIP を渡す。Linux では ZIP 内の AppImage から ELF を取り出して検査し、AppImage 自体を起動する。Windows と macOS では展開した実行ファイルを検査して起動する。
製品スモークが `BUILD-INFO.txt` のソースと対象、同梱ライセンス、実行ファイルのアーキテクチャ・依存を検査する。
配布物の SHA-256 を記録し、各 runner でアプリを起動し、WebView から設定画面、読み取り専用の入力チェック、固定応答のローカルサーバーを使った画像選定とプレビューを確認する。回転情報を持つ合成動画から選定した JPEG とプレビューの寸法を照合する。[配布と公開](release.md)

開発環境には OS に応じて Xcode Command Line Tools、MSVC と WebView2、または WebKitGTK 4.1 などを用意する。[Tauri の開発環境](https://v2.tauri.app/start/prerequisites/)
リポジトリのルートから開発版の画面を起動できる。

```sh
npm ci
npm run tauri -- dev
```

切り替え版の結果は [PR #447 のチェック](https://github.com/mizucopo/game-screen-pick/pull/447/checks) に記録する。対象コミットの `Tauri Quality Checks` を開き、4 対象それぞれの ZIP 作成と `Smoke test … distribution ZIP` の成功を確認する。

[デスクトップ版の使い方](technical-reference.md#デスクトップ版) に沿って次を確認する。

- 入力・出力フォルダを OS のダイアログで選べる。「選定を開始」で不正な設定または出力先を指摘し、通信や書き込みが発生しない。
- 選定の確認画面に送信先と対象が表示される。キャンセルで処理が始まらず、開始後には進捗と失敗理由が確認できる。
- 合成録画と固定応答で選定し、画像、元動画名、時刻、選定理由が実際のファイルやレポートと一致する。出力フォルダを開ける。
- 歯車から設定を開き、× と Esc で閉じて入力・結果を維持できる。設定が再起動後も復元され、右下のバージョンから更新を確認できる。
- 旧 CLI と同じ条件を画面で入力し、既存の成果物・キャッシュを使って、再開・完成結果の再利用と、編集済み出力の拒否を確認する。

## 計測の意味

成功した選定処理は `RunOutcome.metrics` に計測値を返し、テスト子プロセスが `metrics: {JSON}` として stderr に記録する。
計測値を成果物の report から分離し、cold／warm／再開の成果物同一性を維持する。
`elapsed_seconds` と `cache.elapsed_seconds` は `Session::prepare` 以降の累積時間。
`stage_seconds` の範囲は次の通りで、工程合計は elapsed の完全な内訳ではない。

| field                 | 範囲                                                                                                                                                                                            |
| --------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `extraction`          | FFmpeg の候補・前後・chunk・最終原寸 frame 抽出。                                                                                                                                               |
| `machine_quality`     | 候補画像のdecodeと機械的品質評価。                                                                                                                                                              |
| `inference_callbacks` | assessment／semantic／context callback の wall time。HTTP retry、検索、runtime準備やcallback内の再検証を含み得るため、純粋なモデル推論時間ではない。                                            |
| `cache_verification`  | 入力metadata／identity／hash（identity index書込を含む）、checkpoint／domain、assessment-key媒体hash、preflight／staged／公開済み／復旧時の出力所有権確認。通常checkpoint書込・公開copyは除く。 |
| `media_probe`         | 実FFprobe呼出。cache lookupを除く。                                                                                                                                                             |

callback内で検証する場合は計測区間が重なることがある。通常warmでは extraction・machine_quality・inference_callbacks・media_probe は0。
bytes、input hash、probe、assessment／semantic／context callback数も記録する。mock server側の AI／検索呼出数と設定なしruntimeの0件を合成QA計測に併記する。

`peak_memory` は macOS／Linux の `getrusage(RUSAGE_SELF)` による当該process生存期間の最大RSSをbytesへ正規化した値。
開始前の処理・同processのthreadを含み、FFmpeg／FFprobe子processとremote backendは含まない。
取得不能は `unavailable`、非対応OSは `unsupported`。利用者が実backendを測定するときはserver側の計測を別に残す。
中断した選定には完了時の計測値がない。失敗までの外部呼出数はmock記録、実測ではbackend／検索側の非秘密集計を使用する。
環境・build・素材・条件で時間は変わる。速度向上率を推測したり、時間閾値を品質の合格条件にしたりしない。

## 未実施の実モデルと画像評価

必要な入力は、利用許可のある実録画のローカルpath、明示されたendpoint・backend/server version・model/revision・vision設定・上限、既存の利用可能な認証、
Brave生成を試す場合の適用契約（無課金停止、推論用途、生成文保存）と既存の利用可能な認証、画像を確認するreviewerである。
model自動インストール、GPU server構成、秘密設定、認証変更や外部有料サービスへの切替はこの検証で行わない。

各対応backendの画像／動画／JSON Schema／tools・上限を実測し、設定だけを切り替えた対応経路でE2Eを行う。
非対応semantic経路は理由付き停止を確認し、別方式やtext-onlyへfallbackしない。
両方式をそれぞれ複数回実行し、単一／複数動画と直接／生成contextの実施可否を記録する。
同じ条件のcold／warm／batchまたはchunk後の再開について、出典・順位・内容と外部呼出数を比較する。

記録は公開repositoryやartifactの外のprivateな場所に保存し、次の項目を埋める。現在はすべて未実施である。

| 項目           | 記録する内容                                                                                                                                                            |
| -------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 実行条件       | 日時、アプリの commit、OS/arch、FFmpeg/FFprobe version、backend/server version、model/revision、vision/上限、方式、count、context種別。secretとendpoint認証部分を除く。 |
| private入力    | ローカル素材の識別子、動画数・長さ・寸法・向き。公開pathや録画uploadを要求しない。                                                                                      |
| 能力           | image/video/schema/toolsと上限ごとの実測結果・不対応理由。mock結果で代用しない。                                                                                        |
| 計測           | cold/warm/再開のstage time、アプリの peak RSS、必要ならbackend側peak、AI/search/runtime件数と計測方法。                                                                 |
| reviewerと合否 | 実際に画像を確認した人・日時、各runのpass/fail。自動検証担当やこの文書の作成者をHuman reviewerとして記録しない。                                                        |
| 問題画像       | privateなrank/source/要求・実時刻と具体的理由。暗転、白飛び、loading/fade、近似重複、出典や向き誤り、偏りを記録する。                                                   |
| 分散と有用性   | 有効候補と枠がある場合の入力元・時刻・scene分散、通常進行と有用な特別場面。満たせない理由と解決結果。                                                                   |

実能力と具体的な画像品質・障害回復・性能の証拠が揃い、利用を妨げる未解決事項がなくなってから製品の実受入を判断する。
archive の build・checksum・clean 環境検証と、実公開の承認境界は [配布・公開](release.md) を参照する。
