# Game Screen Pick の受入基準

ゲーム録画からブログ用の画像を指定枚数選び、画像・一覧・根拠を一緒に確認できることを合格条件とする。
この仕様とソース checkout の `tests/fixtures/README.md` にある入力素材を Rust テストへ接続する。
配布 ZIP の検証では、アプリのネイティブビルド、展開、WebView の応答を確認する。
固定応答と合成素材の検証範囲は [検証状況](verification.md) に記載する。

## 入力とデスクトップ操作

- 入力・出力フォルダ、枚数（1〜999）、解析方式、非空のゲームの文脈を選定前に設定する。
  文脈は入力またはゲーム名検索で指定する。
- Rust ライブラリの TOML は `[selection] method = "sampled_frames" | "semantic_video"` と `[ai]` を基本とする。
  `[ai]` は `backend`（`strata`／`vllm`）、`base_url`、`model`、`inference_level`、
  `timeout_seconds`、`cache_revision` を明示必須とする。認証には明示した非空の `api_key` を使い、
  省略時は認証なしで接続する。model／推論レベルに暗黙 default を置かない。
  検索・media・runtime の契約は [設定・抽出・選定](technical-reference.md) と [AI 接続](ai-client.md) に従う。
- 未知 key・型・範囲・排他違反・非対応の推論レベル／media を説明して拒否する。
  ライブラリは設定 file の不在や誤りで暗黙に別の設定へ切り替えない。
- 入力直下の通常 file のみを、拡張子を大文字小文字無視で `.mp4`／`.mkv`／`.mov`／`.webm` と判定し、
  UTF-8 ファイル名の順で探索する。再帰探索・symlink 追跡はしない。対象動画の symlink、不正 path、空集合は拒否する。
- attached picture を除く映像 stream のうち、最小の stream index を選ぶ。probe・抽出・semantic chunk は同じ index を使う。
  時刻は、その stream の最初の有効 PTS を 0 秒とした動画内秒数。
  report には要求時刻と実際に抽出した時刻を区別する。start offset、端点、VFR は frame の有効 PTS で照合する。
  抽出の内容・向き・寸法を既知の入力 recipe と直接比較し、選定や cache の試験で代用しない。
- 選定開始時の入力チェックは外部呼び出しと書き込みを行わず、設定と入出力の問題を表示する。
- 選定を始める前に送信対象と送信先を表示する。処理段階、取得できる進捗、失敗時の理由を画面に示す。
  認証値や HTTP header／body の秘密情報は表示しない。
- Rust ライブラリによる時刻指定の抽出は選定と独立して対象フレームを原寸で保存し、元動画、要求時刻、実時刻を記録する。

## 成果物

| 成果物                       | 合格条件                                                                                                                                                                                                                     |
| ---------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `selected-01.jpg` … 指定枚数 | 元動画の正しい内容・実時刻・表示向き・full resolution。評価用縮小画像を出力しない。暗転・白飛び・単色・loading/fade途中・明らかな近似重複を避ける。不足時は枚数だけ埋めず失敗する。                                          |
| `selected-contact-sheet.jpg` | 全画像が順位順に一度ずつ表示される。rank・入力元・実時刻が report と一致し、画像・日本語 label が読める。縦横比・向き・前後 context の対応を実画像で検証する。                                                               |
| `report.json`                | 方式、指定／実枚数、入力元、要求／実時刻、rank、画像 path、scene・選定理由、使用 backend/model・非秘密の実効条件を追跡できる。semantic 方式は event の区間・説明・根拠を含む。保存可能と確認した Game Context のみ記録する。 |

有効候補と枠があれば、入力元・時刻・scene・見た目を分散し、通常進行画面を中心に有用な特別場面も含める。
偏りや除外・不足の理由を report またはエラーで説明する。固定応答時の順序と同点規則は Rust で決定し回帰テストにする。
同じ入力・条件の cold／warm／中断再開で、Rust の同じ選定結果を得る。
内部 ID、score の式、JPEG bytes、font、report 内部 schema はこの仕様で固定しない。

## 再開と出力保護

専用 namespace/schema の Rust cache を使う。入力同一性と変更検出範囲は [cache 仕様](technical-reference.md) に従う。
生成 context の key は game title と実効生成条件（検索条件／仕様、生成用 backend・正規化接続先・model・
推論レベル・prompt/schema・revision）を含む。title または生成条件が変われば生成とその依存結果を無効化する。
解決済みの直接／生成 Game Context を、それに依存する計画・評価・選定の cache key に含める。
context、backend・認証を除く正規化接続先/service identity・model、推論レベル、prompt/schema、media 処理、revision の意味が変われば依存結果を無効化し、
認証値を key や保存内容に含めない。動画追加・directory 移動・枚数変更でも再利用可能な処理を保つ。

warm は推論・検索・runtime 操作が 0 件。batch/chunk 完了後の中断は完了済み結果を再利用し、欠損だけ処理する。
payload 破損・誤参照・画像欠損を正常な hit にしない。同じ入力・条件の正常な warm は media decode、
元動画と未使用候補の content hash を 0 件とする。検証 I/O は入力 file の metadata と使用する checkpoint・
公開済み成果物の内容に限り、動画時間や未使用候補数に比例した走査をしない。時間・読取 bytes・decode/hash 回数を測定する。

未所有 file・未知 report・symlink・特殊 file・path 逸脱・競合実行を拒否し、既存 file を保持して空の別出力先を案内する。
Rust report の出力集合と各画像・sheet の内容 digest で所有権を検証し、同名の有効な画像への編集も検出して保持する。
cache 消失だけで正常出力を失わない。
入力・設定・path・出力所有権と cache/output の排他を、FFmpeg/FFprobe・Brave 検索・推論接続・runtime 操作より先に確認する。
事前確認で拒否した run は外部呼出を 0 件とし、検索枠や server 起動に影響させない。
公開前の失敗は以前の正常成果物を保持する。staging／公開途中の失敗も不完全・混在した出力を成功扱いせず復旧する。
lock、同一 filesystem 内の atomic 書込、cleanup の保証を対象 OS で検証する。未実測の強制 kill／filesystem 横断 transaction は約束しない。

## AI と品質確認

共通 OpenAI 互換 client・設定・mock 契約を context 生成、二段階画像評価、動画理解へ接続する。
Brave は固定検索に絞り、無料枠・停止条件・保存条件を確認する。生レスポンスを永続保存せず、
生成 context の保存・再利用も契約確認前に有効化しない。直接 context は検索しない。有料 API への自動 fallback はしない。

固定応答は ID／前後画像／動画の順序・時刻を照合した mock にだけ返す。
media を取り違えても同じ応答を返す stub では能力や抽出を合格扱いしない。
JSON/schema、未知・欠落・重複 ID、時刻逸脱、拒否／打切り、不正値を検証し、有限 retry を尽くしたら失敗する。
timeout、同一 origin redirect、認証非出力、未設定 runtime 操作 0 件、自己が開始した session の cleanup を確認する。

mock 成功と実能力は別に記録する。Strata／vLLM ごとに server version、model、vision 設定、
image/video/JSON Schema／必要な tools、解像度・枚数・token/context 上限を実測する。
非対応 `semantic_video` は理由付きで停止し、text-only や一枚の静止画へ黙って置換しない。
時刻付き画像列を使う場合も順序・時間・上限・成果物品質を検証する。

両方式×単一／複数動画×直接／生成 context の E2E と、各方式の複数回の実録画・実 model の Human Review を行う。
reviewer、実行条件、問題画像と理由、合否を記録し、秘密情報や実録画を公開 artifact に入れない。
抽出・機械評価・推論・cache 確認時間、peak memory、cold／warm／再開の外部呼出数を測定する。速度向上率を推測しない。

## 配布と実受入

配布 binary は開発用 toolchain の利用者 setup を要求しない。
FFmpeg／FFprobe と推論 server は外部依存。対象は `aarch64-apple-darwin`／`x86_64-unknown-linux-gnu`／`x86_64-pc-windows-msvc`／`aarch64-pc-windows-msvc` とし、
最小 OS の宣言・dynamic library 検査と、実行した OS／FFmpeg 条件の証拠を [配布検証](release.md#配布対象と検証) に分けて記録する。
未検証 target を対応済みとしない。配布準備の完了だけで実録画・実 backend・Brave 契約や Human Review を合格扱いしない。
[検証状況](verification.md) の未実施項目は、Issue の close やコード完了から実施済みと推定しない。
公開は PR の検証と承認後に行い、採番は [release 規約](../CONTRIBUTING.md) に従う。

## デスクトップ版への移行

GUI への切り替え時は以下を確認する。

- OS のダイアログで入力・出力フォルダを選び、選ぶ枚数（1〜999）、画像候補評価／動画理解、ゲームの文脈を設定できる。
  接続先、モデル、認証、ゲーム名からの検索、キャッシュのみの実行と詳細条件は設定画面で扱う。
- 「選定を開始」で設定・入力・出力・キャッシュの問題を表示する。通信、書き込み、外部コマンドの起動は 0 件とする。
  選定開始前に、AI 接続先と送信する候補画像・動画区間、検索を使う場合はその送信先と対象が分かる。
  GUI は TOML を読み込まず、AI・Brave の認証には画面で入力したキーだけを使う。
  API キーは入力欄でマスクし、ログ・レポート・配布物へ含めない。
- 選定中は方式、工程、進捗、失敗理由を画面で確認できる。完成後はサムネイルと拡大画像、
  元動画名、時刻、選定理由を表示し、OS のファイルマネージャーで出力先を開ける。
- 歯車から開いた設定は × または Esc で閉じ、入力と結果を維持する。設定は自動保存し、API キー以外は再起動後も復元する。
- 原寸 JPEG、一覧、レポート、キャッシュ再利用と再開、既存出力の保護に、上記の成果物と再開の基準を適用する。
- 現行配布の各対象で GUI のビルドとウィンドウの起動を記録する。CLI の入口と使い方を廃止し、
  既存設定・成果物・キャッシュと Homebrew Formula からの移行を案内する。公開済みの CLI リリースを保持する。
