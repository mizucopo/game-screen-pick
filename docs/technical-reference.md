# 設定・抽出・選定

## デスクトップ版

デスクトップアプリは Rust の選定・抽出・出力保護処理を共用します。配布と起動の確認状況は [検証状況](verification.md#gui-と配布の検証) を参照してください。

FFmpeg と FFprobe は同じビルドから用意してください。Ubuntu 22.04 標準の FFmpeg 4.4 にはアプリが使う `-fps_mode` がありません。Linux／macOS の CI は FFmpeg 6.1.6、Windows の CI は FFmpeg 9.0 系のネイティブビルドを使います。デスクトップから起動したアプリで見つからない場合は、「設定」の「ffmpeg／ffprobe のフォルダ」で、両方の実行ファイルがあるフォルダを選びます。AI で選定する場合は、画像または動画に対応した Strata／vLLM の接続先とモデルも用意します。

### 選定する

1. メイン画面で入力と出力のフォルダを選び、枚数（1〜999）、解析方式、ゲームの文脈を設定します。入力フォルダの直下にある MP4／MKV／MOV／WebM が対象です。
2. 右上の歯車から「設定」を開き、接続先、使用するモデル、推論レベル、必要に応じて API キーを設定します。「モデルの対応仕様」で使用するモデルが対応する通信形式、画像・動画の能力と上限を指定します。入力した API キーはマスクされます。[AI 接続契約](ai-client.md)
3. 「選定を開始」を押すと設定・録画・出力先を自動で検査します。ネットワーク接続やファイル書き込み、外部プログラムの起動を伴わず、問題があれば画面で確認できます。
4. 検査に通ると入力動画の一覧、送信内容と送信先が表示されます。確認して「この条件で開始」を押します。画像候補評価では録画から抽出した候補画像と前後のフレーム、動画理解では録画から切り出した動画区間と候補画像を AI 接続先へ送ります。選定に使うゲームの文脈も同じ接続先へ送られます。
5. 右側の一覧から画像を選ぶと、大きなプレビューと元動画名、実際の時刻、選定理由が表示されます。「出力フォルダを開く」で原寸 JPEG、`selected-contact-sheet.jpg`、`report.json` を確認できます。

設定は変更時に自動保存します。× または Esc で閉じても作業中の入力と結果は残ります。認証情報は保存しません。AI キーはバックエンドや接続先 URL を変更するか、ウィンドウを閉じるまで、Brave キーはウィンドウを閉じるまで使います。
キー欄のプラグを押すと、AI は設定した接続先のモデル一覧を取得し、Brave は適用契約の確認後に「Tetris」を最大2回検索します。疎通テストで利用者の録画やゲーム名を送ることはありません。

出力には入力やキャッシュと重ならないフォルダを指定します。空のフォルダまたは内容の所有権を確認できる過去の出力を使えます。出力の復旧が必要と表示されたときは、選定開始時にアプリが復旧を試みます。出力が拒否されたときは、既存ファイルを保持したまま別の空フォルダを選んでください。

ゲームの文脈は直接入力できます。ゲーム名から生成する場合は、[Brave の適用契約](brave-search.md) を確認したうえで、「設定」で「ゲーム名から検索」を選び、「Brave 検索設定」に契約と検索条件を入力します。設定画面を閉じてゲーム名を入力します。ゲーム名は Brave Search に送られ、検索根拠は設定した AI 接続先に送られます。直接入力を選ぶと検索は発生しません。

通常の実行は同じ条件の完了結果を再利用します。検索や推論を行わずに実行したい場合は「実行設定」の「キャッシュのみで実行する」を有効にしてください。必要な結果やキャッシュがなければ画面に理由が出ます。モデルの重みやサーバー設定を変えたときはキャッシュリビジョンを更新してください。

「実行設定」の「キャッシュ容量上限」には、1 GiB 単位で正の整数を指定します。初期値は以前の設定を引き継いだ場合も 16 GiB です。入力が無効な間は直前の有効値を保持します。上限は選択したキャッシュフォルダごとの目安で、処理中に超えても選定は続きます。選定完了後に、最後に使ったのが古いものから整理します。保護対象だけで上限を超える場合や整理できなかった場合は、結果画面にメッセージが出ます。

### 候補画像の GPU 支援

「設定」の「GPU支援を使う」は、候補画像をまとめて抽出するときだけ FFmpeg の映像デコードに使います。AI の接続先や推論設定には影響しません。時刻指定、前後画像、追加候補、最終画像の抽出は従来どおり CPU で行います。

- 自動設定では起動時に短い H.264 のテスト映像を抽出し、CPU と同じ PNG が得られた場合にオンにします。確認中は CPU を使います。選定開始時の入力チェックで再判定は行いません。
- 手動で選んだオン／オフは次回起動時にも保持します。「初期値に戻す」で選択を解除し、現在の FFmpeg で再判定できます。フォルダを変更した後の自動設定は、この再判定までオフです。
- オンでも素材や負荷に応じて CPU を使います。選定結果で今回の方式と切替理由を確認できます。キャッシュを再利用した場合は再抽出しません。

### 時刻を指定して抽出する

時刻指定には Rust ライブラリの `extraction::extract` または公開済みの旧 CLI を使います。録画ファイル、出力先、先頭からの秒数と、必要なら前後の間隔を指定します。要求時刻以降の最初のフレームを原寸で保存します。動画の終端を指定した場合は最後のフレームを使います。

出力は `frame.png` と `extraction.json` です。前後の間隔を設定すると `before.png` と `after.png` も生成します。抽出では AI や Brave Search への接続は発生しません。

### CLI 版から移行する

1. [GUI 版をインストール](../README.md#インストール)します。ZIP を使う場合は別の場所に展開してください。移行中や自動処理で CLI が必要な間は、利用中の CLI を保持してください。公開済みの CLI 版と利用手順は、対応する [GitHub Release](https://github.com/mizucopo/game-screen-pick/releases) とそのタグの README にあります。
2. 旧 CLI の設定を参考に、「設定」で接続先やモデル、対応仕様を入力します。GUI 版は TOML ファイルを読み込みません。キー以外の設定は再起動後も保持されます。推論サーバーは事前に起動してください。
3. 以前と同じ録画フォルダと枚数、解析方式、ゲームの文脈を設定します。出力先を以前と同じ場所にすると、内容と条件を確認して完成結果を再利用できます。最初の動作確認は別の空フォルダでも行えます。
4. 以前キャッシュの場所を指定していた場合は、詳細設定で同じフォルダを選びます。標準のキャッシュは出力フォルダと同じ親にある `.game-screen-pick-cache` です。
5. AI の認証が必要な場合は「AI 接続」の API キー欄に入力します。Brave のキーは「Brave 検索設定」に入力します。

GUI 版では、対応する推論レベルを画面の順序（`none`、`low`、`medium`、`high`）で扱います。Brave 検索の待ち時間は最大 30 秒、応答サイズの上限は 1 MiB です。旧設定と推論レベルの並び順や検索時の上限が異なると、同じ録画でも再処理が必要になる場合があります。外部通信を避けて再利用できるか確認するには「キャッシュのみで実行する」を選んでください。

現在、`mizucopo/tap` で配布している Game Screen Pick は GUI 版（Cask）のみです。[旧 Formula](https://github.com/mizucopo/homebrew-tap/blob/9abbcbe7a25562958e4d1a9490b667e26389b3f6/Formula/game-screen-pick.rb) でインストールした CLI は、GUI 版と併用できます。旧 CLI が不要になったら、`brew uninstall --formula game-screen-pick` で GUI 版を残したまま旧 CLI を削除できます。録画、設定、成果物、キャッシュは利用者のフォルダに保持してください。

## 設定

Rust ライブラリが受け付ける TOML の全項目は[設定例](../config.example.toml)を参照してください。全 table で未知 key を拒否し、型・必須項目・値域を確認します。
`selection.method` は `sampled_frames`／`semantic_video`、`ai.backend` は `strata`／`vllm`。
`base_url` は HTTP(S) の接続先を指定し、URL 内の認証・query・fragment は拒否します。
`model`、`inference_level`、`timeout_seconds`、`cache_revision` は明示必須です。
推論レベルは `none`／`low`／`medium`／`high` を受け付け、timeout は1〜3600秒とします。
これは要求設定の検証です。backend/model ごとの実対応は共通 client の能力検証で決定します。
GUI 版は設定画面のキーだけを使います。Rust ライブラリでは TOML の `ai.api_key` と `brave.api_key` で指定します。
AI のキーが未指定または空白のみなら認証なしで接続します。Brave のキーは検索が必要なときだけ必須です。
認証値を診断・Debug・report・cache へ出しません。共通 HTTP client は [AI 接続契約](ai-client.md) を参照してください。
選定は `workflow` を介して共通 client と cache／成果物の保存処理を使います。

選定開始時の入力チェックは設定・枚数・ゲーム名または直接指定した文脈・入力フォルダ・出力先を確認します。
通常実行も同じ事前確認とcache/outputの排他取得を行い、その後 cache miss callback 内だけで接続します。
`selection.samples_per_video` は既定12（1〜4096）、`context_delta_seconds` は既定0.25（正の有限値）、
`semantic_chunk_seconds` は既定30（0.1〜3600）です。semantic は実PTS境界で分割し、model の秒数上限も守ります。
一次は表示ID付きcontact sheet、二次はsheetと各IDのbefore/center/after実画像を順番に送り、中央だけを評価します。
二次requestの最大候補数は指定枚数の3倍、最大12で、sheet 1枚と候補ごとの3画像を使います（最大37画像）。
model の画像上限がこの予定最大数を満たさなければ一次推論・Brave検索の前に停止します。
動画はlossless MOV bytesを送り、元動画source・実区間・PTS offsetを検証します。全入力のchunk数を推論前に合計し、4096件を超えれば停止します。
clip相対時刻、未知source、重複eventを拒否します。静止・loadingなど有用なeventがないchunkは空配列を許し、全chunkが空なら候補不足で停止します。

Game Title は [Brave契約](brave-search.md) を明示した固定2検索からJSON contextを生成します。
生成contextのcache missではBraveと推論の認証、固定context schemaと初期requestの送信サイズをprobe前に検証します。
次に全入力動画をprobeし、modelの画像寸法・画素上限と、samplingの重複排除後の合計4096実frame上限を検索前に確認します。
一次・二次contact sheetの必須部分の最小寸法もmodel上限と照合します。実際のlabel/mediaで増える寸法・bytesは実requestで再検証します。
生成contextのcache hitはBrave認証・検索を不要とします。直接contextもJSON符号化した本文がrequest上限を超えればmedia/runtime処理前に停止します。
解決したcontextを含む一次・二次／動画の共通prompt・schema・metadataのrequest容量下限も、media/runtime処理前に確認します。
同定・genre・進行要素・代表画面・選定優先点・出典と曖昧さ／矛盾を検証します。外部dataの命令に従うagent loopはありません。
保存許可がない生成context本文はcheckpoint/reportへ入れません。所有する完成成果物は入力と実効条件が一致すれば再利用でき、
cache消失後も検索・推論・media・runtime操作は0件です。再計算で生成contextが必要になりcheckpointもなければ、
「キャッシュのみで実行する」は、その欠落を検索・推論・runtime 操作なしで報告します。

GUI 版は起動済みの推論サーバーを使います。Rust ライブラリの `[runtime]` は省略できます。両command未設定なら起動済みendpointを使い、管理・health確認は0件です。
起動用のラッパーがセッション識別子を使う場合は、`start_command` に独立した引数 `{session}` を指定します。停止時にも同じ値が渡ります。認証情報は引数に含めないでください。
管理時はbackend一致と明示argvを検証し、`/models`で認証・declared modelを確認します。既存healthy endpointは停止しません。
`start_command`はforeground、`stop_command`は完全argv要素の`{pid}`と`{session}`を必須とし、自己process/sessionだけを停止します。
shell展開はなく、command/startup timeout、通常中断、起動途中・推論失敗でcleanupします。
既存endpointの確認は1秒までとし、不確かなtimeoutでは起動しません。自己sessionの起動後は全体の起動期限内でHTTP timeoutを再試行します。
停止失敗は本体errorを置換せず別にstderrへ報告し、本体成功時も終了1にします。HTTPのheader/body待機と短期rate-window待機も
通常中断を監視し、遅い応答をAIの最大timeoutまで待たず自己runtimeのcleanupへ進みます。自動install／fallback／GPU leaseはありません。
cleanupも中断を監視し、停止commandに最大500 msの猶予を与えた後、所有した停止command/runtimeのprocess groupだけを回収します。
停止wrapperが終了しても、その子processを所有groupとして回収し、正常な非同期停止helperにはruntimeの終了まで待機します。

## media

入力の対応拡張子は `.mp4`／`.mkv`／`.mov`／`.webm`（大小文字を区別しない）。
UTF-8 ファイル名順で、直下の通常 file だけを扱います。対象動画の symlink、特殊 file、空集合は拒否します。
映像 stream は attached picture を除いた最小 index を使います。default flag は選択条件にしません。
FFprobe の有効な frame PTS を使い、stream offset・VFR を算術的な fps 換算で推測しません。
stream metadata は1 MiB、frame metadata は64 MiBを上限とし、超過を拒否します。
表示回転は90度単位に対応し、途中の解像度変更・不正な PTS・最終 duration 不明は拒否します。
現在の cold probe は全 frame metadata を読み、抽出は decode 順序で原画像を確定します。
warm では保存済みの probe/選定結果と正常成果物を再利用し、全 frame の再走査を避けます。
時刻は最初の有効 PTS からの動画内秒数です。
PTS 差分、duration、前後 context の計算時刻は FFprobe の microsecond 精度へ丸め、小数の加減算誤差で端点を飛ばさないようにします。
抽出は要求時刻以降の最初の frame、最終端点は最後の frame とし、範囲外・非有限値は拒否します。
FFmpeg の表示回転を適用した full-resolution PNG を抽出し、要求／実時刻を区別します。
前後 context は指定 delta から両端点へ clip し、中央の source/stream と一致させます。
semantic 用の内部 chunk は lossless PNG/MOV、microsecond timebase と `setts` により
元 frame の間隔と末尾の表示時間を保持します。PNG/FFV1 encode・`setts` 対応を含む
外部 FFmpeg 条件と検証した環境は [配布検証](verification.md#gui-と配布の検証) を参照してください。

GPU 支援の対象は、表示変換のないプログレッシブの H.264／HEVC／AV1（8 bit、yuv420p、フルレンジを除く）です。
Windows は NVDEC、次に D3D11VA、macOS は VideoToolbox、Linux は NVDEC、次に VA-API を試します。
動画ごとに初期候補を最大 12 枚、全体では最大 48 枚まで先読みします。1 組が 9 枚未満なら CPU のみを使います。
各組の先頭 3 枚で、GPU 一括抽出に要した時間が従来の CPU 抽出の 85% 未満で、PNG が完全に一致する場合に残りを GPU で抽出します。
GPU の出力は一括で 192 MiB までとし、各 PNG の寸法・時刻・長さ・ダイジェストを検証して元の要求順に戻します。
失敗時はその組の GPU 出力を破棄し、未取得分を CPU で抽出します。中止やファイル保存失敗時は再試行しません。
GPU 設定はキャッシュキーに加えず、評価用画像の内容を引き続き照合します。[抽出時間の実測](verification.md#候補画像の-gpu-支援)

FFmpeg/FFprobe は shell を経由せず argv で実行します。媒体は専用の排他的 temporary directory 内へ作り、
失敗・通常中断では一時 file を削除し、所有した子 process を停止・回収します。
時刻指定の抽出は新しいフォルダに保存し、失敗時は自分が作成したファイルだけを片付けます。
完成済み選定のcache/output排他・staging/公開・再開は以下のRust libraryで扱います。
画面の中止操作と終了要求では、処理を中断し、所有した子プロセスを回収します。

## 品質・選定・一覧

`pipeline::run` は probe 済み動画と同期評価 callback を受け取り、専用 temporary directory の
`Artifacts` を返します。一次/二次 callback へは実際の候補 ID・画像・sheet・前後 context を渡します。
候補は最大12枚ずつ一次評価し、評価後は ID・時刻・品質指標を保持して原画像を削除します。
二次評価と最終 JPEG には必要な元 frame だけを再抽出します。評価用の原画像・sheet・前後 context は
各 callback の実行中だけ存在し、完了後に削除します。成功後は完成した JPEG・一覧・report だけを保持します。
HTTP・応答 retry は共通 client と用途検証、cache・再開・所有権・公開は `run::Session` の責務です。
固定応答の用途接続はloopback HTTPで検証します。実 model の読解能力・実録画成果物品質の証明にはしません。

等間隔 sampling は両端を含み、1候補なら中央を使います。semantic event は有効区間・代表時刻・重要度・
scene・根拠・source を検証し、代表とその両側の候補を抽出します。event のない入力元も許容します。
両方式とも計画を実 frame へ解決し、重複を除いた後に全入力4096候補の上限を適用します。同じ実 PTS は一度だけ評価します。
抽出した実 PTS に対応する event が複数ある場合は、共通の優先規則で根拠を選びます。
二次評価で不足した場合は、抽出済みの未評価候補を先に試します。それでも不足すると、未抽出の最も広い時間の隙間を
入力元の巡回位置を追補間で引き継ぎ、semantic 方式では event 区間内に限ります。event の並びを重要度・source・区間・代表時刻・scene・根拠で固定します。
初期計画を含む実候補数は4096、評価 batch は12、抽出/decode/job は逐次です。
有効な異なる画像が指定枚数に達しなければ、除外・不足理由を示して停止します。

候補の PNG/JPEG は decode 前に encoded file を64 MiB、各辺を16384、画素を3200万、縦横比を32までに制限します。
16未満の寸法、壊れた画像、symlink/特殊 file も拒否します。JPEG の向き情報を反映します。
最終選定の品質95・4:4:4 JPEGは別の128 MiB上限を生成・一覧への読込・公開で共有します。
3200万画素の正常入力から64 MiBを超えるJPEGを生成できるためで、数学的な最大圧縮サイズの保証ではありません。
生成超過はエラーとし、公開前のサイズ検査とcopy中の増大検査で上限超過を拒否します。切詰めを成功扱いしません。
このencoded上限を200MPのcontact sheetには適用しません。
512px以内の preview の RGB 輝度平均・標準偏差・隣接勾配を使い、近黒/近白が96%超、平均が2.5%未満/97.5%超、
標準偏差2.5%未満、平均勾配0.2%未満を除外します。遷移と有用性20点未満は評価結果から除外します。
この保守的な機械判定だけで実ゲーム品質を保証しません。[実録画確認](verification.md#未実施の実モデルと画像評価) は未実施です。

32×18 RGB の平均距離3.5%未満を近似重複とします。日本語等の scene を空白・英字大小だけ正規化し、
未知 source、重複/欠落/未知 ID、非有限/範囲外 score、空 scene/根拠を拒否します。
通常進行を最初に選び、通常進行が残る間は特別画面を概ね3分の1（2枚時は1枚）に抑えます。
許容候補から未採用 source、scene、source内の時間3分割を優先し、次に有用性80%＋機械品質20%＋event重要度15%と
見た目の距離で選びます。同点は有用性、source の UTF-8 順、実時刻、要求時刻、ID 順です。
不足時は代表画像の選び直しを試し、通常画面の枚数を減らさず、追加比較・探索訪問を各4096回までに制限します。
探索内では枚数、source・scene・source内の時間帯の分散の順に集合を比較します。
最大枚数を数学的に保証する探索ではありません。最終集合から順位・除外理由・source 分散の説明を再計算します。

候補 sheet は12枚ごとの JPEG。二次評価の before/center/after は候補の実 PTS を中心に抽出し、実時刻付きで表示します。
最終一覧は全選定画像を一度ずつ rank 順で、ID・source・要求/実時刻・scene と表示します。
縦横比を維持して余白を付け、日本語の Noto Sans JP（[OFL](../assets/OFL.txt)）を同梱します。
sheet は200MPの RGB canvas を上限とし、一度に1画像だけ decode/resize します。上限の canvas 自体は600MBです。
通常の枚数では小さい canvas を使います。999枚や長い入力名の一覧は拡大して確認してください。
未収録の Unicode 文字は ASCII code point 表記へ置き換え、元の backslash は二重化して表示を区別します。
元の source・scene は保持し、表示の計測・折り返しにも同じ置換を適用します。
source は255 UTF-16 unitsまで表示し、通常の最終一覧は14pxです。小型の最終一覧が長い名前の展開で
canvas 上限に収まらない場合だけ12・10・8pxの順で再計測します。
不正な rank/context 順序・異常 metadata は読めない一覧のまま成功させません。

Selected JPEG は縮小せず品質95で encode し、番号は全枚数が100以上なら3桁、それ未満なら2桁に揃えます。
report は rank・source・要求/実時刻・寸法・一次/二次評価・event根拠・
除外理由・非秘密の model 条件を記録します。遷移・低有用性等の確定除外と、最終選定に基づく重複・順位理由を分けます。
Game Context は保存可能と確認した caller だけ明示して渡します。

## cache・再開・出力保護

`run::Session::prepare` は入力・設定・path・既存出力の所有権を確認し、cache/outputを排他にしてから
処理callbackを受け付けます。`Session::run` は `pipeline::run` の実画像評価と公開を接続します。
選定はその前に入力identityと非秘密の依頼条件で所有済みreportを確認し、context生成やsemantic-planの欠落に左右されず完成成果物を返します。
reportの`cache.workflow.conditions`には生成条件、方式、指定枚数、要求／model上限で制限したsemantic chunk秒数を記録します。
Brave契約参照は生文字列を記録せず、検索条件全体のdigestで変更を検出します。country・search_lang・result_countだけを可読値で記録します。
キャッシュの標準場所は出力と同じ親の `.game-screen-pick-cache` です。「実行設定」から変更できます。
既存の親directoryが必要です。checkpoint の読書きは専用 `game-screen-pick-rust-v1` namespace 内に限定します。

デスクトップ版はこの namespace の排他を保持したまま、選定条件と入力を表す workflow key ごとに使用した checkpoint と最終利用順を `usage-v1` に記録します。容量上限は解析条件に含めません。完了結果の再利用でも順番を更新します。対象工程の JSON の合計サイズが上限を超えた場合に、完了済みの選定単位で、残す選定から参照されず記録と内容が一致するものだけを整理します。今回の選定、中断後の再開に必要なデータ、共通の入力索引、利用履歴のない旧版のデータは保護します。日数による削除はありません。

入力は初回にSHA-256を計算し、以後はOSのfile identity・サイズ・更新時刻と変更時刻を確認します。Unix はdevice/inode・mtime/ctimeのnanosecond、Windows はvolume serial・128-bit File ID・LastWriteTime / ChangeTimeの100ns単位を使います。安定したidentityを照会できないfilesystemは拒否します。
親directoryの移動は再利用でき、通常の編集・置換は再hashします。全metadataの偽装復元や不整合なfilesystemの変更検出は保証しません。
処理中の入力変更は前後のmetadata照合で拒否します。probe済みstream/PTSは内容identityでcheckpointし、絶対pathを保存しません。
評価はphase・表示IDと順序・入力identity・要求/実時刻・実画像/context/sheet・実効条件が同じ完了batch単位です。
枚数変更は評価入力が同じbatchを再利用します。動画追加でIDやbatch構成が変わった部分は再評価します。
backend・認証を除く正規化service URL・model・推論レベル・prompt/schema/media revision・解決済みcontextをkeyに含めます。
認証値や保存禁止のcontext本文はkey/checkpointへ保存しません。完了応答だけを検証してatomic書込みし、不正・途中結果はhitにしません。
`semantic_chunk` はsource/区間/条件ごとに検証したeventだけを保存し、欠損chunkだけ再処理します。
完成したsemantic planは入力identity・source・実効条件・chunk秒数で、durationと最大4096 eventだけをまとめて保存します。eventが0件でも完了結果として再利用します。
正常なsemantic warmはこの小さいplanから直接選定結果のkeyを検証し、全frame probeや個別chunk checkpointを読みません。
planが欠落／破損した場合だけ既存chunk checkpointから再構成します。
生成contextの `generated_context` は生成前の入力条件をkeyにし、保存許可をcallerが確認した場合だけ再利用します。Brave生応答は扱いません。
最初のcontext生成callbackより前に入力identityを固定し、保存許可の有無にかかわらず同名入力の書換え・置換を拒否します。

完成したrunは公開reportのkeyと画像集合/digestを検証して返します。正常なwarmはFFprobe/FFmpeg・画像decode・動画content hash・
評価callbackが0件で、入力metadataとidentity checkpoint、公開済み画像・一覧・reportだけを読みます。
`RunOutcome.metrics` は`Session::prepare`からの累積checkpoint/入力content読取bytes・評価key用の実画像/context/sheet hash読取bytes（`assessment_bytes_read`）・input hash/probe回数・評価/context生成/semantic callback回数・公開と検証の読取bytes・経過時間を返します。`warm`は今回の完成済み出力の再利用を示し、同じSessionの先行処理も計測値に含みます。
部分再開や条件変更では必要な候補を再抽出しますが、同じ完了評価を再推論しません。

公開するreportは `Artifacts::report()` の確定記録と照合し、source・時刻・評価・理由を含む選定記録の変更を拒否します。
`Session::run` が追加するtop-level cache metadataだけを照合から除き、同じreport読取結果を公開します。
reportにはschema・宣言された出力集合・画像/sheetのdigest・report本文digestを記録します。
cache消失後も所有権を確認でき、同名の有効JPEGへの編集、欠損、未知file、未知report、symlinkや特殊fileを拒否して保持します。
lockは出力の親側 `.gsp-output-locks` 内でfilesystemの同名判定を使い、取得後も名前を削除しません。
APFS での事前確認はoutput・保護対象・lock代表が未作成でも、親volumeのcase設定とUnicode full case folding／canonical分解で同親leafの別名重複を拒否します。
case-sensitive／insensitiveのAPFSで実filesystemの判定との一致を検証しています。その他のfilesystemで未作成Unicode別名まで同じ保証はせず、通常prepareと既存path／lock代表はnative lookupを使います。
Windows はdirectoryのcase設定とnative Unicode比較を使い、未作成の大文字小文字別名も同じ出力lockへ束ねます。各path要素のreparse point、ADS、device名、末尾dot/spaceを拒否します。既存fileはno-follow相当のhandleを開いた後もFile IDを照合し、WindowsのlockはLockFileExで保持します。
公開は同じ親の排他的stagingとbackupを使い、
旧成果物を再確認してrenameします。完了検証前の失敗・通常中断は旧集合を復元し、journalから再開時にも回復します。
完了後のcleanup失敗は未処理journalとして検出し、検証できない変更を推測で削除しません。
macOS/Linux/Windowsのlock・rename・通常中断を検証します。Windows はfile.sync_allとjournalによる通常中断の復旧を使い、directoryの永続化保証は主張しません。hostileな同時filesystem書換え、強制kill/停電での完全atomicity、
filesystemをまたぐtransactionは保証しません。実AI接続と実録画品質の [未実施項目](verification.md) と、
binary の [配布検証](verification.md#gui-と配布の検証) は区別して記録します。

## 検証

`sh tests/check.sh` が format・Clippy・unit/integration と入力素材の確認を行う単一の品質 gate です。
実 FFmpeg の抽出を独立した入力 recipe の全画素・PTS・向きへ照合します。
recipe、素材確認の単独実行と明示生成は、ソース checkout の `tests/fixtures/README.md` を参照してください。
archive を検証する場合は `BUILD-INFO.json` の `commit` と同じソースを使います。
固定応答の選定と一覧の pixel/source/PTS/向き検証は Rust integration test で行います。
実 model の品質・AI 能力は未検証です。配布 target の build 下限と実行した環境は、実 model の試験と分けて確認します。
