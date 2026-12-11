# SDTS — 話者分離付き音声文字起こし

> 言語: [English](README.md) | [中文](README.zh.md) | **日本語** ・ バージョン: **0.3.0** ・ [変更履歴](CHANGELOG.md) ・ [リリース手順](docs/versioning.md) ・ [Web ワークベンチ](docs/web-ui.md)

音声を入れると、**誰が**・**いつ**・**何を**話したかが分かる文字起こしが出てきます：

```text
[00:00:04.120] SPEAKER_00: それでは、本日の議題を始めます。
[00:00:09.480] SPEAKER_01: よろしくお願いします。
[00:00:12.010] SPEAKER_02: 一点だけ確認させてください。
```

1行が1つの完全な文で、元の句読点と話者ラベルが残ります。単語単位のタイムスタンプは任意機能で、デフォルトはオフです。

---

## 最初に読む

この README は、Whisper と pyannote の名前は知っているが、まだ組み合わせたことはない、という方向けに書いています。10分ほどで次が説明できるようになります：

- どのライブラリが文字を書き、どれが「誰が話したか」を決めるのか？
- 独立した2つの結果を、文を落とさずにどう統合するのか？
- 最初の実行前に、何をインストール／申請する必要があるのか？
- 精度を実際に動かすのは、どの2、3の設定なのか？

すでに技術スタックに慣れていてリファレンスが欲しい場合は、[§9 さらに深く](#9-さらに深く)へどうぞ。

---

## 1. 全体像を1枚の図で

```mermaid
flowchart TD
    A["音声ファイル<br/>mp4 / m4a / mp3 / wav / webm"] --> B["ffmpeg<br/>情報取得と 16 kHz モノラルへのデコード"]
    B --> C["チャンク分割<br/>30分窓、15秒の重なり"]
    C --> D{"チャンクごとに"}

    D --> E["pyannote community-1<br/><b>誰がいつ話すか</b><br/>→ Turns"]
    D --> F["faster-whisper large-v3-turbo<br/><b>何を言ったか</b><br/>→ Segments + Words"]

    E --> G["任意: wav2vec2 CTC アライメント<br/>正確な単語境界"]
    F --> G
    G --> H["wespeaker による話者埋め込み<br/>チャンク間の話者IDを統一"]
    H --> I["fuse.py<br/>単語・文を話者に割り当て"]
    I --> J["TranscriptResult"]
    J --> K["json · txt · srt · md"]
```

2つの分支を意図的に分けています：

| 技術 | 答える質問 | 本プロジェクトでの出力 |
|---|---|---|
| **ffmpeg** | このコンテナをどう読むか？ | 16 kHz モノラルの float サンプル |
| **pyannote**（`speaker-diarization-community-1`） | 各瞬間に**誰が**話しているか？ | `Turn(start, end, speaker)` |
| **faster-whisper**（`large-v3-turbo`） | **何を**言ったか、だいたいいつか？ | `Segment(text, words, language)` |
| **WhisperX**（`alignment` のみ、任意） | 各単語の開始・終了は正確にどこか？ | 精修済み `Word(start, end)` |
| **wespeaker**（任意） | 2つのチャンクは同じ人か？ | グローバルな `SPEAKER_00…N` |
| **自作の `fuse.py`** | 各単語・各文は誰のものか？ | `Utterance(speaker, start, end, text)` |

「`whisperx --diarize` でいいのでは？」という質問もよくあります。ワンコールの話者分離はデモには便利ですが、ここでは3つのものが失われます：pyannote のバージョンと話者番号の制御、チャンク間の同一性照合、そして単語を一切捨てない統合処理です。そのため WhisperX は**CTC アライナーとしてのみ** import し（`whisperx.alignment`）、話者分離には使いません。

---

## 2. 最初の実行前に必要なもの

| 前提 | 理由 | 備考 |
|---|---|---|
| Python **3.11 または 3.12** | pyannote 4.x は ≥3.11、WhisperX は <3.14 | 3.13 は使わないでください：ctranslate2 / torchcodec の wheel 組み合わせが不安定です |
| **ffmpeg** と対応する共有ライブラリ | コンテナのデコードに ffmpeg、`torchcodec` も同じライブラリを読み込みます | `ffmpeg -version` で確認。`Could not load libtorchcodec` が出たら `conda install -c conda-forge ffmpeg` |
| NVIDIA GPU（推奨） | ASR と話者分離が大幅に速くなります | RTX 50xx / Blackwell には CUDA 12.8 の wheel が必要。`torch.cuda.is_available()` で確認 |
| Hugging Face token | `speaker-diarization-community-1` は**ゲート付き**モデル | [モデルのページ](https://hf.co/pyannote/speaker-diarization-community-1)で規約に同意し、`HF_TOKEN` を export するか `hf auth login`。token を YAML に書いてコミットしないこと |
| 聞き取りやすい音声 | 入力品質が上限を決めます | 接話マイクまたは会議室マイク阵列、16 kHz 以上が最適 |

```bash
# 1. 環境を用意
python3.12 -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. NVIDIA GPU: ほかのインストールで上書きされる前に CUDA 版 torch を入れる
#    （Windows の PyPI 既定は CPU-only wheel です）
pip install --index-url https://download.pytorch.org/whl/cu128 \
    torch==2.8.0+cu128 torchaudio==2.8.0+cu128
python -c "import torch; print(torch.cuda.is_available())"

# 3. pyannote の規約に同意したうえで token を設定
export HF_TOKEN=hf_xxxxxxxxxxxxxxxxx

# 4. インストール確認：モデルも GPU も不要
python -m pytest -q
```

CPU だけでも `--device cpu --compute-type int8` で動きますが、約20倍速ではなくおおよそリアルタイム程度になります。

> **ライセンスを一言で**：Whisper の重みと faster-whisper は MIT、pyannote のライブラリは MIT、pyannote community-1 の**重みは CC-BY-4.0**（商用可・帰属表示必須・ゲート付き）、wespeaker は CC-BY-4.0、WhisperX は BSD-2 です。ffmpeg のライセンスはビルド次第なので、GPL 有効のバイナリをクローズド製品に同梱して配布しないでください。

---

## 3. 最初の実行

```bash
# 日本語の会議、4人と分かっている場合
python -m sdts meeting.mp4 --language ja --num-speakers 4

# 英語のインタビューを CPU で
python -m sdts interview.wav --language en --device cpu --compute-type int8

# 長い ASR ジョブの前に話者のタイムラインを確認
python -m sdts call.mp3 --diarize-only

# 設定はファイルに。コマンドライン引数がファイルの値を上書きします
cp configs/example-ja.yaml config.yaml
python -m sdts meeting.mp4 --config config.yaml
```

結果は `out/<名前>_<hash>.{json,txt,srt,md}` に出ます（形式は設定可能）。JSON が唯一の情報源で、改名や統合の後はそこからテキスト形式を再生成します：

```json
{
  "language": "ja",
  "duration": 3725.4,
  "speakers": ["SPEAKER_00", "SPEAKER_01"],
  "speaker_stats": {"SPEAKER_00": {"turns": 42, "speech_seconds": 1204.3, "share": 0.323}},
  "utterances": [
    {"speaker": "SPEAKER_00", "start": 4.12, "end": 9.48,
     "text": "それでは、本日の議題を始めます。",
     "words": [{"start": 4.12, "end": 4.39, "text": "それでは", "score": 0.94}]}
  ]
}
```

`speaker` は生のクラスタID、`speaker_display` は人の名前で、出力時は後者が優先されます。2つを意図的に分けています。

---

## 4. 各コンポーネントの呼び出し関係

```mermaid
sequenceDiagram
    autonumber
    actor あなた
    participant CLI as python -m sdts
    participant P as Pipeline.run
    participant AU as audio.py / ffmpeg
    participant DI as Diarizer / pyannote
    participant AS as ASR エンジン / faster-whisper
    participant AL as Aligner / WhisperX
    participant FU as fuse.py
    participant ID as identify.py / 声紋DB
    participant RE as render.py

    あなた->>CLI: 音声ファイル + 引数または YAML
    CLI->>P: Pipeline(cfg).run(path)
    P->>AU: probe + plan_chunks
    loop 30分ごとのチャンク
        P->>AU: decode [start, end] → 16 kHz float32
        P->>DI: diarize_array(audio) → Turns
        P->>AS: transcribe(audio) → Segments + Words
        opt align.enabled = true
            P->>AL: align(segments, audio) → 精修済み Words
        end
        Note over P: 中心点がこのチャンクの stride 内にあるものだけ残す
    end
    P->>P: _reconcile_speakers() で wespeaker<br/>→ グローバル SPEAKER_0i
    P->>FU: fuse(segments, turns, merge 設定) → Utterances
    opt identification.enabled = true
        P->>ID: identify_speakers() → speaker_display
    end
    P->>RE: write_all() → json / txt / srt / md
    P-->>あなた: TranscriptResult + out/ 以下のファイル
```

ステージ間ではサードパーティ製の辞書ではなく、必ず `sdts/types.py` のデータクラスを渡します。これが「ASR エンジンを替えても統合コードは無変更」で済む境界です：

| データ構造 | 意味 | 生成元 |
|---|---|---|
| `Word(start, end, text, score)` | 1単語とその時刻 | ASR エンジン。任意でアライナーが精修 |
| `Segment(start, end, text, words, language)` | Whisper が聞き取った1区間 | ASR エンジン |
| `Turn(start, end, speaker)` | その区間は誰のものか | pyannote（経由先は `Diarizer`） |
| `Utterance(speaker, start, end, text, words, speaker_display)` | 1人の発言としてまとめた文 | `fuse()` |
| `TranscriptResult(utterances, speakers, duration, meta)` | ファイル全体と実行情報 | `Pipeline.run()` |

---

## 5. 各ステップの内容と調整ポイント

### 5.1 デコードとチャンク分割（`sdts/audio.py`）

ffmpeg で情報を取得し、15秒ずつ重なる30分の窓をデコードします。各チャンクが**所有する**のは `[start, start + 1785s)` だけです。単語やターンは「中心点を持つチャンク」だけに残ります。重なりは境界での右文脈をモデルに与えるためのもので、同じ音声を2回文字起こしするためではありません。ここを間違えると30分ごとに重複文が出ます。

*調整ポイント*：`audio.chunk_seconds`、`audio.chunk_overlap_seconds`。サンプリングレートは 16000 のままにしてください。

### 5.2 話者分離（`sdts/diarize.py`、pyannote）

`Diarizer` がトークンを使って `pyannote/speaker-diarization-community-1` を読み込み、各チャンクで `diarize_array()` を呼びます。出力は `Turn` のタイムラインだけで、文字の知識はありません。

*効くパラメータ*：

- `diarization.num_speakers`：精度への影響が最大。人数が分かっていれば指定し、`--diarize-only` で先にタイムラインを確認できます。
- `diarization.min_duration_off: 1.0`：同一話者のターン内の短い休止を埋めます。28分のサンプルでは422断片が101ターンに減り、話者も全員残りました。
- `diarization.mode: exclusive`：重なり発言を明示的に1人に割り当て、読みやすい文字稿にします。

エアギャップ環境では、単体で完結している pyannote パイプラインを `git lfs clone` して `Pipeline.from_pretrained("/path/to/local/dir")` から読み込めます。埋め込みが使えない場合、パイプラインは**警告を出して**劣化し、検証できない同一性を黙って主張しません。

### 5.3 音声認識（`sdts/asr.py`、faster-whisper / Whisper）

`FasterWhisperEngine.transcribe()` が CTranslate2 経由で `large-v3-turbo` を動かし、単語タイミング付きの `Segment` を返します。Whisper は**話者を認識しません**：人が切り替わる箇所で文を切ることはありますが、その人が誰かは分かりません。

*効くパラメータ*：`asr.language`（指定すれば自動検出をスキップ）、`asr.initial_prompt`（人名・専門用語）、`asr.vad_filter`（無音と幻覚）、そして `asr.condition_on_previous_text: true`。本プロジェクトの日本語サンプルでは、オンで97/98文、オフで3/42文に句読点が付きました。句読点は後処理ではなく Whisper 自身が生成します。

### 5.4 強制アライメント（`sdts/align.py`、任意）

Whisper 自身の単語時刻は ±200〜300ms 程度の誤差があります。単語単位の帰属が必要なときだけ、`align.enabled: true` と `merge.granularity: word` を同時に設定します。wav2vec2 CTC は `whisperx.alignment` 経由でのみ呼び出し、NLTK の `punkt_tab` も必要です（`python -m nltk.downloader punkt_tab`）。文単位の出力には不要なので、既定では両方オフです。

### 5.5 チャンク間の話者統一（`sdts/pipeline.py`）

pyannote は呼び出しごとに番号を振り直すため、チャンク3の `SPEAKER_00` とチャンク4の `SPEAKER_00` は無関係です。ローカルクラスタごとに最大5件の最長ターンを wespeaker で埋め込み、平均とL2正規化を行い、コサイン距離でクラスタリングしたうえで、グローバルな `SPEAKER_00…N` に振り直します。埋め込みモデルが使えない場合は位置情報にフォールバックし、**警告を出します**。

### 5.6 融合（`sdts/fuse.py` —— 核心）

「重なりが最大の話者に Whisper のセグメント全体を割り当てる」という素朴な方法では、短い相槌が消え、人が替わる場所もずれた単語で切れます。ここでは各単語を4段階で決めます：

1. 加算した重なりが単語長の60%以上 → その話者に確定。
2. そうでなければ、単語の中心点を含む話者。
3. さらにそうでなければ、最大の重なり。
4. 重なりが全く無ければ、`snap_tolerance`（0.5秒）以内の最も近いターンへスナップ。

同じ話者の連続する単語を `Utterance` にまとめます。別の話者がその文の少なくとも `min_part_share`（0.25）を占める場合だけ分割し、切れ目は単語境界か句読点に置きます。テキストを1文字ずつ再構成しないため、日本語の句読点が壊れません。

### 5.7 名前・統合・出力（任意）

`identify.py` は保存済みの話者ベクトルをローカルの SQLite 声紋DBと照合し、`speaker_display` を埋められます。`python -m sdts calibrate --pairs pairs.csv` を実行するまでは閾値は暫定値です。表示名と生のクラスタは別の決定であり、耳で確認する手順は [§6](#6-日常的な使い方)を参照してください。

---

## 6. 日常的な使い方

```mermaid
flowchart LR
    A["新規ジョブ<br/>アップロード / ローカルパス"] --> B["単一ワーカーのキュー<br/>リアルタイム進捗"]
    B --> C["ジョブ画面<br/>試聴 · 改名 · 統合 · 声紋登録"]
    C --> D["中間成果物<br/>segments + turns + vectors"]
    D --> E["リプレイ / パラメータ実験<br/>融合と識別のみ"]
    E --> F["評価<br/>gold JSON との DER / WER"]
```

| やりたいこと | 方法 |
|---|---|
| ブラウザで試す | `pip install "sdts[web]"` → `python -m sdts serve --open-browser` → <http://127.0.0.1:8765/> |
| 1人が複数の `SPEAKER_0i` に分かれている | ジョブ画面で該当カードにチェック → **選択を統合**（取り消し可）→ **声紋登録**を1回だけ |
| 再認識せずに閾値を試す | ジョブ画面の **パラメータ実験**。`fuse → identify → export` だけを実行（最大24通り） |
| 精度を数値で見る | 人手修正した gold JSON（結果JSONと同じ形）を用意し、**評価**で DER / WER を算出 |
| 次の音声でもその声を認識させたい | Web の **声紋登録**、または CLI `python -m sdts enroll --name … --audio sample.wav` |
| CLI でラベル付けしたい | `python -m sdts labels init out/file.json`、`*.review.html` を編集、`python -m sdts labels apply out/file.json --labels out/file.labels.json` |

ワークベンチは既定で `127.0.0.1` にバインドし、`--allow-remote` なしでは公開アドレスへのバインドを拒否します。書き込みは `Origin` を検査し、声紋ベクトルをブラウザへ送ることはありません。前提は単一の信頼できるローカル環境です。詳細は [docs/web-ui.md](docs/web-ui.md)。

> リプレイには中間成果物が必要で、リプレイ機能以降に作られたジョブだけが保存します。古いジョブは再認識するまでリプレイできません。リプレイで変えられるのは融合と識別で、ASR・話者分離・チャンク間クラスタリングは変えられません。

---

## 7. 結果を信じる前に

| 症状 | 考えられる原因 | 対処 |
|---|---|---|
| 話者が多すぎる／少なすぎる | 話者数の指定が誤り | `--num-speakers` を渡し、`--diarize-only` と `speaker_stats` で確認 |
| 1人が複数の `SPEAKER_0i` になる | 分離が同じ声を細かく切った | Web でクラスタを統合し、統合後の声を1回だけ登録 |
| 文に前後の人の言葉が混ざる | 短い割り込みでは分割条件に達しない | リプレイで `merge.min_part_share`（0.10 / 0.15 / 0.25）をスイープしテキストを比較 |
| 2人が同時に話す | pyannote は片方しか割り当てられない | `mode: exclusive` で明示的に扱い、重なり区間は人に確認させる |
| 無音や音楽で存在しない文が出る | Whisper の幻覚 | `vad_filter: true`、`avg_logprob < -1.0` のセグメントを除外 |
| 人名や専門用語の表記が変 | デコーディングのヒント不足 | 短い `initial_prompt` に期待する用語を入れる |
| 日本語の単語区切りが変 | 単語という単位自体が曖昧 | 既定の `granularity: segment` を維持 |
| 自動で付いた名前が怪しい | 閾値が未較正 | `review` モードで試聴してから、`calibrate` で較正 |

本プロジェクトの28分日本語サンプル・RTX 5090 での実測：デコード1.6秒、話者分離13秒、ASR約50秒、融合＋出力1秒未満 — **90発言 / 4話者を約83秒（RTF 0.047）**。RTX 4090 クラスで1時間の16 kHz音声なら、デコード約5秒＋ASR約55秒＋分離約110秒です。CPU/int8 は RTF 0.6〜0.8 程度で、夜間バッチ向きです。

音声と文字起こしは機微な情報です。パイプライン・声紋DB・Web UI はいずれもローカル実行を前提としています。`PYANNOTE_METRICS_ENABLED=0` で pyannote のテレメトリは既定でオフ、声紋DBは単一マシンの平文 SQLite で暗号化やユーザー権限はありません。

---

## 8. よくある質問

### 混同されやすい概念

| 同じではないもの | 違い |
|---|---|
| **話者分離（diarization）** と **話者識別（identification）** | pyannote が返すのは「4.1秒〜9.5秒は話者A」という情報だけです。そのクラスタを実名に対応づけるのは別の声紋登録／識別ステップで、既定ではオフです。 |
| `speaker` と `speaker_display` | `speaker` は生のクラスタID（`SPEAKER_00`）、`speaker_display` は任意の人名です。出力では後者が優先されます。 |
| **改名** と **統合** | 改名はこの文字起こし内のラベルを1つ変えるだけ。統合は複数クラスタを同じ声と宣言し、全発言・ターン・ベクトル・出力を書き換えます。 |
| **リプレイ** と **新規ジョブ** | リプレイは保存済みの segments / turns / ベクトルを使い、融合・識別・出力だけを再実行します。新規ジョブは高価な ASR と話者分離をやり直します。 |
| `granularity: segment` と `word` | 既定の segment は Whisper の文をそのまま残します。word は強制アライメントと NLTK データが必要で、単語単位の帰属が要るときだけ使います。 |

### 設定とモデル

**pyannote に話者数を事前に指定できますか？**
できます。YAML の `diarization.num_speakers: 4`、CLI の `--num-speakers 4`、Web の新規ジョブフォームの同じ欄で指定します。まず `--diarize-only` でタイムラインを安く確認するのがおすすめです。間違った指定は指定しないより厄介で、少なすぎると別人をまとめ、多すぎると一人を分割してしまいます。**適用範囲**：`min_speakers` / `max_speakers` も設定とCLIに存在しますが、pyannote へ渡すのは単一ファイル用の `Diarizer.diarize()` だけです。CLI / Web のチャンク処理は `diarize_array()` を呼び、`num_speakers` しか渡しません。ジョブでは範囲指定に頼らないでください。

**Whisper と pyannote、どちらが先に動きますか？**
各チャンク内では `Diarizer.diarize_array()`（pyannote）が先、ASR エンジン（Whisper）が後です。任意のアライメントはその後。両者がラベルを交換するのは `fuse()` が `Segment` と `Turn` を結合するときだけなので、どちらかを差し替えても影響は1モジュール内です。

**チャンク設定は何を変えるの？**
`chunk_seconds: 1800` は一度に最大30分だけデコードして GPU メモリを一定に保ちます。`chunk_overlap_seconds: 15` は境界での右文脈をモデルに与えます。各チャンクは中心点が自分の stride 内にあるものだけ残すので、重なりによって文が重複することはありません。`audio.sample_rate` は変更しないでください（Whisper も pyannote も 16000 を要求します）。

**GPU なしでも動きますか？オフラインでも？**
動きます。`--device cpu --compute-type int8` で RTF 0.6〜0.8（おおよそリアルタイム）です。初回は Hugging Face から Whisper の重みとゲート付き pyannote パイプラインを取得する必要があります。エアギャップ環境なら、単体で完結する pyannote リポジトリを `git lfs clone` してローカルから読み込めます。CLI 自身は外部へ情報を送らず、Web ワークベンチは `127.0.0.1` にバインドします。

### 結果と精度

**`SPEAKER_00` は人の名前ですか？**
違います。このジョブ内でだけ意味を持つクラスタIDです。Web で名前を入力すると `speaker_display` が書かれてそのジョブの出力が再生成されますが、声紋は作られません。今後の音声でその声を認識させたいなら **声紋登録** または `sdts enroll` を使ってください。

**なぜ文に前後の人の言葉が混ざるの？**
2人目がその文の少なくとも `min_part_share`（0.25）を占めないと分割されないため、短い相槌は支配的な話者の発言に折り込まれます。Whisper の単語時刻がずれて境界語が変わることもあります。リプレイで `merge.min_part_share` を 0.10 / 0.15 / 0.25 とスイープしてテキストを比べてみてください。あるクラスタにずっと別人の長い区間が混じっているなら、それは話者分離側の問題で、`num_speakers` の調整か統合が必要です。

**1人が複数のクラスタに分かれるのはなぜ？統合は何を変える？**
pyannote は休止ごとに分割し、声が短いと安定したクラスタを作れません。**選択を統合** はそれらのIDを同一とみなし、全発言・ターン・ベクトル・出力を最初に選んだIDへ移します。スナップショットからの取り消しもできます。音声そのものは変更しません。**統合してから声紋登録** すれば、その人の全サンプルから登録できます。

**0.70 / 0.55 の一致閾値はそのまま信じていい？**
いいえ、暫定値です。まず `mode: review` で候補を試聴し、自分のラベル付きペアで `python -m sdts calibrate --pairs pairs.csv` を実行してから `auto` に切り替えてください。Web のジョブ画面は受理済み候補にワンクリックの **採用** を用意しているので、名前を採用するために再認識する必要はありません。

**どの出力ファイルが正ですか？**
JSON です。`.txt` / `.srt` / `.md` はそこから描画したもので、改名・統合・リプレイの後に再生成されます。`meta` には使用モデル、所要時間、RTF が記録されています。

**長い ASR の前に話者のタイムラインだけ見たい**
`python -m sdts call.mp3 --diarize-only` でタイムラインを JSON 表示して終了します。pyannote のモデルと token は使いますが、Whisper は完全にスキップします。

**閾値を変えた効果はどう測る？**
結果 JSON をコピーして人手修正した gold ファイル（utterance 構造は同じ）を用意し、Web の **評価** ページか `POST /api/eval` で DER、WER/CER、漏検／誤検／混同の内訳を出します。リプレイと評価はセットで使う設計です。

### 日常的な落とし穴

**日本語の句読点が消えた**
`condition_on_previous_text: false` だと、初期プロンプトが効かなくなった後に Whisper が無句読点の文体へ収束します。`true`（本プロジェクトの既定）に戻してください。`initial_prompt` は人名など短く書くこと。長くしても句読点は改善しません。句読点復元モデルを足すのは適切ではありません（主要モデルは日本語非対応です）。

**古いジョブがリプレイできない**
リプレイは保存済みの segments / turns / ベクトルを読みます。リプレイ機能より前に作られたジョブにはそれらが無いため、一度だけ再認識が必要です。新しいジョブでも、リプレイで変えられるのは ASR・話者分離・チャンク間クラスタリングより後の部分だけです。

**Web ワークベンチを同僚に公開できる？**
そのままではできません。認証が無いため、`--allow-remote` を付けない限り非ループバック側へのバインドを拒否し、付けた場合も同一オリジン検査だけです。単一の信頼できるローカル環境が前提です。共有するなら前に認証を置き、声紋DBも信頼できるストレージに置いてください。

**リアルタイム文字起こしはできる？**
できません。本設計はファイルバッチです。ASR をスライディングウィンドウにすることは可能ですが、pyannote のオフラインパイプラインをオンラインクラスタラーに置き換え、話者同一性も動的 centroid へ移す必要があります。設定トグルではなく、別プロジェクトの話です。

---

## 9. さらに深く

- [docs/web-ui.md](docs/web-ui.md) —— 各画面、REST エンドポイント、リプレイ／スイープ、gold JSON 形式、セキュリティ境界。
- [docs/speaker-identity-plan.md](docs/speaker-identity-plan.md) —— なぜ名前は「話者分離」ではなく「登録」なのか、閾値と同意範囲の設計。
- [configs/example-ja.yaml](configs/example-ja.yaml) —— 全設定項目に説明のコメント付き。
- [CHANGELOG.md](CHANGELOG.md) と [docs/versioning.md](docs/versioning.md) —— 変更履歴とリリース手順。
- `python -m sdts --help`、`python -m sdts serve --help` —— 全 CLI オプション。

拡張するときは `sdts/asr.py` の `AsrEngine` プロトコルを実装して登録します。`Word` リスト付きの `Segment` を返す限り、下流は一切変わりません。意図的にやらないことも2つあります：人が実際に言ったことを LLM で書き換えること、ストリーミングとファイルバッチを混ぜること（pyannote のパイプラインはそもそもオフラインです）。
