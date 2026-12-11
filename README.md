# SDTS — Speaker-diarized transcription

> Language: [中文](README.zh.md) | **English** | [日本語](README.ja.md) · Version: **0.3.0** · [Changelog](CHANGELOG.md) · [Release process](docs/versioning.md) · [Web workbench](docs/web-ui.md)

Give it a recording; get back a transcript that says **who** spoke **when**:

```text
[00:00:04.120] SPEAKER_00: それでは、本日の議題を始めます。
[00:00:09.480] SPEAKER_01: よろしくお願いします。
[00:00:12.010] SPEAKER_02: 一点だけ確認させてください。
```

One line is one sentence, with the speaker label and the original punctuation kept. Word-level timing is optional and off by default.

---

## Start here

This README is written for a first-time user who has heard of Whisper and pyannote but has not combined them before. In about ten minutes you should be able to answer:

- Which library writes the text, and which one decides who said it?
- How are those two independent results joined without dropping a sentence?
- What has to be installed or approved before the first run?
- Which two or three settings actually move accuracy?

If you already know the stack and want reference material, go straight to [§9 Going further](#9-going-further).

---

## 1. The whole pipeline in one picture

```mermaid
flowchart TD
    A["Audio file<br/>mp4 / m4a / mp3 / wav / webm"] --> B["ffmpeg<br/>probe + decode to 16 kHz mono"]
    B --> C["Chunk planner<br/>30 min windows, 15 s overlap"]
    C --> D{"For each chunk"}

    D --> E["pyannote community-1<br/><b>who speaks when</b><br/>→ Turns"]
    D --> F["faster-whisper large-v3-turbo<br/><b>what was said</b><br/>→ Segments + Words"]

    E --> G["Optional: wav2vec2 CTC alignment<br/>precise word boundaries"]
    F --> G
    G --> H["wespeaker embeddings<br/>reconcile local SPEAKER ids<br/>across chunks"]
    H --> I["fuse.py<br/>assign words / sentences<br/>to one speaker"]
    I --> J["TranscriptResult"]
    J --> K["json · txt · srt · md"]
```

The two colored-in branches are independent on purpose:

| Technology | Question it answers | Output in this project |
|---|---|---|
| **ffmpeg** | How do I read this container at all? | 16 kHz mono float samples |
| **pyannote** (`speaker-diarization-community-1`) | *Who* is speaking at each moment? | `Turn(start, end, speaker)` |
| **faster-whisper** (`large-v3-turbo`) | *What* was said, and roughly when? | `Segment(text, words, language)` |
| **WhisperX** (`alignment` only, optional) | Exactly where does each word start/end? | refined `Word(start, end)` |
| **wespeaker** (optional) | Are these two chunks talking to the same person? | global `SPEAKER_00…N` labels |
| **our own `fuse.py`** | Which speaker owns each word and sentence? | `Utterance(speaker, start, end, text)` |

A common question is "why not just use `whisperx --diarize`?". One-call diarization is convenient for a demo, but here it would hide three things we need: control of the pyannote version and speaker numbering, reconciliation across chunks, and a fusion step that never discards a word. WhisperX is therefore imported **only** as the CTC aligner (`whisperx.alignment`), never as the diarizer.

---

## 2. What you need before the first run

| Requirement | Why | Notes |
|---|---|---|
| Python **3.11 or 3.12** | pyannote 4.x needs ≥3.11; WhisperX caps below 3.14 | Do not use 3.13: the ctranslate2/torchcodec wheel matrix is not reliable there |
| **ffmpeg** with matching shared libs | ffmpeg decodes the container; `torchcodec` loads the same libs | `ffmpeg -version`; if torchcodec fails to load, install via `conda install -c conda-forge ffmpeg` |
| NVIDIA GPU (recommended) | ASR and diarization are many times faster | CUDA 12.8 wheels are needed for RTX 50xx / Blackwell; check `torch.cuda.is_available()` |
| Hugging Face token | `speaker-diarization-community-1` is a **gated** model | Accept its terms at [the model page](https://hf.co/pyannote/speaker-diarization-community-1), then export `HF_TOKEN` or run `hf auth login`. Never commit the token into YAML |
| A quiet, legible recording | Garbage in, garbage out | Close-talk or meeting-room audio with 16 kHz or better works best |

```bash
# 1. environment
python3.12 -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. NVIDIA GPU: install CUDA torch BEFORE anything overwrites it
#    (PyPI's default torch wheel is CPU-only on Windows)
pip install --index-url https://download.pytorch.org/whl/cu128 \
    torch==2.8.0+cu128 torchaudio==2.8.0+cu128
python -c "import torch; print(torch.cuda.is_available())"

# 3. token, after accepting the pyannote terms
export HF_TOKEN=hf_xxxxxxxxxxxxxxxxx

# 4. install check: no model download, no GPU needed
python -m pytest -q
```

CPU-only installs work with `--device cpu --compute-type int8`, but expect roughly realtime speed instead of ~20x.

> **Licensing in one line:** Whisper weights and faster-whisper are MIT, pyannote's library is MIT, the pyannote community-1 **weights are CC-BY-4.0** (commercial use allowed, attribution required, gated), wespeaker is CC-BY-4.0, WhisperX is BSD-2. ffmpeg licensing depends on how your binary was built — avoid shipping a GPL-enabled binary inside a closed product.

---

## 3. First run

```bash
# Japanese meeting, four participants known in advance
python -m sdts meeting.mp4 --language ja --num-speakers 4

# English interview on CPU
python -m sdts interview.wav --language en --device cpu --compute-type int8

# Look at the speaker timeline BEFORE committing to a long ASR job
python -m sdts call.mp3 --diarize-only

# Keep settings in a file; CLI flags override the file
cp configs/example-ja.yaml config.yaml
python -m sdts meeting.mp4 --config config.yaml
```

Results land in `out/<name>_<hash>.{json,txt,srt,md}` (formats configurable). The JSON is the source of truth; text exports are regenerated from it after a rename or merge:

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

`speaker` is the raw cluster id. `speaker_display`, when set, is the human name shown in exports; they are deliberately different fields.

---

## 4. How the pieces call each other

```mermaid
sequenceDiagram
    autonumber
    actor You
    participant CLI as python -m sdts
    participant P as Pipeline.run
    participant AU as audio.py / ffmpeg
    participant DI as Diarizer / pyannote
    participant AS as ASR engine / faster-whisper
    participant AL as Aligner / WhisperX
    participant FU as fuse.py
    participant ID as identify.py / registry
    participant RE as render.py

    You->>CLI: audio file + flags or YAML
    CLI->>P: Pipeline(cfg).run(path)
    P->>AU: probe + plan_chunks
    loop every 30-min chunk
        P->>AU: decode [start, end] to 16 kHz float32
        P->>DI: diarize_array(audio) → Turns
        P->>AS: transcribe(audio) → Segments + Words
        opt align.enabled = true
            P->>AL: align(segments, audio) → refined Words
        end
        Note over P: keep only items whose midpoint<br/>falls inside this chunk's stride
    end
    P->>P: _reconcile_speakers() with wespeaker<br/>→ global SPEAKER_0i
    P->>FU: fuse(segments, turns, merge cfg) → Utterances
    opt identification.enabled = true
        P->>ID: identify_speakers() → speaker_display
    end
    P->>RE: write_all() → json / txt / srt / md
    P-->>You: TranscriptResult + files under out/
```

Each stage boundary uses the dataclasses in `sdts/types.py`, never a library's native dictionary. That is the seam that lets you replace the ASR engine or the diarizer without touching the fusion code:

| Data shape | Meaning | Produced by |
|---|---|---|
| `Word(start, end, text, score)` | one token and its timing | ASR engine, optionally refined by the aligner |
| `Segment(start, end, text, words, language)` | what Whisper heard in one stretch | ASR engine |
| `Turn(start, end, speaker)` | who owned that stretch | pyannote, via `Diarizer` |
| `Utterance(speaker, start, end, text, words, speaker_display)` | one sentence attributed to one speaker | `fuse()` |
| `TranscriptResult(utterances, speakers, duration, meta)` | the whole file, plus run metadata | `Pipeline.run()` |

---

## 5. What happens at each step, and what to tune

### 5.1 Decode and chunk (`sdts/audio.py`)

ffmpeg probes the file and decodes 30-minute windows that overlap by 15 seconds. Each chunk only **owns** `[start, start + 1785s)`; a word or turn is kept by the chunk containing its midpoint. The overlap exists to give the models right-context at the boundary — it is not there to transcribe speech twice. Getting this wrong puts duplicate sentences at every 30-minute mark.

*Knobs:* `audio.chunk_seconds`, `audio.chunk_overlap_seconds`. Keep the sample rate at 16000.

### 5.2 Diarization (`sdts/diarize.py`, pyannote)

`Diarizer` loads `pyannote/speaker-diarization-community-1` with your token and calls `diarize_array()` on each chunk. Its output is a timeline of `Turn`s — it knows nothing about words.

*Knobs that matter:*

- `diarization.num_speakers`: the single biggest accuracy lever. Set it when you know the count; `--diarize-only` lets you inspect the timeline cheaply first.
- `diarization.min_duration_off: 1.0`: fills short gaps inside one person's turn. On a 28-minute sample this reduced 422 fragments to 101 turns without losing a speaker.
- `diarization.mode: exclusive`: assigns overlapping speech to one speaker explicitly, which suits a readable transcript.

For an air-gapped machine, `git lfs clone` the self-contained pyannote pipeline once and load it from disk with `Pipeline.from_pretrained("/path/to/local/dir")`. If embeddings are unavailable the pipeline degrades **loudly** with a warning — it never silently claims an identity it cannot verify.

### 5.3 ASR (`sdts/asr.py`, faster-whisper / Whisper)

`FasterWhisperEngine.transcribe()` runs `large-v3-turbo` through CTranslate2 and returns `Segment`s with optional word timings. Whisper is **not speaker-aware**: it can split a sentence exactly where a person changes, but it does not know who that person is.

*Knobs that matter:* `asr.language` (set it to skip detection), `asr.initial_prompt` (names and jargon), `asr.vad_filter` (silence and hallucinations), and `asr.condition_on_previous_text: true` — on this project's Japanese sample, 97/98 sentences were punctuated with it on versus 3/42 with it off. Punctuation comes from Whisper itself, not from a post-processing model.

### 5.4 Forced alignment (`sdts/align.py`, optional)

Whisper's own word timings are approximate (±200–300 ms). When you need per-word attribution, set `align.enabled: true` together with `merge.granularity: word`: the wav2vec2 CTC aligner is reached through `whisperx.alignment` only, and NLTK's `punkt_tab` must be installed (`python -m nltk.downloader punkt_tab`). Sentence-level output needs none of this, so both are off by default.

### 5.5 Cross-chunk speaker reconciliation (`sdts/pipeline.py`)

pyannote numbers speakers per call, so `SPEAKER_00` in chunk 3 has nothing to do with `SPEAKER_00` in chunk 4. The pipeline embeds up to five longest turns per local cluster with wespeaker, averages and L2-normalises them, clusters on cosine distance, then renumber everything as global `SPEAKER_00…N`. If the embedding model is unavailable it falls back to positional mapping **with a warning**.

### 5.6 Fusion (`sdts/fuse.py` — the core)

The naive approach — "label a whole Whisper segment by whichever speaker overlaps most" — loses short back-channels and cuts sentences at the wrong word. Here each word is assigned with four fallbacks:

1. weighted overlap ≥ 60 % of the word → that speaker;
2. otherwise the speaker owning the word's midpoint;
3. otherwise the largest overlap;
4. if there is no overlap at all, snap to the nearest turn within `snap_tolerance` (0.5 s).

Consecutive words with the same speaker become an `Utterance`. A sentence is split only when a second speaker holds at least `min_part_share` (0.25) of it, and the break is placed on a word or punctuation boundary. Text is never rebuilt character by character, so Japanese punctuation survives.

### 5.7 Names, merges and exports (optional)

`identify.py` can match the saved speaker vectors against a local SQLite voice registry and fill `speaker_display`. Thresholds are placeholders until you run `python -m sdts calibrate --pairs pairs.csv`. A display name is a separate, explicit decision from a raw cluster; see [§6](#6-everyday-workflows) for the UI that does this by ear.

---

## 6. Everyday workflows

```mermaid
flowchart LR
    A["New job<br/>upload / local path"] --> B["Single-worker queue<br/>live stage progress"]
    B --> C["Job page<br/>listen · rename · merge · enrol"]
    C --> D["Saved artifacts<br/>segments + turns + vectors"]
    D --> E["Replay / sweep<br/>fusion + identification only"]
    E --> F["Evaluation<br/>DER / WER vs gold JSON"]
```

| I want to… | Do this |
|---|---|
| Try it in a browser | `pip install "sdts[web]"` then `python -m sdts serve --open-browser` → <http://127.0.0.1:8765/> |
| Fix a person split across many `SPEAKER_0i` | On the job page, tick their cards → **Merge selected** (undo is available) → **Enrol voice** once |
| Try different thresholds without re-transcribing | Job page → **Parameter sweep**; only `fuse → identify → export` runs (≤24 variants) |
| Measure accuracy | Prepare a corrected gold JSON (same shape as the result JSON) → **Evaluate** for DER / WER |
| Remember a voice for future files | Web **Enrol voice**, or CLI `python -m sdts enroll --name … --audio sample.wav` |
| Label a recording via CLI instead | `python -m sdts labels init out/file.json`, edit `*.review.html`, then `python -m sdts labels apply out/file.json --labels out/file.labels.json` |

The workbench binds to `127.0.0.1` by default, refuses a public bind without `--allow-remote`, checks the `Origin` of writes, and never sends voice vectors to the browser. It is for one trusted local machine. Full details: [docs/web-ui.md](docs/web-ui.md).

> Replays need artifacts, which only jobs created after the replay feature save. An older job cannot be replayed until it is transcribed again. Replaying can change fusion and identification, not ASR, diarization or cross-chunk clustering.

---

## 7. Before you trust the output

| Symptom | Likely cause | What to do |
|---|---|---|
| Too many or too few speakers | speaker count guess is wrong | pass `--num-speakers`, inspect with `--diarize-only`, check `speaker_stats` |
| One person appears as many `SPEAKER_0i` | diarization split one voice | merge the clusters in the web UI, then enrol that single merged voice |
| A phrase contains words from the person before/after | a short interruption was not enough to split the sentence | sweep `merge.min_part_share` (0.10 / 0.15 / 0.25) via replay and compare text |
| Two people talking at once | pyannote assigns one of them | `mode: exclusive` makes this explicit; flag overlap regions for human review |
| Invented sentences in silence/music | Whisper hallucination | `vad_filter: true`, reject segments with `avg_logprob < -1.0` |
| Names or jargon spelled oddly | no decoding hint | short `initial_prompt` with the expected terms |
| Japanese word boundaries look wrong | ill-defined word units | stay with the default `granularity: segment` |
| Automatic name matching looks wrong | thresholds are uncalibrated | use `review` mode, listen first, and run `calibrate` on labelled pairs |

Measured on this project's 28-minute Japanese sample on an RTX 5090: decode 1.6 s, diarization 13 s, ASR ~50 s, fusion+render <1 s — **90 utterances / 4 speakers in ~83 s (RTF 0.047)**. A 1-hour 16 kHz recording is roughly 5 s decode + 55 s ASR + 110 s diarization on an RTX 4090-class card. CPU/int8 is around 0.6–0.8 RTF, usable for overnight batches rather than interactive work.

Audio and transcripts are sensitive data: the whole pipeline, registry and web UI are designed to run locally. pyannote telemetry is off via `PYANNOTE_METRICS_ENABLED=0`; the voice registry is plain SQLite on one trusted machine, with no encryption or user permissions.

---

## 8. Common questions

### Concepts that are easy to mix up

| Not the same | Difference |
|---|---|
| **Diarization** vs **identification** | pyannote only says "speaker A spoke from 4.1 s to 9.5 s". Mapping that cluster to a real name is a separate enrolment/identification step, off by default. |
| `speaker` vs `speaker_display` | `speaker` is the raw cluster id (`SPEAKER_00`); `speaker_display` is the optional human name. Exports show the latter when present. |
| **Rename** vs **Merge** | Renaming changes one label for this transcript only. Merging declares several clusters to be the same voice and rewrites all utterances, turns, vectors and exports. |
| **Replay** vs **a new job** | Replay reuses saved segments/turns/vectors and only redoes fusion + identification + export. A new job repeats the expensive ASR and diarization. |
| `granularity: segment` vs `word` | Segment mode is the default and preserves Whisper's sentences. Word mode needs forced alignment plus NLTK data and is only useful for per-word attribution. |

### Settings and models

**Can pyannote be told how many speakers are in the recording?**
Yes. Set `diarization.num_speakers: 4` in YAML, pass `--num-speakers 4` on the CLI, or use the same field in the web form. Run `--diarize-only` first to inspect the timeline cheaply. A wrong count is worse than no count: too few merges different people, too many splits one person. **Scope note:** `min_speakers` / `max_speakers` also exist in the config and CLI, but they are only forwarded by the single-file `Diarizer.diarize()` API. The chunked CLI/web pipeline calls `diarize_array()`, which forwards only `num_speakers` — do not rely on the range fields for jobs.

**Which runs first, Whisper or pyannote?**
Inside each chunk the code calls `Diarizer.diarize_array()` (pyannote) first and the ASR engine (Whisper) second; optional wav2vec2 alignment follows both. They do not exchange labels until `fuse()` joins `Segment`s with `Turn`s, which is why swapping either engine is local to one module.

**What do the chunk settings actually change?**
`chunk_seconds: 1800` decodes at most 30 minutes at a time so GPU memory stays flat; `chunk_overlap_seconds: 15` gives the models context at the boundary. Each chunk keeps only items whose midpoint falls in its own stride, so the overlap does not duplicate sentences. Do not change `audio.sample_rate` — both Whisper and pyannote require 16000.

**Can this run without a GPU or without internet?**
CPU works with `--device cpu --compute-type int8` at roughly 0.6–0.8 RTF (about realtime). The first run needs the Whisper weights and the gated pyannote pipeline from Hugging Face. For an air-gapped machine, `git lfs clone` the self-contained pyannote repo once and load it from disk; the CLI itself never phones home, and the workbench binds to `127.0.0.1`.

### Results and accuracy

**Is `SPEAKER_00` a real person's name?**
No. It is a cluster id that is only meaningful inside this run. Typing a name in the web UI writes `speaker_display` and regenerates exports for that job; it does not create a voiceprint. Use **Enrol voice** (or `sdts enroll`) when you want future recordings to match that voice.

**Why does one sentence contain words from the person before or after?**
A second speaker must hold at least `min_part_share` (0.25) of a sentence before it is split, so short back-channels get folded into the dominant speaker. Approximate Whisper word timings can move a boundary word too. Try a replay sweep with `merge.min_part_share` 0.10 / 0.15 / 0.25 and compare the text. A long stretch of the wrong speaker inside one cluster is a different problem — diarization itself — and needs `num_speakers` tuning or a merge.

**Why is one person split across many clusters, and what does Merge change?**
pyannote splits on pauses, and a weak/short voice may not produce enough samples for a stable cluster. **Merge selected** makes those ids one identity: utterances, turns, vectors and exports all move to the first selected id, with a snapshot you can undo. Merge does not touch the audio. Enrol *after* merging so the voiceprint is built from all of that person's samples.

**Are the 0.70 / 0.55 match thresholds safe?**
No — they are placeholders. Use `mode: review`, listen to the suggested matches, and run `python -m sdts calibrate --pairs pairs.csv` on your own labelled pairs before switching to `auto`. The web job page has a one-click **Apply** for accepted suggestions so you never need to re-transcribe just to accept a name.

**Which output file is authoritative?**
The JSON. `.txt`, `.srt` and `.md` are renderings of it and are regenerated after a rename, merge or replay. The `meta` block records the models, timing and RTF used for that run.

**Can I check the speaker timeline before paying for a full ASR run?**
Yes: `python -m sdts call.mp3 --diarize-only` prints the timeline as JSON and exits. It still uses the pyannote model and token, but skips Whisper entirely.

**How do I measure whether a threshold change helped?**
Correct a copy of the result JSON into a gold file (same utterance shape) and use the web **Evaluate** page or `POST /api/eval` to get DER, WER/CER and the miss/false-alarm/confusion breakdown. Replays and evaluation are designed to be used together.

### Day-to-day pitfalls

**Why did Japanese punctuation disappear?**
`condition_on_previous_text: false` makes Whisper settle into an unpunctuated style after the initial prompt wears off. Keep it `true` (the default here). Use a short `initial_prompt` for names; a longer prompt does not help punctuation. Do not bolt on a punctuation-restoration model — the common ones do not support Japanese.

**Why can't I replay an older job?**
Replay reads segments, turns and vectors saved at transcription time. Jobs created before artifacts existed have none, so they must be transcribed once more. Even for new jobs, replay cannot change ASR, diarization or cross-chunk clustering — only the tail of the pipeline.

**Can I expose the web workbench to teammates?**
Not as-is. It has no login, so it refuses a non-loopback bind unless `--allow-remote` is passed, and then only with same-origin checks. It is built for one trusted local machine; put authentication in front of it if you must share it, and keep the voice registry on trusted storage.

**Can it transcribe live audio?**
No. This is a file-batch design. Keeping the ASR stage on a sliding window would be possible, but pyannote's offline pipeline would need to be replaced with an online clusterer, and identity tracking would have to move to running centroids. That is a separate project, not a config toggle.

---

## 9. Going further

- [docs/web-ui.md](docs/web-ui.md) — pages, REST endpoints, replay/sweep, gold JSON format, security boundary.
- [docs/speaker-identity-plan.md](docs/speaker-identity-plan.md) — why names are enrolment rather than diarization, thresholds and consent model.
- [configs/example-ja.yaml](configs/example-ja.yaml) — every config key with an inline explanation.
- [CHANGELOG.md](CHANGELOG.md) and [docs/versioning.md](docs/versioning.md) — what changed and how releases are cut.
- `python -m sdts --help` and `python -m sdts serve --help` — complete CLI flags.

To extend the pipeline, implement the `AsrEngine` protocol in `sdts/asr.py` and register it; as long as you return `Segment`s with `Word` lists, nothing downstream changes. Two deliberate non-goals: no LLM rewriting of what people actually said, and no streaming/file-batch hybrid — pyannote's pipeline is offline by design.
