# SDTS — 带说话人归属的语音转录

> 语言：[English](README.md) | **中文** | [日本語](README.ja.md) · 版本：**0.3.0** · [更新日志](CHANGELOG.md) · [发布流程](docs/versioning.md) · [Web 工作台](docs/web-ui.md)

给它一段录音，得到一份知道「**谁**在**什么时候**说了**什么**」的文字稿：

```text
[00:00:04.120] SPEAKER_00: それでは、本日の議題を始めます。
[00:00:09.480] SPEAKER_01: よろしくお願いします。
[00:00:12.010] SPEAKER_02: 一点だけ確認させてください。
```

一行就是一个完整句子，保留原始标点与说话人编号。词级时间戳是可选功能，默认关闭。

---

## 先读这里

这份 README 面向第一次接触 Whisper 和 pyannote、但还没把两者组合用过的读者。读完大约十分钟，你应该能回答：

- 哪个库负责写出文字，哪个库判断是谁说的？
- 两份互相独立的结果如何合并，才不会丢句子？
- 第一次运行前，需要安装或申请什么？
- 哪两三个设置真正影响准确率？

如果你已经熟悉这套技术栈，只想查资料，直接跳到 [§9 延伸阅读](#9-延伸阅读)。

---

## 1. 一张图看懂整体流程

```mermaid
flowchart TD
    A["音频文件<br/>mp4 / m4a / mp3 / wav / webm"] --> B["ffmpeg<br/>探测格式并解码为 16 kHz 单声道"]
    B --> C["分块规划<br/>每块 30 分钟，重叠 15 秒"]
    C --> D{"逐块处理"}

    D --> E["pyannote community-1<br/><b>谁在何时说话</b><br/>→ Turns"]
    D --> F["faster-whisper large-v3-turbo<br/><b>说了什么</b><br/>→ Segments + Words"]

    E --> G["可选：wav2vec2 CTC 对齐<br/>精确的词边界"]
    F --> G
    G --> H["wespeaker 声纹向量<br/>跨分块统一说话人编号"]
    H --> I["fuse.py<br/>把词 / 句分配给说话人"]
    I --> J["TranscriptResult"]
    J --> K["json · txt · srt · md"]
```

两条分支刻意保持独立：

| 技术 | 回答的问题 | 在本项目中的输出 |
|---|---|---|
| **ffmpeg** | 这个容器文件怎么读？ | 16 kHz 单声道浮点采样 |
| **pyannote**（`speaker-diarization-community-1`） | 每个时刻**谁**在说话？ | `Turn(start, end, speaker)` |
| **faster-whisper**（`large-v3-turbo`） | 说了**什么**，大致何时？ | `Segment(text, words, language)` |
| **WhisperX**（仅 `alignment`，可选） | 每个词精确从哪开始、到哪结束？ | 更精确的 `Word(start, end)` |
| **wespeaker**（可选） | 两个分块里是不是同一个人？ | 全局 `SPEAKER_00…N` 标签 |
| **自研 `fuse.py`** | 每个词、每个句子属于谁？ | `Utterance(speaker, start, end, text)` |

常见问题是「为什么不直接用 `whisperx --diarize`？」。一键式分离做演示很方便，但在这里会丢掉三样我们需要的东西：pyannote 版本与说话人编号的控制权、跨分块的身份统一，以及绝不丢词的融合步骤。因此本项目**只**把 WhisperX 当 CTC 对齐库使用（`whisperx.alignment`），绝不把它的 diarize 模块接进来。

---

## 2. 第一次运行前的准备

| 前提 | 为什么需要 | 说明 |
|---|---|---|
| Python **3.11 或 3.12** | pyannote 4.x 要求 ≥3.11；WhisperX 要求 <3.14 | 不要用 3.13：ctranslate2 / torchcodec 的 wheel 组合不可靠 |
| **ffmpeg** 及匹配的共享库 | ffmpeg 负责解码容器，`torchcodec` 也要加载同一批库 | 用 `ffmpeg -version` 检查；若报 torchcodec 加载失败，用 `conda install -c conda-forge ffmpeg` |
| NVIDIA GPU（推荐） | ASR 和说话人分离会快很多 | RTX 50xx / Blackwell 需要 CUDA 12.8 的 wheel；用 `torch.cuda.is_available()` 验证 |
| Hugging Face token | `speaker-diarization-community-1` 是**受限门控**模型 | 先在[模型页面](https://hf.co/pyannote/speaker-diarization-community-1)同意条款，再 `export HF_TOKEN` 或运行 `hf auth login`。不要把 token 写进 YAML 提交 |
| 清晰可辨的录音 | 输入质量决定上限 | 近距离麦克风或会议麦克风阵列、16 kHz 以上效果最好 |

```bash
# 1. 建立环境
python3.12 -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. NVIDIA GPU：先装 CUDA 版 torch，避免后续安装把它覆盖成 CPU 版
#    （PyPI 在 Windows 上默认给的是 CPU-only wheel）
pip install --index-url https://download.pytorch.org/whl/cu128 \
    torch==2.8.0+cu128 torchaudio==2.8.0+cu128
python -c "import torch; print(torch.cuda.is_available())"

# 3. 同意 pyannote 条款后再设置 token
export HF_TOKEN=hf_xxxxxxxxxxxxxxxxx

# 4. 安装自检：不需要模型，也不需要 GPU
python -m pytest -q
```

纯 CPU 也能跑：`--device cpu --compute-type int8`，但速度大约只有实时倍率，而不是约 20 倍速。

> **许可一句话**：Whisper 权重与 faster-whisper 是 MIT，pyannote 库本身是 MIT；pyannote community-1 的**权重是 CC-BY-4.0**（可商用、须署名、需要申请），wespeaker 是 CC-BY-4.0，WhisperX 是 BSD-2。ffmpeg 的许可取决于你安装的构建版本——不要把带 GPL 的二进制直接塞进闭源产品里分发。

---

## 3. 第一次运行

```bash
# 日语会议，已知 4 位参会者
python -m sdts meeting.mp4 --language ja --num-speakers 4

# 英语访谈，纯 CPU
python -m sdts interview.wav --language en --device cpu --compute-type int8

# 在启动漫长的 ASR 之前，先看一眼说话人时间线
python -m sdts call.mp3 --diarize-only

# 把设置放进配置文件；命令行参数会覆盖文件里的值
cp configs/example-ja.yaml config.yaml
python -m sdts meeting.mp4 --config config.yaml
```

结果写在 `out/<文件名>_<哈希>.{json,txt,srt,md}`（格式可配置）。JSON 是唯一数据源；改名或合并后，文本格式会从它重新生成：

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

`speaker` 是原始聚类编号；`speaker_display` 是人工姓名，导出时优先显示。两者刻意分开。

---

## 4. 各组件如何互相调用

```mermaid
sequenceDiagram
    autonumber
    actor 你
    participant CLI as python -m sdts
    participant P as Pipeline.run
    participant AU as audio.py / ffmpeg
    participant DI as Diarizer / pyannote
    participant AS as ASR 引擎 / faster-whisper
    participant AL as Aligner / WhisperX
    participant FU as fuse.py
    participant ID as identify.py / 声纹库
    participant RE as render.py

    你->>CLI: 音频文件 + 参数或 YAML
    CLI->>P: Pipeline(cfg).run(path)
    P->>AU: probe + plan_chunks
    loop 每个 30 分钟分块
        P->>AU: decode [start, end] 为 16 kHz float32
        P->>DI: diarize_array(audio) → Turns
        P->>AS: transcribe(audio) → Segments + Words
        opt align.enabled = true
            P->>AL: align(segments, audio) → 更精确的 Words
        end
        Note over P: 只保留中心点落在本块 stride 内的结果
    end
    P->>P: _reconcile_speakers() 调用 wespeaker<br/>→ 全局 SPEAKER_0i
    P->>FU: fuse(segments, turns, merge 配置) → Utterances
    opt identification.enabled = true
        P->>ID: identify_speakers() → speaker_display
    end
    P->>RE: write_all() → json / txt / srt / md
    P-->>你: TranscriptResult + out/ 下的文件
```

每个阶段之间只传递 `sdts/types.py` 里的数据类，不传第三方库的原生字典。这正是「换 ASR 引擎不必动融合代码」的接缝：

| 数据结构 | 含义 | 由谁产生 |
|---|---|---|
| `Word(start, end, text, score)` | 一个词及其时间 | ASR 引擎；对齐开启后被精修 |
| `Segment(start, end, text, words, language)` | Whisper 听到的一段话 | ASR 引擎 |
| `Turn(start, end, speaker)` | 这段时间属于谁 | pyannote，经 `Diarizer` |
| `Utterance(speaker, start, end, text, words, speaker_display)` | 归属于一位说话人的句子 | `fuse()` |
| `TranscriptResult(utterances, speakers, duration, meta)` | 整个文件与运行信息 | `Pipeline.run()` |

---

## 5. 每一步在做什么，该调什么

### 5.1 解码与分块（`sdts/audio.py`）

ffmpeg 先探测文件，再解码出互相重叠 15 秒的 30 分钟窗口。每个分块只**拥有** `[start, start + 1785s)`：词或说话人片段由「中心点所在的块」保留。重叠只是给模型在边界处的右侧上下文，不是为了让同一段话被转录两次。搞错这一点，每 30 分钟就会出现重复句子。

*可调参数*：`audio.chunk_seconds`、`audio.chunk_overlap_seconds`。采样率保持 16000。

### 5.2 说话人分离（`sdts/diarize.py`，pyannote）

`Diarizer` 用你的 token 加载 `pyannote/speaker-diarization-community-1`，对每个分块调用 `diarize_array()`，输出一串 `Turn` 时间线——它完全不知道文字内容。

*真正有用的参数*：

- `diarization.num_speakers`：对准确率影响最大。知道人数就写上；先用 `--diarize-only` 便宜地检查时间线。
- `diarization.min_duration_off: 1.0`：填补同一人说话片段中的短暂停顿。在 28 分钟样本上把 422 个碎片降到 101 个 turn，且没有丢掉任何说话人。
- `diarization.mode: exclusive`：把重叠语音明确判给一个人，更适合生成可读文字稿。

离线机器上可以 `git lfs clone` 那个自带全部文件的 pyannote 仓库，再用 `Pipeline.from_pretrained("/path/to/local/dir")` 从本地加载。嵌入模型不可用时，流水线会**明确告警**并降级，绝不默默宣称无法验证的身份。

### 5.3 语音识别（`sdts/asr.py`，faster-whisper / Whisper）

`FasterWhisperEngine.transcribe()` 通过 CTranslate2 运行 `large-v3-turbo`，返回带词时间戳的 `Segment`。Whisper **不认识说话人**：它能在一个人切换的时刻切分句子，但不知道那个人是谁。

*真正有用的参数*：`asr.language`（写上就跳过自动检测）、`asr.initial_prompt`（人名与术语）、`asr.vad_filter`（静音与幻觉），以及 `asr.condition_on_previous_text: true`——在本项目的日语样本上，开启时 97/98 句有标点，关闭时只有 3/42 句。标点来自 Whisper 自身，不是后处理模型加的。

### 5.4 强制对齐（`sdts/align.py`，可选）

Whisper 自带的词级时间戳误差约 ±200–300 ms。确实需要逐词归属时，同时设置 `align.enabled: true` 与 `merge.granularity: word`：wav2vec2 CTC 对齐器只通过 `whisperx.alignment` 调用，还需要 NLTK 的 `punkt_tab`（`python -m nltk.downloader punkt_tab`）。按句输出用不到这些，所以默认全关。

### 5.5 跨分块说话人统一（`sdts/pipeline.py`）

pyannote 每次调用都重新编号，所以第 3 块的 `SPEAKER_00` 和第 4 块的 `SPEAKER_00` 毫无关系。流水线用 wespeaker 为每个局部聚类取最多 5 个最长 turn 求嵌入，平均并 L2 归一化后做余弦距离聚类，最后统一重排为全局 `SPEAKER_00…N`。嵌入模型加载失败时会回退到按位置映射，**同时输出告警**。

### 5.6 融合（`sdts/fuse.py` —— 核心）

朴素做法是「按重叠最多的说话人给整句 Whisper segment 打标签」，它会丢掉短促的附和，也会在错误的词上切开句子。这里每个词按四级回退决定归属：

1. 加权重叠达到词长的 60 % 以上 → 判给该说话人；
2. 否则看词的中心点落在谁的区间里；
3. 再否则取重叠最大者；
4. 完全没有重叠时，吸附到 `snap_tolerance`（0.5 秒）内最近的 turn。

连续同说话人的词合成一个 `Utterance`。只有第二位说话人占据该句至少 `min_part_share`（0.25）时才切句，切点落在词边界或标点处。文本绝不逐字重建，因此日语标点能完整保留。

### 5.7 姓名、合并与导出（可选）

`identify.py` 可以把保存的说话人向量与本地 SQLite 声纹库比对，填入 `speaker_display`。在跑 `python -m sdts calibrate --pairs pairs.csv` 之前，阈值都只是占位值。显示姓名与原始 Cluster 是两个独立决定；用耳朵确认的方式见 [§6](#6-日常用法)。

---

## 6. 日常用法

```mermaid
flowchart LR
    A["新建任务<br/>上传 / 本机路径"] --> B["单 worker 队列<br/>实时阶段进度"]
    B --> C["任务页<br/>试听 · 改名 · 合并 · 注册声纹"]
    C --> D["中间产物<br/>segments + turns + vectors"]
    D --> E["重放 / 参数扫描<br/>只跑融合与识别"]
    E --> F["评测<br/>与 gold JSON 比 DER / WER"]
```

| 我想…… | 这样做 |
|---|---|
| 在浏览器里试用 | `pip install "sdts[web]"`，然后 `python -m sdts serve --open-browser` → <http://127.0.0.1:8765/> |
| 修同一个人被拆成多个 `SPEAKER_0i` | 任务页勾选这些卡片 → **合并选中**（可撤销）→ **注册声纹**一次即可 |
| 不重新转录就试不同阈值 | 任务页 → **参数实验**；只跑 `fuse → identify → export`（最多 24 组） |
| 量化准确率 | 准备人工校对过的 gold JSON（格式与结果 JSON 相同）→ **评测**看 DER / WER |
| 让以后的文件认出这个声音 | Web 的 **注册声纹**，或 CLI `python -m sdts enroll --name … --audio sample.wav` |
| 用命令行标注 | `python -m sdts labels init out/file.json`，编辑 `*.review.html`，再 `python -m sdts labels apply out/file.json --labels out/file.labels.json` |

工作台默认只绑 `127.0.0.1`，没有 `--allow-remote` 时会拒绝公开监听，写请求检查 `Origin`，并且从不把声纹向量发给浏览器。它面向单台可信本机。完整说明见 [docs/web-ui.md](docs/web-ui.md)。

> 重放需要中间产物，只有支持重放之后创建的任务才会保存。旧任务必须重新转录才能重放。重放能改融合与识别参数，改不了 ASR、说话人分离和跨分块聚类。

---

## 7. 相信结果之前

| 现象 | 可能原因 | 怎么办 |
|---|---|---|
| 说话人太多或太少 | 人数猜错了 | 传 `--num-speakers`，先用 `--diarize-only` 检查，再看 `speaker_stats` |
| 一个人被拆成多个 `SPEAKER_0i` | 分离把同一声音切碎 | 在 Web 页合并这些 cluster，再对合并后的声音注册一次 |
| 一句话里混进前后人的词 | 短插话不足以触发切句 | 用重放扫描 `merge.min_part_share`（0.10 / 0.15 / 0.25）并对比文本 |
| 两人同时说话 | pyannote 只能判给一人 | 用 `mode: exclusive` 明确处理，把重叠区段留给人审 |
| 静音/音乐里冒出不存在的话 | Whisper 幻觉 | `vad_filter: true`，丢弃 `avg_logprob < -1.0` 的 segment |
| 人名、术语拼写奇怪 | 没有解码提示 | 在简短的 `initial_prompt` 里写上预期术语 |
| 日语分词看着不对 | 词的单位本来就模糊 | 保持默认的 `granularity: segment` |
| 自动姓名匹配结果可疑 | 阈值未标定 | 用 `review` 模式，先试听，再用已标注样本 `calibrate` |

在本项目 28 分钟日语样本、RTX 5090 上实测：解码 1.6 秒、说话人分离 13 秒、ASR 约 50 秒、融合+导出不到 1 秒——**90 句 / 4 人共约 83 秒（RTF 0.047）**。RTX 4090 级别的卡处理 1 小时 16 kHz 音频大约需要解码 5 秒 + ASR 55 秒 + 分离 110 秒。纯 CPU/int8 约 0.6–0.8 RTF，适合夜间批处理而非交互式使用。

音频和文字稿都是敏感数据：整条流水线、声纹库与 Web UI 都按本地运行设计。`PYANNOTE_METRICS_ENABLED=0` 默认关闭 pyannote 遥测；声纹库是单机上的明文 SQLite，没有加密与多用户权限。

---

## 8. 常见问题

### 容易混淆的概念

| 不是一回事 | 区别 |
|---|---|
| **说话人分离（diarization）** vs **身份识别（identification）** | pyannote 只说「4.1 秒到 9.5 秒是说话人 A」。把这个 cluster 对应到真名，是独立的声纹注册/识别步骤，默认关闭。 |
| `speaker` vs `speaker_display` | `speaker` 是原始聚类编号（`SPEAKER_00`）；`speaker_display` 是可选的人工姓名，导出时优先显示后者。 |
| **改名** vs **合并** | 改名只改本次转录里的一个标签。合并是判定多个 cluster 属于同一个声音，会重写所有句子、turn、向量和导出。 |
| **重放** vs **新建任务** | 重放复用已保存的 segments / turns / 向量，只重跑融合、识别与导出；新建任务会重跑昂贵的 ASR 和说话人分离。 |
| `granularity: segment` vs `word` | 默认 segment 模式保留 Whisper 的句子；word 模式需要强制对齐和 NLTK 数据，只有在逐词归属时才值得开。 |

### 设置与模型

**pyannote 可以预先指定说话人数吗？**
可以。YAML 里写 `diarization.num_speakers: 4`，命令行用 `--num-speakers 4`，Web 新建任务表单里也有同一字段。建议先用 `--diarize-only` 便宜地看一眼时间线。人数猜错比不猜更糟：猜少会把不同的人合并，猜多会把一个人拆开。**适用范围**：`min_speakers` / `max_speakers` 虽然也在配置和 CLI 里，但只有单文件接口 `Diarizer.diarize()` 会把它们传给 pyannote；CLI / Web 的分块流水线走 `diarize_array()`，只传 `num_speakers`——跑任务时不要依赖这两个范围字段。

**Whisper 和 pyannote 谁先跑？**
每个分块里代码先调用 `Diarizer.diarize_array()`（pyannote），再调用 ASR 引擎（Whisper）；可选对齐在两者之后。它们直到 `fuse()` 把 `Segment` 与 `Turn` 拼起来时才交换标签，所以替换其中任何一个都只需改一个模块。

**分块参数到底改了什么？**
`chunk_seconds: 1800` 表示一次最多解码 30 分钟，让显存占用保持平稳；`chunk_overlap_seconds: 15` 给模型在边界处的上下文。每个块只保留中心点落在自己 stride 内的结果，所以重叠不会产生重复句子。`audio.sample_rate` 不要改——Whisper 和 pyannote 都要求 16000。

**没有 GPU 能跑吗？能离线跑吗？**
能，用 `--device cpu --compute-type int8`，速度约 0.6–0.8 RTF（基本实时）。首次运行需要从 Hugging Face 下载 Whisper 权重和受控的 pyannote 流水线；离线机器可以 `git lfs clone` 那个自带全部文件的仓库再从本地加载。CLI 本身不会联网回传，Web 工作台只绑 `127.0.0.1`。

### 结果与精度

**`SPEAKER_00` 是人名吗？**
不是，它只在本任务内有意义的聚类编号。在 Web 页填名字只会写 `speaker_display` 并重新导出该任务，不会生成声纹。想让以后的录音认出这个声音，要点 **注册声纹** 或用 `sdts enroll`。

**为什么一句话里混进了前后人的词？**
第二个人要占据该句至少 `min_part_share`（0.25）才会切句，所以短促的附和会被并进主导说话人。Whisper 的词级时间戳也可能让边界词偏一点。可以用重放扫描 `merge.min_part_share` 0.10 / 0.15 / 0.25 并对比文本。如果是某个 cluster 里长期混着另一个人的大段话，那是说话人分离本身的问题，要调 `num_speakers` 或做合并。

**为什么一个人被拆成很多 cluster？合并到底改了什么？**
pyannote 遇到停顿就切，声音短弱时样本不够，聚类就不稳定。**合并选中**会把这些编号认定为同一身份：所有句子、turn、向量和导出都归到第一个选中的编号，并且有快照可撤销。合并不动音频。建议**先合并再注册声纹**，这样样本才完整。

**0.70 / 0.55 的匹配阈值能直接信吗？**
不能，它们只是占位值。先用 `mode: review`，把建议逐条试听，再用自己的标注样本跑 `python -m sdts calibrate --pairs pairs.csv`，之后才切 `auto`。Web 任务页对已接受的建议提供一键 **采用**，不需要为了接受姓名而重跑转录。

**哪个输出文件是权威的？**
JSON。`.txt`、`.srt`、`.md` 都是从它渲染出来的，改名、合并或重放后会重新生成。`meta` 里记录了本次使用的模型、耗时和 RTF。

**能在跑完整 ASR 之前先看说话人时间线吗？**
能：`python -m sdts call.mp3 --diarize-only` 会把时间线以 JSON 打印后退出。它仍会加载 pyannote 模型和 token，但完全跳过 Whisper。

**怎么判断改阈值有没有变好？**
把结果 JSON 复制一份、人工校对成 gold 文件（utterance 结构相同），用 Web 的 **评测** 页或 `POST /api/eval` 得到 DER、WER/CER 以及漏检/误报/混淆分量。重放和评测就是设计成一起用的。

### 日常踩坑

**日语标点怎么突然没了？**
`condition_on_previous_text: false` 会让 Whisper 在初始提示词失效后退化成无标点风格。保持 `true`（本项目的默认值）。`initial_prompt` 写短一点、只放人名术语；写更长并不能改善标点。不要外挂标点恢复模型——常见模型根本不支持日语。

**为什么旧任务不能重放？**
重放依赖转录时保存的 segments、turns 和向量。支持重放之前创建的任务没有这些文件，只能重新转录一次。即使是新任务，重放也改不了 ASR、说话人分离和跨块聚类——只能改流水线尾部。

**Web 工作台能开放给同事用吗？**
目前不行。它没有登录，除非传 `--allow-remote` 否则拒绝非回环地址监听，开放后也只做同源检查。它面向单台可信本机；真要共享，请在外面加认证，并把声纹库放在可信存储上。

**能做实时转录吗？**
不能，这是文件批处理设计。ASR 阶段理论上可以改成滑动窗口，但 pyannote 的离线流水线必须换成在线聚类器，身份跟踪也要改成动态维护的 centroid。那是另一个项目，不是一个配置开关。

---

## 9. 延伸阅读

- [docs/web-ui.md](docs/web-ui.md) —— 页面、REST 接口、重放/参数扫描、gold JSON 格式、安全边界。
- [docs/speaker-identity-plan.md](docs/speaker-identity-plan.md) —— 为什么姓名属于「注册」而非「分离」、阈值与同意范围的设计。
- [configs/example-ja.yaml](configs/example-ja.yaml) —— 每个配置项都有行内说明。
- [CHANGELOG.md](CHANGELOG.md) 与 [docs/versioning.md](docs/versioning.md) —— 变更记录与发版规则。
- `python -m sdts --help`、`python -m sdts serve --help` —— 完整命令行参数。

扩展流水线时，在 `sdts/asr.py` 中实现 `AsrEngine` 协议并注册即可；只要返回带 `Word` 列表的 `Segment`，下游完全不用改。两个刻意不做的事：不用 LLM 改写别人真正说过的话；不做流式与文件批处理的混合——pyannote 的流水线本来就是离线的。
