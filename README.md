# media-transcribe

**URL or local audio/video → transcript with speaker labels and second-level timestamps, as Markdown or Word.**

Fully offline. Audio never leaves your machine. 中文 / English, with automatic engine routing.

[中文说明](#中文说明) · [English](#english)

---

## 中文说明

把一段**网页视频**或**本地音视频文件**转成可直接使用的文字稿：区分说话人、时间精确到秒、自动补标点，输出 Markdown 或 Word。

不需要 API key，不需要联网识别，不需要上传任何文件到第三方服务。

### 它解决什么

现成的语音识别工具大多只给"一整段文字"。放到真实会议、访谈、庭审录音里，缺两样东西就用不了：**谁在说**、**什么时候说的**。这个脚本专门补这两项：

- **说话人分离**：按声纹聚类判定每句话是谁说的，可指定人数与真实姓名
- **秒级时间戳**：每段标注 `[00:01:23 – 00:01:31]`
- **自动补标点**：中文句读、英文大小写一并规整
- **一键出稿**：Markdown 便于速读，Word 可直接交付（楷体 11 号 / Times New Roman 11 号 / 页码）

### 安装

```bash
git clone https://github.com/tiantianlvshi/media-transcribe.git
cd media-transcribe
bash install.sh
```

`install.sh` 会做四件事：建独立虚拟环境（不改动系统 Python）、装 Python 依赖、下载约 1.3 GB 模型、生成 `transcribe` 命令。

前置依赖只有两个外部程序：

```bash
# macOS
brew install ffmpeg yt-dlp

# Ubuntu / Debian
sudo apt install ffmpeg && pipx install yt-dlp
```

仅处理本地文件时，`yt-dlp` 可以不装。

### 使用

```bash
# 网址：自动用 yt-dlp 下载音频
transcribe "https://www.youtube.com/watch?v=XXXXXXXX"

# 本地视频 / 音频：跳过下载
transcribe ~/Downloads/会议录像.mp4
transcribe ~/Desktop/访谈录音.m4a -f both

# 已知 3 位说话人并直接命名（准确度最高，重要访谈建议这样做）
transcribe ~/Desktop/访谈.m4a --speakers 3 --names "1:张律师,2:王总,3:李经理" -f both

# 纯英文材料：跳过逐段路由，速度更快
transcribe lecture.mp4 --engine whisper --lang en

# 单人录音：跳过说话人分离
transcribe 演讲.mp3 --no-spk
```

### 输出样式

Markdown（默认）：

```markdown
**[00:00:07 – 00:00:13] 张律师**

你好，我是张律师，今天想和你确认一下招股书的时间表。

**[00:00:14 – 00:00:21] 王总**

好的，我们底稿已经准备好了，下周一可以提交。
```

Word（`-f docx` 或 `-f both`）：

- 中文楷体 11 号、英文 Times New Roman 11 号
- 页脚居中插入页码
- 文件名自动附 `_YYYYMMDD_HHMM`
- 文首含来源、时长、说话人数、识别引擎、生成时间
- 文末 `## 发言统计` 表：每位说话人的段数、累计发言时长、占比

### 参数

| 参数 | 说明 |
|---|---|
| `-o, --outdir` | 输出目录，默认当前目录 |
| `-f, --format` | `md`（默认）/ `docx` / `both` |
| `--engine` | `auto`（默认：中文 SenseVoice + 英文 Whisper）/ `sensevoice` / `whisper` |
| `--lang` | `auto`（默认）/ `zh` / `en` / `ja` / `ko` / `yue` |
| `--speakers N` | 已知人数时务必填写，比自动判定可靠得多 |
| `--threshold` | 自动判定时同一说话人的余弦相似度阈值，默认 0.70。判少了调低（0.60），误并了调高（0.78） |
| `--names` | 说话人重命名，按首次发言顺序：`"1:张律师,2:王总"` |
| `--max-gap` | 同一人相邻片段合并的最大间隔（秒），默认 1.2 |
| `--max-seg-len` | 单段最长秒数，超长片段在最低能量处再切，默认 12 |
| `--max-merge-len` | 合并后单段最长秒数，默认 30 |
| `--min-cluster-dur` | 累计发言短于此秒数的"说话人"并入最相似者，抑制过度分裂，默认 2.0 |
| `--min-seg` | 丢弃短于该秒数的碎片，默认 0.35 |
| `--threads` | 推理线程数，默认 `min(4, CPU 核数)` |
| `--no-punct` | 不恢复标点 |
| `--itn` | 逆文本规整（中文数字转阿拉伯数字），默认关闭以保真 |
| `--no-spk` | 跳过说话人分离 |
| `--keep-audio` | 保留中间 WAV 与原始下载文件 |
| `--title` / `--note` | 自定义标题 / 文末附注 |

### 处理链路

```
网址 ──yt-dlp──┐
               ├─→ ffmpeg 转 16 kHz 单声道 PCM
本地文件 ───────┘            │
                             ├─→ Silero-VAD 按自然停顿切句（前后各留 0.2 秒，避免丢首音）
                             │       └─ 超 12 秒的片段在能量最低点（约等于停顿）再切
                             ├─→ 逐句识别 + 补标点
                             │       ├─ 含中日韩字符 → SenseVoice-int8 + ct-transformer 补标点
                             │       └─ 纯英文       → Whisper-turbo（large-v3 蒸馏版）
                             ├─→ cam++ 逐句提取说话人嵌入
                             └─→ 余弦相似度层次聚类 → 判定说话人
                                     → 合并同一人相邻片段（单段 ≤30 秒）
                                             │
                                        Markdown / Word
```

**三处关键设计取舍**（均来自实测，非推测）

1. **先切句、再取嵌入，而不是先做说话人分段。** 最初按常规做法实现为"pyannote 分段 → 按段切片识别"，实测句子会从词中间被切断，同一段内混入两位说话人。改为"VAD 切句 → 逐句取嵌入 → 聚类"后，说话人边界与文本天然对齐。
2. **中英分引擎，但路由依据是文字脚本而非模型的语言标记。** SenseVoice 对普通话强、英文偏弱；Whisper 反之。而 SenseVoice 自带的语种标记不可靠（实测把英文样本判为粤语），因此改为看输出文本是否含中日韩字符。
3. **含中文的片段绝不交给 Whisper。** 实测 Whisper 在 `language=en` 时会把「这个 schedule 我们下周一 confirm 一下」**翻译**成 "This schedule we will confirm in the next week."。译文混入转写稿属重大事故，因此守死这条边界，代价是混说单句中的英文词可能全大写。

### 实测表现

| 场景 | 结果 |
|---|---|
| 中文双人对话 6 轮交替 | 说话人完全正确，标点正确，时间边界吻合 |
| 中英混说双人对话 | 说话人正确交替，中英文均准确 |
| 5.5 分钟混说（48 段） | 说话人严格交替，32 秒完成 |
| 纯中文 2 分 54 秒 | 3.9 秒完成，不加载 Whisper，内存 1.1 GB |
| 8 分钟双人重复材料（12 轮） | 说话人跨轮无漂移 |

英文引擎升级前后对比（同一段真人录音）：

| 引擎 | 输出 |
|---|---|
| 升级前 SenseVoice-int8 | `THE TRIVBAL CHIEF THIN CALLED FOR THE BOY AND PRESENTED HIM WITH FIFTY PIECES OF COOD` |
| 升级后 Whisper-turbo | `The tribal chieftain called for the boy and presented him with 50 pieces of gold.` |

### 已知限制

1. **中英混说的单句仍走中文引擎**，英文词可能全大写（`SCHEDULE`）。内容通常正确，仅大小写不规范——原因见上方第 3 点取舍。
2. **数字与专名的保真度有限。** 中文数字默认保留汉字（`--itn` 可转阿拉伯数字）；人名、机构名、金额、法条编号务必人工核对。
3. **重叠说话无法拆分**，会归给其中一人。
4. **自动判定人数不如指定人数准确。** 短音频或片段过少时程序会主动提示；3 人以上请用 `--speakers N`。
5. **英文引擎内存占用较高**，含英文材料峰值约 3.3 GB。8 GB 内存机器建议加 `--threads 2`。
6. 转写稿属**辅助工作底稿**，不建议直接作为正式笔录或证据使用。

### 模型与体积

| 模型 | 用途 | 体积 |
|---|---|---|
| SenseVoice-int8 | 中 / 英 / 日 / 韩 / 粤识别 | ~230 MB |
| Whisper-turbo int8 | 英文识别（large-v3 蒸馏版） | ~990 MB |
| Silero-VAD | 语音端点检测、切句 | 0.6 MB |
| cam++ | 说话人声纹嵌入 | 28 MB |
| ct-transformer int8 | 中英标点恢复 | 62 MB |

合计约 1.3 GB，首次安装时下载。模型目录可用环境变量 `MEDIA_TRANSCRIBE_MODELS` 指定到其他磁盘。

### 常见问题

**下载失败（需登录 / 地区限制）**
部分站点要求登录。先用浏览器 cookie 手动下载，再按本地文件处理：

```bash
yt-dlp --cookies-from-browser chrome -f bestaudio -o "下载.%(ext)s" "URL"
transcribe 下载.*
```

**只判出 1 位说话人，但实际多人**
先试 `--threshold 0.60`；仍不行就用 `--speakers N`。

**同一个说话人被拆成两个人**
调高 `--threshold` 至 `0.75`–`0.80`，或提高 `--min-cluster-dur`。

### macOS 图形界面（可选）

仓库不含应用壳，但可以自己包一个：用 AppleScript 或 Platypus 把 `transcribe` 命令包成 `.app`，即可双击选文件、或把文件拖到图标上。核心只是一行调用：

```bash
transcribe "$1" -f md -o "$(dirname "$1")"
```

### 技术栈

[sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx)（离线推理） · [SenseVoice](https://github.com/FunAudioLLM/SenseVoice) · [Whisper](https://github.com/openai/whisper) · [Silero VAD](https://github.com/snakers4/silero-vad) · [3D-Speaker cam++](https://github.com/modelscope/3D-Speaker) · ffmpeg · yt-dlp

### License

[MIT](LICENSE)

---

## English

**media-transcribe** turns a web video or a local media file into a usable transcript: speaker-labelled, timestamped to the second, punctuated, exported as Markdown or Word.

Everything runs offline. No API key, no upload, no third-party service.

```bash
git clone https://github.com/tiantianlvshi/media-transcribe.git
cd media-transcribe
bash install.sh

transcribe "https://www.youtube.com/watch?v=XXXXXXXX"     # URL: downloaded via yt-dlp
transcribe meeting.mp4 -f both                            # local file
transcribe interview.m4a --speakers 2 --names "1:Alice,2:Bob"
```

Output:

```markdown
**[00:00:07 – 00:00:13] Alice**

I think we should move the filing date to next Monday.
```

**How it works.** ffmpeg normalises the audio to 16 kHz mono. Silero-VAD splits it at natural pauses, so no sentence is cut mid-word. Each segment is transcribed — SenseVoice for Chinese, Whisper-turbo for English, routed by the script of the recognised text rather than the model's own language tag, which proved unreliable in testing. Speaker embeddings are then extracted per segment with cam++ and clustered by cosine similarity. Because segmentation and diarization share the same boundaries, speakers align with text by construction.

**Known limits.** Overlapping speech is not separated. Automatic speaker counting is less reliable than declaring it with `--speakers N`. Numbers and proper nouns still need human review. Treat the output as a working draft, not a verbatim record.
