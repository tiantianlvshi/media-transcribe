#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
media-transcribe —— 链接 / 本地音视频 → 带说话人分离、精确到秒的转写稿（Markdown / Word）

处理链路：
  1) 输入为网址：yt-dlp 下载音频；输入为本地音视频文件则跳过
  2) ffmpeg 统一转 16kHz 单声道 PCM WAV
  3) Silero-VAD 按自然停顿切句（保证不从词中间截断）
  4) 每个语音片段：SenseVoice-int8 识别 + cam++ 提取说话人嵌入
  5) 嵌入余弦相似度层次聚类 → 判定说话人；合并同一人相邻片段
  6) 输出 .md / .docx（中文楷体 11pt、英文 Times New Roman 11pt、含页码）

全程离线，音频不出本机。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

# ---------------------------------------------------------------- 常量

HOME = Path.home()
# 模型目录可用环境变量覆盖，便于迁移或放到外置磁盘
MODEL_ROOT = Path(os.environ.get(
    "MEDIA_TRANSCRIBE_MODELS",
    HOME / ".local" / "share" / "media-transcribe" / "models"))
ASR_DIR = MODEL_ROOT / "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2025-09-09"
ASR_MODEL = ASR_DIR / "model.int8.onnx"
ASR_TOKENS = ASR_DIR / "tokens.txt"
VAD_MODEL = MODEL_ROOT / "silero_vad.onnx"
SPK_MODEL = MODEL_ROOT / "3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx"
PUNC_DIR = MODEL_ROOT / "sherpa-onnx-punct-ct-transformer-zh-en-vocab272727-2024-04-12-int8"
PUNC_MODEL = PUNC_DIR / "model.int8.onnx"

WHISPER_DIR = MODEL_ROOT / "sherpa-onnx-whisper-turbo"
WHISPER_ENC = WHISPER_DIR / "turbo-encoder.int8.onnx"
WHISPER_DEC = WHISPER_DIR / "turbo-decoder.int8.onnx"
WHISPER_TOK = WHISPER_DIR / "turbo-tokens.txt"

SAMPLE_RATE = 16000
VIDEO_EXT = {".mp4", ".mov", ".mkv", ".avi", ".flv", ".webm", ".m4v", ".ts", ".wmv", ".mpeg", ".mpg"}
AUDIO_EXT = {".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg", ".opus", ".wma", ".aiff", ".amr"}


# ---------------------------------------------------------------- 基础工具

def log(msg: str) -> None:
    print(msg, flush=True)


def die(msg: str, code: int = 1):
    print(f"\n错误：{msg}", file=sys.stderr, flush=True)
    sys.exit(code)


def find_bin(name: str) -> str | None:
    p = shutil.which(name)
    if p:
        return p
    cand = HOME / ".local" / "bin" / name
    if cand.is_file() and os.access(cand, os.X_OK):
        return str(cand)
    return None


def run(cmd: list[str], desc: str, cwd: str | None = None) -> subprocess.CompletedProcess:
    log(f"  → {desc}")
    env = os.environ.copy()
    env["PATH"] = str(HOME / ".local" / "bin") + os.pathsep + env.get("PATH", "")
    try:
        return subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True)
    except FileNotFoundError:
        die(f"找不到命令：{cmd[0]}")


def is_url(s: str) -> bool:
    return bool(re.match(r"^(https?://|www\.)", s.strip(), re.I))


def fmt_ts(seconds: float) -> str:
    s = int(round(max(0.0, seconds)))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{sec:02d}"


def sanitize(name: str, fallback: str = "transcript") -> str:
    name = re.sub(r'[\\/:*?"<>|\r\n\t]+', "_", name).strip()
    name = re.sub(r"\s+", " ", name).strip(" ._-")
    return (name or fallback)[:80]


def strip_asr_tags(text: str) -> str:
    """去除 SenseVoice 输出的 <|zh|><|NEUTRAL|> 等标签。"""
    return re.sub(r"<\|[^|]*\|>", "", text).strip()


_CJK = re.compile(r"[\u3400-\u9fff]")
_ASCII_PUNCT = {"，": ", ", "。": ". ", "？": "? ", "！": "! ", "：": ": ",
                "；": "; ", "、": ", ", "（": " (", "）": ") ", "“": '"', "”": '"'}


_PROPER = ("monday tuesday wednesday thursday friday saturday sunday "
           "january february march april may june july august september october "
           "november december").split()


def normalize_text(text: str) -> str:
    """纯英文片段：中文全角标点转 ASCII、全大写转正常句首大写。
    含中文的片段保持原样（中文标点本身正确）。"""
    if not text or _CJK.search(text):
        return text

    for k, v in _ASCII_PUNCT.items():
        text = text.replace(k, v)
    text = re.sub(r"\s+", " ", text).strip()

    letters = [c for c in text if c.isalpha()]
    if letters and sum(c.isupper() for c in letters) / len(letters) > 0.7:
        text = text.lower()
        text = re.sub(r"\bi\b", "I", text)
        text = re.sub(r"\bi'", "I'", text)
        text = re.sub(r"(^|[.!?]\s+)([a-z])",
                      lambda m: m.group(1) + m.group(2).upper(), text)
        for w in _PROPER:
            text = re.sub(rf"\b{w}\b", w.capitalize(), text)
    return text


# ---------------------------------------------------------------- 1) 取音源

def download(url: str, workdir: Path) -> tuple[Path, dict]:
    ytdlp = find_bin("yt-dlp")
    if not ytdlp:
        die("未找到 yt-dlp（应位于 ~/.local/bin/yt-dlp）。")

    log("[1/5] yt-dlp 下载音频")
    cmd = [
        ytdlp, "--no-playlist", "--no-warnings", "--newline", "--no-mtime",
        "--write-info-json", "-f", "bestaudio/best",
        "-o", str(workdir / "source.%(ext)s"), url,
    ]
    proc = run(cmd, f"下载：{url}")
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-8:]
        die("yt-dlp 下载失败：\n  " + "\n  ".join(tail) +
            "\n  （若受登录/地区限制，可加 --cookies-from-browser chrome，见 README）")

    media = [p for p in workdir.glob("source.*")
             if p.suffix.lower() not in {".json", ".part", ".ytdl"}]
    if not media:
        die("yt-dlp 未产出音频文件。")
    media_path = max(media, key=lambda p: p.stat().st_size)

    meta = {"title": media_path.stem, "uploader": "", "webpage_url": url}
    info = workdir / "source.info.json"
    if info.is_file():
        try:
            d = json.loads(info.read_text(encoding="utf-8"))
            meta["title"] = d.get("title") or meta["title"]
            meta["uploader"] = d.get("uploader") or d.get("channel") or ""
            meta["webpage_url"] = d.get("webpage_url") or url
        except Exception:
            pass
    log(f"      已下载 {media_path.name}（{media_path.stat().st_size / 1048576:.1f} MB）")
    return media_path, meta


def local_media(path_str: str) -> tuple[Path, dict]:
    p = Path(path_str).expanduser()
    if not p.is_file():
        die(f"文件不存在：{p}")
    if p.suffix.lower() not in (VIDEO_EXT | AUDIO_EXT):
        log(f"      提示：{p.suffix} 不在常见扩展名内，仍尝试用 ffmpeg 处理。")
    log(f"[1/5] 本地文件，跳过下载：{p.name}")
    return p, {"title": p.stem, "uploader": "", "webpage_url": str(p)}


# ---------------------------------------------------------------- 2) 标准化音频

def to_wav(src: Path, wav: Path) -> float:
    ffmpeg = find_bin("ffmpeg")
    if not ffmpeg:
        die("未找到 ffmpeg（应位于 ~/.local/bin/ffmpeg）。")

    log("[2/5] ffmpeg 提取并标准化音频（16 kHz / 单声道 / PCM）")
    proc = run([ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-i", str(src),
                "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE), "-c:a", "pcm_s16le", str(wav)],
               f"{src.name} → {wav.name}")
    if proc.returncode != 0 or not wav.is_file() or wav.stat().st_size == 0:
        die("ffmpeg 转换失败（该文件可能不含音轨）：\n  " + (proc.stderr or "").strip()[:600])

    duration = 0.0
    ffprobe = find_bin("ffprobe")
    if ffprobe:
        q = subprocess.run([ffprobe, "-v", "error", "-show_entries", "format=duration",
                            "-of", "default=nw=1:nk=1", str(wav)], capture_output=True, text=True)
        try:
            duration = float(q.stdout.strip())
        except ValueError:
            duration = 0.0
    if duration <= 0:
        duration = wav.stat().st_size / (SAMPLE_RATE * 2)
    log(f"      音频时长 {fmt_ts(duration)}")
    return duration


# ---------------------------------------------------------------- 3) VAD 切句

def _split_at_pause(arr, sr, max_len: float, min_len: float = 1.0):
    """递归在能量最低处切开超长片段（最低点通常是句间停顿）。"""
    import numpy as np

    n = len(arr)
    if n <= max_len * sr:
        return [arr]

    hop = int(0.02 * sr)
    frames = n // hop
    if frames < 10:
        return [arr]
    e = np.array([np.sqrt(float((arr[i * hop:(i + 1) * hop] ** 2).mean()))
                  for i in range(frames)])

    lo, hi = int(frames * 0.35), int(frames * 0.80)
    if hi - lo < 3:
        cut = n // 2
    else:
        cut = (lo + int(np.argmin(e[lo:hi]))) * hop

    lower, upper = int(min_len * sr), n - int(min_len * sr)
    cut = max(lower, min(cut, upper))
    if cut <= 0 or cut >= n:
        return [arr]
    return (_split_at_pause(arr[:cut], sr, max_len, min_len)
            + _split_at_pause(arr[cut:], sr, max_len, min_len))


def vad_chunks(samples, opts):
    """按自然停顿切出语音片段，返回 [(start_sec, end_sec, numpy_slice)]。"""
    import numpy as np
    import sherpa_onnx as so

    if not VAD_MODEL.is_file():
        die(f"缺少 VAD 模型：{VAD_MODEL}")

    cfg = so.VadModelConfig()
    cfg.silero_vad.model = str(VAD_MODEL)
    cfg.silero_vad.threshold = 0.5
    cfg.silero_vad.min_silence_duration = 0.35
    cfg.silero_vad.min_speech_duration = 0.25
    cfg.silero_vad.max_speech_duration = 20.0
    cfg.silero_vad.window_size = 512
    try:
        cfg.sample_rate = SAMPLE_RATE
        cfg.num_threads = 1
    except Exception:
        pass

    vad = so.VoiceActivityDetector(cfg, buffer_size_in_seconds=120)
    win = cfg.silero_vad.window_size
    out = []

    def collect():
        while not vad.empty():
            seg = vad.front
            st = int(seg.start)
            arr = np.asarray(seg.samples, dtype=np.float32)
            if arr.size:
                out.append((st / SAMPLE_RATE, (st + arr.size) / SAMPLE_RATE, arr.copy()))
            vad.pop()

    for i in range(0, len(samples), win):
        vad.accept_waveform(samples[i:i + win])
        collect()
    vad.flush()
    collect()

    # 过短片段并入前一段（多为语气词或噪声）
    merged = []
    for st, en, arr in out:
        if en - st < opts.min_seg and merged and st - merged[-1][1] < 0.3:
            pst, _, parr = merged[-1]
            merged[-1] = (pst, en, np.concatenate([parr, arr]))
        else:
            merged.append((st, en, arr))

    # 前后各留 0.2 秒余量：VAD 会把起始/收尾的弱音削掉，导致丢字（如「你好」丢「你」）
    pad = 0.2
    total = len(samples) / SAMPLE_RATE
    padded = []
    for i, (st, en, _arr) in enumerate(merged):
        lo = max(0.0, st - pad)
        hi = min(total, en + pad)
        if i > 0:
            lo = max(lo, merged[i - 1][1])
        if i + 1 < len(merged):
            hi = min(hi, merged[i + 1][0])
        a = int(lo * SAMPLE_RATE)
        b = int(hi * SAMPLE_RATE)
        padded.append((lo, hi, samples[a:b].copy()))

    # 超长片段再切：单段含多句会导致说话人/语种路由失效
    if opts.max_seg_len > 0:
        out2 = []
        for lo, hi, arr in padded:
            parts = _split_at_pause(arr, SAMPLE_RATE, opts.max_seg_len)
            if len(parts) == 1:
                out2.append((lo, hi, arr))
                continue
            off = 0
            for p in parts:
                pst = lo + off / SAMPLE_RATE
                off += len(p)
                out2.append((pst, lo + off / SAMPLE_RATE, p))
        padded = out2
    return padded


# ---------------------------------------------------------------- 4) 识别 + 说话人嵌入

def load_models(opts):
    import sherpa_onnx as so

    for f in (ASR_MODEL, ASR_TOKENS, SPK_MODEL):
        if not f.is_file():
            die(f"缺少模型文件：{f}")
    rec = so.OfflineRecognizer.from_sense_voice(
        model=str(ASR_MODEL), tokens=str(ASR_TOKENS), num_threads=opts.threads,
        use_itn=opts.itn, language=opts.lang, debug=False)
    ext = so.SpeakerEmbeddingExtractor(
        so.SpeakerEmbeddingExtractorConfig(model=str(SPK_MODEL), num_threads=opts.threads))

    punc = None
    if not opts.no_punct:
        if PUNC_MODEL.is_file():
            punc = so.OfflinePunctuation(so.OfflinePunctuationConfig(
                model=so.OfflinePunctuationModelConfig(
                    ct_transformer=str(PUNC_MODEL), num_threads=opts.threads)))
        else:
            log(f"      提示：未找到标点模型（{PUNC_MODEL}），本次不添加标点。")
    return rec, ext, punc


_WHISPER = {"rec": None, "tried": False}


def get_whisper(opts):
    """英文专用引擎，按需惰性加载（约占 1 GB 内存）。"""
    import sherpa_onnx as so

    if opts.engine == "sensevoice":
        return None
    if _WHISPER["tried"]:
        return _WHISPER["rec"]
    _WHISPER["tried"] = True

    if not (WHISPER_ENC.is_file() and WHISPER_DEC.is_file() and WHISPER_TOK.is_file()):
        if opts.engine == "whisper":
            die(f"缺少 Whisper 模型：{WHISPER_DIR}")
        log("      提示：未找到 Whisper 模型，英文将继续使用 SenseVoice（准确度较低）。")
        return None

    lang = opts.lang if opts.lang != "auto" else "en"
    log("      加载 Whisper-turbo（英文引擎，首次使用需数秒）")
    _WHISPER["rec"] = so.OfflineRecognizer.from_whisper(
        encoder=str(WHISPER_ENC), decoder=str(WHISPER_DEC), tokens=str(WHISPER_TOK),
        num_threads=opts.threads, language=lang, task="transcribe",
        tail_paddings=-1, debug=False)
    return _WHISPER["rec"]


def _decode(rec, arr) -> str:
    stream = rec.create_stream()
    stream.accept_waveform(SAMPLE_RATE, arr)
    rec.decode_stream(stream)
    return strip_asr_tags(stream.result.text)


def looks_english(text: str) -> bool:
    """无中日韩字符且含拉丁字母 → 判定为英文，交由 Whisper 处理。"""
    if not text or _CJK.search(text):
        return False
    return bool(re.search(r"[A-Za-z]", text))


def analyze_chunks(rec, ext, punc, chunks, opts, with_spk: bool):
    import numpy as np

    rows = []
    total = len(chunks)

    for i, (st, en, arr) in enumerate(chunks, 1):
        text = ""
        from_whisper = False

        if opts.engine == "whisper":
            wh = get_whisper(opts)
            if wh is not None:
                text = _decode(wh, arr)
                from_whisper = True
            else:
                text = _decode(rec, arr)
        else:
            text = _decode(rec, arr)
            # auto：中文走 SenseVoice，英文改用 Whisper 重解
            if (opts.engine == "auto" and looks_english(text)
                    and len(arr) >= int(0.4 * SAMPLE_RATE)):
                wh = get_whisper(opts)
                if wh is not None:
                    t2 = _decode(wh, arr)
                    if re.search(r"[A-Za-z]", t2):
                        text = t2
                        from_whisper = True

        # Whisper 自带标点与大小写，故标点恢复只用于中文片段
        if text and punc is not None and not from_whisper and _CJK.search(text):
            try:
                text = punc.add_punctuation(text).strip()
            except Exception:
                pass
        text = normalize_text(text)

        emb = None
        # 过短片段的嵌入不可靠，宁可不取、沿用相邻判断（阈值 1.2 秒）
        if with_spk and text and arr.size >= int(1.2 * SAMPLE_RATE):
            es = ext.create_stream()
            es.accept_waveform(SAMPLE_RATE, arr)
            if ext.is_ready(es):
                v = np.asarray(ext.compute(es), dtype=np.float32)
                n = float(np.linalg.norm(v))
                if n > 0:
                    emb = v / n

        if text:
            rows.append({"start": st, "end": en, "text": text, "emb": emb})
        pct = i / total * 100 if total else 100.0
        print(f"\r      已处理 {i}/{total} 段（{pct:5.1f}%）", end="", flush=True)
    print(flush=True)
    return rows


# ---------------------------------------------------------------- 5) 聚类

def _agglomerative(E, k: int, sim_thresh: float):
    """平均连接层次聚类（余弦距离）。返回每个样本的簇号。"""
    import numpy as np

    n = len(E)
    D = 1.0 - E @ E.T
    np.fill_diagonal(D, 0.0)
    sizes = np.ones(n, dtype=np.float64)
    members = {i: [i] for i in range(n)}
    active = list(range(n))
    target = k if k > 0 else 1

    while len(active) > target:
        sub = D[np.ix_(active, active)].copy()
        np.fill_diagonal(sub, np.inf)
        idx = np.unravel_index(int(np.argmin(sub)), sub.shape)
        d = float(sub[idx])
        if k <= 0 and d > (1.0 - sim_thresh):
            break
        a, b = active[idx[0]], active[idx[1]]
        # 平均连接（UPGMA）：以簇规模加权
        new = (D[a] * sizes[a] + D[b] * sizes[b]) / (sizes[a] + sizes[b])
        D[a, :] = new
        D[:, a] = new
        D[a, a] = 0.0
        sizes[a] += sizes[b]
        members[a].extend(members[b])
        del members[b]
        active.remove(b)

    cluster_of = {}
    for ci, rep in enumerate(active):
        for m in members[rep]:
            cluster_of[m] = ci
    return [cluster_of[i] for i in range(n)]


def _greedy(E, k: int, sim_thresh: float):
    """样本量大时的贪心聚类（与簇质心比较）。"""
    import numpy as np

    labels = []
    centroids = []
    counts = []
    for v in E:
        if centroids:
            sims = np.array([float(v @ c) for c in centroids])
            j = int(np.argmax(sims))
            if sims[j] >= sim_thresh and (k <= 0 or len(centroids) <= k):
                labels.append(j)
                counts[j] += 1
                centroids[j] = (centroids[j] * (counts[j] - 1) + v) / counts[j]
                centroids[j] /= np.linalg.norm(centroids[j])
                continue
        if k > 0 and len(centroids) >= k:
            sims = np.array([float(v @ c) for c in centroids])
            j = int(np.argmax(sims))
            labels.append(j)
            counts[j] += 1
            centroids[j] = (centroids[j] * (counts[j] - 1) + v) / counts[j]
            centroids[j] /= np.linalg.norm(centroids[j])
            continue
        centroids.append(v.copy())
        counts.append(1)
        labels.append(len(centroids) - 1)
    return labels


def _absorb_small_clusters(E, labels, durs, min_cluster_dur: float):
    """把累计发言时长过短的簇并入最相似的簇，抑制短片段造成的过度分裂。"""
    import numpy as np

    labels = list(labels)
    while True:
        ids = sorted(set(labels))
        if len(ids) <= 1:
            break
        tot = {}
        for lab, d in zip(labels, durs):
            tot[lab] = tot.get(lab, 0.0) + d
        small = [c for c in ids if tot[c] < min_cluster_dur]
        if not small:
            break
        c = min(small, key=lambda x: tot[x])
        idx_c = [i for i, l in enumerate(labels) if l == c]
        centroid_c = E[idx_c].mean(axis=0)
        best, best_sim = None, -2.0
        for d in ids:
            if d == c:
                continue
            idx_d = [i for i, l in enumerate(labels) if l == d]
            sim = float(centroid_c @ E[idx_d].mean(axis=0))
            if sim > best_sim:
                best, best_sim = d, sim
        for i in idx_c:
            labels[i] = best

    remap = {v: i for i, v in enumerate(sorted(set(labels)))}
    return [remap[v] for v in labels]


def cluster_speakers(rows, opts):
    import numpy as np

    idx = [i for i, r in enumerate(rows) if r["emb"] is not None]
    if not idx:
        for r in rows:
            r["spk"] = 0
        return 1
    E = np.stack([rows[i]["emb"] for i in idx])
    labels = (_greedy(E, opts.speakers, opts.threshold) if len(idx) > 600
              else _agglomerative(E, opts.speakers, opts.threshold))

    if opts.speakers <= 0 and opts.min_cluster_dur > 0:
        durs = [rows[i]["end"] - rows[i]["start"] for i in idx]
        labels = _absorb_small_clusters(E, labels, durs, opts.min_cluster_dur)

    for i, lab in zip(idx, labels):
        rows[i]["spk"] = lab
    # 无嵌入（过短）的片段继承前一段
    last = 0
    for r in rows:
        if "spk" not in r:
            r["spk"] = last
        last = r["spk"]
    return len({r["spk"] for r in rows})


def merge_rows(rows, max_gap: float, max_len: float = 30.0):
    """合并同一说话人、间隔小于 max_gap 的相邻片段；单段不超过 max_len 秒。"""
    out = []
    for r in rows:
        if (out and out[-1]["spk"] == r["spk"]
                and r["start"] - out[-1]["end"] <= max_gap
                and (max_len <= 0 or r["end"] - out[-1]["start"] <= max_len)):
            out[-1]["end"] = r["end"]
            out[-1]["text"] = out[-1]["text"] + r["text"]
        else:
            out.append(dict(r))
    return out


def label_speakers(rows, name_map: dict[str, str]):
    order = []
    for r in rows:
        if r["spk"] not in order:
            order.append(r["spk"])
    labels = {}
    for i, spk in enumerate(order, 1):
        tag = f"SPEAKER_{i:02d}"
        alias = name_map.get(str(i)) or name_map.get(tag)
        labels[spk] = alias.strip() if alias else tag
    for r in rows:
        r["label"] = labels[r["spk"]]
    return [labels[s] for s in order]


# ---------------------------------------------------------------- 输出：Markdown

def engine_label(opts) -> str:
    e = getattr(opts, "engine", "auto")
    if e == "sensevoice":
        return "SenseVoice-int8"
    if e == "whisper":
        return "Whisper-turbo"
    return "SenseVoice-int8（中文）+ Whisper-turbo（英文）"

def build_markdown(rows, speakers, meta, duration, opts) -> str:
    stats = {s: {"n": 0, "t": 0.0} for s in speakers}
    for r in rows:
        stats[r["label"]]["n"] += 1
        stats[r["label"]]["t"] += max(0.0, r["end"] - r["start"])

    L = [f"# 转写稿：{meta['title']}", ""]
    L.append(f"- **来源**：{meta['webpage_url']}")
    if meta.get("uploader"):
        L.append(f"- **发布者 / 频道**：{meta['uploader']}")
    L.append(f"- **时长**：{fmt_ts(duration)}")
    L.append(f"- **说话人**：{len(speakers)} 位（{'、'.join(speakers)}）")
    L.append(f"- **识别引擎**：sherpa-onnx 1.13.8 · {engine_label(opts)} · Silero-VAD · cam++")
    L.append(f"- **生成时间**：{datetime.now().strftime('%Y-%m-%d %H:%M')}")
    L.append("")
    L.append("## 发言统计")
    L.append("")
    L.append("| 说话人 | 段数 | 累计发言 | 占比 |")
    L.append("|---|---:|---:|---:|")
    for s in speakers:
        d = stats[s]
        pct = (d["t"] / duration * 100) if duration else 0.0
        L.append(f"| {s} | {d['n']} | {fmt_ts(d['t'])} | {pct:.1f}% |")
    L.append("")
    L.append("---")
    L.append("")
    for r in rows:
        L.append(f"**[{fmt_ts(r['start'])} – {fmt_ts(r['end'])}] {r['label']}**")
        L.append("")
        L.append(r["text"].strip())
        L.append("")
    if opts.note:
        L.append("---")
        L.append("")
        L.append(f"> 备注：{opts.note}")
        L.append("")
    return "\n".join(L)


# ---------------------------------------------------------------- 输出：Word

def _set_run(run, size=11, bold=False, cjk="楷体", latin="Times New Roman"):
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Pt

    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.name = latin
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("w:ascii"), latin)
    rfonts.set(qn("w:hAnsi"), latin)
    rfonts.set(qn("w:eastAsia"), cjk)
    rfonts.set(qn("w:cs"), latin)


def _add_page_number(paragraph):
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    run = paragraph.add_run()
    _set_run(run, size=11)
    b = OxmlElement("w:fldChar"); b.set(qn("w:fldCharType"), "begin")
    i = OxmlElement("w:instrText"); i.set(qn("xml:space"), "preserve"); i.text = " PAGE "
    e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), "end")
    run._r.append(b); run._r.append(i); run._r.append(e)


def build_docx(rows, speakers, meta, duration, opts, out_path: Path) -> None:
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml.ns import qn
    from docx.shared import Pt, RGBColor

    doc = Document()
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(11)
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), "楷体")

    sec = doc.sections[0]
    sec.top_margin = sec.bottom_margin = Pt(72)
    sec.left_margin = sec.right_margin = Pt(72)

    footer = sec.footer
    fp = footer.paragraphs[0] if footer.paragraphs else footer.add_paragraph()
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    _add_page_number(fp)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(8)
    _set_run(p.add_run(f"转写稿：{meta['title']}"), size=16, bold=True)

    meta_lines = [f"来源：{meta['webpage_url']}"]
    if meta.get("uploader"):
        meta_lines.append(f"发布者 / 频道：{meta['uploader']}")
    meta_lines.append(f"时长：{fmt_ts(duration)}")
    meta_lines.append(f"说话人：{len(speakers)} 位（{'、'.join(speakers)}）")
    meta_lines.append(f"识别引擎：sherpa-onnx 1.13.8 · {engine_label(opts)} · Silero-VAD · cam++")
    meta_lines.append(f"生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M')}")
    for line in meta_lines:
        mp = doc.add_paragraph()
        mp.paragraph_format.space_after = Pt(2)
        r = mp.add_run(line)
        _set_run(r, size=11)
        r.font.color.rgb = RGBColor(0x44, 0x44, 0x44)

    doc.add_paragraph()

    for r in rows:
        head = doc.add_paragraph()
        head.paragraph_format.space_before = Pt(8)
        head.paragraph_format.space_after = Pt(2)
        head.paragraph_format.keep_with_next = True
        _set_run(head.add_run(f"[{fmt_ts(r['start'])} – {fmt_ts(r['end'])}] {r['label']}"),
                 size=11, bold=True)
        body = doc.add_paragraph()
        body.paragraph_format.space_after = Pt(6)
        body.paragraph_format.line_spacing = 1.35
        _set_run(body.add_run(r["text"].strip()), size=11)

    if opts.note:
        doc.add_paragraph()
        np_ = doc.add_paragraph()
        _set_run(np_.add_run(f"备注：{opts.note}"), size=11)

    doc.save(str(out_path))


# ---------------------------------------------------------------- 主流程

def main():
    ap = argparse.ArgumentParser(
        description="链接 / 本地音视频 → 带说话人分离、精确到秒的转写稿",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""示例：
  transcribe "https://www.youtube.com/watch?v=XXXX"
  transcribe ~/Downloads/meeting.mp4 -f both
  transcribe ~/Desktop/访谈.m4a --speakers 3 --names "1:张律师,2:王总,3:李经理"
  transcribe "https://vimeo.com/123456" -o ~/Desktop --lang zh
""")
    ap.add_argument("source", help="视频/音频网址，或本地音视频文件路径")
    ap.add_argument("-o", "--outdir", default=".", help="输出目录（默认当前目录）")
    ap.add_argument("-f", "--format", default="md", choices=["md", "docx", "both"],
                    help="输出格式：md（默认）| docx | both")
    ap.add_argument("--lang", default="auto", choices=["auto", "zh", "en", "ja", "ko", "yue"],
                    help="语种（默认 auto，SenseVoice 自动判定）")
    ap.add_argument("--engine", default="auto", choices=["auto", "sensevoice", "whisper"],
                    help="识别引擎：auto（中文 SenseVoice + 英文 Whisper，默认）| sensevoice | whisper")
    ap.add_argument("--speakers", type=int, default=0, metavar="N",
                    help="已知说话人数量则指定，可显著提升准确度；0 为自动判定")
    ap.add_argument("--threshold", type=float, default=0.70,
                    help="判定同一说话人的余弦相似度阈值（默认 0.70；漏分则调低，错并则调高）")
    ap.add_argument("--names", default="", metavar='"1:张律师,2:王总"',
                    help="说话人重命名，按首次发言顺序编号")
    ap.add_argument("--max-gap", type=float, default=1.2,
                    help="同一说话人相邻片段合并的最大间隔秒数（默认 1.2）")
    ap.add_argument("--max-seg-len", type=float, default=12.0, metavar="SEC",
                    help="单段最长秒数，超长片段在最低能量处再切分（默认 12；设 0 关闭）")
    ap.add_argument("--max-merge-len", type=float, default=30.0, metavar="SEC",
                    help="同一说话人合并后单段最长秒数，便于阅读（默认 30；设 0 不限）")
    ap.add_argument("--min-seg", type=float, default=0.35, help="丢弃短于该秒数的碎片（默认 0.35）")
    ap.add_argument("--min-cluster-dur", type=float, default=2.0, metavar="SEC",
                    help="累计发言短于该秒数的说话人并入最相似者，抑制过度分裂（默认 2.0；设 0 关闭）")
    ap.add_argument("--threads", type=int, default=min(4, os.cpu_count() or 4), help="推理线程数")
    ap.add_argument("--no-punct", action="store_true", help="不添加标点（默认用 ct-transformer 恢复标点）")
    ap.add_argument("--itn", action="store_true",
                    help="启用逆文本规整（把中文数字转为阿拉伯数字等；默认关闭以提高原文保真度）")
    ap.add_argument("--title", default="", help="自定义标题（默认取文件名或网页标题）")
    ap.add_argument("--note", default="", help="附注，写入文稿末尾")
    ap.add_argument("--keep-audio", action="store_true", help="保留中间 WAV 与原始下载文件")
    ap.add_argument("--no-spk", action="store_true", help="跳过说话人分离（单人录音更快）")
    args = ap.parse_args()

    t0 = time.time()
    outdir = Path(args.outdir).expanduser()
    outdir.mkdir(parents=True, exist_ok=True)

    name_map = {}
    for item in re.split(r"[,，;；]", args.names):
        item = item.strip()
        if not item:
            continue
        for sep in (":", "：", "="):
            if sep in item:
                k, v = item.split(sep, 1)
                name_map[k.strip()] = v.strip()
                break

    workdir = Path(tempfile.mkdtemp(prefix="media-transcribe-"))
    try:
        src = args.source.strip()
        if is_url(src):
            url = src if src.lower().startswith("http") else "https://" + src
            media, meta = download(url, workdir)
        else:
            media, meta = local_media(src)
        if args.title:
            meta["title"] = args.title

        wav = workdir / "audio.wav"
        duration = to_wav(media, wav)

        log("[3/5] 加载模型")
        import numpy as np
        import soundfile as sf

        samples, sr = sf.read(str(wav), dtype="float32", always_2d=False)
        if samples.ndim > 1:
            samples = samples.mean(axis=1)
        if sr != SAMPLE_RATE:
            die(f"采样率异常（{sr}），预期 {SAMPLE_RATE}。")
        samples = np.ascontiguousarray(samples, dtype=np.float32)

        rec, ext, punc = load_models(args)

        log("[4/5] VAD 切句")
        chunks = vad_chunks(samples, args)
        if not chunks:
            die("未检测到语音（音频可能为静音或纯音乐）。")
        log(f"      切出 {len(chunks)} 个语音片段")

        log("[5/5] 语音识别 + 说话人判定")
        rows = analyze_chunks(rec, ext, punc, chunks, args, with_spk=not args.no_spk)
        if not rows:
            die("未识别到有效文本。")

        if args.no_spk:
            n_spk = 1
            for r in rows:
                r["spk"] = 0
        else:
            n_spk = cluster_speakers(rows, args)
            if duration < 60 or len(rows) <= 5:
                log("      提示：音频较短或片段过少，自动判定人数可能不稳定；"
                    "若结果不符，请用 --speakers N 指定人数。")
            if n_spk == 1 and len(rows) > 4:
                log("      注意：仅判定出 1 位说话人。若实际为多人，可调低 --threshold（如 0.60）"
                    "或直接指定 --speakers N。")
        rows = merge_rows(rows, args.max_gap, args.max_merge_len)
        speakers = label_speakers(rows, name_map)
        log(f"      说话人 {n_spk} 位，输出 {len(rows)} 段")

        stem = sanitize(meta["title"])
        stamp = datetime.now().strftime("%Y%m%d_%H%M")
        outputs = []

        if args.format in ("md", "both"):
            md_path = outdir / f"{stem}_转写稿.md"
            md_path.write_text(build_markdown(rows, speakers, meta, duration, args), encoding="utf-8")
            outputs.append(md_path)

        if args.format in ("docx", "both"):
            docx_path = outdir / f"{stem}_转写稿_{stamp}.docx"
            build_docx(rows, speakers, meta, duration, args, docx_path)
            outputs.append(docx_path)

        if args.keep_audio:
            kept = outdir / f"{stem}_audio.wav"
            shutil.copy2(wav, kept)
            outputs.append(kept)

        log("")
        log(f"完成，用时 {time.time() - t0:.1f} 秒。输出：")
        for p in outputs:
            log(f"  {p}")
    finally:
        if args.keep_audio:
            log(f"中间文件保留于：{workdir}")
        else:
            shutil.rmtree(workdir, ignore_errors=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n已中断。", file=sys.stderr)
        sys.exit(130)
