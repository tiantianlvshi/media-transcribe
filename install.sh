#!/usr/bin/env bash
# media-transcribe 安装脚本
# 建虚拟环境 → 装依赖 → 下载模型 → 生成 transcribe 命令
# 不改动系统 Python，不需 root（除非自定义安装目录）

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${MEDIA_TRANSCRIBE_VENV:-$HOME/.local/venvs/media-transcribe}"
MODEL_DIR="${MEDIA_TRANSCRIBE_MODELS:-$HOME/.local/share/media-transcribe/models}"
BIN_DIR="$HOME/.local/bin"
BASE="https://github.com/k2-fsa/sherpa-onnx/releases/download"

say() { printf '\033[1m%s\033[0m\n' "$*"; }
warn() { printf '\033[33m%s\033[0m\n' "$*"; }
fail() { printf '\033[31m错误：%s\033[0m\n' "$*" >&2; exit 1; }

# ---------------------------------------------------------------- 0. 前置检查
say "[1/5] 检查前置依赖"

command -v ffmpeg >/dev/null 2>&1 || fail "缺少 ffmpeg。macOS: brew install ffmpeg | Debian: sudo apt install ffmpeg"
command -v python3 >/dev/null 2>&1 || fail "缺少 python3（需 3.9 以上）"

PY_VER="$(python3 -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)' \
    || fail "Python 版本过低：$PY_VER（需 3.9 以上）"
echo "  ffmpeg: $(command -v ffmpeg)"
echo "  python: $(command -v python3) ($PY_VER)"

if command -v yt-dlp >/dev/null 2>&1; then
    echo "  yt-dlp: $(command -v yt-dlp)"
else
    warn "  提示：未检测到 yt-dlp，仅本地文件可用；如需处理网址请安装（brew install yt-dlp）"
fi

# ---------------------------------------------------------------- 1. 虚拟环境
say "[2/5] 准备虚拟环境：$VENV_DIR"
if [ ! -x "$VENV_DIR/bin/python" ]; then
    mkdir -p "$(dirname "$VENV_DIR")"
    python3 -m venv "$VENV_DIR"
    echo "  已创建"
else
    echo "  已存在，复用"
fi
"$VENV_DIR/bin/python" -m pip install --quiet --upgrade pip

# ---------------------------------------------------------------- 2. Python 依赖
say "[3/5] 安装 Python 依赖"
"$VENV_DIR/bin/python" -m pip install --quiet -r "$REPO_DIR/requirements.txt"
echo "  完成"

# ---------------------------------------------------------------- 3. 模型
say "[4/5] 下载模型到：$MODEL_DIR"
mkdir -p "$MODEL_DIR"
cd "$MODEL_DIR"

fetch_tar() {   # $1=URL  $2=解压后应存在的目录名  $3=显示名
    if [ -d "$2" ]; then
        echo "  $3 已存在，跳过"
        return
    fi
    echo "  下载 $3 ..."
    local tmp; tmp="$(mktemp -d)"
    curl -fSL --retry 3 --connect-timeout 20 -o "$tmp/p.tar.bz2" "$1" \
        || fail "$3 下载失败，请检查网络后重试"
    tar xjf "$tmp/p.tar.bz2" -C "$MODEL_DIR"
    rm -rf "$tmp"
    echo "  $3 完成"
}

fetch_file() {  # $1=URL  $2=目标文件名  $3=显示名
    if [ -s "$2" ]; then
        echo "  $3 已存在，跳过"
        return
    fi
    echo "  下载 $3 ..."
    curl -fSL --retry 3 --connect-timeout 20 -o "$2.part" "$1" \
        || fail "$3 下载失败，请检查网络后重试"
    mv -f "$2.part" "$2"
    echo "  $3 完成"
}

fetch_tar "$BASE/asr-models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2025-09-09.tar.bz2" \
          "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2025-09-09" "SenseVoice（中文识别）"

fetch_tar "$BASE/asr-models/sherpa-onnx-whisper-turbo.tar.bz2" \
          "sherpa-onnx-whisper-turbo" "Whisper-turbo（英文识别）"

fetch_tar "$BASE/punctuation-models/sherpa-onnx-punct-ct-transformer-zh-en-vocab272727-2024-04-12-int8.tar.bz2" \
          "sherpa-onnx-punct-ct-transformer-zh-en-vocab272727-2024-04-12-int8" "标点恢复模型"

fetch_file "$BASE/asr-models/silero_vad.onnx" "silero_vad.onnx" "Silero-VAD（切句）"

# 注意：发布方的目录名 "speaker-recongition-models" 本身拼写有误，须照抄否则 404
fetch_file "$BASE/speaker-recongition-models/3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx" \
           "3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx" "cam++（声纹嵌入）"

# 移除模型包内的示例音频，省约 40 MB
rm -rf "$MODEL_DIR"/*/test_wavs 2>/dev/null || true

echo "  模型合计：$(du -sh "$MODEL_DIR" | cut -f1)"

# ---------------------------------------------------------------- 4. 命令
say "[5/5] 生成 transcribe 命令"
mkdir -p "$BIN_DIR"
cat > "$BIN_DIR/transcribe" <<SH
#!/bin/sh
# 由 media-transcribe 安装脚本生成
export MEDIA_TRANSCRIBE_MODELS="\${MEDIA_TRANSCRIBE_MODELS:-$MODEL_DIR}"
exec "$VENV_DIR/bin/python" "$REPO_DIR/transcribe.py" "\$@"
SH
chmod +x "$BIN_DIR/transcribe"
echo "  $BIN_DIR/transcribe"

# ---------------------------------------------------------------- 完成
say "安装完成"
echo
echo "自检："
"$BIN_DIR/transcribe" --help >/dev/null 2>&1 && echo "  transcribe --help 正常" || fail "自检失败，请把上述报错发到 issue"

case ":$PATH:" in
    *":$BIN_DIR:"*) ;;
    *)
        echo
        warn "注意：$BIN_DIR 不在 PATH 中，请把下面一行加入 ~/.zshrc 或 ~/.bashrc："
        echo "  export PATH=\"\$HOME/.local/bin:\$PATH\""
        ;;
esac

echo
echo "试试："
echo "  transcribe ~/Desktop/某个录音.m4a -f both"
