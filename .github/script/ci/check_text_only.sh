#!/usr/bin/env bash
# Fail if a text-only flm build (FLM_ENABLE_AUDIO=OFF) carries audio code: audio
# decoders, FFT, the FFmpeg loader, Whisper, Qwen3-ASR or Cohere Transcribe code,
# libraries or kernels.
#
# Usage: check_text_only.sh <prefix>
#   <prefix> holds bin/flm (cmake --install), flm-real or flm (portable), or
#   bin/flm.exe / flm.exe (Windows, checked under Git Bash).
# Exit 0 = clean, 1 = audio found, 2 = bad usage or a missing tool.
set -uo pipefail

prefix=${1:-}
if [ -z "$prefix" ] || [ ! -d "$prefix" ]; then
    echo "usage: $0 <install prefix>" >&2
    exit 2
fi
bin=""
for candidate in bin/flm flm-real flm bin/flm.exe flm.exe; do
    if [ -f "$prefix/$candidate" ]; then
        bin="$prefix/$candidate"
        break
    fi
done
if [ -z "$bin" ]; then
    echo "no flm binary under $prefix" >&2
    exit 2
fi
case "$bin" in
    *.exe) elf=false ;;
    *) elf=true ;;
esac
if [ "$elf" = true ]; then
    for tool in nm readelf; do
        if ! command -v "$tool" >/dev/null; then
            echo "$tool is needed to check $bin" >&2
            exit 2
        fi
    done
fi

status=0
fail() {
    echo "FAIL: $*"
    status=1
}

symbol_re='(^| )(opus_|ogg_|vorbis_|ov_open|ov_read|drwav|drmp3|drflac|ma_dr_|fftw_|fftwf_|av(format|codec|util)_|sws_scale)|pocketfft|Whisper::|whisper_npu|Qwen3_ASR|qwen3_asr_npu|CohereASR|cohere_asr_npu|AudioReader::load|audio::(decode|probe)_audio_file|audioproc'
string_re='libopus|libvorbis|libogg|Xiph\.Org|dr_wav|dr_mp3|dr_flac|pocketfft|fftw|libavformat|libavcodec|libswscale|avformat_|avcodec_|sws_getContext|FLM_FFMPEG_DIR|whisper_npu|qwen3_asr_npu|cohere_asr_npu|Whisper-V3-Turbo-NPU2|Whisper-Medium-NPU2|Cohere-Transcribe-[0-9A-Za-z.-]*NPU2'
needed_re='^lib(opus|ogg|vorbis|vorbisfile|vorbisenc|fftw3[a-z_]*|av(format|codec|util|filter|device)|sw(scale|resample)|whisper_npu|qwen3_asr_npu|cohere_asr_npu)[.]so'

echo "binary: $bin"

if [ "$elf" = true ]; then
    hits=$( { nm -C "$bin" 2>/dev/null; nm -D -C "$bin" 2>/dev/null; } | grep -E "$symbol_re" | sort -u)
    if [ -n "$hits" ]; then
        fail "audio symbols in $(basename "$bin"):"
        echo "$hits" | head -20
    fi
else
    echo "symbols: not checked (no nm for $(basename "$bin")); its import names are in the string check"
fi

hits=$(LC_ALL=C grep -aoE "[[:print:]]{0,60}($string_re)[[:print:]]{0,60}" "$bin" | sort -u)
if [ -n "$hits" ]; then
    fail "audio strings in $(basename "$bin"):"
    echo "$hits" | head -20
fi

if [ "$elf" = true ]; then
    hits=$(readelf -d "$bin" | sed -n 's/.*(NEEDED).*\[\(.*\)\]/\1/p' | grep -E "$needed_re")
    if [ -n "$hits" ]; then
        fail "$(basename "$bin") links: $hits"
    fi
    hits=$(ldd "$bin" 2>/dev/null | awk '{print $1}' | grep -E "$needed_re")
    if [ -n "$hits" ]; then
        fail "ldd $(basename "$bin") resolves: $hits"
    fi

    while IFS= read -r -d '' f; do
        hits=$(readelf -d "$f" 2>/dev/null | sed -n 's/.*(NEEDED).*\[\(.*\)\]/\1/p' | grep -E "$needed_re")
        [ -n "$hits" ] && fail "${f#"$prefix"/} links: $hits"
    done < <(find "$prefix" -type f -name '*.so*' -print0)
fi

hits=$(find "$prefix" \( -type f -o -type l \) -printf '%P\n' |
       grep -E '(^|/)lib(whisper_npu|qwen3_asr_npu|cohere_asr_npu|opus|ogg|vorbis[a-z]*|fftw3[a-z_]*|av(format|codec|util)|sw(scale|resample))[.](so|a)|(^|/)(whisper_npu|qwen3_asr_npu|cohere_asr_npu)[.](dll|lib)$')
if [ -n "$hits" ]; then
    fail "audio libraries in the install tree:"
    echo "$hits"
fi

hits=$(find "$prefix" -type d \( -iname 'Whisper-*' -o -iname 'Confucius4-R2T2-*' -o -iname 'Cohere-Transcribe-*' \) -printf '%P\n')
if [ -n "$hits" ]; then
    fail "audio model kernels (xclbins) in the install tree:"
    echo "$hits"
fi

if [ "$status" -eq 0 ]; then
    echo "OK: no audio decoders, FFT, FFmpeg loader, Whisper, Qwen3-ASR or Cohere Transcribe code, libraries or kernels in $prefix"
fi
exit "$status"
