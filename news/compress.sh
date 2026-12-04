#!/bin/bash
# Delivery encode: turn the render master (render.py output, ~7 Mbps, 600+ MB) into release files that are < 50 MB
# with NO downscale and NO fps change (1080p30), and the SAME voice-only audio (AAC 96k, dual-mono source).
#   bash news/compress.sh <master.mp4> <outdir> [name]        e.g. bash news/compress.sh news/projects/ep03/out/master.mp4 news/projects/ep03/out nebians-news-ep03
# Produces:  <name>.mp4                  AV1 (SVT-AV1 preset 4) + AAC  -- main release file, best quality per byte
#            <name>-h264-compat.mp4      H.264 High (x264 veryslow, tune animation, 2-pass) + AAC -- plays everywhere
# Env: TARGET_BYTES (default 48000000 = safely under 50 MB), ABR (audio kbps, default 96), FFMPEG (default ffmpeg), SKIP_H264=1.
# Why: Ep.2 shipped the CRF-15 master (641 MB). Measured on a 40 s clip at 440 kb/s (PSNR vs master): x264 36.1 dB, x264 +animation 37.0,
# x265 38.2, SVT-AV1 40.5. Flat vector graphics + Ken-Burns photos compress extremely well in AV1.
set -euo pipefail
SRC=${1:?usage: compress.sh master.mp4 outdir [name]}; OUT=${2:?outdir}; NAME=${3:-$(basename "${SRC%.*}")}
F=${FFMPEG:-ffmpeg}; TARGET=${TARGET_BYTES:-48000000}; ABR=${ABR:-96}
mkdir -p "$OUT"; T=$(mktemp -d "$OUT/.cmp.XXXX"); trap 'rm -rf "$T"' EXIT
DUR=$($F -hide_banner -i "$SRC" 2>&1 | sed -n 's/.*Duration: \([0-9:.]*\),.*/\1/p' | awk -F: '{print $1*3600+$2*60+$3}')
# 2 % container overhead + 2 % rate-control slack
VBR=$(python3 -c "d=$DUR;t=$TARGET;a=$ABR;print(int((t*8/d/1000*0.96)-a))")
echo "duration=${DUR}s target=${TARGET}B audio=${ABR}k video=${VBR}k"
# full-range BT.601 JPEG-derived frames -> limited-range BT.709 (what HD players assume), tagged
V="scale=in_range=pc:out_range=tv:in_color_matrix=bt601:out_color_matrix=bt709,format=yuv420p"
CT="-colorspace bt709 -color_primaries bt709 -color_trc bt709 -color_range tv"
$F -y -loglevel error -i "$SRC" -vn -c:a aac -b:a ${ABR}k -aac_coder twoloop -ar 48000 -ac 2 "$T/a.m4a"
$F -y -loglevel error -i "$SRC" -an -vf "$V" -r 30 -c:v libsvtav1 -preset 4 -b:v ${VBR}k -g 240 -svtav1-params tune=0:scd=1 $CT "$T/av1.mp4"
$F -y -loglevel error -i "$T/av1.mp4" -i "$T/a.m4a" -c copy -movflags +faststart "$OUT/$NAME.mp4"
if [ "${SKIP_H264:-0}" != 1 ]; then
  X="-an -vf $V -r 30 -c:v libx264 -preset veryslow -tune animation -profile:v high -b:v ${VBR}k -g 240 $CT"
  $F -y -loglevel error -i "$SRC" $X -pass 1 -passlogfile "$T/x" -f null -
  $F -y -loglevel error -i "$SRC" $X -pass 2 -passlogfile "$T/x" "$T/h264.mp4"
  $F -y -loglevel error -i "$T/h264.mp4" -i "$T/a.m4a" -c copy -movflags +faststart "$OUT/$NAME-h264-compat.mp4"
fi
for f in "$OUT/$NAME.mp4" "$OUT/$NAME-h264-compat.mp4"; do
  [ -f "$f" ] || continue; s=$(stat -c%s "$f"); echo "$f $s bytes"
  [ "$s" -lt 50000000 ] || { echo "FAIL: $f is >= 50 MB; lower TARGET_BYTES and rerun"; exit 1; }
done
echo "OK: all delivery files < 50 MB"
