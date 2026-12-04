#!/bin/bash
# Publish a NEBians News episode as a GitHub release. Default = DRAFT; PUBLISH=1 publishes it (only when the owner asked for a release).
#   bash news/release.sh ep02            (PUBLISH=1 bash news/release.sh ep02 to go public; run from the repo root on the box, after render + qa.py video)
# Token comes from the GIT_ASKPASS helper (/tmp/gitenv.sh), never from a tracked file. Old drafts with the same tag are replaced.
set -e
EP=${1:?usage: release.sh epNN}; N=${EP#ep}; N=$((10#$N))
cd "$(dirname "$0")/.."; P=news/projects/$EP; B=$P/build; O=$P/out; REPO=NikitHamal/Sakhiya; TAG=news-$EP
TOK=$(${GIT_ASKPASS:-/tmp/gitenv.sh} Password)
MP4=$O/nebians-news-$EP.mp4
# SIZE GATE (Ep.2 lesson: the CRF-15 master was 641 MB). render.py's output is the master; deliver only files < 50 MB.
if [ -f "$MP4" ] && [ "$(stat -c%s "$MP4")" -ge 50000000 ]; then mv "$MP4" "$O/master-$EP.mp4"; fi
if [ ! -f "$MP4" ]; then bash news/compress.sh "$O/master-$EP.mp4" "$O" "nebians-news-$EP"; fi
[ "$(stat -c%s "$MP4")" -lt 50000000 ] || { echo "release mp4 >= 50 MB, aborting"; exit 1; }
ffmpeg -y -loglevel error -i $B/mix.wav -c:a libmp3lame -b:a 160k $O/sakhiya-voice-only.mp3
ffmpeg -y -loglevel error -ss 8 -i $MP4 -frames:v 1 -q:v 2 $O/poster.jpg
cp $B/subtitles.srt $O/nebians-news-$EP.srt; cp $B/chapters.txt $O/chapters.txt; cp $B/credits_full.json $O/credits_full.json; cp $P/script.json $O/script.json
NOTES="NEBians News, Episode $N (Friday weekly recap). Voice-only mix (no background music), 1080p30 (AV1 main file + H.264 compatibility file, both under 50 MB), bilingual captions, real images / video / sound with on-screen credits.$([ "$PUBLISH" = 1 ] || echo ' DRAFT: not published.')"
API=https://api.github.com/repos/$REPO/releases
for OLD in $(curl -s -H "Authorization: token $TOK" "$API?per_page=100" | python3 -c "import sys,json;[print(r['id']) for r in json.load(sys.stdin) if r.get('tag_name')=='$TAG']"); do curl -s -X DELETE -H "Authorization: token $TOK" "$API/$OLD" >/dev/null; done
curl -s -X DELETE -H "Authorization: token $TOK" "https://api.github.com/repos/$REPO/git/refs/tags/$TAG" >/dev/null || true
ID=$(curl -s -X POST -H "Authorization: token $TOK" $API -d "$(python3 -c "import json,sys;pub='$PUBLISH'=='1';print(json.dumps(dict(tag_name='$TAG',name='NEBians News Ep.$N'+('' if pub else ' (draft)'),body=sys.argv[1],target_commitish='main',draft=not pub)))" "$NOTES")" | python3 -c "import sys,json;print(json.load(sys.stdin)['id'])")
for f in nebians-news-$EP.mp4 nebians-news-$EP-h264-compat.mp4 nebians-news-$EP.srt chapters.txt sakhiya-voice-only.mp3 poster.jpg credits_full.json script.json; do
  curl -s -X POST -H "Authorization: token $TOK" -H "Content-Type: application/octet-stream" --data-binary @$O/$f "https://uploads.github.com/repos/$REPO/releases/$ID/assets?name=$f" | python3 -c "import sys,json;d=json.load(sys.stdin);print(d.get('name'),d.get('size'))"
done
