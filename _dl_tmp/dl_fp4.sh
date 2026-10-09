#!/bin/bash
# ModelScope download of Maincode/matilda-jev-fp4 (adapted from proven dl_ms.sh)
set -u
MS="https://modelscope.cn/api/v1/models/Maincode/matilda-jev-fp4/repo?Revision=master&FilePath="
DEST="/root/autodl-tmp/models/matilda-jev-fp4"
SIZES="/root/autodl-tmp/models/_sizes.tsv"
PAR="${PAR:-6}"

mkdir -p "$DEST"
cd "$DEST" || exit 1

get() {
  local f="$1" want="$2"
  [ -z "$f" ] && return 0
  mkdir -p "$(dirname "$f")"

  local have=0
  [ -f "$f" ] && have=$(stat -c%s "$f" 2>/dev/null || echo 0)

  if [ "$have" = "$want" ]; then
    echo "skip   $f"
    return 0
  fi
  [ "$have" -gt 0 ] && echo "resume $f ($have/$want)" || echo "get    $f"

  # ModelScope needs path encoded (/ -> %2F)
  local enc
  enc=$(printf '%s' "$f" | sed 's|/|%2F|g')
  curl -sL --retry 6 --retry-delay 3 --connect-timeout 20 --max-time 14400 \
       -C - -o "$f" "${MS}${enc}"

  local now
  now=$(stat -c%s "$f" 2>/dev/null || echo 0)
  if [ "$now" = "$want" ]; then
    echo "done   $f"
  else
    echo "SHORT  $f  ($now / $want)"
    return 1
  fi
}
export -f get
export MS

echo "=== ModelScope fp4 download start, PAR=$PAR $(date) ==="
sort -t$'\t' -k2 -nr "$SIZES" | awk -F'\t' '{print $1, $2}' \
  | xargs -P "$PAR" -n 2 bash -c 'get "$1" "$2"' _
echo "=== done $(date) ==="
du -sh "$DEST"
