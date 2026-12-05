#!/bin/bash
# Parallel chunked downloader with per-chunk resume + retry.
# usage: parallel_dl.sh <url> <output> <num_parts>
set -u
URL="$1"; OUT="$2"; PARTS="${3:-12}"
SIZE=$(curl -sIL "$URL" | grep -i '^content-length:' | tail -1 | tr -dc '0-9')
if [ -z "$SIZE" ]; then echo "ERROR: could not get size for $URL"; exit 1; fi
echo "Downloading $OUT ($SIZE bytes) in $PARTS parts"
CHUNK=$(( (SIZE + PARTS - 1) / PARTS ))
mkdir -p "$(dirname "$OUT")"

dl_part() {
    local i="$1"
    local start=$((i * CHUNK))
    local end=$(( (i+1) * CHUNK - 1 ))
    [ $end -ge $SIZE ] && end=$((SIZE - 1))
    local f="$OUT.part$(printf %04d $i)"
    local want=$((end - start + 1))
    for attempt in 1 2 3 4 5 6 7 8; do
        local have=0
        [ -f "$f" ] && have=$(stat -c %s "$f")
        if [ "$have" -ge "$want" ]; then return 0; fi
        curl -sL --max-time 600 -r $((start + have))-$end -o - "$URL" >> "$f"
    done
    [ "$(stat -c %s "$f" 2>/dev/null || echo 0)" -ge "$want" ] && return 0
    return 1
}

pids=()
for i in $(seq 0 $((PARTS-1))); do
    dl_part "$i" &
    pids+=($!)
done
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
if [ "$fail" -ne 0 ]; then echo "ERROR: some parts failed for $OUT"; exit 1; fi
cat $(for i in $(seq 0 $((PARTS-1))); do echo "$OUT.part$(printf %04d $i)"; done) > "$OUT"
rm -f "$OUT".part*
echo "DONE: $OUT ($(stat -c %s "$OUT") bytes)"
