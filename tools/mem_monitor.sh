#!/usr/bin/env bash
# 跑 test_yolo_detect_jpeg(32路 1080P 解码+推理+OSD+NVJPEG) 约 10 分钟，
# 每 5s 采样进程 RSS(内存) 与 GPU 显存，输出 CSV。jpg 每轮清理，避免占满磁盘。
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/.."

DUR=${1:-600}              # 监控时长(秒)
STREAMS=${2:-32}
OUT=/tmp/jpeg_mem
CSV=/tmp/mem.csv
LOG=/tmp/jpeg_mem.log
ENGINE=resource/models/yolov8s.640x352.b32.engine
VIDEO=resource/test_video/vehicle_count.mp4

rm -rf "$OUT"; mkdir -p "$OUT"
echo "elapsed_s,rss_mb,vram_mb" > "$CSV"

# 启动被测程序；stdin 用 sleep 顶住(否则 getchar 立即 EOF 退出)
sleep $((DUR + 30)) | stdbuf -oL ./build_corex/test_yolo_detect_jpeg \
    "$STREAMS" 1 "$VIDEO" "$ENGINE" "$OUT" 1.0 > "$LOG" 2>&1 &

sleep 8
TPID=$(pgrep -f 'build_corex/test_yolo_detect_jpeg' | head -1)
echo "monitor: TPID=$TPID, 时长=${DUR}s" >&2

N=$((DUR / 5))
for i in $(seq 1 "$N"); do
    t=$((i * 5))
    rss=NA; vram=NA
    if [ -n "$TPID" ] && [ -d "/proc/$TPID" ]; then
        rss=$(awk '/VmRSS/{print int($2/1024)}' "/proc/$TPID/status" 2>/dev/null)
    fi
    vram=$(ixsmi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null \
        | awk -F',' -v p="$TPID" '($1+0)==p{gsub(/ /,"",$2);print $2}' | head -1)
    [ -z "$vram" ] && vram=NA
    echo "$t,${rss:-NA},${vram}" >> "$CSV"
    rm -f "$OUT"/*.jpg 2>/dev/null
    sleep 5
done

kill -INT "$TPID" 2>/dev/null; sleep 2; kill -9 "$TPID" 2>/dev/null
pkill -9 -f 'build_corex/test_yolo_detect_jpeg' 2>/dev/null
echo "DONE" >> "$CSV"
echo "monitor done -> $CSV" >&2
