#!/bin/bash
# Снять видео с камеры робота без ROS и сохранить каждый N-й кадр в отдельный jpg.
#   track_capture.sh СЕКУНД [N]
set -e
DUR=${1:-600}
EVERY=${2:-5}
OUT=~/calib_frames/$(date +%Y%m%d_%H%M%S)
mkdir -p "$OUT"
v4l2-ctl -d /dev/video0 --set-fmt-video=width=640,height=480,pixelformat=MJPG
timeout -s TERM -k 3 "$DUR" v4l2-ctl -d /dev/video0 --stream-mmap --stream-to="$OUT/stream.mjpeg" >/dev/null 2>&1 || true
python3 - "$OUT" "$EVERY" <<'EOF'
import os, sys
out, every = sys.argv[1], int(sys.argv[2])
data = open(os.path.join(out, 'stream.mjpeg'), 'rb').read()
n = kept = 0
pos = 0
while True:
    s = data.find(b'\xff\xd8', pos)
    if s < 0:
        break
    e = data.find(b'\xff\xd9', s)
    if e < 0:
        break
    if n % every == 0:
        open(os.path.join(out, f'frame_{n:05d}.jpg'), 'wb').write(data[s:e + 2])
        kept += 1
    n += 1
    pos = e + 2
print(f'{out}: кадров {n}, сохранено {kept}')
EOF
