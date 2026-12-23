#!/bin/bash
# Проверить распознавание на кадрах, снятых track_capture.sh. Запускать на ноутбуке.
#   frames.sh            — скачать с робота последнюю съёмку
#   frames.sh ПАПКА      — взять кадры, которые уже лежат на ноутбуке
# Картинки с масками будут в ПАПКА/check/frames, таблица в ПАПКА/check/check.csv.
HOST=${HOST:-robocar}
PY=${PY:-$HOME/Prog/robotics/ros_ws/.pixi/envs/default/bin/python}
OUT=${OUT:-$HOME/Prog/robotics/robot_runs}
cd "$(dirname "$0")/../.." || exit 1
if [ -n "$1" ]; then
    DIR=$1
else
    last=$(ssh "$HOST" 'ls -d ~/calib_frames/*/ | tail -1') || exit 1
    [ -n "$last" ] || { echo 'на роботе нет съёмок track_capture.sh'; exit 1; }
    DIR=$OUT/$(basename "$last")
    mkdir -p "$DIR"
    rsync -a --include 'frame_*.jpg' --exclude '*' "$HOST:$last" "$DIR/" || exit 1
fi
"$PY" tools/calib/check.py "$DIR" --raw --calib tools/robot/track.yaml tools/robot/race.yaml --out "$DIR/check"
