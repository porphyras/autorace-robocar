#!/bin/bash
# Скачать записи заездов с робота. Запускать на ноутбуке.
#   fetch_runs.sh [КУДА] [ИМЯ_BAG...]   без имён — все записи, которых ещё нет целиком
# Робот сам раскладывает запись на кадры и log.jsonl. Сначала качаются журналы, потом кадры.
# Если загрузка оборвалась, та же команда её продолжит.
HOST=${HOST:-robocar}
DST=${1:-$HOME/Prog/robotics/robot_runs}; shift
mkdir -p "$DST"
RUNS=${*:-$(ssh "$HOST" 'cd ~/bags 2>/dev/null && ls -d */ | tr -d /')}
[ -n "$RUNS" ] || { echo 'записей на роботе нет'; exit 1; }
TODO=
for r in $RUNS; do [ -f "$DST/$r/.complete" ] || TODO="$TODO $r"; done
[ -n "$TODO" ] || { echo 'всё уже скачано'; exit 0; }
scp -q "$(dirname "$0")/bag2jpg.py" "$HOST:/tmp/bag2jpg.py" || exit 1
for r in $TODO; do
    ssh "$HOST" "[ -f ~/runs/$r/.done ] || { source /opt/ros/lyrical/setup.bash; \
        source ~/ardu_ws/install/setup.bash; \
        nice python3 /tmp/bag2jpg.py ~/bags/$r ~/runs/$r && touch ~/runs/$r/.done; }" || exit 1
    mkdir -p "$DST/$r"
    scp -q "$HOST:runs/$r/log.jsonl" "$DST/$r/" && echo "$r: журнал есть"
done
for r in $TODO; do
    rsync -a --partial "$HOST:runs/$r/" "$DST/$r/" || { echo "$r: оборвалось, запустить ещё раз"; exit 1; }
    want=$(ssh "$HOST" "ls ~/runs/$r | wc -l"); have=$(ls "$DST/$r" | wc -l)
    [ "$want" -eq "$have" ] || { echo "$r: файлов $have из $want"; exit 1; }
    touch "$DST/$r/.complete"; echo "$r: файлов $have, целиком"
done
