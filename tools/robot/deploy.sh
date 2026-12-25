#!/bin/bash
# Скопировать код с ноутбука на робота и собрать там. Запускать на ноутбуке.
# На роботе код лежит в ~/robocar_ws.
HOST=${HOST:-robocar}
WS=${WS:-robocar_ws}
cd "$(dirname "$0")/../.." || exit 1
PKGS="robocar_perception robocar_lidar robocar_control robocar_mission robocar_safety robocar_bringup"
if ssh "$HOST" 'pgrep -f "[l]ib/robocar_safety/platform|[l]ib/robocar_platform/platform" >/dev/null'; then
    echo 'на роботе запущен стек — сначала остановить заезд'; exit 1
fi
ssh "$HOST" "mkdir -p ~/$WS/src/robocar/src ~/$WS/src/robocar/tools" || exit 1
for p in $PKGS; do
    rsync -a --delete --exclude __pycache__ --exclude .pytest_cache "src/$p" "$HOST:$WS/src/robocar/src/" || exit 1
done
rsync -a --delete --exclude __pycache__ tools/robot "$HOST:$WS/src/robocar/tools/" || exit 1
ssh "$HOST" "source /opt/ros/lyrical/setup.bash; source ~/ardu_ws/install/setup.bash; cd ~/$WS && \
    colcon build --packages-select $PKGS 2>&1 | tail -3 && ln -sf ~/$WS/src/robocar/tools/robot/race.sh ~/race.sh" || exit 1
# Проверить, что на роботе собрался именно этот код, а не остался старый.
for p in $PKGS; do
    [ -d "src/$p/$p" ] || continue
    a=$(export LC_ALL=C; cd "src/$p/$p" && cat *.py | md5 -q 2>/dev/null || cat "src/$p/$p"/*.py | md5sum | cut -d' ' -f1)
    ssh "$HOST" "export LC_ALL=C; d=\$(find -L ~/$WS/install/$p -type d -path '*site-packages/$p' | head -1); cat \$d/*.py | md5sum" | grep -q "$a" \
        && echo "$p: на роботе новая версия" || { echo "$p: НА РОБОТЕ СТАРАЯ ВЕРСИЯ"; exit 1; }
done
git log -1 --format='поставлен код: %h %s'
[ -z "$(git status --porcelain src tools/robot)" ] || echo '(есть незакоммиченные правки)'
