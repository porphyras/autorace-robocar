#!/bin/bash
# Поехать на заданное время и записать заезд в bag. По умолчанию робот просто держит полосу.
#   lane_run.sh look — робот стоит, узлы работают, кадры с камеры сохраняются в /tmp
#   lane_run.sh 20   — ехать 20 с, потом остановиться и снять взвод
#   MODE=race lane_run.sh 270 — полный заезд со светофором и всеми станциями
#   MODE=race,from_parking lane_run.sh 60 — заезд с середины трассы
# Рядом идёт человек с рукой на кнопке Safety. Перед камерой и лидаром должно быть свободно.
cd "$(dirname "$0")" || exit 1
set -m  # фоновые процессы — в своих группах, иначе не слышат SIGINT
source /opt/ros/lyrical/setup.bash
source ~/ardu_ws/install/setup.bash
# Рабочая папка на четыре уровня выше: ПАПКА/src/robocar/tools/robot.
source "$(readlink -f "$PWD/../../../..")/install/setup.bash"
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-23}
./isolate.sh
if [ "$(timeout 8 ros2 topic info /ap/time 2>/dev/null | awk '/Publisher/{print $3}')" != 1 ]; then
    echo '/ap/time: издатель не один (нет Agent или в домене чужой робот) — не еду'; exit 1
fi
SEC=$1
# В MODE имена yaml-файлов из этой папки через запятую. Последний важнее.
CALIB=$PWD/track.yaml
for m in $(echo "${MODE:-lane_only}" | tr ',' ' '); do
    [ -f "$m.yaml" ] || { echo "нет файла $m.yaml"; exit 1; }
    CALIB=$CALIB,$PWD/$m.yaml
done
stop() {
    # Сначала выключить наши узлы: без команд runtime сам остановит робота через 0.3 с.
    [ -n "$STACK" ] && kill -INT -- -$STACK 2>/dev/null
    sleep 1
    [ "$SEC" = look ] || ./arm.sh off | tail -1
    [ -n "$BAG" ] && kill -INT -- -$BAG 2>/dev/null
    [ -n "$TIMER" ] && kill $TIMER 2>/dev/null
    wait 2>/dev/null
}
trap stop EXIT
trap 'exit 1' INT TERM
# Кадры камеры не помещаются в общую память Fast DDS по умолчанию. Нужно и узлам, и записи.
export FASTDDS_DEFAULT_PROFILES_FILE=$PWD/fastdds.xml
if [ "$SEC" != look ]; then
    case "$SEC" in ''|*[!0-9]*) echo "использование: $0 look | секунды"; exit 1 ;; esac
    timeout 8 ros2 service call /ap/arm_motors ardupilot_msgs/srv/ArmMotors '{arm: true}' | tail -1
    tmux kill-window -t robot:bringup 2>/dev/null
    tmux new-window -t robot -n bringup
    tmux send-keys -t robot:bringup "source ~/.bashrc; ros2 launch robocar_runtime bringup.launch.py ap_estimator_verified:=true" Enter
    sleep 5
    mkdir -p ~/bags
    OUT=~/bags/lane_$(date +%m%d_%H%M%S)
    ros2 bag record -o "$OUT" --topics /camera/image_raw /scan /odom /cmd_vel /lane/cmd_vel /ap/status \
        /ap/imu/experimental/data /mission/state /platform/status /safety/stop_reason \
        /lane_controller/telemetry >/tmp/bag.log 2>&1 &
    BAG=$!
    sleep 2
    kill -0 $BAG 2>/dev/null || { echo "запись bag не началась:"; tail -2 /tmp/bag.log; exit 1; }
fi
# Журнал хранится не в /tmp, чтобы не пропал при выключении питания.
mkdir -p ~/logs
LOG=~/logs/stack_$(date +%m%d_%H%M%S).log
ln -sf "$LOG" /tmp/stack.log
ros2 launch robocar_bringup robocar_lane.launch.py platform:=robot calib:="$CALIB" >"$LOG" 2>&1 &
STACK=$!
if [ "$SEC" = look ]; then
    sleep 5; python3 grab.py; exit 0
fi
# Обычный sleep здесь не подходит: пока он идёт, bash не выполняет trap, и Ctrl+C не работает.
sleep $((SEC + 5)) &
TIMER=$!
wait $TIMER
echo "записано: $OUT"
