#!/bin/bash
# Заезд на роботе. ./race.sh — полный круг, старт по зелёному сигналу светофора.
#   ./race.sh from_construction | from_parking | from_gate — с середины трассы, едет СРАЗУ
#   ./race.sh look — робот стоит, можно проверить камеру и настройки
# Ctrl+C — остановить робота и выключить моторы. На финише он остановится сам.
# Заезд идёт в tmux: если пропадёт Wi-Fi, робот поедет дальше, останавливать кнопкой Safety.
cd "$(dirname "$(readlink -f "$0")")" || exit 1
source /opt/ros/lyrical/setup.bash
source ~/ardu_ws/install/setup.bash
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-23}
mkdir -p ~/logs
case "$1" in
    '') MODE=race; SEC=600 ;;
    look) MODE=race; SEC=look ;;
    from_*) [ -f "$1.yaml" ] || { echo "нет режима $1"; exit 1; }; MODE=race,$1; SEC=600 ;;
    *) sed -n 2,6p race.sh; exit 1 ;;
esac
running() { pgrep -f '^/bin/bash ./lane_run.sh' >/dev/null; }
armed() {
    timeout 6 ros2 topic echo /ap/status ardupilot_msgs/msg/Status --once \
        --qos-reliability best_effort 2>/dev/null | grep -q 'armed: true'
}
halt() {
    trap '' INT
    echo; echo 'останавливаю...'
    pkill -TERM -f '^/bin/bash ./lane_run.sh'
    for _ in $(seq 20); do running || break; sleep 1; done
    if armed; then ./arm.sh off | tail -1; fi
    armed && echo 'ВНИМАНИЕ: моторы ещё взведены, выключить Safety' || echo 'остановлен, моторы сняты с взвода'
    exit 0
}
running && { echo 'заезд уже идёт. Остановить: pkill -TERM -f lane_run.sh'; exit 1; }
if ! tmux has-session -t robot 2>/dev/null; then
    echo 'поднимаю Pixhawk, лидар и runtime (15 с)...'
    ./robot_up.sh >/dev/null; sleep 8
fi
rm -f /tmp/stack.log
tmux kill-window -t robot:run 2>/dev/null
tmux new-window -d -t robot -n run "MODE=$MODE ./lane_run.sh $SEC > ~/logs/run.log 2>&1"
trap halt INT
echo 'запускаю, около 20 с...'
for _ in $(seq 45); do
    grep -aqE 'состояние (WAIT_GREEN|CRUISE)' /tmp/stack.log 2>/dev/null && break
    running || { sleep 1; running || { echo 'не запустилось:'; cat ~/logs/run.log; exit 1; }; }
    sleep 1
done
if [ "$SEC" != look ] && ! armed; then
    echo 'моторы НЕ взвелись: Safety должна гореть постоянно. Включить и запустить ещё раз'; halt
fi
# Показать ход заезда без служебных строк. Время считается от зелёного сигнала.
shown=0; begin=
while running; do
    total=$(wc -l < /tmp/stack.log)
    while IFS= read -r line; do
        case "$line" in
            *'состояние WAIT_GREEN'*) echo 'ГОТОВ: жду зелёного' ;;
            *'состояние RUNUP'*) begin=$SECONDS; echo '0 с: зелёный, поехал' ;;
            *'состояние DONE'*) echo "$((SECONDS - begin)) с: ФИНИШ"; sleep 2; halt ;;
            *'останов: obstacle'*) echo 'СТОП: препятствие ближе 35 см. Дальше сам не поедет: Ctrl+C' ;;
            *'состояние '*|*'[parking]'*|*'CONSTRUCTION: первый'*|*'не найдена'*|*'searching'*)
                echo "${begin:+$((SECONDS - begin)) с: }$(sed -E 's/^\[[a-z_]+-[0-9]+\] //; s/^\[[A-Z]+\] \[[0-9.]+\] //; s/^\[[a-z_]+\]: //' <<< "$line")" ;;
        esac
    done < <(sed -n "$((shown + 1)),${total}p" /tmp/stack.log | grep -a .)
    shown=$total
    sleep 0.5
done
[ "$SEC" = look ] && { grep -a 'камера к/с' ~/logs/run.log; echo 'кадры: /tmp/cam.jpg, /tmp/lane.jpg'; }
