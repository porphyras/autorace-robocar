#!/bin/bash
# Закрыть ROS-трафик робота от общей сети. У всех robocar одинаковый домен 23, и по Wi-Fi
# команды одного робота доходят до остальных, даже Arm и cmd_vel. Действует до перезагрузки.
#   isolate.sh      — закрыть
#   isolate.sh off  — открыть, например для RViz на ноутбуке
D=${ROS_DOMAIN_ID:-23}
P=$((7400 + 250 * D)):$((7649 + 250 * D))
for i in wlan0 p2p0 wt0; do
    for r in "INPUT -i" "OUTPUT -o"; do
        while sudo iptables -D $r $i -p udp --dport $P -j DROP 2>/dev/null; do :; done
        [ "$1" = off ] || sudo iptables -A $r $i -p udp --dport $P -j DROP
    done
done
echo "домен $D, порты $P: правил $(sudo iptables -S | grep -c "$P")"
