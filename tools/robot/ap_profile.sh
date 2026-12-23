#!/bin/bash
# Прочитать или записать параметры Pixhawk через ROS. Значения из руководства robocar.
#   tools/robot/ap_profile.sh show         — показать все, ничего не меняя
#   tools/robot/ap_profile.sh ekf          — оценка положения без GPS и координаты площадки.
#                                            Потом выключить и включить питание
#   tools/robot/ap_profile.sh drive        — моторы для проверки на стенде
#   tools/robot/ap_profile.sh steer FF P I — регулятор поворота, покажет и старые значения
#   tools/robot/ap_profile.sh wenc         — масштаб энкодеров как у эталонного робота
# Записывать можно только при снятом взводе и запущенном агенте Pixhawk.
# За один вызов сервиса проходит не больше 8 параметров.
source /opt/ros/lyrical/setup.bash
source ~/ardu_ws/install/setup.bash
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-23}

# Координаты корпуса НГУ, Пирогова, 1. Нужны для модели магнитного поля, точность не важна.
ORIGIN_LAT=${ORIGIN_LAT:-54.844}
ORIGIN_LON=${ORIGIN_LON:-83.090}
ORIGIN_ALT=${ORIGIN_ALT:-160.0}

get() {
    local names="$*"
    local out
    out=$(timeout 20 ros2 service call /ap/get_parameters rcl_interfaces/srv/GetParameters \
        "{names: [${names// /, }]}" 2>&1 | tr -d '\n')
    local vals
    vals=$(echo "$out" | sed 's/ParameterValue/\n/g' | grep -o -E 'type=[0-9]+, bool_value=[A-Za-z]+, integer_value=-?[0-9]+, double_value=[-0-9.e]+')
    local i=1
    for n in $names; do
        local v
        v=$(echo "$vals" | sed -n "${i}p")
        local t
        t=$(echo "$v" | grep -o -E 'type=[0-9]+' | cut -d= -f2)
        case "$t" in
            2) printf '%-18s %s\n' "$n" "$(echo "$v" | grep -o -E 'integer_value=-?[0-9]+' | cut -d= -f2)" ;;
            3) printf '%-18s %s\n' "$n" "$(echo "$v" | grep -o -E 'double_value=[-0-9.e]+' | cut -d= -f2)" ;;
            *) printf '%-18s %s\n' "$n" 'нет такого параметра' ;;
        esac
        i=$((i + 1))
    done
}

# set_params ИМЯ=int:ЧИСЛО ИМЯ=double:ЧИСЛО ...
set_params() {
    local items=()
    for kv in "$@"; do
        local name=${kv%%=*}
        local rest=${kv#*=}
        local kind=${rest%%:*}
        local value=${rest#*:}
        if [ "$kind" = double ]; then
            items+=("{name: $name, value: {type: 3, double_value: $value}}")
        else
            items+=("{name: $name, value: {type: 2, integer_value: $value}}")
        fi
    done
    local joined
    joined=$(IFS=,; echo "${items[*]}")
    local res
    res=$(timeout 20 ros2 service call /ap/set_parameters rcl_interfaces/srv/SetParameters \
        "{parameters: [$joined]}" 2>&1 | grep -o -E 'successful=[A-Za-z]+' | tr '\n' ' ')
    if [ -z "$res" ]; then
        echo 'ОШИБКА: /ap/set_parameters не ответил (Agent запущен? домен?)'
        exit 1
    fi
    echo "$res"
}

armed() {
    timeout 8 ros2 topic echo /ap/status ardupilot_msgs/msg/Status --once \
        --qos-reliability best_effort 2>/dev/null | grep -E '^armed:' | awk '{print $2}'
}

EKF="AHRS_EKF_TYPE EK3_ENABLE EK3_SRC1_POSXY EK3_SRC1_VELXY EK3_SRC1_POSZ EK3_SRC1_VELZ EK3_SRC1_YAW AHRS_OPTIONS"
ORIGIN="AHRS_ORIGIN_LAT AHRS_ORIGIN_LON AHRS_ORIGIN_ALT INITIAL_MODE DDS_DOMAIN_ID"
DRIVE1="MOT_PWM_TYPE MOT_PWM_FREQ CRUISE_SPEED CRUISE_THROTTLE MOT_THR_MAX MOT_THR_MIN WRC_ENABLE MOT_THST_EXPO"
DRIVE2="SERVO1_FUNCTION SERVO1_MIN SERVO1_TRIM SERVO1_MAX SERVO1_REVERSED SERVO3_FUNCTION SERVO3_MIN SERVO3_TRIM"
DRIVE3="SERVO3_MAX SERVO3_REVERSED SERVO2_FUNCTION SERVO4_FUNCTION SERVO7_FUNCTION RELAY1_FUNCTION RELAY1_PIN RELAY2_FUNCTION"
DRIVE4="RELAY2_PIN ARMING_REQUIRE ARMING_SKIPCHK BRD_SAFETY_DEFLT BATT_MONITOR"
WENC="WENC_TYPE WENC2_TYPE WENC_CPR WENC2_CPR WENC_RADIUS WENC2_RADIUS WENC_POS_Y WENC2_POS_Y"
STEER="ATC_STR_RAT_FF ATC_STR_RAT_P ATC_STR_RAT_I ATC_STR_RAT_MAX ATC_SPEED_P ATC_SPEED_I"

show() {
    for group in "$EKF" "$ORIGIN" "$DRIVE1" "$DRIVE2" "$DRIVE3" "$DRIVE4" "$STEER" "$WENC"; do
        get $group
    done
}

need_disarmed() {
    local a
    a=$(armed)
    if [ "$a" != "false" ]; then
        echo "Pixhawk вооружён или /ap/status не пришёл (armed=$a) — нужен Disarmed: tools/robot/arm.sh off"
        exit 1
    fi
}

case "${1:-show}" in
    show)
        show
        ;;
    ekf)
        need_disarmed
        set_params EK3_SRC1_POSXY=int:0 EK3_SRC1_VELXY=int:7 EK3_SRC1_POSZ=int:0 EK3_SRC1_VELZ=int:0 \
            EK3_SRC1_YAW=int:1 AHRS_EKF_TYPE=int:3 EK3_ENABLE=int:1
        set_params AHRS_ORIGIN_LAT=double:$ORIGIN_LAT AHRS_ORIGIN_LON=double:$ORIGIN_LON \
            AHRS_ORIGIN_ALT=double:$ORIGIN_ALT AHRS_OPTIONS=int:19 INITIAL_MODE=int:4
        get $EKF
        get $ORIGIN
        echo
        echo 'Теперь выключить робота (sudo systemctl poweroff -i), выключить и включить питание.'
        echo 'После загрузки: ros2 topic echo /ap/gps_global_origin/filtered --once --qos-reliability best_effort'
        ;;
    drive)
        need_disarmed
        set_params MOT_PWM_TYPE=int:3 MOT_PWM_FREQ=int:2 CRUISE_SPEED=double:0.1 CRUISE_THROTTLE=int:35 \
            MOT_THR_MAX=int:40 MOT_THR_MIN=int:0 WRC_ENABLE=int:0 MOT_THST_EXPO=double:0
        set_params SERVO1_MIN=int:1000 SERVO1_TRIM=int:1000 SERVO1_MAX=int:1900 \
            SERVO3_MIN=int:1000 SERVO3_TRIM=int:1000 SERVO3_MAX=int:1900
        get $DRIVE1
        get $DRIVE2
        get $DRIVE3
        echo 'MOT_PWM_FREQ применяется только после перезагрузки Pixhawk.'
        ;;
    steer)
        for v in "$2" "$3" "$4"; do
            [[ "$v" =~ ^[0-9]*\.?[0-9]+$ ]] || { echo "использование: $0 steer FF P I (числа)"; exit 1; }
        done
        need_disarmed
        echo 'было:'; get $STEER
        set_params ATC_STR_RAT_FF=double:$2 ATC_STR_RAT_P=double:$3 ATC_STR_RAT_I=double:$4
        echo 'стало:'; get $STEER
        ;;
    wenc)
        need_disarmed
        set_params WENC_CPR=int:3438 WENC2_CPR=int:3438 WENC_RADIUS=double:0.0425 WENC2_RADIUS=double:0.0425
        get $WENC
        echo 'Энкодеры применяются после перезагрузки Pixhawk; потом проверить tools/robot/push_test.py.'
        ;;
    *)
        echo "использование: $0 show|ekf|drive|steer|wenc"
        exit 1
        ;;
esac
