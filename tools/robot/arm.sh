#!/bin/bash
# Взвести моторы: режим Guided, проверка prearm, затем Arm. Снять взвод — arm.sh off.
source /opt/ros/lyrical/setup.bash
source ~/ardu_ws/install/setup.bash
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-23}
status() {
    timeout 8 ros2 topic echo /ap/status ardupilot_msgs/msg/Status --once \
        --qos-reliability best_effort 2>/dev/null | grep -E '^(armed|mode|flying|failsafe):' | tr '\n' ' '
    echo
}
if [ "$1" = off ]; then
    ros2 service call /robocar/enable_control std_srvs/srv/SetBool '{data: false}' >/dev/null 2>&1
    ros2 service call /ap/arm_motors ardupilot_msgs/srv/ArmMotors '{arm: false}' | tail -1
    ros2 service call /ap/mode_switch ardupilot_msgs/srv/ModeSwitch '{mode: 4}' | tail -1
    status
    exit 0
fi
ros2 service call /ap/mode_switch ardupilot_msgs/srv/ModeSwitch '{mode: 15}' | tail -1
ros2 service call /ap/prearm_check std_srvs/srv/Trigger '{}' | tail -1
ros2 service call /ap/arm_motors ardupilot_msgs/srv/ArmMotors '{arm: true}' | tail -1
sleep 2
status
ros2 service call /robocar/check_ready std_srvs/srv/Trigger '{}' | tail -1
