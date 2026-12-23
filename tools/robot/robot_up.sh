#!/bin/bash
# Запустить на роботе агент Pixhawk, лидар и runtime, каждый в своём окне tmux «robot».

# Чужие роботы в той же сети работают в том же домене ROS, поэтому сначала закрыться от них.
"$(dirname "$0")/isolate.sh"
if tmux has-session -t robot 2>/dev/null; then
    # Если перезапустить всё при взведённых моторах, они так и останутся взведёнными.
    "$(dirname "$0")/arm.sh" off >/dev/null 2>&1
    tmux kill-session -t robot
fi
# Кадр камеры весит около 900 КБ и не помещается в общую память Fast DDS по умолчанию.
DDS="export FASTDDS_DEFAULT_PROFILES_FILE=$(cd "$(dirname "$0")" && pwd)/fastdds.xml"
tmux new-session -d -s robot -n agent
tmux send-keys -t robot:agent "source ~/.bashrc; ros2 run micro_ros_agent micro_ros_agent serial --dev /dev/ttyS3 -b 115200 -v 4" Enter
tmux new-window -t robot -n lidar
tmux send-keys -t robot:lidar "source ~/.bashrc; ros2 launch sllidar_ros2 sllidar_c1_launch.py serial_port:=/dev/ttyS0 serial_baudrate:=460800 frame_id:=laser_frame scan_mode:=Standard inverted:=false angle_compensate:=true" Enter
sleep 8
tmux new-window -t robot -n bringup
tmux send-keys -t robot:bringup "source ~/.bashrc; ros2 launch robocar_runtime bringup.launch.py ap_estimator_verified:=true" Enter
tmux new-window -t robot -n control
# Эта команда только набрана в окне. Enter нажать, когда робот на старте и моторы взведены.
tmux send-keys -t robot:control "source ~/.bashrc; $DDS; ros2 launch robocar_bringup robocar_lane.launch.py platform:=robot"
echo "tmux robot: agent, lidar, bringup, control (ssh -t robocar tmux attach -t robot)"
