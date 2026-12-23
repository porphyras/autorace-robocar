"""Запуск всех узлов робота. С sim:=true запускается и симулятор."""

# Команда идёт по цепочке: регулятор полосы, стейт-машина, защита, /cmd_vel.
# С disturb:=ПРОФИЛЬ между симулятором и узлами встаёт узел помех из robocar_sim_tools.

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

# Пределы скорости и разгон, как у самого симулятора. В robocar_runtime из пакета курса они
# гораздо ниже: 0.1 м/с, 0.3 рад/с, 0.25 м/с^2 и 0.75 рад/с^2.
SIM_LIMITS = {'max_linear': 0.40, 'max_angular': 1.25, 'accel_linear': 0.5, 'accel_angular': 2.5}
# Скорости симулятора, но разгон медленный, как в runtime. Так видно, хватает ли станциям
# запаса, когда робот набирает скорость не сразу.
SIM_SPEED_R6_ACCEL = {'max_linear': 0.40, 'max_angular': 1.25}
# Пределы, поднятые на роботе через tools/robot/runtime_limits.patch. Разгон прежний.
ROBOT_LIMITS = {'max_linear': 0.35, 'max_angular': 0.7}
# С пределами из пакета курса стройка должна знать, что робот поворачивает не быстрее
# 0.3 рад/с. Тогда на крутых местах змейки она сама снизит скорость. Иначе runtime обрежет
# команду, и робот не успеет отвернуть от блока.
# Это файл, а не словарь в launch: словарь ROS применяет после всех файлов, и calib не смог бы
# его изменить.
R6_STATIONS = 'r6_stations.yaml'
# Топики датчиков, которые узел помех повторяет в /disturbed/...
SENSORS = ('/camera/image_raw', '/scan', '/odom', '/imu')


def stack(context):
    config = LaunchConfiguration('config')
    platform = LaunchConfiguration('platform').perform(context)
    use_sim_time = LaunchConfiguration('use_sim_time').perform(context)
    if use_sim_time == 'auto':
        # На роботе время обычное, системное.
        use_sim_time = 'false' if platform == 'robot' else 'true'
    # Файлы поверх config, например track.yaml и race.yaml на роботе.
    calib = LaunchConfiguration('calib').perform(context)
    over = [os.path.expanduser(p) for p in calib.split(',') if p] \
        + [{'use_sim_time': use_sim_time == 'true'}]
    params = [config] + over
    limits = LaunchConfiguration('runtime_limits').perform(context)
    # Низкие пределы скорости действуют на роботе и в имитации с runtime_limits:=r6.
    slow_drive = platform == 'robot' or (platform == 'fake' and limits == 'r6')
    # Файлы calib идут после r6_stations.yaml. Если пределы runtime подняты, они поднимут и
    # предел стройки.
    r6 = os.path.join(get_package_share_directory('robocar_bringup'), 'config', R6_STATIONS)
    mission_params = [config, r6] + over if slow_drive else params
    disturb = LaunchConfiguration('disturb').perform(context)
    nodes = []
    sensors = []
    camera = '/camera/image_raw'
    if disturb != 'off':
        # Имя профиля из robocar_sim_tools/profiles или путь к своему yaml.
        profile = disturb if os.sep in disturb else os.path.join(
            get_package_share_directory('robocar_sim_tools'), 'profiles', disturb + '.yaml')
        if not os.path.isfile(profile):
            raise RuntimeError(f'нет профиля помех {profile}')
        nodes.append(Node(package='robocar_sim_tools', executable='disturb', output='screen',
                          parameters=[profile, {'use_sim_time': use_sim_time == 'true'}]))
        sensors = [(topic, '/disturbed' + topic) for topic in SENSORS]
        camera = '/disturbed' + camera
    if platform == 'robot':
        # На роботе гироскоп стоит в Pixhawk, отдельного топика /imu нет.
        sensors = [('/imu', '/ap/imu/experimental/data')]
        if LaunchConfiguration('camera').perform(context) == 'true':
            nodes.append(Node(package='robocar_perception', executable='camera', output='screen',
                              parameters=params + [{'fps': float(
                                  LaunchConfiguration('camera_fps').perform(context))}]))
    # В sim защита пишет прямо в /cmd_vel, а в fake и robot команда идёт ещё через узел platform.
    safety_out = [] if platform == 'sim' else [('cmd_vel', 'cmd_vel_safe')]
    nodes += [
        Node(package='robocar_control', executable='lane_controller', output='screen',
             parameters=params,
             remappings=[('color/image', camera), ('cmd_vel', 'lane/cmd_vel')]),
        Node(package='robocar_mission', executable='mission', output='screen',
             parameters=mission_params, remappings=sensors),
        Node(package='robocar_safety', executable='safety_gate', output='screen',
             parameters=params, remappings=safety_out + sensors),
    ]
    if platform == 'robot':
        nodes.append(Node(package='robocar_safety', executable='platform', output='screen',
                          parameters=params))
    elif platform == 'fake':
        # /cmd_vel слушает сам симулятор. Поэтому имитация runtime получает команды по другому
        # топику, а результат пишет в /sim/cmd_vel.
        to_fake = [('cmd_vel', 'fake/cmd_vel')]
        extra = {'sim': [SIM_LIMITS], 'r6accel': [SIM_SPEED_R6_ACCEL],
                 'robot': [ROBOT_LIMITS]}.get(limits, [])
        fake_params = params + extra
        nodes += [
            Node(package='robocar_safety', executable='platform', output='screen',
                 parameters=params, remappings=to_fake),
            Node(package='robocar_sim_tools', executable='fake_runtime', output='screen',
                 parameters=fake_params, remappings=to_fake + sensors),
        ]
    return nodes


def generate_launch_description():
    config = os.path.join(get_package_share_directory('robocar_bringup'), 'config',
                          'robocar.yaml')
    actions = [
        DeclareLaunchArgument('config', default_value=config),
        # Файлы поверх config через запятую. Последний важнее.
        DeclareLaunchArgument('calib', default_value=''),
        DeclareLaunchArgument('use_sim_time', default_value='auto',
                              choices=['auto', 'true', 'false']),
        DeclareLaunchArgument('sim', default_value='false'),
        DeclareLaunchArgument('rviz', default_value='false'),
        # Куда идут команды: sim — сразу в симулятор, fake — в симулятор через имитацию
        # robocar_runtime, robot — в настоящий robocar_runtime.
        DeclareLaunchArgument('platform', default_value='sim', choices=['sim', 'fake', 'robot']),
        # Пределы и разгон имитации: r6 — как в пакете курса, sim — как у симулятора,
        # r6accel — скорости симулятора с разгоном из пакета курса, robot — как на нашем
        # роботе, 0.35 м/с и 0.7 рад/с.
        DeclareLaunchArgument('runtime_limits', default_value='r6',
                              choices=['r6', 'sim', 'r6accel', 'robot']),
        # Помехи датчиков в симуляторе: off или имя профиля из robocar_sim_tools/profiles.
        DeclareLaunchArgument('disturb', default_value='off'),
        # Запускать ли на роботе наш узел камеры. Он публикует /camera/image_raw.
        DeclareLaunchArgument('camera', default_value='true', choices=['true', 'false']),
        DeclareLaunchArgument('camera_fps', default_value='15'),
    ]
    try:
        sim_launch = os.path.join(get_package_share_directory('robot_bringup'), 'launch',
                                  'autorace_2026.launch.py')
        actions.append(IncludeLaunchDescription(
            PythonLaunchDescriptionSource(sim_launch),
            launch_arguments={'rviz': LaunchConfiguration('rviz')}.items(),
            condition=IfCondition(LaunchConfiguration('sim'))))
    except LookupError:
        pass  # на роботе симулятора нет
    actions.append(OpaqueFunction(function=stack))
    return LaunchDescription(actions)
