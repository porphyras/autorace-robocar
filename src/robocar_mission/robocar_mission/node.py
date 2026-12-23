"""Узел ROS для стейт-машины, стоит между регулятором полосы и защитным остановом."""

from dataclasses import fields
import math

from geometry_msgs.msg import TwistStamped, Vector3Stamped
from nav_msgs.msg import Odometry
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from robocar_lidar.scan import scan_to_base
from robocar_mission import mission
from robocar_mission.registry import STATIONS
from robocar_perception import brake_zone, light
from robocar_perception.frames import to_bgr, top_bgr
from sensor_msgs.msg import Image, Imu, LaserScan
from std_msgs.msg import String


def declare_config(node, prefix, cls):
    """Объявить параметры prefix.<поле> по dataclass cls и собрать из них настройки."""
    defaults = cls()
    values = {}
    for f in fields(cls):
        default = getattr(defaults, f.name)
        name = f'{prefix}.{f.name}' if prefix else f.name
        node.declare_parameter(name, list(default) if isinstance(default, tuple) else default)
        value = node.get_parameter(name).value
        values[f.name] = tuple(value) if isinstance(default, tuple) else value
    cfg = cls(**values)
    if hasattr(cfg, 'validate'):
        cfg.validate()
    return cfg


def seconds(stamp):
    return Time.from_msg(stamp).nanoseconds / 1e9


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


class MissionNode(Node):

    def __init__(self):
        super().__init__('mission')
        self.mission_cfg = declare_config(self, '', mission.MissionConfig)
        self.light_cfg = declare_config(self, 'light', light.LightConfig)
        self.light = light.LightTracker(self.light_cfg)
        self.declare_parameter('start_state', mission.WAIT_GREEN)
        self.declare_parameter('stations', [''])
        # Для каждой станции: с какого пути от старта её ждать, сколько проехать после предыдущей
        # и через сколько пропустить, если не нашлась, м.
        self.declare_parameter('station_min_path', [0.0])
        self.declare_parameter('station_gap', [0.0])
        self.declare_parameter('station_give_up', [0.0])
        # Лидар стоит в 0.130 м позади оси колёс и повёрнут на pi.
        self.declare_parameter('laser_x', -0.130)
        self.declare_parameter('laser_yaw', math.pi)

        get = self.get_parameter
        stations = []
        for name in [n for n in get('stations').value if n]:
            if name not in STATIONS:
                raise ValueError(f'станция {name} не зарегистрирована: {sorted(STATIONS)}')
            cls = STATIONS[name]
            stations.append(cls(declare_config(self, name.lower(), cls.Config)))
        min_paths = [float(v) for v in get('station_min_path').value][:len(stations)]
        gaps = [float(v) for v in get('station_gap').value][:len(stations)]
        min_paths += [0.0] * (len(stations) - len(min_paths))
        gaps += [0.0] * (len(stations) - len(gaps))
        give_up = [float(v) for v in get('station_give_up').value][:len(stations)]
        give_up += [0.0] * (len(stations) - len(give_up))
        self.brake_cfg = declare_config(self, 'brake', brake_zone.BrakeConfig)
        self.mission = mission.Mission(self.mission_cfg, stations, get('start_state').value,
                                       min_paths, gaps, self.brake_cfg, give_up)
        self.laser = (float(get('laser_x').value), float(get('laser_yaw').value))

        self.obs = mission.Observation(now=0.0)
        # До первой одометрии в obs нули, и станция приняла бы их за настоящее место.
        self.odom_seen = False
        self.imu_stamp = None
        self.gyro_bias = 0.0
        self.standing = False
        self.last_light = None
        self.last_light_note = ''
        self.last_state = None
        self.last_note = ''
        self.create_subscription(Image, '/camera/image_raw', self.on_image,
                                 qos_profile_sensor_data)
        self.create_subscription(LaserScan, '/scan', self.on_scan, qos_profile_sensor_data)
        self.create_subscription(Odometry, '/odom', self.on_odom, 10)
        self.create_subscription(Imu, '/imu', self.on_imu, qos_profile_sensor_data)
        self.create_subscription(Vector3Stamped, '/lane_controller/telemetry', self.on_lane_error,
                                 10)
        self.create_subscription(TwistStamped, 'lane/cmd_vel', self.on_lane, 10)
        self.publisher = self.create_publisher(TwistStamped, 'cmd_vel_raw', 10)
        self.state_pub = self.create_publisher(String, 'mission/state', 10)
        self.get_logger().info(f'станции: {[s.name for s in stations]}')
        self.report()

    def now(self):
        return self.get_clock().now().nanoseconds / 1e9

    def report(self):
        state = self.mission.state
        if state != self.last_state:
            extra = f', путь {self.mission.path:.2f} м' if state != mission.WAIT_GREEN else ''
            if state == mission.BRAKE_STOP:
                extra += ', ' + self.mission.brake_note
            self.get_logger().info(f'состояние {state}{extra}')
            self.last_state = state
        while self.mission.missed:
            name = self.mission.missed.pop(0)
            self.get_logger().warning(f'станция {name} не найдена, пропущена, '
                                      f'путь {self.mission.path:.2f} м')
        # Станция сама пишет в note, чем занята.
        note = getattr(self.mission.active, 'note', '')
        if note and note != self.last_note:
            self.get_logger().info(f'{state}: {note}, путь {self.mission.path:.2f} м')
        self.last_note = note
        self.state_pub.publish(String(data=state))

    def on_image(self, msg):
        try:
            if self.mission.state == mission.WAIT_GREEN:
                # Светофор ищем только вверху кадра, остальные строки не декодируем.
                top = top_bgr(msg, self.light_cfg.roi[3])
                lamps = light.find_lamps(top, self.light_cfg, msg.height)
                state = self.light.update(lamps, self.now(), msg.width)
                if state != self.last_light or self.light.note != self.last_light_note:
                    seen = ', '.join(f'{lamp.color} ({lamp.x:.0f}, {lamp.y:.0f}) '
                                     f'{lamp.area} пикс.' for lamp in lamps)
                    self.get_logger().info(f'светофор: {state} [{seen}] {self.light.note}')
                    self.last_light = state
                    self.last_light_note = self.light.note
                self.mission.on_light(state)
                self.report()
            else:
                self.obs.image = to_bgr(msg)
                self.obs.image_stamp = seconds(msg.header.stamp)
        except ValueError as exc:
            self.get_logger().warning(str(exc), throttle_duration_sec=2.0)

    def on_scan(self, msg):
        self.obs.scan_xy = scan_to_base(msg, *self.laser)
        self.obs.scan_stamp = seconds(msg.header.stamp)

    def on_odom(self, msg):
        p = msg.pose.pose.position
        self.odom_seen = True
        self.obs.x, self.obs.y = p.x, p.y
        self.obs.yaw = yaw_of(msg.pose.pose.orientation)
        self.obs.speed = msg.twist.twist.linear.x
        self.obs.yaw_rate = msg.twist.twist.angular.z
        self.standing = abs(self.obs.speed) < 1e-3 and abs(msg.twist.twist.angular.z) < 1e-3
        self.mission.on_odom(self.now(), p.x, p.y, self.obs.speed)

    def on_imu(self, msg):
        t = seconds(msg.header.stamp)
        w = msg.angular_velocity.z
        # У гироскопа Pixhawk ось z смотрит вниз, поэтому меняем знак.
        if msg.header.frame_id.endswith('_ned'):
            w = -w
        # Пока робот стоит, уточняем ноль гироскопа.
        if self.standing:
            self.gyro_bias += 0.02 * (w - self.gyro_bias)
        if self.imu_stamp is not None and 0.0 < t - self.imu_stamp < 0.5:
            # Начинаем с курса одометрии, чтобы оба курса отсчитывались от одного нуля.
            yaw = self.obs.gyro_yaw if self.obs.gyro_yaw is not None else self.obs.yaw
            self.obs.gyro_yaw = yaw + (w - self.gyro_bias) * (t - self.imu_stamp)
        self.imu_stamp = t

    def on_lane_error(self, msg):
        self.obs.lane_error = None if math.isnan(msg.vector.x) else msg.vector.x

    def on_lane(self, msg):
        self.obs.now = self.now()
        self.obs.lane_linear = msg.twist.linear.x
        self.obs.lane_angular = msg.twist.angular.z
        linear, angular = self.mission.step(self.obs) if self.odom_seen else (0.0, 0.0)
        out = TwistStamped()
        out.header.stamp = self.get_clock().now().to_msg()
        out.header.frame_id = msg.header.frame_id or 'base_link'
        out.twist.linear.x = float(linear)
        out.twist.angular.z = float(angular)
        self.publisher.publish(out)
        self.report()


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = MissionNode()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
