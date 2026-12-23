"""Узел помех: портит данные датчиков симулятора и публикует их в /disturbed/..."""

from dataclasses import asdict
import heapq
import math

import cv2
from nav_msgs.msg import Odometry
import numpy as np
import rclpy
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from robocar_sim_tools.camera import CameraPipeline
from robocar_sim_tools.gz_pose import GazeboPose, PoseHistory
from robocar_sim_tools.sensors import disturb_ranges, OdomError
from robocar_sim_tools.settings import Profile
from sensor_msgs.msg import Image, Imu, LaserScan


def seconds(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


class Disturb(Node):

    def __init__(self):
        super().__init__('disturb')
        defaults = asdict(Profile())
        for name, value in defaults.items():
            self.declare_parameter(name, list(value) if isinstance(value, tuple) else value)
        values = {name: self.get_parameter(name).value for name in defaults}
        self.cfg = cfg = Profile(**{
            name: tuple(float(v) for v in values[name]) if isinstance(default, tuple)
            else values[name] for name, default in defaults.items()})
        cfg.validate()
        self.rng = np.random.default_rng(cfg.seed)
        self.pipeline = CameraPipeline(cfg, self.rng)
        self.odom_error = OdomError(cfg.odom_scale, cfg.odom_yaw_drift, cfg.odom_yaw_per_meter)
        self.poses = PoseHistory()
        self.gazebo = None
        if self.pipeline.maps is not None and cfg.pose_source == 'gazebo':
            try:
                self.gazebo = GazeboPose(self.poses, cfg.world, cfg.model)
            except (ImportError, RuntimeError) as exc:
                self.get_logger().warning(f'нет позы из Gazebo ({exc}): блики по /odom')

        # Настройки QoS такие же, как у симулятора: камера, лидар и IMU — best effort.
        sensor = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.image_pub = self.create_publisher(Image, '/disturbed/camera/image_raw', sensor)
        self.scan_pub = self.create_publisher(LaserScan, '/disturbed/scan', sensor)
        self.imu_pub = self.create_publisher(Imu, '/disturbed/imu', sensor)
        self.odom_pub = self.create_publisher(Odometry, '/disturbed/odom', 10)
        self.create_subscription(Image, '/camera/image_raw', self.on_image, sensor)
        self.create_subscription(LaserScan, '/scan', self.on_scan, sensor)
        self.create_subscription(Imu, '/imu', self.on_imu, sensor)
        self.create_subscription(Odometry, '/odom', self.on_odom, 10)
        # Сообщения, которые ждут своей задержки: (когда отправить, номер, издатель, сообщение).
        self.queue = []
        self.count = 0
        self.last_now = 0.0
        self.timer = self.create_timer(0.005, self.flush,
                                       clock=Clock(clock_type=ClockType.STEADY_TIME))
        self.warned = False
        self.get_logger().info(
            f'помехи: палитра {cfg.palette}, блики {cfg.glare_strength}, яркость '
            f'{cfg.brightness}, шум {cfg.noise}, лидар σ {cfg.scan_sigma}, одометрия x'
            f'{cfg.odom_scale}')

    def now(self):
        return self.get_clock().now().nanoseconds / 1e9

    def send(self, publisher, message, delay):
        if delay <= 0:
            publisher.publish(message)
            return
        self.count += 1
        heapq.heappush(self.queue, (self.now() + delay, self.count, publisher, message))

    def flush(self):
        now = self.now()
        if now < self.last_now - 1.0:
            # Время пошло назад, значит, симулятор перезапустили. Старые сообщения не нужны.
            self.queue.clear()
        self.last_now = now
        while self.queue and self.queue[0][0] <= now:
            _, _, publisher, message = heapq.heappop(self.queue)
            publisher.publish(message)

    def on_image(self, msg):
        encoding = msg.encoding.lower()
        if encoding not in ('rgb8', 'bgr8') or msg.step < msg.width * 3 \
                or len(msg.data) != msg.height * msg.step:
            if not self.warned:
                self.get_logger().warning(f'кадр {msg.encoding} передаётся без помех')
                self.warned = True
            self.send(self.image_pub, msg, self.cfg.delay_camera)
            return
        rows = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)
        image = rows[:, :msg.width * 3].reshape(msg.height, msg.width, 3)
        if encoding == 'rgb8':
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        pose = None
        if self.pipeline.maps is not None:
            pose = self.poses.at(seconds(msg.header.stamp))
        result = self.pipeline.apply(image, pose)
        if encoding == 'rgb8':
            result = cv2.cvtColor(result, cv2.COLOR_BGR2RGB)
        out = Image()
        out.header = msg.header
        out.height, out.width = msg.height, msg.width
        out.encoding, out.is_bigendian = msg.encoding, msg.is_bigendian
        out.step = msg.width * 3
        out.data = result.tobytes()
        self.send(self.image_pub, out, self.cfg.delay_camera)

    def on_scan(self, msg):
        cfg = self.cfg
        if cfg.scan_sigma > 0 or cfg.scan_dropout > 0:
            msg.ranges = disturb_ranges(msg.ranges, self.rng, cfg.scan_sigma,
                                        cfg.scan_dropout).tolist()
        self.send(self.scan_pub, msg, cfg.delay_scan)

    def on_imu(self, msg):
        cfg = self.cfg
        if cfg.gyro_bias != 0 or cfg.gyro_noise > 0:
            msg.angular_velocity.z += cfg.gyro_bias + self.rng.normal(0.0, cfg.gyro_noise)
        self.send(self.imu_pub, msg, cfg.delay_imu)

    def on_odom(self, msg):
        cfg = self.cfg
        stamp = seconds(msg.header.stamp)
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        yaw = yaw_of(q)
        if self.gazebo is None:
            # Позы из Gazebo нет, поэтому блики привязываются к одометрии без помех.
            self.poses.add(stamp, (p.x, p.y, 0.0, 0.0, 0.0, yaw))
        if (cfg.odom_scale, cfg.odom_yaw_drift, cfg.odom_yaw_per_meter) != (1.0, 0.0, 0.0):
            twist = msg.twist.twist
            p.x, p.y, yaw = self.odom_error.update(stamp, p.x, p.y, yaw)
            q.x, q.y, q.z, q.w = 0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)
            twist.angular.z += self.odom_error.rate(twist.linear.x)
            twist.linear.x *= cfg.odom_scale
            twist.linear.y *= cfg.odom_scale
        self.send(self.odom_pub, msg, cfg.delay_odom)


def main(args=None):
    # Кадр маленький, и лишние потоки OpenCV только отнимают ядра у симулятора.
    cv2.setNumThreads(1)
    rclpy.init(args=args)
    node = None
    try:
        node = Disturb()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except Exception:
        # Если узел остановили посреди обработки кадра, ROS уже закрыт, и ошибка не важна.
        if rclpy.ok():
            raise
    finally:
        if node is not None:
            if node.gazebo is not None:
                node.gazebo.close()
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
