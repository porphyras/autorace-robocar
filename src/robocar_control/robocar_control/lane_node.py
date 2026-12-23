"""Узел движения по полосе: получает кадры камеры и отдаёт команды скорости."""

from dataclasses import asdict
import math
import time

import cv2
from geometry_msgs.msg import TwistStamped, Vector3Stamped
from nav_msgs.msg import Odometry
from rcl_interfaces.msg import SetParametersResult
import rclpy
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from robocar_control.guard import Guard, GuardConfig
from robocar_control.pid import PID, PidConfig
from robocar_control.search import Search, SearchConfig
from robocar_control.speed import SpeedConfig, SpeedPlanner
from robocar_perception.image_codec import covered, from_bgr, to_bgr
from robocar_perception.lane import debug_panel, detect, DetectorConfig
from sensor_msgs.msg import Image


class LaneController(Node):
    def __init__(self):
        super().__init__('lane_controller')
        self.defaults = dict(asdict(DetectorConfig()), **asdict(PidConfig()),
                             **asdict(SpeedConfig()), **asdict(GuardConfig()),
                             **asdict(SearchConfig()),
                             image_timeout=0.35, wall_timeout=1.1)
        for name, value in self.defaults.items():
            self.declare_parameter(name, list(value) if isinstance(value, tuple) else value)
        self.settings = {name: self.get_parameter(name).value for name in self.defaults}
        self.detector, pid_config, speed_config, guard_config, search_config = \
            self.parse(self.settings)
        self.pid = PID(pid_config)
        self.planner = SpeedPlanner(speed_config)
        self.guard = Guard(guard_config)
        self.search = Search(search_config)
        self.camera = self.create_subscription(
            Image, 'color/image', self.on_image,
            QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))
        # Одометрия нужна защите от наезда на ленты и поиску потерянной полосы.
        self.odometry = self.create_subscription(Odometry, '/odom', self.on_odom, 10)
        self.command = self.create_publisher(TwistStamped, 'cmd_vel', 1)
        self.debug = self.create_publisher(Image, '~/debug/image', 1)
        self.telemetry = self.create_publisher(Vector3Stamped, '~/telemetry', 10)
        # x — куда уходит полоса впереди, рад; y — на скольких дугах её нашли;
        # z — 0, если видно обе границы, -1 — только правую, +1 — только левую.
        self.lookahead = self.create_publisher(Vector3Stamped, '~/lookahead', 10)
        self.last_received = None
        self.last_stamp = None
        self.last_clock = None
        self.last_status = ''
        # Направление на цель в прошлом кадре: подсказка детектору, какую ленту брать.
        self.hint = None
        # Последняя одометрия (x, y, курс, время прихода), она же на прошлом кадре
        # и скорость поворота по ней.
        self.pose = None
        self.pose_seen = None
        self.rate = None
        # Прошлая команда и её время. По ним считаем путь, если одометрии нет.
        self.sent = None
        self.wall_clock = Clock(clock_type=ClockType.STEADY_TIME)
        self.watchdog = self.create_timer(0.05, self.on_watchdog, clock=self.wall_clock)
        self.add_on_set_parameters_callback(self.validate_update)
        self.add_post_set_parameters_callback(self.apply_update)

    @staticmethod
    def parse(values):
        detector = DetectorConfig(**{
            key: tuple(values[key]) if isinstance(default, tuple) else values[key]
            for key, default in asdict(DetectorConfig()).items()
        })
        pid_config = PidConfig(**{key: values[key] for key in asdict(PidConfig())})
        speed_config = SpeedConfig(**{key: values[key] for key in asdict(SpeedConfig())})
        guard_config = GuardConfig(**{key: values[key] for key in asdict(GuardConfig())})
        search_config = SearchConfig(**{key: values[key] for key in asdict(SearchConfig())})
        detector.validate()
        pid_config.validate()
        speed_config.validate()
        guard_config.validate()
        search_config.validate()
        for key in ('image_timeout', 'wall_timeout'):
            if not math.isfinite(values[key]) or values[key] <= 0:
                raise ValueError(f'{key} must be finite and positive')
        return detector, pid_config, speed_config, guard_config, search_config

    def candidate(self, parameters):
        return self.settings | {p.name: p.value for p in parameters if p.name in self.defaults}

    def validate_update(self, parameters):
        try:
            self.parse(self.candidate(parameters))
        except (TypeError, ValueError) as exc:
            return SetParametersResult(successful=False, reason=str(exc))
        return SetParametersResult(successful=True)

    def apply_update(self, parameters):
        candidate = self.candidate(parameters)
        if candidate == self.settings:
            return
        self.settings = candidate
        self.detector, pid_config, speed_config, guard_config, search_config = \
            self.parse(candidate)
        self.pid = PID(pid_config)
        self.planner = SpeedPlanner(speed_config)
        self.guard = Guard(guard_config)
        self.search = Search(search_config)
        self.stop('parameters changed; waiting for a new frame')

    def simulation_time(self):
        now = self.get_clock().now().nanoseconds / 1e9
        if self.last_clock is not None and now < self.last_clock:
            self.last_stamp = None
            self.last_received = None
            self.stop('clock moved backwards')
        self.last_clock = now
        return now

    def publish(self, status, error=None, linear=0.0, angular=0.0, look=None):
        """Отправить команду и телеметрию; если полосы не видно, вместо ошибки NaN."""
        command = TwistStamped()
        command.header.stamp = self.get_clock().now().to_msg()
        command.header.frame_id = 'base_link'
        twist = command.twist
        twist.linear.x = float(linear)
        twist.angular.z = float(angular)
        self.command.publish(command)
        trace = Vector3Stamped()
        trace.header.stamp = command.header.stamp
        trace.vector.x = float('nan') if error is None else error
        trace.vector.y = twist.angular.z
        trace.vector.z = twist.linear.x
        self.telemetry.publish(trace)
        if look is not None:
            extra = Vector3Stamped()
            extra.header.stamp = command.header.stamp
            extra.vector.x, extra.vector.y, extra.vector.z = (float(v) for v in look)
            self.lookahead.publish(extra)
        if status != self.last_status:
            self.get_logger().info(status)
            self.last_status = status

    def stop(self, reason):
        self.pid.reset()
        self.planner.reset()
        self.guard.reset()
        self.hint = None
        self.sent = None
        self.publish(reason)

    def on_watchdog(self):
        now = self.simulation_time()
        if (self.last_received is None or self.last_stamp is None
                or time.monotonic() - self.last_received > self.settings['wall_timeout']
                or now - self.last_stamp > self.settings['image_timeout']):
            self.stop('camera timeout')

    def on_odom(self, message):
        pose, turn = message.pose.pose, message.pose.pose.orientation
        heading = math.atan2(2.0 * (turn.w * turn.z + turn.x * turn.y),
                             1.0 - 2.0 * (turn.y * turn.y + turn.z * turn.z))
        now = time.monotonic()
        if self.pose is not None and 0.02 < now - self.pose[3] < 0.5:
            step = math.remainder(heading - self.pose[2], math.tau) / (now - self.pose[3])
            # Сглаживаем: одометрия приходит 10 раз в секунду, и курс шумит.
            self.rate = step if self.rate is None else self.rate + 0.5 * (step - self.rate)
        else:
            self.rate = None
        self.pose = (pose.position.x, pose.position.y, heading, now)

    def travelled(self, stamp):
        """Путь (м) и поворот (рад) с прошлого кадра, по одометрии или прошлой команде."""
        fresh = self.pose is not None and time.monotonic() - self.pose[3] < 0.5
        before, self.pose_seen = self.pose_seen, self.pose if fresh else None
        if fresh and before is not None:
            turn = math.remainder(self.pose[2] - before[2], math.tau)
            middle = before[2] + turn / 2
            return ((self.pose[0] - before[0]) * math.cos(middle)
                    + (self.pose[1] - before[1]) * math.sin(middle)), turn
        if self.sent is None:
            return 0.0, 0.0
        linear, angular, sent = self.sent
        return linear * (stamp - sent), angular * (stamp - sent)

    def guarded(self, linear, angular, stamp):
        """Поправить команду, чтобы не наехать на ленту, и сбавить скорость, если надо."""
        changed = False
        if self.guard.config.guard:
            angular, changed = self.guard.steer(linear, angular, self.pid.config.max_angular,
                                                self.rate)
            if changed:
                slow = min(self.planner.config.turn_speed, self.planner.config.speed)
                linear = self.planner.linear = min(linear, slow)
            self.planner.angular = angular
        self.sent = (linear, angular, stamp)
        return linear, angular, ' guard' if changed else ''

    def on_image(self, message):
        received = time.monotonic()
        now = self.simulation_time()
        stamp = message.header.stamp.sec + message.header.stamp.nanosec / 1e9
        if now <= 0 or stamp <= 0 or abs(now - stamp) > self.settings['image_timeout']:
            self.stop('invalid or stale image timestamp')
            return
        if self.last_stamp is not None and stamp <= self.last_stamp:
            self.stop('non-increasing image timestamp')
            return
        self.last_stamp = stamp
        self.last_received = received
        try:
            image = to_bgr(message)
            result = detect(image, self.detector, self.hint)
            if self.guard.config.guard:
                self.guard.move(*self.travelled(stamp))
                self.guard.observe(result, self.detector, stamp)
        except (cv2.error, ValueError, TypeError) as exc:
            self.get_logger().warning(f'Invalid camera frame: {exc}', throttle_duration_sec=2.0)
            self.stop('invalid image')
            return
        if result.error is None:
            held = self.planner.lost(stamp)
            if held is None:
                fresh = self.pose is not None and time.monotonic() - self.pose[3] < 0.5
                if covered(image, self.search.config.search_min_contrast):
                    self.search.reset()
                    self.stop('camera covered')
                    label = 'STOP: camera covered'
                elif (turn := self.search.step(stamp, self.pose[2] if fresh else None)) == 0.0:
                    self.stop('lane lost')
                    label = 'STOP: lane lost'
                else:
                    self.pid.reset()
                    self.hint = None
                    self.guard.reset()
                    self.publish('lane lost, searching', None, 0.0, turn)
                    label = f'SEARCH  w={turn:+.3f} rad/s'
            else:
                # Полоса пропала ненадолго, едем по последней команде.
                linear, angular, note = self.guarded(*held, stamp)
                self.publish('lane lost, holding last command', None, linear, angular)
                label = f'HOLD  v={linear:.2f}  w={angular:+.3f} rad/s{note}'
        else:
            self.hint = result.angle
            self.search.found(result.angle, stamp)
            angular = self.pid.update(result.error, stamp)
            linear = self.planner.update(result.error, result.ahead, angular, stamp)
            linear, angular, note = self.guarded(linear, angular, stamp)
            code = {'pair': 0.0, 'right': -1.0, 'left': 1.0}[result.mode]
            self.publish('tracking lane', result.error, linear, angular,
                         look=(result.ahead, len(result.pairs), code))
            label = f'e={result.error:+.3f} v={linear:.2f} w={angular:+.3f} {result.mode}{note}'
        if self.debug.get_subscription_count():
            preview = debug_panel(image, result, self.detector, label)
            self.debug.publish(from_bgr(preview, message.header))


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = LaneController()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            if rclpy.ok():
                node.stop('controller shutdown')
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
