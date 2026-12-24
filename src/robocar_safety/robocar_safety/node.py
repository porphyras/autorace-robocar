"""Узел защиты: пропускает команду дальше или останавливает робота."""

import math

from geometry_msgs.msg import TwistStamped
import rclpy
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from robocar_safety import gate
from sensor_msgs.msg import Image, LaserScan
from std_msgs.msg import String


def seconds(stamp):
    """Перевести метку времени ROS в секунды."""
    return Time.from_msg(stamp).nanoseconds / 1e9


class SafetyGate(Node):

    def __init__(self):
        """Прочитать настройки, подписаться на топики и запустить таймер."""
        super().__init__('safety_gate')
        defaults = gate.Limits()
        self.declare_parameter('max_frame_age', defaults.max_frame_age)
        self.declare_parameter('max_scan_age', defaults.max_scan_age)
        self.declare_parameter('obstacle_distance', defaults.obstacle_distance)
        self.declare_parameter('command_timeout', defaults.command_timeout)
        # Лидар стоит в 13 см позади оси колёс и повёрнут назад.
        self.declare_parameter('laser_x', -0.130)
        self.declare_parameter('laser_yaw', math.pi)
        # Передний край корпуса и половина ширины коридора. Робот по колёсам 0.216 м,
        # остальное запас.
        self.declare_parameter('front_x', 0.066)
        self.declare_parameter('corridor_half_width', 0.14)
        self.declare_parameter('rate', 20.0)
        self.declare_parameter('frame_id', 'base_link')

        p = {name: self.get_parameter(name).value for name in (
            'max_frame_age', 'max_scan_age', 'obstacle_distance', 'command_timeout')}
        self.limits = gate.Limits(**p)
        self.limits.validate()
        self.geometry = tuple(float(self.get_parameter(name).value) for name in (
            'laser_x', 'laser_yaw', 'front_x', 'corridor_half_width'))
        self.frame_id = self.get_parameter('frame_id').value
        rate = float(self.get_parameter('rate').value)

        self.frame_stamp = None
        self.scan_stamp = None
        self.front_min = math.inf
        self.command_time = None
        self.command = (0.0, 0.0)
        self.reason = None

        self.create_subscription(Image, '/camera/image_raw', self.on_image,
                                 qos_profile_sensor_data)
        self.create_subscription(LaserScan, '/scan', self.on_scan, qos_profile_sensor_data)
        self.create_subscription(TwistStamped, 'cmd_vel_raw', self.on_command, 10)
        self.publisher = self.create_publisher(TwistStamped, 'cmd_vel', 10)
        self.status = self.create_publisher(String, 'safety/stop_reason', 10)
        # Таймер идёт по часам компьютера, а возраст данных считается по часам ROS.
        self.create_timer(1.0 / rate, self.on_timer,
                          clock=Clock(clock_type=ClockType.STEADY_TIME))

    def now(self):
        """Текущее время в секундах."""
        return self.get_clock().now().nanoseconds / 1e9

    def on_image(self, msg):
        """Пришёл кадр: запомнить, когда он снят."""
        self.frame_stamp = seconds(msg.header.stamp)

    def on_scan(self, msg):
        """Пришёл скан: запомнить время и расстояние до предмета впереди."""
        self.scan_stamp = seconds(msg.header.stamp)
        self.front_min = gate.corridor_min_range(
            msg.ranges, msg.angle_min, msg.angle_increment, msg.range_min, msg.range_max,
            *self.geometry)

    def on_command(self, msg):
        """Пришла команда: запомнить её и сразу проверить."""
        self.command_time = self.now()
        self.command = (msg.twist.linear.x, msg.twist.angular.z)
        self.step(publish_ok=True)

    def on_timer(self):
        """Проверить по таймеру, даже если новых сообщений нет."""
        self.step(publish_ok=False)

    def step(self, publish_ok):
        """Спросить gate.py, можно ли ехать: пропустить команду или отправить нули."""
        reason = gate.stop_reason(self.now(), self.frame_stamp, self.scan_stamp,
                                  self.front_min, self.command_time, self.command,
                                  self.limits)
        if reason != self.reason:
            if reason:
                extra = f' ({self.front_min:.2f} м)' if reason == gate.OBSTACLE else ''
                self.get_logger().warning(f'останов: {reason}{extra}')
            else:
                self.get_logger().info('движение разрешено')
            self.reason = reason
        if reason:
            self.send(0.0, 0.0)
        elif publish_ok:
            self.send(*self.command)
        self.status.publish(String(data=reason or 'ok'))

    def send(self, linear, angular):
        """Отправить скорость вперёд и поворот."""
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.frame_id
        msg.twist.linear.x = float(linear)
        msg.twist.angular.z = float(angular)
        self.publisher.publish(msg)


def main(args=None):
    """Запустить узел, а при выключении остановить робота."""
    rclpy.init(args=args)
    node = None
    try:
        node = SafetyGate()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            if rclpy.ok():
                node.send(0.0, 0.0)
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
