"""Узел, который в симуляторе заменяет robocar_runtime и Pixhawk."""

from dataclasses import fields
import signal
import time

from ardupilot_msgs.msg import Status
from ardupilot_msgs.srv import ArmMotors, ModeSwitch
from geometry_msgs.msg import Twist, TwistStamped
from nav_msgs.msg import Odometry
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, qos_profile_sensor_data, QoSProfile, ReliabilityPolicy
from rclpy.signals import SignalHandlerOptions
from rclpy.time import Time
from robocar_sim_tools import fake_core
from sensor_msgs.msg import LaserScan
from std_srvs.srv import SetBool, Trigger


class FakeRuntime(Node):

    def __init__(self):
        super().__init__('fake_runtime')
        defaults = fake_core.Limits()
        values = {}
        for f in fields(fake_core.Limits):
            self.declare_parameter(f.name, getattr(defaults, f.name))
            values[f.name] = self.get_parameter(f.name).value
        # Состояние Pixhawk при запуске. Оператор уже снял Safety, взвёл моторы и включил Hold.
        self.declare_parameter('initial_mode', fake_core.HOLD)
        self.declare_parameter('initial_armed', True)
        self.declare_parameter('safety_released', True)
        self.declare_parameter('hold_delay', 0.05)
        self.declare_parameter('check_sensors', True)
        # За сколько секунд робот набирает угловую скорость (постоянная времени). 0 — сразу.
        # У настоящего робота около 1 с.
        self.declare_parameter('yaw_lag', 0.0)
        get = self.get_parameter
        autopilot = fake_core.Autopilot(get('initial_mode').value, get('initial_armed').value,
                                        get('safety_released').value)
        self.robot = fake_core.FakeRobot(fake_core.Limits(**values), autopilot,
                                         get('hold_delay').value,
                                         check_sensors=get('check_sensors').value)

        # QoS такие же, как у настоящих runtime и ArduPilot.
        reliable = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                              durability=DurabilityPolicy.VOLATILE)
        status_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                                durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.sim_pub = self.create_publisher(Twist, '/sim/cmd_vel', 10)
        self.ap_pub = self.create_publisher(TwistStamped, '/ap/cmd_vel', qos_profile_sensor_data)
        self.status_pub = self.create_publisher(Status, '/ap/status', status_qos)
        self.create_subscription(TwistStamped, 'cmd_vel', self.on_command, reliable)
        self.create_subscription(Odometry, '/odom', self.on_odom, 10)
        self.create_subscription(LaserScan, '/scan', self.on_scan, qos_profile_sensor_data)
        self.create_service(ModeSwitch, '/ap/mode_switch', self.on_mode_switch)
        self.create_service(ArmMotors, '/ap/arm_motors', self.on_arm)
        self.create_service(Trigger, '/ap/prearm_check', self.on_prearm)
        self.create_service(SetBool, '/robocar/enable_control', self.on_enable)
        self.create_service(Trigger, '/robocar/check_ready', self.on_check_ready)
        self.yaw_lag = fake_core.YawLag(get('yaw_lag').value)
        self.sent = None
        self.sent_time = 0.0
        self.create_timer(0.02, self.pump)
        lim = self.robot.runtime.limits
        self.get_logger().info(
            f'имитация runtime r6: |v| <= {lim.max_linear}, |w| <= {lim.max_angular}, '
            f'разгон {lim.accel_linear} и {lim.accel_angular}, режим Rover {autopilot.mode}')

    def wall(self):
        return self.get_clock().now().nanoseconds

    def pump(self):
        """Один шаг: проверить команды, опубликовать статус и отправить скорость в симулятор."""
        wall = self.wall()
        status = self.robot.step(wall)
        if status is not None:
            msg = Status()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.vehicle_type = status.vehicle_type
            msg.armed = status.armed
            msg.mode = status.mode
            msg.flying = status.flying
            msg.external_control = True
            msg.failsafe = list(status.failsafe)
            self.status_pub.publish(msg)
        self.flush(wall * 1e-9)

    def flush(self, now):
        for level, text in self.robot.runtime.messages:
            # rclpy запоминает уровень для каждой строки кода, поэтому вызовов три.
            if level == 'error':
                self.get_logger().error(text)
            elif level == 'warning':
                self.get_logger().warning(text)
            else:
                self.get_logger().info(text)
        self.robot.runtime.messages.clear()
        for v, w in self.robot.ap_commands:
            msg = TwistStamped()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.header.frame_id = 'base_link'
            msg.twist.linear.x, msg.twist.angular.z = v, w
            self.ap_pub.publish(msg)
        self.robot.ap_commands.clear()
        velocity = self.yaw_lag.step(self.robot.ap.velocity(now), now)
        if velocity != self.sent or now - self.sent_time >= 0.1:
            self.sent, self.sent_time = velocity, now
            out = Twist()
            out.linear.x, out.angular.z = velocity
            self.sim_pub.publish(out)

    def on_command(self, msg):
        t = msg.twist
        values = (t.linear.x, t.linear.y, t.linear.z, t.angular.x, t.angular.y, t.angular.z)
        wall = self.wall()
        self.robot.on_command(values, Time.from_msg(msg.header.stamp).nanoseconds, wall,
                              msg.header.frame_id)
        self.flush(wall * 1e-9)

    def on_odom(self, msg):
        self.robot.runtime.on_odom(self.wall() * 1e-9)

    def on_scan(self, msg):
        self.robot.runtime.on_scan(self.wall() * 1e-9)

    def on_mode_switch(self, request, response):
        response.status, response.curr_mode = self.robot.ap.set_mode(request.mode)
        self.get_logger().info(f'/ap/mode_switch {request.mode}: '
                               f'{"принят" if response.status else "отклонён"}')
        return response

    def on_arm(self, request, response):
        response.result = self.robot.ap.arm(request.arm)
        return response

    def on_prearm(self, request, response):
        response.success, response.message = True, 'имитация: проверки пройдены'
        return response

    def on_enable(self, request, response):
        now = self.wall() * 1e-9
        response.success, response.message = self.robot.enable(request.data, now)
        self.get_logger().info(f'/robocar/enable_control {request.data}: {response.message}')
        self.flush(now)
        return response

    def on_check_ready(self, request, response):
        response.success, response.message = self.robot.runtime.check_ready(self.wall() * 1e-9)
        return response


def main(args=None):
    # Симулятор держит последнюю команду, и без нуля в конце робот ехал бы дальше. Поэтому
    # Ctrl+C обрабатывается здесь: сначала отправить нули, потом закрыть ROS.
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    stopping = []
    for number in (signal.SIGINT, signal.SIGTERM):
        signal.signal(number, lambda *_: stopping.append(True))
    node = FakeRuntime()
    try:
        while rclpy.ok() and not stopping:
            rclpy.spin_once(node, timeout_sec=0.1)
    finally:
        for _ in range(3):
            node.sim_pub.publish(Twist())
            time.sleep(0.05)
        node.destroy_node()
        rclpy.shutdown()
