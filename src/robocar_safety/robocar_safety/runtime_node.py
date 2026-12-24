"""Узел между защитой и robocar_runtime: включает управление и передаёт команды."""

from dataclasses import fields

from ardupilot_msgs.msg import Status
from ardupilot_msgs.srv import ModeSwitch
from geometry_msgs.msg import TwistStamped
import rclpy
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from robocar_safety import runtime_session as session
from std_msgs.msg import String
from std_srvs.srv import SetBool, Trigger


class Platform(Node):

    def __init__(self):
        """Прочитать настройки, подключить топики и сервисы, запустить таймер."""
        super().__init__('robocar_platform')
        defaults = session.SessionConfig()
        values = {}
        for f in fields(session.SessionConfig):
            self.declare_parameter(f.name, getattr(defaults, f.name))
            values[f.name] = self.get_parameter(f.name).value
        self.declare_parameter('rate', 20.0)
        self.session = session.Session(session.SessionConfig(**values))

        self.publisher = self.create_publisher(TwistStamped, 'cmd_vel', 10)
        self.status_pub = self.create_publisher(String, 'platform/status', 10)
        self.mode_client = self.create_client(ModeSwitch, '/ap/mode_switch')
        self.enable_client = self.create_client(SetBool, '/robocar/enable_control')
        self.create_service(Trigger, 'platform/resume', self.on_resume)
        # Подписка на /ap/status такая же, как в runtime: нужно только последнее сообщение.
        status_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT,
                                durability=DurabilityPolicy.VOLATILE)
        self.create_subscription(Status, '/ap/status', self.on_status, status_qos)
        self.create_subscription(String, 'safety/stop_reason', self.on_reason, 10)
        self.create_subscription(String, 'mission/state', self.on_mission, 10)
        self.create_subscription(TwistStamped, 'cmd_vel_safe', self.on_command, 10)
        # Таймер идёт по часам компьютера, а возраст данных считается по часам ROS.
        self.create_timer(1.0 / float(self.get_parameter('rate').value), self.on_timer,
                          clock=Clock(clock_type=ClockType.STEADY_TIME))
        self.get_logger().info('прослойка runtime: жду команду движения, Rover должен быть '
                               'в Arm, Safety разрешена, режим Hold')

    def now(self):
        """Текущее время в секундах."""
        return self.get_clock().now().nanoseconds / 1e9

    def on_command(self, msg):
        """Пришла проверенная команда: посчитать её возраст и передать сессии."""
        t = msg.twist
        values = (t.linear.x, t.linear.y, t.linear.z, t.angular.x, t.angular.y, t.angular.z)
        now = self.now()
        age = now - Time.from_msg(msg.header.stamp).nanoseconds / 1e9
        self.run(self.session.on_command(now, values, msg.header.frame_id, age))

    def on_reason(self, msg):
        """Пришла причина остановки от safety_gate."""
        self.run(self.session.on_stop_reason(self.now(), msg.data))

    def on_mission(self, msg):
        """Пришёл этап трассы от стейт-машины."""
        self.session.on_mission_state(msg.data)

    def on_status(self, msg):
        """Пришло состояние Pixhawk: режим, разрешены ли моторы, есть ли ошибки."""
        status = session.Status(msg.vehicle_type, msg.armed, msg.mode, msg.flying,
                                tuple(msg.failsafe))
        self.run(self.session.on_status(self.now(), status))

    def on_resume(self, request, response):
        """Человек разрешил ехать дальше."""
        response.success = self.session.operator_resume(self.now())
        response.message = self.session.text
        self.run(self.session.tick(self.now()))
        return response

    def on_timer(self):
        """Проверить сессию по таймеру и опубликовать её состояние."""
        self.run(self.session.tick(self.now()))
        self.status_pub.publish(String(data=self.session.text))

    def run(self, actions):
        """Выполнить то, что решила сессия: команды, вызовы сервисов, записи в журнал."""
        for action in actions:
            kind = action[0]
            if kind == session.FORWARD:
                self.send(action[1], action[2])
            elif kind == session.MODE:
                self.call_mode(action[1], action[2])
            elif kind == session.ENABLE:
                self.call_enable(action[1])
            elif kind == session.LOG:
                self.log(action[1], action[2])

    def log(self, level, text):
        """Записать в журнал с нужной важностью."""
        # rclpy запоминает уровень для каждой строки кода, поэтому вызовов три.
        if level == 'error':
            self.get_logger().error(text)
        elif level == 'warning':
            self.get_logger().warning(text)
        else:
            self.get_logger().info(text)

    def send(self, linear, angular):
        """Отправить скорость в robocar_runtime."""
        # runtime принимает только свежую команду в base_link, из неё linear.x и angular.z.
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'base_link'
        msg.twist.linear.x = float(linear)
        msg.twist.angular.z = float(angular)
        self.publisher.publish(msg)

    def call_mode(self, mode, epoch):
        """Попросить Pixhawk сменить режим."""
        if not self.mode_client.service_is_ready():
            self.run(self.session.on_mode_result(self.now(), epoch, mode, False, 0,
                                                 'сервис /ap/mode_switch недоступен'))
            return
        future = self.mode_client.call_async(ModeSwitch.Request(mode=mode))
        future.add_done_callback(lambda f: self.mode_done(f, epoch, mode))

    def mode_done(self, future, epoch, mode):
        """Пришёл ответ о смене режима."""
        try:
            result = future.result()
            args = (bool(result.status), int(result.curr_mode), '')
        except Exception as exc:  # noqa: B902
            args = (False, 0, str(exc))
        self.run(self.session.on_mode_result(self.now(), epoch, mode, *args))

    def call_enable(self, epoch):
        """Попросить robocar_runtime разрешить движение."""
        if not self.enable_client.service_is_ready():
            self.run(self.session.on_enable_result(
                self.now(), epoch, False, 'сервис /robocar/enable_control недоступен'))
            return
        future = self.enable_client.call_async(SetBool.Request(data=True))
        future.add_done_callback(lambda f: self.enable_done(f, epoch))

    def enable_done(self, future, epoch):
        """Пришёл ответ, разрешено ли движение."""
        try:
            result = future.result()
            args = (bool(result.success), result.message)
        except Exception as exc:  # noqa: B902
            args = (False, str(exc))
        self.run(self.session.on_enable_result(self.now(), epoch, *args))


def main(args=None):
    """Запустить узел, а при выключении остановить робота."""
    rclpy.init(args=args)
    node = None
    try:
        node = Platform()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            if rclpy.ok():
                node.run(node.session.shutdown())
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
