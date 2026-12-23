"""Проверить моторы через robocar_runtime, пока робот стоит на подставке.

    python3 tools/robot/bench_test.py            # только вперёд, 0.1 м/с, 2 с
    python3 tools/robot/bench_test.py all        # вперёд, назад, влево, вправо

Колёса должны висеть в воздухе, Safety гореть постоянно, а агент, лидар и runtime работать.
Скрипт сам взводит моторы, даёт каждую команду по 2 секунды и печатает, какую скорость показала
одометрия. В конце снимает взвод.
"""
import sys
import time

import rclpy
from ardupilot_msgs.msg import Status
from ardupilot_msgs.srv import ArmMotors, ModeSwitch
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from std_srvs.srv import SetBool, Trigger

FORWARD = [('вперёд', 0.1, 0.0)]
ALL = FORWARD + [('назад', -0.1, 0.0), ('поворот влево', 0.0, 0.3), ('поворот вправо', 0.0, -0.3)]


class Bench(Node):

    def __init__(self):
        super().__init__('bench_test')
        be = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT,
                        history=HistoryPolicy.KEEP_LAST)
        self.pub = self.create_publisher(TwistStamped, '/cmd_vel', 10)
        self.create_subscription(Odometry, '/odom', self.on_odom, 10)
        self.create_subscription(Status, '/ap/status', self.on_status, be)
        self.mode = self.create_client(ModeSwitch, '/ap/mode_switch')
        self.ready = self.create_client(Trigger, '/robocar/check_ready')
        self.enable = self.create_client(SetBool, '/robocar/enable_control')
        self.arm = self.create_client(ArmMotors, '/ap/arm_motors')
        self.prearm = self.create_client(Trigger, '/ap/prearm_check')
        self.samples = None
        self.status = None

    def on_odom(self, msg):
        if self.samples is not None:
            self.samples.append((time.time(), msg.twist.twist.linear.x, msg.twist.twist.angular.z))

    def on_status(self, msg):
        self.status = msg

    def call(self, client, req, timeout=5.0):
        if not client.wait_for_service(timeout_sec=timeout):
            return None
        fut = client.call_async(req)
        rclpy.spin_until_future_complete(self, fut, timeout_sec=timeout)
        return fut.result()

    def spin_for(self, sec):
        end = time.time() + sec
        while time.time() < end:
            rclpy.spin_once(self, timeout_sec=0.02)

    def state(self):
        s = self.status
        return f'armed={s.armed} flying={s.flying} mode={s.mode} failsafe={list(s.failsafe)}' \
            if s else 'нет /ap/status'

    def step(self, name, v, w):
        r = self.call(self.mode, ModeSwitch.Request(mode=15))
        self.spin_for(0.8)
        if r is None or not r.status:
            print(f'[{name}] Guided не включился: {r}; {self.state()}')
            return False
        rd = self.call(self.ready, Trigger.Request())
        if not rd or not rd.success:
            msg = rd.message if rd else 'нет ответа'
            print(f'[{name}] runtime не готов: {msg}')
            if 'Discontinuous' in msg:
                print('  скачок позы EKF: перезапустить runtime (окно bringup: Ctrl+C, launch)')
            return False
        en = self.call(self.enable, SetBool.Request(data=True))
        if not en or not en.success:
            print(f'[{name}] enable отклонён: {en.message if en else "нет ответа"}')
            return False
        self.samples = []
        t0 = time.time()
        while time.time() - t0 < 2.0:
            msg = TwistStamped()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.header.frame_id = 'base_link'
            msg.twist.linear.x = v
            msg.twist.angular.z = w
            self.pub.publish(msg)
            self.spin_for(0.1)
        late = [s for s in self.samples if s[0] - t0 > 1.0]
        self.samples = None
        self.spin_for(1.5)
        vx = sum(s[1] for s in late) / max(1, len(late))
        wz = sum(s[2] for s in late) / max(1, len(late))
        print(f'[{name}] команда v={v:+.2f} w={w:+.2f} -> odom v={vx:+.3f} м/с w={wz:+.3f} рад/с; '
              f'после стопа {self.state()}')
        return True


def main():
    steps = ALL if len(sys.argv) > 1 and sys.argv[1] == 'all' else FORWARD
    rclpy.init()
    n = Bench()
    n.spin_for(1.0)
    print('старт:', n.state())
    if not (n.status and n.status.armed):
        r = n.call(n.mode, ModeSwitch.Request(mode=15))
        n.spin_for(0.8)
        print('Guided:', r.status if r else None)
        pa = n.call(n.prearm, Trigger.Request())
        print('prearm:', (pa.success, pa.message) if pa else None)
        ar = n.call(n.arm, ArmMotors.Request(arm=True))
        print('arm:', ar.result if ar else None)
        n.spin_for(2.0)
    print('перед шагами:', n.state())
    try:
        for name, v, w in steps:
            if not n.step(name, v, w):
                break
            n.spin_for(1.0)
    except KeyboardInterrupt:
        print('прервано — останавливаю')
    finally:
        # Выключить управление и снять взвод надо в любом случае, даже после ошибки.
        n.call(n.enable, SetBool.Request(data=False))
        n.spin_for(0.5)
        n.call(n.arm, ArmMotors.Request(arm=False))
        n.call(n.mode, ModeSwitch.Request(mode=4))
        n.spin_for(1.0)
        print('конец:', n.state())
        rclpy.shutdown()


if __name__ == '__main__':
    main()
