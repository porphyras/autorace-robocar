"""Проехать по полу заданное расстояние или повернуть на заданный угол.

    python3 floor_test.py go 1.0       # вперёд на 1 м, go -0.5 — назад
    python3 floor_test.py turn 90      # на месте влево на 90 градусов, turn -90 — вправо
Вокруг должно быть свободно, Safety горит, рядом идёт человек с рукой на кнопке. Робот
останавливается сам по одометрии или по времени, а ещё по Ctrl+C. В конце взвод снимается.
"""
import math
import sys
import time

from ardupilot_msgs.srv import ArmMotors, ModeSwitch
from bench_test import Bench
from geometry_msgs.msg import PoseStamped, TwistStamped
import rclpy
from rclpy.qos import qos_profile_sensor_data
from std_srvs.srv import SetBool, Trigger


class Floor(Bench):

    def __init__(self):
        super().__init__()
        self.pose = None
        self.spin = 0.0
        self.ap = None
        self.track = []
        self.create_subscription(PoseStamped, '/ap/pose/filtered', self.on_ap, qos_profile_sensor_data)

    def on_ap(self, msg):
        p, q = msg.pose.position, msg.pose.orientation
        self.ap = (p.x, p.y, math.degrees(math.atan2(2 * (q.w * q.z + q.x * q.y),
                                                     1 - 2 * (q.y * q.y + q.z * q.z))))

    def on_odom(self, msg):
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        self.pose = (p.x, p.y, yaw)
        self.spin = msg.twist.twist.angular.z
        self.track.append((time.time(), self.pose, msg.twist.twist.linear.x, self.ap))

    def run(self, kind, goal):
        self.call(self.mode, ModeSwitch.Request(mode=15))
        self.spin_for(0.8)
        for client, req in ((self.ready, Trigger.Request()), (self.enable, SetBool.Request(data=True))):
            r = self.call(client, req)
            if not r or not r.success:
                print('нет разрешения:', r.message if r else 'нет ответа', '|', self.state())
                return
        v = math.copysign(0.1, goal) if kind == 'go' else 0.0
        w = math.copysign(0.3, goal) if kind == 'turn' else 0.0
        target = abs(goal) if kind == 'go' else math.radians(abs(goal))
        limit = 3.0 + 2.0 * target / (abs(v) + abs(w))
        x0, y0, h0 = self.pose
        turned, last, start, why = 0.0, h0, time.time(), 'время вышло'
        along = side = 0.0
        while time.time() - start < limit:
            msg = TwistStamped()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.header.frame_id = 'base_link'
            msg.twist.linear.x, msg.twist.angular.z = v, w
            self.pub.publish(msg)
            self.spin_for(0.05)
            x, y, h = self.pose
            turned += math.atan2(math.sin(h - last), math.cos(h - last))
            last = h
            along = (x - x0) * math.cos(h0) + (y - y0) * math.sin(h0)
            side = -(x - x0) * math.sin(h0) + (y - y0) * math.cos(h0)
            if (abs(along) if kind == 'go' else abs(turned)) >= target:
                why = 'цель достигнута'
                break
            # Робота закрутило. Скорее всего, перепутаны стороны моторов, энкодеры или гироскоп.
            if abs(self.spin) > 1.0 or (kind == 'go' and abs(turned) > math.radians(30)):
                why = f'АВАРИЙНЫЙ ОСТАНОВ: крутит ({self.spin:+.2f} рад/с)'
                break
            if self.status and (self.status.mode != 15 or not self.status.flying):
                why = 'остановлен: ' + self.state()
                break
        took = time.time() - start
        self.spin_for(1.5)
        shown = 0.0
        for stamp, o, speed, ap in self.track:
            if stamp >= start - 0.3 and stamp - shown >= 0.8 and ap:
                shown = stamp
                print(f'{stamp - start:5.1f} с  odom x{o[0]:+.3f} y{o[1]:+.3f} курс{math.degrees(o[2]):+6.1f} '
                      f'v{speed:+.3f} | Pixhawk восток{ap[0]:+.3f} север{ap[1]:+.3f} курс{ap[2]:+6.1f}')
        x, y, h = self.pose
        turned += math.atan2(math.sin(h - last), math.cos(h - last))
        along = (x - x0) * math.cos(h0) + (y - y0) * math.sin(h0)
        side = -(x - x0) * math.sin(h0) + (y - y0) * math.cos(h0)
        print(f'{why} за {took:.1f} с: вперёд {along:+.3f} м, вбок {side:+.3f} м '
              f'(плюс — влево), поворот {math.degrees(turned):+.1f} град')


def main():
    if len(sys.argv) != 3 or sys.argv[1] not in ('go', 'turn'):
        sys.exit(__doc__)
    rclpy.init()
    n = Floor()
    try:
        n.spin_for(1.0)
        if n.pose is None:
            sys.exit('нет /odom')
        n.run(sys.argv[1], float(sys.argv[2]))
    except KeyboardInterrupt:
        print('прервано')
    finally:
        n.call(n.enable, SetBool.Request(data=False))
        n.call(n.arm, ArmMotors.Request(arm=False))
        n.call(n.mode, ModeSwitch.Request(mode=4))
        rclpy.shutdown()


if __name__ == '__main__':
    main()
