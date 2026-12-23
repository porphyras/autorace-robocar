"""Проверить одометрию без моторов: толкнуть робота рукой и сравнить путь с рулеткой.

    python3 tools/robot/push_test.py [секунд]

Агент Pixhawk и runtime запущены, Safety мигает, то есть моторы выключены. Толкнуть робота
вперёд ровно на 1 м. Скрипт каждые полсекунды печатает путь, сдвиг вбок и поворот, путь должен
выйти около +1.00 м. Если он с минусом, энкодеры считают назад. Если заметно другой, неверны
WENC_CPR или WENC_RADIUS.
"""
import math
import sys
import time

import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


class Push(Node):

    def __init__(self):
        super().__init__('push_test')
        self.start = None
        self.last = None
        self.create_subscription(Odometry, '/odom', self.on_odom, 10)

    def on_odom(self, msg):
        p = msg.pose.pose
        pose = (p.position.x, p.position.y, yaw_of(p.orientation), msg.twist.twist.linear.x)
        if self.start is None:
            self.start = pose
        self.last = pose


def main():
    duration = float(sys.argv[1]) if len(sys.argv) > 1 else 30.0
    rclpy.init()
    node = Push()
    end = time.time() + duration
    next_print = 0.0
    while time.time() < end:
        rclpy.spin_once(node, timeout_sec=0.05)
        if node.last is None or time.time() < next_print:
            continue
        next_print = time.time() + 0.5
        x0, y0, h0, _ = node.start
        x, y, h, v = node.last
        dx, dy = x - x0, y - y0
        along = dx * math.cos(h0) + dy * math.sin(h0)
        side = -dx * math.sin(h0) + dy * math.cos(h0)
        turn = math.degrees(math.atan2(math.sin(h - h0), math.cos(h - h0)))
        print(f'путь {along:+.3f} м  вбок {side:+.3f} м  поворот {turn:+6.1f} град  '
              f'скорость {v:+.3f} м/с', flush=True)
    if node.last is None:
        print('нет /odom: запущены ли Agent и runtime?')
    rclpy.shutdown()


if __name__ == '__main__':
    main()
