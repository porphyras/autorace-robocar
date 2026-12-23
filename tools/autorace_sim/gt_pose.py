"""Точное положение робота из Gazebo, без ROS."""

import argparse
import math
import threading
import time

from gz.msgs.pose_v_pb2 import Pose_V
from gz.transport import Node


def euler(q):
    """Перевести кватернион в (roll, pitch, yaw)."""
    roll = math.atan2(2 * (q.w * q.x + q.y * q.z), 1 - 2 * (q.x * q.x + q.y * q.y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (q.w * q.y - q.z * q.x))))
    yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
    return roll, pitch, yaw


class GroundTruth:
    """Подписка на позу робота, около 60 раз в секунду."""

    # Поза — это середина ведущей оси на полу, base_footprint.
    # callback(t, x, y, z, roll, pitch, yaw) вызывается из потока gz-transport.

    def __init__(self, callback=None, world='autorace_2026', model='robocar'):
        self.model = model
        self.callback = callback
        self.pose = None
        self.ready = threading.Event()
        self.node = Node()
        self.topic = f'/world/{world}/dynamic_pose/info'
        if not self.node.subscribe(Pose_V, self.topic, self.on_poses):
            raise RuntimeError(f'не удалось подписаться на {self.topic}')

    def on_poses(self, msg):
        stamp = msg.header.stamp.sec + msg.header.stamp.nsec * 1e-9
        for pose in msg.pose:
            if pose.name == self.model:
                p = pose.position
                self.pose = (stamp, p.x, p.y, p.z) + euler(pose.orientation)
                self.ready.set()
                if self.callback is not None:
                    self.callback(*self.pose)
                return

    def close(self):
        """Отписаться, иначе callback может сработать, когда Python уже завершается."""
        self.node.unsubscribe(self.topic)
        time.sleep(0.1)

    def wait(self, timeout=5.0):
        """Дождаться первой позы. None, если симулятор не отвечает."""
        return self.pose if self.ready.wait(timeout) else None


def main():
    parser = argparse.ArgumentParser(description='Мировая поза робота из Gazebo')
    parser.add_argument('--watch', type=float, metavar='SEC', default=0.0,
                        help='печатать позу каждые SEC секунд до Ctrl-C')
    parser.add_argument('--model', default='robocar')
    parser.add_argument('--world', default='autorace_2026')
    args = parser.parse_args()
    source = GroundTruth(world=args.world, model=args.model)
    if source.wait() is None:
        raise SystemExit('нет позы: симулятор не запущен или другой GZ_PARTITION/GZ_IP')
    while True:
        t, x, y, z, roll, pitch, yaw = source.pose
        print(f't={t:.2f} x={x:+.3f} y={y:+.3f} z={z:+.4f} yaw={yaw:+.3f} '
              f'roll={roll:+.3f} pitch={pitch:+.3f}', flush=True)
        if args.watch <= 0:
            break
        time.sleep(args.watch)
    source.close()


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass
