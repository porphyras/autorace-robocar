"""Точное положение робота из Gazebo. По нему блики рисуются на своём месте пола."""

import bisect
from collections import deque
import math
import threading
import time


def euler(q):
    """Перевести кватернион в (roll, pitch, yaw)."""
    roll = math.atan2(2 * (q.w * q.x + q.y * q.z), 1 - 2 * (q.x * q.x + q.y * q.y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (q.w * q.y - q.z * q.x))))
    yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
    return roll, pitch, yaw


class PoseHistory:
    """Последние позы робота и поиск ближайшей к нужному времени."""

    def __init__(self, keep=120):
        self.items = deque(maxlen=keep)
        self.lock = threading.Lock()

    def add(self, stamp, pose):
        with self.lock:
            if self.items and stamp < self.items[-1][0]:
                # Время пошло назад, значит, симулятор перезапустили.
                self.items.clear()
            self.items.append((stamp, pose))

    def at(self, stamp, tolerance=0.2):
        """Поза, ближайшая к метке времени. None, если она дальше tolerance секунд."""
        with self.lock:
            items = list(self.items)
        if not items:
            return None
        i = bisect.bisect_left([t for t, _ in items], stamp)
        best = min(items[max(0, i - 1):i + 1], key=lambda item: abs(item[0] - stamp))
        return best[1] if abs(best[0] - stamp) <= tolerance else None


class GazeboPose:
    """Подписка на позы из Gazebo через gz-transport, без ROS."""

    def __init__(self, history, world, model):
        from gz.msgs.pose_v_pb2 import Pose_V
        from gz.transport import Node

        self.history = history
        self.model = model
        self.node = Node()
        self.topic = f'/world/{world}/dynamic_pose/info'
        if not self.node.subscribe(Pose_V, self.topic, self.on_poses):
            raise RuntimeError(f'не удалось подписаться на {self.topic}')

    def close(self):
        """Отписаться, иначе gz-transport вызовет on_poses, когда Python уже завершается."""
        self.node.unsubscribe(self.topic)
        time.sleep(0.1)

    def on_poses(self, msg):
        stamp = msg.header.stamp.sec + msg.header.stamp.nsec * 1e-9
        for pose in msg.pose:
            if pose.name == self.model:
                p = pose.position
                self.history.add(stamp, (p.x, p.y, p.z) + euler(pose.orientation))
                return
