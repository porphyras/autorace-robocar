"""Записать кадры камеры и для каждого точное положение робота в симуляторе.

Кадры сохраняются в папку --out, а в frames.csv на каждый по строке: номер и время, x, y, yaw
из Gazebo, ox, oy, oyaw, speed по одометрии и состояние стейт-машины.
Потом запись проверяет station_scan.py.
"""

import argparse
import math
import os
import sys

import cv2
from nav_msgs.msg import Odometry
import numpy as np
import rclpy
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import String

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gt_pose import GroundTruth  # noqa: E402, I100


def yaw_of(q):
    """Курс из кватерниона."""
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def main():
    """Писать кадры, пока не пройдёт --seconds или не нажмут Ctrl+C."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True)
    parser.add_argument('--seconds', type=float, default=200.0, help='по меткам кадров')
    parser.add_argument('--image', default='/camera/image_raw',
                        help='например /disturbed/camera/image_raw (узел помех)')
    parser.add_argument('--odom', default='/odom')
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    source = GroundTruth()
    if source.wait() is None:
        raise SystemExit('нет позы: симулятор не запущен')
    rclpy.init()
    node = rclpy.create_node('frame_rec')
    log = open(os.path.join(args.out, 'frames.csv'), 'w')
    log.write('i,t,x,y,yaw,ox,oy,oyaw,speed,state\n')
    st = {'odom': None, 'state': '', 'first': None, 'count': 0, 'done': False}

    def on_odom(msg):
        p = msg.pose.pose.position
        st['odom'] = (p.x, p.y, yaw_of(msg.pose.pose.orientation), msg.twist.twist.linear.x)

    def on_state(msg):
        st['state'] = msg.data

    def on_image(msg):
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        st['first'] = t if st['first'] is None else st['first']
        pose, odom = source.pose, st['odom']
        if odom is None or msg.encoding not in ('rgb8', 'bgr8'):
            return
        data = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)
        image = data[:, :msg.width * 3].reshape(msg.height, msg.width, 3)
        if msg.encoding == 'rgb8':
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        i = st['count']
        cv2.imwrite(os.path.join(args.out, f'{i:05d}.png'), image,
                    [cv2.IMWRITE_PNG_COMPRESSION, 1])
        log.write(f'{i},{t:.3f},{pose[1]:.4f},{pose[2]:.4f},{pose[6]:.4f},{odom[0]:.4f},'
                  f'{odom[1]:.4f},{odom[2]:.4f},{odom[3]:.3f},{st["state"]}\n')
        log.flush()
        st['count'] += 1
        st['done'] = t - st['first'] >= args.seconds

    node.create_subscription(Image, args.image, on_image, qos_profile_sensor_data)
    node.create_subscription(Odometry, args.odom, on_odom, 10)
    node.create_subscription(String, '/mission/state', on_state, 10)
    try:
        while rclpy.ok() and not st['done']:
            rclpy.spin_once(node, timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    log.close()
    source.close()
    print(f'{st["count"]} кадров в {args.out}')


if __name__ == '__main__':
    main()
