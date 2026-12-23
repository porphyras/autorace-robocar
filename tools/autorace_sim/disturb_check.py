"""Проверить узел помех: не теряет ли он сообщения и не портит ли их время."""

import argparse
import time

from nav_msgs.msg import Odometry
import rclpy
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image, Imu, LaserScan

TOPICS = (('/camera/image_raw', Image), ('/scan', LaserScan), ('/odom', Odometry),
          ('/imu', Imu))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seconds', type=float, default=10.0, help='сколько слушать, с')
    args = parser.parse_args()
    rclpy.init()
    node = rclpy.create_node('disturb_check')
    # Для каждой метки времени запоминается, когда сообщение пришло по часам компьютера.
    seen = {}
    qos = QoSProfile(depth=50, reliability=ReliabilityPolicy.BEST_EFFORT)

    def listen(topic, kind):
        seen[topic] = {}

        def on_message(msg):
            stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            seen[topic].setdefault(stamp, time.monotonic())

        node.create_subscription(kind, topic, on_message, qos)

    for topic, kind in TOPICS:
        listen(topic, kind)
        listen('/disturbed' + topic, kind)
    end = time.monotonic() + args.seconds
    while time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.05)
    print('топик                  сообщений  Гц     /disturbed  Гц     потеряно  лишних  '
          'задержка мс (средн/макс)')
    ok = True
    for topic, _ in TOPICS:
        raw, out = seen[topic], seen['/disturbed' + topic]
        # Начало и конец записи не считаются: там сообщение могло прийти только в один топик.
        stamps = sorted(raw)[2:-5]
        if len(stamps) < 2:
            print(f'{topic:22s} нет сообщений')
            ok = False
            continue
        span = stamps[-1] - stamps[0]
        both = [s for s in stamps if s in out]
        # Метка есть только в /disturbed. Либо её изменил узел, либо сама проверка пропустила
        # исходное сообщение, подписка best effort это допускает.
        extra = [s for s in out if stamps[0] <= s <= stamps[-1] and s not in raw]
        lag = [(out[s] - raw[s]) * 1000 for s in both]
        rate = (len(stamps) - 1) / span
        rate_out = (len(both) + len(extra) - 1) / span if both else 0.0
        mean = sum(lag) / len(lag) if lag else float('nan')
        print(f'{topic:22s} {len(stamps):9d}  {rate:5.1f}  {len(both):10d}  {rate_out:5.1f}  '
              f'{len(stamps) - len(both):8d}  {len(extra):6d}  '
              f'{mean:6.1f} / {max(lag, default=float("nan")):.1f}')
        missing = [s for s in stamps if s not in out]
        if missing:
            # Много пропусков подряд значит, что узел ещё запускался или завис.
            runs = [[missing[0]]]
            for s in missing[1:]:
                if stamps.index(s) - stamps.index(runs[-1][-1]) == 1:
                    runs[-1].append(s)
                else:
                    runs.append([s])
            longest = max(runs, key=len)
            print(f'  пропусков подряд: {len(runs)}, самый длинный {len(longest)} сообщений '
                  f'с t={longest[0]:.2f} (окно с t={stamps[0]:.2f})')
        limit = max(2, 0.02 * len(stamps))
        ok = ok and len(extra) <= limit and len(stamps) - len(both) <= limit
    node.destroy_node()
    rclpy.shutdown()
    print('итог:', 'метки времени сохранены, частоты совпадают' if ok else 'ЕСТЬ РАСХОЖДЕНИЯ')
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
