"""Проверить и откалибровать акселерометры Pixhawk по USB.

    MAVPORT=... python3 accel_cal.py          # показать, в покое должно быть 0, 0, -9.81
    MAVPORT=... python3 accel_cal.py cal      # калибровать
Для калибровки робот стоит ровно и неподвижно, взвод снят. Если акселерометры врут, Pixhawk
после взвода моторов неверно считает положение робота.
"""
import math
import statistics
import struct
import sys

import mavlink_usb as mav

mav.EXTRA.update({27: 144, 26: 170, 116: 76})
mav.LEN.update({27: 29, 26: 24, 116: 24})


def read(fd, sec=3.0):
    """Измерить ускорения двух акселерометров, м/с^2, и насколько они дрожат."""
    data = {26: [], 116: []}
    for m, p in mav.read_msgs(fd, sec):
        if m in data:
            data[m].append(struct.unpack('<I9h', p[:22])[1:7])
    out = []
    for m, name in ((26, 'IMU0'), (116, 'IMU1')):
        rows = data[m]
        if len(rows) < 5:
            continue
        acc = [statistics.mean(r[i] for r in rows) * 9.80665 / 1000 for i in range(3)]
        noise = max(statistics.pstdev(r[i] for r in rows) for i in range(3)) * 9.80665 / 1000
        tilt = math.degrees(math.atan2(math.hypot(acc[0], acc[1]), abs(acc[2])))
        g = math.sqrt(sum(a * a for a in acc))
        print(f'{name}: x{acc[0]:+.2f} y{acc[1]:+.2f} z{acc[2]:+.2f}, модуль {g:.2f}, '
              f'наклон {tilt:.1f} град, дрожание {noise:.3f}')
        out.append((acc, noise, tilt))
    return out


def main():
    fd = mav.open_port()
    hb = [p for m, p in mav.read_msgs(fd, 1.5) if m == 0]
    for msgid in (26, 116):
        mav.command(fd, 511, float(msgid), 50000.0)
    before = read(fd)
    if sys.argv[1:] != ['cal']:
        return
    if not hb or hb[-1][6] & 128:
        sys.exit('вооружён или нет связи — не калибрую')
    if not before or any(noise > 0.15 or tilt > 8 for _, noise, tilt in before):
        sys.exit('робот двигается или стоит неровно — не калибрую')
    mav.command(fd, 241, 0.0, 0.0, 0.0, 0.0, 4.0)
    mav.show(mav.read_msgs(fd, 8.0))
    read(fd)


if __name__ == '__main__':
    main()
