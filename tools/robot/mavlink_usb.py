"""Настройка и проверка Pixhawk напрямую, без ROS.

    python3 mavlink_usb.py status                 # режим, взвод и сообщения за 3 с
    python3 mavlink_usb.py get NAME [NAME ...]    # прочитать параметры
    python3 mavlink_usb.py set NAME=VALUE ...     # записать параметры
    python3 mavlink_usb.py outputs [секунд]       # что Pixhawk выдаёт на выходы MAIN1..8
    python3 mavlink_usb.py motortest pct 30       # покрутить моторы, тяга в процентах
    python3 mavlink_usb.py motortest pct -30      # то же назад, проверка реле направления
    python3 mavlink_usb.py motortest pwm 1350     # прямой ШИМ мимо реле, если pct отклонён
    python3 mavlink_usb.py disarm                 # снять взвод
    python3 mavlink_usb.py reboot                 # перезагрузить Pixhawk
    python3 mavlink_usb.py logs                   # список журналов на карте Pixhawk
    python3 mavlink_usb.py log N ФАЙЛ.BIN [МБ]    # скачать журнал N, с МБ — только его конец

Для motortest колёса должны висеть в воздухе, а кнопка Safety гореть постоянно. Записывать
параметры, перезагружать и качать журналы можно только при снятом взводе.

Обычно Pixhawk подключён по USB, порт /dev/ttyACM*. Можно и без кабеля, по TELEM1. Для этого
поставить SERIAL1_PROTOCOL=2, выключить и включить питание, не запускать агент и указать порт:
    MAVPORT=/dev/ttyS3 python3 mavlink_usb.py status
Потом вернуть SERIAL1_PROTOCOL=45 и снова выключить и включить питание.
"""
import glob
import os
import select
import struct
import sys
import termios
import time

EXTRA = {0: 50, 22: 220, 36: 222, 77: 143, 118: 56, 120: 134, 253: 83}
LEN = {0: 9, 22: 25, 36: 37, 77: 10, 118: 14, 120: 97, 253: 54}
buf = bytearray()
seq = 0


def open_port():
    if os.environ.get('MAVPORT'):
        ports = [os.environ['MAVPORT']]
    else:
        ports = sorted(glob.glob('/dev/serial/by-id/*ArduPilot*') + glob.glob('/dev/ttyACM*'))
    if not ports:
        sys.exit('нет /dev/ttyACM*: кабель Micro-USB Pixhawk -> USB Orange Pi (с передачей данных)')
    fd = os.open(ports[0], os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
    a = termios.tcgetattr(fd)
    a[0] = 0
    a[1] = 0
    a[2] = termios.CS8 | termios.CREAD | termios.CLOCAL
    a[3] = 0
    a[4] = a[5] = termios.B115200
    a[6][termios.VMIN] = 0
    a[6][termios.VTIME] = 0
    termios.tcsetattr(fd, termios.TCSANOW, a)
    termios.tcflush(fd, termios.TCIOFLUSH)
    print('порт', ports[0])
    return fd


def crc16(data, crc=0xFFFF):
    for b in data:
        t = (b ^ (crc & 0xFF)) & 0xFF
        t = (t ^ (t << 4)) & 0xFF
        crc = ((crc >> 8) ^ (t << 8) ^ (t << 3) ^ (t >> 4)) & 0xFFFF
    return crc


def send(fd, msgid, payload, extra):
    global seq
    hdr = bytes([len(payload), seq & 0xFF, 255, 190, msgid])
    c = crc16(bytes([extra]), crc16(hdr + payload))
    os.write(fd, b'\xfe' + hdr + payload + struct.pack('<H', c))
    seq += 1


def command(fd, cmd, *params):
    p = list(params) + [0.0] * (7 - len(params))
    send(fd, 76, struct.pack('<7fHBBB', *p, cmd, 1, 1, 0), 152)


def read_msgs(fd, timeout):
    end = time.time() + timeout
    out = []
    while time.time() < end:
        r, _, _ = select.select([fd], [], [], 0.05)
        if r:
            try:
                buf.extend(os.read(fd, 4096))
            except (BlockingIOError, OSError):
                pass
        while buf:
            i = next((k for k, b in enumerate(buf) if b in (0xFD, 0xFE)), -1)
            if i < 0:
                buf.clear()
                break
            del buf[:i]
            v2 = buf[0] == 0xFD
            hl = 10 if v2 else 6
            if len(buf) < hl:
                break
            plen = buf[1]
            total = hl + plen + 2 + (13 if v2 and buf[2] & 1 else 0)
            if len(buf) < total:
                break
            msgid = (buf[7] | buf[8] << 8 | buf[9] << 16) if v2 else buf[5]
            if msgid in EXTRA:
                c = crc16(bytes([EXTRA[msgid]]), crc16(bytes(buf[1:hl + plen])))
                if c != struct.unpack('<H', bytes(buf[hl + plen:hl + plen + 2]))[0]:
                    del buf[:1]
                    continue
                out.append((msgid, bytes(buf[hl:hl + plen]).ljust(LEN[msgid], b'\0')))
            del buf[:total]
    return out


def show(msgs, outputs=False):
    for m, p in msgs:
        if m == 253:
            print('STATUSTEXT', p[1:51].split(b'\0')[0].decode(errors='replace'))
        elif m == 77:
            cmd, res = struct.unpack('<HB', p[:3])
            print(f'COMMAND_ACK {cmd}: {res} (0 — принято, 4 — отказ)')
        elif m == 36 and outputs:
            s = struct.unpack('<I8HB', p[:21])
            print('MAIN1..8:', ' '.join(str(v) for v in s[1:9]))


def param(fd, name):
    for _ in range(4):
        send(fd, 20, struct.pack('<hBB16s', -1, 1, 1, name.encode()), 214)
        for m, p in read_msgs(fd, 0.8):
            if m == 22:
                v, cnt, idx, pid, ptype = struct.unpack('<fHH16sB', p[:25])
                if pid.split(b'\0')[0].decode(errors='replace') == name:
                    return v, ptype
    return None


def log_list(fd):
    entries = {}
    for _ in range(4):
        send(fd, 117, struct.pack('<HHBB', 0, 0xFFFF, 1, 1), 128)
        for m, p in read_msgs(fd, 1.5):
            if m == 118:
                utc, size, num, count, last = struct.unpack('<IIHHH', p[:14])
                entries[num] = (size, utc, count)
        if entries and len(entries) >= max(e[2] for e in entries.values()):
            break
    return entries


def log_get(fd, num, path, tail=0):
    size = log_list(fd).get(num, (0, 0, 0))[0]
    if not size:
        sys.exit(f'журнала {num} нет или он пустой')
    data = bytearray(size)
    todo = set(range(0, size, 90))
    head = 90 * 700
    if tail and size > head + tail:
        # Качаются начало файла, там описаны форматы записей, и последние tail байт.
        cut = (size - tail) // 90 * 90
        todo = set(range(0, head, 90)) | set(range(cut, size, 90))
    else:
        cut = head = 0
    start = shown = time.time()
    while todo:
        # Запросить первый недостающий кусок целиком.
        first = last = min(todo)
        while last + 90 in todo:
            last += 90
        send(fd, 119, struct.pack('<IIHBB', first, min(last + 90, size) - first, num, 1, 1), 116)
        before = len(todo)
        quiet = time.time()
        while todo and time.time() - quiet < 1.0:
            for m, p in read_msgs(fd, 0.2):
                if m == 253:
                    show([(m, p)])
                if m == 120:
                    ofs, lid, cnt = struct.unpack('<IHB', p[:7])
                    if lid == num and ofs in todo and cnt:
                        data[ofs:ofs + cnt] = p[7:7 + cnt]
                        todo.discard(ofs)
                        quiet = time.time()
            if time.time() - shown > 5:
                shown = time.time()
                print(f'осталось {len(todo) * 90 // 1024} КБ, {shown - start:.0f} с', flush=True)
        if len(todo) == before:
            sys.exit('Pixhawk не отдаёт журнал (вооружён?)')
    send(fd, 122, struct.pack('<BB', 1, 1), 203)
    with open(path, 'wb') as f:
        f.write(data[:head] + data[cut:size] if cut else data[:size])
    print(f'{path}: {size} байт за {time.time() - start:.0f} с')


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    fd = open_port()
    msgs = read_msgs(fd, 2.0)
    hb = [p for m, p in msgs if m == 0]
    if hb:
        cm, typ, ap, bm, st, mv = struct.unpack('<IBBBBB', hb[-1][:9])
        print(f'HEARTBEAT: mode={cm} armed={bool(bm & 128)} status={st}')
    else:
        print('нет HEARTBEAT')
    what = sys.argv[1]
    if what == 'status':
        show(read_msgs(fd, 3.0))
    elif what == 'disarm':
        command(fd, 400, 0.0)
        show(read_msgs(fd, 1.5))
    elif what == 'reboot':
        # Обычную перезагрузку Pixhawk может отклонить. Число 20190226 заставляет выполнить её.
        if hb and hb[-1][6] & 128:
            sys.exit('вооружён — перезагрузку не делаю')
        command(fd, 246, 1.0, 0.0, 0.0, 0.0, 0.0, 20190226.0)
        show(read_msgs(fd, 1.0))
    elif what == 'logs':
        for num, (size, utc, _) in sorted(log_list(fd).items()):
            when = time.strftime('%d.%m %H:%M', time.localtime(utc)) if utc else 'без времени'
            print(f'{num:4d} {size:10d} байт  {when}')
    elif what == 'log':
        log_get(fd, int(sys.argv[2]), sys.argv[3],
                int(float(sys.argv[4]) * 1e6) if len(sys.argv) > 4 else 0)
    elif what == 'get':
        for name in sys.argv[2:]:
            r = param(fd, name)
            print(f'{name:18s} {"нет такого параметра" if r is None else r[0]}')
    elif what == 'set':
        for kv in sys.argv[2:]:
            name, value = kv.split('=')
            cur = param(fd, name)
            if cur is None:
                print(f'{name:18s} нет такого параметра')
                continue
            send(fd, 23, struct.pack('<fBB16sB', float(value), 1, 1, name.encode(), cur[1]), 168)
            new = param(fd, name)
            print(f'{name:18s} {cur[0]} -> {new[0] if new else "?"}')
    elif what == 'outputs':
        # Просим присылать выходы 5 раз в секунду.
        command(fd, 511, 36.0, 200000.0)
        show(read_msgs(fd, float(sys.argv[2]) if len(sys.argv) > 2 else 10.0), outputs=True)
    elif what == 'motortest':
        # Тип 0 — проценты, с учётом реле и MOT_THR_MAX. Pixhawk может потребовать для него
        # калибровку пульта. Тип 1 — прямой ШИМ без этой проверки: 1000 — это 0 %, 1900 — 90 %.
        kind = sys.argv[2] if len(sys.argv) > 2 else 'pct'
        if kind == 'pwm':
            ttype, value = 1.0, float(sys.argv[3]) if len(sys.argv) > 3 else 1350.0
        else:
            ttype, value = 0.0, float(sys.argv[3]) if len(sys.argv) > 3 else 30.0
        command(fd, 511, 36.0, 200000.0)
        # Номера моторов в Rover: 3 — левый, 4 — правый.
        for motor, name in ((3, 'левый'), (4, 'правый')):
            print(f'--- {name} мотор, {kind} {value:.0f} на 2 с')
            command(fd, 209, float(motor), ttype, value, 2.0, 1.0)
            show(read_msgs(fd, 3.0), outputs=True)
    else:
        sys.exit(__doc__)
    os.close(fd)


if __name__ == '__main__':
    main()
