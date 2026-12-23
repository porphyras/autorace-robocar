"""Прочитать журнал Pixhawk, файл .BIN из папки APM/LOGS на его карте памяти.

    python3 ap_log.py 00000012.BIN            # сводка: режимы, сообщения, ошибки, моторы
    python3 ap_log.py 00000012.BIN RCOU THR   # все записи выбранных типов

В RCOU лежит ШИМ на моторы: C1 — левый, C3 — правый. Около 1000 тяги нет, выше 1000 есть.
В THR — нужная скорость, измеренная скорость и тяга.
"""
import struct
import sys

HEAD = b'\xa3\x95'
FMT_TYPE = 128
CHARS = {'a': '64s', 'b': 'b', 'B': 'B', 'h': 'h', 'H': 'H', 'i': 'i', 'I': 'I', 'f': 'f',
         'd': 'd', 'n': '4s', 'N': '16s', 'Z': '64s', 'c': 'h', 'C': 'H', 'e': 'i', 'E': 'I',
         'L': 'i', 'M': 'B', 'q': 'q', 'Q': 'Q', 'g': 'e'}
SCALE = {'c': 0.01, 'C': 0.01, 'e': 0.01, 'E': 0.01, 'L': 1e-7}
ROVER_MODES = {0: 'Manual', 1: 'Acro', 3: 'Steering', 4: 'Hold', 5: 'Loiter', 6: 'Follow',
               7: 'Simple', 10: 'Auto', 11: 'RTL', 12: 'SmartRTL', 15: 'Guided', 16: 'Initialising'}


def read(path):
    data = open(path, 'rb').read()
    formats = {FMT_TYPE: ('FMT', 89, 'BBnNZ', ['Type', 'Length', 'Name', 'Format', 'Columns'])}
    pos = 0
    while True:
        pos = data.find(HEAD, pos)
        if pos < 0 or pos + 3 > len(data):
            return
        mtype = data[pos + 2]
        if mtype not in formats:
            pos += 1
            continue
        name, length, fmt, cols = formats[mtype]
        body = data[pos + 3:pos + length]
        if len(body) < length - 3:
            return
        try:
            values = struct.unpack('<' + ''.join(CHARS[c] for c in fmt), body)
        except (struct.error, KeyError):
            pos += 1
            continue
        out = {}
        for col, c, v in zip(cols, fmt, values):
            if isinstance(v, bytes):
                v = v.split(b'\0')[0].decode(errors='replace')
            elif c in SCALE:
                v = v * SCALE[c]
            out[col] = v
        if mtype == FMT_TYPE:
            formats[out['Type']] = (out['Name'], out['Length'], out['Format'],
                                    out['Columns'].split(','))
        else:
            yield name, out
        pos += length


def summary(path):
    rcou = []
    thr = []
    guip = 0
    for name, m in read(path):
        t = m.get('TimeUS', 0) / 1e6
        if name == 'MODE':
            mode = m.get('Mode', m.get('ModeNum'))
            print(f'{t:8.2f} MODE {ROVER_MODES.get(mode, mode)} (причина {m.get("Rsn")})')
        elif name == 'MSG':
            print(f'{t:8.2f} MSG  {m.get("Message")}')
        elif name == 'ERR':
            print(f'{t:8.2f} ERR  подсистема {m.get("Subsys")} код {m.get("ECode")}')
        elif name == 'ARM':
            print(f'{t:8.2f} ARM  {m}')
        elif name == 'EV':
            print(f'{t:8.2f} EV   {m.get("Id")}')
        elif name == 'RCOU':
            rcou.append((t, m.get('C1'), m.get('C2'), m.get('C3'), m.get('C4')))
        elif name == 'THR':
            thr.append((t, m))
        elif name == 'GUIP':
            guip += 1
    if rcou:
        c1 = [r[1] for r in rcou]
        c3 = [r[3] for r in rcou]
        print(f'RCOU: записей {len(rcou)}; MAIN1 (левый) {min(c1)}..{max(c1)}, '
              f'MAIN3 (правый) {min(c3)}..{max(c3)}')
        busy = [r for r in rcou if (r[1] or 0) > 1010 or (r[3] or 0) > 1010]
        for r in busy[:40]:
            print(f'  {r[0]:8.2f} C1={r[1]} C2={r[2]} C3={r[3]} C4={r[4]}')
        if not busy:
            print('  газа на MAIN1/MAIN3 не было ни разу (всё около 1000)')
    if thr:
        nan = [x for x in thr if x[1].get('Speed') != x[1].get('Speed')]
        out = [x[1].get('ThrOut', 0) or 0 for x in thr]
        moving = [x for x in thr if abs(x[1].get('DesSpeed', 0) or 0) > 0.01]
        print(f'THR: записей {len(thr)}; Speed=NaN (нет оценки скорости — газ 0) в {len(nan)}; '
              f'ThrOut {min(out):.2f}..{max(out):.2f}; DesSpeed != 0 в {len(moving)}')
        shown = moving if moving else [x for x in thr if abs(x[1].get('ThrOut', 0) or 0) > 0.01]
        for t, m in shown[:20]:
            print(f'  {t:8.2f} ' + ' '.join(f'{k}={v:.3f}' if isinstance(v, float) else f'{k}={v}'
                                            for k, v in m.items() if k != 'TimeUS'))
    print(f'GUIP (команды Guided): {guip}')


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    if len(sys.argv) == 2:
        summary(sys.argv[1])
        return
    wanted = set(sys.argv[2:])
    for name, m in read(sys.argv[1]):
        if name in wanted:
            print(name, m)


if __name__ == '__main__':
    main()
