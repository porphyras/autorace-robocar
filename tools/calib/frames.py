"""Достать кадры камеры из записи bag или из папки с картинками.

    python3 tools/calib/frames.py ~/calib_bags/*/ --out ~/calib/frames --every 5
Записи .db3 читаются без ROS, для mcap нужен rosbag2_py.
"""

import argparse
import csv
import glob
import os
import sqlite3
import struct

import cv2
import numpy as np

IMAGE = 'sensor_msgs/msg/Image'
COMPRESSED = 'sensor_msgs/msg/CompressedImage'
PICTURES = ('.png', '.jpg', '.jpeg', '.bmp')
# Кодировки, которые понимают lane_controller и mission.
STACK_ENCODINGS = ('rgb8', 'bgr8')


class Cdr:
    """Разбирает сообщение ROS в двоичном формате CDR."""

    def __init__(self, data):
        if len(data) < 4 or not data[1] & 1:
            raise ValueError('ожидался CDR little endian')
        self.data = data
        self.pos = 4

    def align(self, size):
        self.pos += (-(self.pos - 4)) % size

    def uint32(self):
        self.align(4)
        value = struct.unpack_from('<I', self.data, self.pos)[0]
        self.pos += 4
        return value

    def int32(self):
        self.align(4)
        value = struct.unpack_from('<i', self.data, self.pos)[0]
        self.pos += 4
        return value

    def uint8(self):
        value = self.data[self.pos]
        self.pos += 1
        return value

    def string(self):
        size = self.uint32()
        text = bytes(self.data[self.pos:self.pos + size]).rstrip(b'\0').decode('utf-8', 'replace')
        self.pos += size
        return text

    def octets(self):
        size = self.uint32()
        chunk = self.data[self.pos:self.pos + size]
        self.pos += size
        return chunk


def header(cdr):
    sec = cdr.int32()
    nanosec = cdr.uint32()
    frame_id = cdr.string()
    return sec + nanosec * 1e-9, frame_id


def decode_image(data):
    """Разобрать sensor_msgs/Image. Вернуть кадр BGR, его время и кодировку."""
    cdr = Cdr(data)
    stamp, _ = header(cdr)
    height, width = cdr.uint32(), cdr.uint32()
    encoding = cdr.string()
    cdr.uint8()  # is_bigendian
    step = cdr.uint32()
    raw = np.frombuffer(cdr.octets(), np.uint8)
    return to_bgr(raw, height, width, step, encoding), stamp, encoding


def to_bgr(raw, height, width, step, encoding):
    enc = encoding.lower()
    rows = raw[:height * step].reshape(height, step)
    if enc in ('rgb8', 'bgr8'):
        image = rows[:, :width * 3].reshape(height, width, 3)
        return cv2.cvtColor(image, cv2.COLOR_RGB2BGR) if enc == 'rgb8' else image.copy()
    if enc in ('rgba8', 'bgra8'):
        image = rows[:, :width * 4].reshape(height, width, 4)
        return cv2.cvtColor(image, cv2.COLOR_RGBA2BGR if enc == 'rgba8' else cv2.COLOR_BGRA2BGR)
    if enc in ('mono8', '8uc1'):
        return cv2.cvtColor(rows[:, :width].copy(), cv2.COLOR_GRAY2BGR)
    if enc in ('yuv422_yuy2', 'yuyv'):
        return cv2.cvtColor(rows[:, :width * 2].reshape(height, width, 2), cv2.COLOR_YUV2BGR_YUY2)
    if enc in ('yuv422', 'uyvy'):
        return cv2.cvtColor(rows[:, :width * 2].reshape(height, width, 2), cv2.COLOR_YUV2BGR_UYVY)
    raise ValueError(f'кодировка {encoding} не поддерживается')


def decode_compressed(data):
    """Разобрать sensor_msgs/CompressedImage. Вернуть кадр BGR, его время и формат."""
    cdr = Cdr(data)
    stamp, _ = header(cdr)
    fmt = cdr.string()
    image = cv2.imdecode(np.frombuffer(cdr.octets(), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f'не удалось распаковать кадр {fmt}')
    return image, stamp, fmt


def bag_topics(path):
    """Какие топики есть в записи: {топик: тип}."""
    files = db3_files(path)
    if files:
        topics = {}
        for name in files:
            with sqlite3.connect(f'file:{name}?mode=ro', uri=True) as db:
                topics.update(db.execute('SELECT name, type FROM topics').fetchall())
        return topics
    reader = open_rosbag2(path)
    return {t.name: t.type for t in reader.get_all_topics_and_types()}


def db3_files(path):
    if os.path.isfile(path) and path.endswith('.db3'):
        return [path]
    return sorted(glob.glob(os.path.join(path, '*.db3')))


def open_rosbag2(path):
    try:
        import rosbag2_py
    except ImportError as exc:
        raise SystemExit(f'{path}: не sqlite3-bag, а для mcap нужен rosbag2_py (ROS 2); '
                         'записывайте с -s sqlite3 (так делает record_track.sh)') from exc
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=path, storage_id=''),
                rosbag2_py.ConverterOptions('', ''))
    return reader


def pick_topic(topics, wanted=None):
    if wanted:
        if wanted not in topics:
            raise SystemExit(f'в bag нет {wanted}; есть: {sorted(topics)}')
        return wanted
    images = [t for t, kind in sorted(topics.items()) if kind == IMAGE]
    images += [t for t, kind in sorted(topics.items()) if kind == COMPRESSED]
    if not images:
        raise SystemExit(f'в bag нет кадров камеры; топики: {sorted(topics)}')
    return images[0]


def bag_messages(path, topic):
    """Сообщения топика по порядку: (время записи, данные)."""
    files = db3_files(path)
    if files:
        for name in files:
            with sqlite3.connect(f'file:{name}?mode=ro', uri=True) as db:
                rows = db.execute('SELECT m.timestamp, m.data FROM messages m JOIN topics t '
                                  'ON m.topic_id = t.id WHERE t.name = ? ORDER BY m.timestamp',
                                  (topic,))
                for stamp, data in rows:
                    yield stamp * 1e-9, data
        return
    import rosbag2_py
    reader = open_rosbag2(path)
    reader.set_filter(rosbag2_py.StorageFilter(topics=[topic]))
    while reader.has_next():
        _, data, stamp = reader.read_next()
        yield stamp * 1e-9, data


def bag_frames(path, topic=None, every=1):
    """Кадры из записи, каждый every-й: (номер, время, BGR, кодировка)."""
    topics = bag_topics(path)
    topic = pick_topic(topics, topic)
    decode = decode_compressed if topics[topic] == COMPRESSED else decode_image
    for i, (recorded, data) in enumerate(bag_messages(path, topic)):
        if i % every:
            continue
        image, stamp, encoding = decode(data)
        yield i, stamp if stamp > 0 else recorded, image, encoding


def folder_frames(path):
    """Кадры из папки: (имя, время, BGR). Время берётся из frames.csv, если он есть."""
    stamps = {}
    table = os.path.join(path, 'frames.csv')
    if os.path.exists(table):
        with open(table, encoding='utf-8') as f:
            stamps = {row['name']: float(row['stamp']) for row in csv.DictReader(f)}
    names = sorted(n for n in os.listdir(path) if n.lower().endswith(PICTURES))
    for i, name in enumerate(names):
        image = cv2.imread(os.path.join(path, name), cv2.IMREAD_COLOR)
        if image is not None:
            yield name, stamps.get(name, i / 15), image


def is_bag(path):
    return bool(db3_files(path)) or os.path.exists(os.path.join(path, 'metadata.yaml')) \
        or path.endswith('.mcap')


def extract(paths, out, topic=None, every=5, limit=0):
    """Сохранить кадры из записей в папку вместе с таблицей frames.csv."""
    os.makedirs(out, exist_ok=True)
    table = os.path.join(out, 'frames.csv')
    rows = []
    if os.path.exists(table):
        with open(table, encoding='utf-8') as f:
            rows = list(csv.DictReader(f))
    names = {row['name'] for row in rows}
    total = 0
    for path in paths:
        bag = os.path.basename(os.path.normpath(path))
        count = 0
        encodings = set()
        for i, stamp, image, encoding in bag_frames(path, topic, every):
            name = f'{bag}_{i:05d}.png'
            cv2.imwrite(os.path.join(out, name), image)
            if name not in names:
                rows.append({'name': name, 'bag': bag, 'index': i, 'stamp': f'{stamp:.3f}',
                             'width': image.shape[1], 'height': image.shape[0],
                             'encoding': encoding})
                names.add(name)
            encodings.add(encoding)
            count += 1
            if limit and count >= limit:
                break
        total += count
        note = ''
        if encodings - set(STACK_ENCODINGS) and not encodings & {'jpeg', 'png'}:
            note = f' — стек понимает только {"/".join(STACK_ENCODINGS)}!'
        print(f'{bag}: {count} кадров, кодировка {", ".join(sorted(encodings))}{note}')
    with open(table, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, ['name', 'bag', 'index', 'stamp', 'width', 'height',
                                    'encoding'])
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: r['name']))
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('bags', nargs='+', help='каталоги bag (или .db3/.mcap)')
    parser.add_argument('--out', help='папка для кадров')
    parser.add_argument('--topic', help='топик камеры (по умолчанию первый Image)')
    parser.add_argument('--every', type=int, default=5, help='брать каждый N-й кадр')
    parser.add_argument('--limit', type=int, default=0, help='не больше N кадров с bag')
    parser.add_argument('--info', action='store_true', help='только показать топики')
    args = parser.parse_args()
    if args.info:
        for path in args.bags:
            print(path)
            for name, kind in sorted(bag_topics(path).items()):
                print(f'  {name}  {kind}')
        return
    if not args.out:
        parser.error('нужен --out (или --info)')
    total = extract(args.bags, args.out, args.topic, max(1, args.every), args.limit)
    print(f'всего {total} кадров в {args.out}')


if __name__ == '__main__':
    main()
