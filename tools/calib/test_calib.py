import os
import sqlite3
import struct
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check  # noqa: E402, I100
import fit  # noqa: E402
import frames  # noqa: E402
import labels  # noqa: E402
import recolor  # noqa: E402
import stack  # noqa: E402


def cdr_string(text, pos):
    data = text.encode() + b'\0'
    pad = b'\0' * ((-pos) % 4)
    return pad + struct.pack('<I', len(data)) + data


def image_message(bgr, encoding='rgb8', stamp=(12, 500000000), pad=0):
    """Собрать sensor_msgs/Image в таком же виде, как в записи ros2 bag."""
    height, width = bgr.shape[:2]
    pixels = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if encoding == 'rgb8' else bgr
    step = width * 3 + pad
    rows = np.zeros((height, step), np.uint8)
    rows[:, :width * 3] = pixels.reshape(height, -1)
    body = struct.pack('<iI', *stamp)
    body += cdr_string('camera_link', len(body))
    body += b'\0' * ((-len(body)) % 4) + struct.pack('<II', height, width)
    body += cdr_string(encoding, len(body))
    body += b'\0'  # is_bigendian
    body += b'\0' * ((-len(body)) % 4) + struct.pack('<I', step)
    body += struct.pack('<I', rows.size) + rows.tobytes()
    return b'\0\x01\0\0' + body


def random_image(seed=0, size=(48, 64)):
    return np.random.default_rng(seed).integers(0, 256, size + (3,), dtype=np.uint8)


@pytest.mark.parametrize('encoding, pad', [('rgb8', 0), ('bgr8', 4)])
def test_image_cdr_roundtrip(encoding, pad):
    bgr = random_image()
    image, stamp, enc = frames.decode_image(image_message(bgr, encoding, pad=pad))
    assert enc == encoding and stamp == pytest.approx(12.5)
    assert np.array_equal(image, bgr)


def write_db3(path, messages, topic='/camera/image_raw'):
    db = sqlite3.connect(path)
    db.execute('CREATE TABLE topics(id INTEGER PRIMARY KEY, name TEXT, type TEXT, '
               'serialization_format TEXT, offered_qos_profiles TEXT)')
    db.execute('CREATE TABLE messages(id INTEGER PRIMARY KEY, topic_id INTEGER, '
               'timestamp INTEGER, data BLOB)')
    db.execute('INSERT INTO topics VALUES (1, ?, ?, "cdr", "")', (topic, frames.IMAGE))
    db.execute('INSERT INTO topics VALUES (2, "/odom", "nav_msgs/msg/Odometry", "cdr", "")')
    for i, data in enumerate(messages):
        db.execute('INSERT INTO messages VALUES (?, 1, ?, ?)', (i + 1, i * 66_000_000, data))
    db.commit()
    db.close()


def test_extract_frames_from_sqlite_bag(tmp_path):
    bag = tmp_path / '101500_start_light'
    bag.mkdir()
    images = [random_image(i) for i in range(6)]
    write_db3(str(bag / 'x_0.db3'), [image_message(im, stamp=(i, 0))
                                     for i, im in enumerate(images)])
    assert frames.is_bag(str(bag))
    assert frames.pick_topic(frames.bag_topics(str(bag))) == '/camera/image_raw'
    out = tmp_path / 'frames'
    assert frames.extract([str(bag)], str(out), every=2) == 3
    got = sorted(n for n in os.listdir(out) if n.endswith('.png'))
    assert got == ['101500_start_light_00000.png', '101500_start_light_00002.png',
                   '101500_start_light_00004.png']
    assert np.array_equal(cv2.imread(str(out / got[1])), images[2])
    listed = list(frames.folder_frames(str(out)))
    assert [stamp for _, stamp, _ in listed] == [0.0, 2.0, 4.0]


def test_place_from_frame_name():
    assert check.place('101500_start_light_00004.png') == 'start_light'
    assert check.place('finish_a.png') == 'finish_a'


def test_red_range_wraps_around_zero():
    assert fit.red_range(np.array([175, 178, 2, 4] * 10), 2) == [0, 6, 173, 179]
    assert fit.red_range(np.array([5, 6, 7] * 10), 1) == [4, 8]


def test_labels_roundtrip(tmp_path):
    boxes = {}
    labels.add(boxes, 'a.png', 'lane_yellow', [30, 40, 10, 20])
    labels.add(boxes, 'a.png', 'light_red', [1, 1, 1, 5])  # пустая рамка не добавляется
    path = tmp_path / 'labels.yaml'
    labels.save(str(path), boxes, str(tmp_path / 'frames'))
    loaded, folder = labels.load(str(path))
    assert loaded == {'a.png': {'lane_yellow': [[10, 20, 30, 40]]}}
    assert folder == str(tmp_path / 'frames')


def hsv_patch(h, s, v, size=(40, 60), noise=6, seed=0):
    rng = np.random.default_rng(seed)
    hsv = np.empty(size + (3,), np.float32)
    hsv[..., 0], hsv[..., 1], hsv[..., 2] = h, s, v
    hsv += rng.normal(0, noise, hsv.shape) * np.array([0.3, 1, 1])
    hsv = np.clip(hsv, 0, (179, 255, 255)).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def test_fit_separates_real_track_colors(tmp_path):
    """На цветах настоящей трассы пороги берутся с запасом, а фон в них не попадает."""
    colors = {'lane_yellow': (21, 157, 230), 'lane_white': (12, 48, 206),
              'finish_zone': (74, 90, 68), 'parking_blue': (109, 126, 150),
              'island_floor': (75, 6, 198), 'asphalt': (107, 46, 94),
              'brake_zone': (17, 150, 78), 'boom_red': (2, 200, 160)}
    image = np.zeros((480, 640, 3), np.uint8)
    boxes = {}
    for i, (name, color) in enumerate(colors.items()):
        x, y = 70 * i, 250
        image[y:y + 40, x:x + 60] = hsv_patch(*color, seed=i)
        boxes.setdefault('f.png', {})[name] = [[x + 2, y + 2, x + 58, y + 38]]
    # Светофор справа, у красной лампы пересвечен центр.
    cv2.circle(image, (520, 120), 5, (60, 60, 250), -1)
    cv2.circle(image, (520, 120), 2, (240, 240, 255), -1)
    boxes['f.png']['light_red'] = [[513, 113, 528, 128]]
    folder = tmp_path / 'frames'
    folder.mkdir()
    cv2.imwrite(str(folder / 'f.png'), image)
    path = tmp_path / 'labels.yaml'
    labels.save(str(path), boxes, str(folder))
    text, report, new = fit.run(str(path), str(tmp_path / 'out'))
    assert os.path.exists(tmp_path / 'out' / 'masks' / 'f.jpg')
    assert 'НЕ РАЗДЕЛЯЕТСЯ' not in '\n'.join(report)
    # Готовый файл загружается поверх robocar.yaml.
    cfg = stack.configs([stack.DEFAULT_CONFIG, str(tmp_path / 'out' / 'calib.yaml')])
    lane, fin, park = cfg['lane'], cfg['finish'], cfg['parking']
    assert lane.white_lower[2] <= 206 - 10 and lane.yellow_lower[2] > 78  # не тормозная зона
    assert fin.zone_lower[0] <= 74 <= fin.zone_upper[0] and fin.zone_lower[2] <= 60
    assert fin.zone_upper[0] < 107 or fin.zone_lower[1] > 46  # не асфальт
    assert park.blue_lower[1] > 46 + 5  # асфальт не сойдёт за клетку
    assert cfg['light'].roi[0] > 0.5 and cfg['light'].red_hue[0] == 0
    # С новыми порогами детектор видит лампу справа.
    res, lamps = check.run_frame(image, cfg)
    assert [lamp.color for lamp in lamps] == ['red']


def test_recolor_makes_teal_zone_dark_green():
    sim = np.zeros((480, 640, 3), np.uint8)
    sim[:] = cv2.cvtColor(np.uint8([[[106, 36, 105]]]), cv2.COLOR_HSV2BGR)[0, 0]
    sim[300:] = cv2.cvtColor(np.uint8([[[86, 193, 140]]]), cv2.COLOR_HSV2BGR)[0, 0]
    real = cv2.cvtColor(recolor.recolor(sim, windows=False, noise=0), cv2.COLOR_BGR2HSV)
    assert abs(int(real[400, 320, 0]) - 74) <= 2 and abs(int(real[400, 320, 2]) - 68) <= 3
    assert abs(int(real[250, 320, 0]) - 107) <= 2


def test_interactive_labeling_window(tmp_path, monkeypatch):
    """Проверка окна разметки без экрана. Нажатия и движения мыши подставляются."""
    folder = tmp_path / 'frames'
    folder.mkdir()
    for name in ('a.png', 'b.png'):
        cv2.imwrite(str(folder / name), random_image(size=(120, 160)))
    hooks = {}
    for fn in ('namedWindow', 'imshow', 'destroyAllWindows'):
        monkeypatch.setattr(cv2, fn, lambda *args: None)
    monkeypatch.setattr(cv2, 'setMouseCallback', lambda name, cb: hooks.setdefault('cb', cb))
    # Окно увеличено в 2 раза, поэтому координаты мыши делятся на 2.
    script = iter([('key', '1'), ('drag', (10, 10, 40, 30)), ('key', 'n'), ('key', 'y'),
                   ('drag', (100, 60, 60, 40)), ('drag', (0, 0, 20, 20)), ('key', 'u'),
                   ('key', 'q')])

    def wait_key(delay):
        kind, value = next(script)
        if kind == 'key':
            return ord(value)
        x0, y0, x1, y1 = value
        hooks['cb'](cv2.EVENT_LBUTTONDOWN, x0, y0, 0, None)
        hooks['cb'](cv2.EVENT_MOUSEMOVE, x1, y1, 0, None)
        hooks['cb'](cv2.EVENT_LBUTTONUP, x1, y1, 0, None)
        return 255

    monkeypatch.setattr(cv2, 'waitKey', wait_key)
    path = tmp_path / 'labels.yaml'
    labels.interactive(str(folder), str(path), 2.0)
    loaded, where = labels.load(str(path))
    assert where == str(folder)
    assert loaded == {'a.png': {'light_red': [[5, 5, 20, 15]]},
                      'b.png': {'lane_yellow': [[30, 20, 50, 30]]}}
