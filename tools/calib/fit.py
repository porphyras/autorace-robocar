"""Подобрать пороги цвета по размеченным кадрам и записать их в yaml.

    python3 tools/calib/fit.py ~/calib/labels.yaml --out ~/calib/fit
"""

import argparse
from dataclasses import replace
import datetime
import math
import os

import cv2
import numpy as np
import stack

import labels as labels_module  # noqa: I100
import preview

# Порог берётся по размеченным пикселям без крайних 2 % и ещё расширяется на этот запас. Если
# при этом в него попадает фон, запас уменьшается по шагам STEPS.
MARGIN = {'h': 5, 's': 30, 'v': 40}
WHITE_MARGIN = {'s': 25, 'v': 35}
STEPS = (1.0, 0.75, 0.5, 0.25, 0.0)
MAX_OVERLAP = 0.01
# Какой фон не должен попадать в порог. Допускается доля пикселей до MAX_OVERLAP.
AVOID = {
    'lane_yellow': ('asphalt', 'brake_zone', 'finish_zone', 'island_floor', 'lane_white'),
    'lane_white': ('asphalt', 'brake_zone', 'finish_zone', 'lane_yellow', 'parking_blue'),
    'stop_line': ('asphalt', 'brake_zone', 'lane_yellow'),
    'checker_white': ('asphalt', 'brake_zone', 'finish_zone', 'lane_yellow'),
    'island_floor': ('asphalt', 'parking_blue', 'finish_zone', 'lane_yellow'),
    'parking_blue': ('asphalt', 'island_floor', 'lane_white'),
    'finish_zone': ('asphalt', 'brake_zone', 'island_floor', 'lane_yellow', 'parking_blue'),
    # Красное на стене и одежде и оранжевые блоки стройки размечаются как background.
    'boom_red': ('asphalt', 'brake_zone', 'lane_yellow', 'background'),
}
# Об этом фоне только предупредить, отделить его по цвету нельзя. Блики такие же белые, как
# лента, на стенах бывает синее и красное, а пол острова почти такой же яркий.
WATCH = ('glare', 'background')
WATCH_WHITE = ('island_floor',)
KIND = {'lane_yellow': 'box', 'parking_blue': 'box', 'finish_zone': 'box',
        'lane_white': 'white', 'stop_line': 'white', 'checker_white': 'white',
        'island_floor': 'white', 'boom_red': 'red'}
LAMPS = ('light_red', 'light_yellow', 'light_green')
UNIFORM = ('asphalt', 'brake_zone')
# Тон светодиода плавает вместе с балансом белого, поэтому запас больше, чем у краски.
LAMP_HUE_MARGIN = 8


def pct(values, q):
    return float(np.percentile(values, q)) if len(values) else 0.0


def clip(value, lo, hi):
    return int(round(min(max(value, lo), hi)))


def red_range(h, margin):
    """Диапазон красного тона. Он лежит вокруг нуля, поэтому может распасться на два."""
    shifted = (h.astype(int) + 90) % 180
    lo = pct(shifted, 2) - margin - 90
    hi = pct(shifted, 98) + margin - 90
    if lo >= 0:
        return [clip(lo, 0, 179), clip(hi, 0, 179)]
    if hi < 0:
        return [clip(lo + 180, 0, 179), clip(hi + 180, 0, 179)]
    return [0, clip(hi, 0, 179), clip(lo + 180, 0, 179), 179]


def fit_one(kind, hsv, m):
    """Порог по пикселям одного класса. m — какую долю запаса добавить."""
    h, s, v = hsv[:, 0], hsv[:, 1], hsv[:, 2]
    if kind == 'box':
        return {'lower': [clip(pct(h, 2) - m * MARGIN['h'], 0, 179),
                          clip(pct(s, 2) - m * MARGIN['s'], 0, 255),
                          clip(pct(v, 2) - m * MARGIN['v'], 0, 255)],
                'upper': [clip(pct(h, 98) + m * MARGIN['h'], 0, 179), 255, 255]}
    if kind == 'white':
        return {'max_s': clip(pct(s, 98) + m * WHITE_MARGIN['s'], 0, 255),
                'min_v': clip(pct(v, 2) - m * WHITE_MARGIN['v'], 0, 255)}
    return {'hue': red_range(h, m * MARGIN['h']),
            'min_s': clip(pct(s, 2) - m * MARGIN['s'], 0, 255),
            'min_v': clip(pct(v, 2) - m * MARGIN['v'], 0, 255)}


def hue_in(h, ranges):
    return preview.hue_in(h, ranges)


def inside(kind, t, hsv):
    """Какие пиксели проходят порог t."""
    h, s, v = hsv[:, 0], hsv[:, 1], hsv[:, 2]
    if kind == 'box':
        lo, hi = t['lower'], t['upper']
        return (h >= lo[0]) & (h <= hi[0]) & (s >= lo[1]) & (s <= hi[1]) & (v >= lo[2]) \
            & (v <= hi[2])
    if kind == 'white':
        return (s <= t['max_s']) & (v >= t['min_v'])
    return hue_in(h, t['hue']) & (s >= t['min_s']) & (v >= t['min_v'])


# Границы, которые можно сужать, если фон всё ещё проходит: (ключ, индекс, шаг).
BOUNDS = {'box': (('lower', 0, 1), ('upper', 0, -1), ('lower', 1, 4), ('lower', 2, 4)),
          'white': (('max_s', None, -3), ('min_v', None, 4)),
          'red': (('min_s', None, 4), ('min_v', None, 4))}
MIN_COVERAGE = 0.85


def moved(t, key, index, step):
    t = {k: list(v) if isinstance(v, list) else v for k, v in t.items()}
    if index is None:
        t[key] = clip(t[key] + step, 0, 255)
    else:
        t[key][index] = clip(t[key][index] + step, 0, 179 if index == 0 else 255)
    return t


def separate(kind, t, hsv, negatives):
    """Сужать порог, пока в него попадает фон."""
    # Каждый раз сдвигается та граница, которая отсекает больше фона и меньше своих пикселей.
    def overlap(th):
        return sum(max(0.0, float(inside(kind, th, px).mean()) - MAX_OVERLAP)
                   for px in negatives)

    for _ in range(80):
        bad = overlap(t)
        if bad <= 0:
            break
        best = None
        for key, index, step in BOUNDS[kind]:
            cand = moved(t, key, index, step)
            gain = bad - overlap(cand)
            loss = float(inside(kind, t, hsv).mean() - inside(kind, cand, hsv).mean())
            if gain > 0 and (best is None or gain / (loss + 1e-3) > best[0]):
                best = (gain / (loss + 1e-3), cand)
        if best is None or inside(kind, best[1], hsv).mean() < MIN_COVERAGE:
            break
        t = best[1]
    return t


def fit_class(name, samples):
    """Найти порог с наибольшим запасом, при котором фон почти не проходит."""
    kind = KIND[name]
    hsv = samples[name]
    watch = WATCH + (WATCH_WHITE if kind == 'white' and name != 'island_floor' else ())
    negatives = [samples[neg] for neg in AVOID[name] if len(samples.get(neg, ()))]
    for m in STEPS:
        t = fit_one(kind, hsv, m)
        if all(inside(kind, t, px).mean() <= MAX_OVERLAP for px in negatives):
            break
    else:
        # Фон проходит даже без запаса, например из-за неточной разметки.
        t = separate(kind, t, hsv, negatives)
    return {'kind': kind, 'threshold': t, 'margin': m, 'pixels': len(hsv),
            'coverage': float(inside(kind, t, hsv).mean()),
            'overlap': {neg: float(inside(kind, t, samples[neg]).mean())
                        for neg in AVOID[name] if len(samples.get(neg, ()))},
            'watch': {neg: float(inside(kind, t, samples[neg]).mean())
                      for neg in watch if len(samples.get(neg, ()))}}


def lamp_pixels(image, rect):
    """Найти в рамке горящую часть лампы. Вернуть её пиксели HSV и площадь."""
    x0, y0, x1, y1 = rect
    patch = cv2.cvtColor(image[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    v = patch[..., 2]
    lit = (v >= max(0.8 * int(v.max()), 60)).astype(np.uint8)
    count, comp, stats, _ = cv2.connectedComponentsWithStats(lit)
    if count < 2:
        return np.zeros((0, 3), np.uint8), 0
    big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return patch[comp == big], int(stats[big, cv2.CC_STAT_AREA])


def fit_lamps(frames, boxes, old, camera):
    """Подобрать параметры светофора по рамкам ламп."""
    # Где горизонт, в долях высоты кадра.
    horizon = 0.5
    lit = {name: [] for name in LAMPS}
    areas, centers = [], []
    for frame, classes in boxes.items():
        image = frames[frame]
        height, width = image.shape[:2]
        horizon = 0.5 - 0.5 * width / height * math.tan(camera.camera_pitch) \
            / math.tan(camera.camera_hfov / 2)
        for name in LAMPS:
            for rect in classes.get(name, ()):
                px, area = lamp_pixels(image, rect)
                if area:
                    lit[name].append(px)
                    areas.append(area * 640 * 480 / (width * height))
                    centers.append(((rect[0] + rect[2]) / 2 / width,
                                    (rect[1] + rect[3]) / 2 / height, rect[3] / height))
    if not areas:
        return None, {}
    allpx = np.concatenate([np.concatenate(v) for v in lit.values() if v])
    # Центр лампы бывает пересвечен до белого, поэтому насыщенность берётся по цветной части.
    colored_all = allpx[allpx[:, 1] >= 40]
    min_value = clip(pct(allpx[:, 2], 5) - 30, 120, 250)
    min_saturation = clip(pct(colored_all[:, 1], 10) - 40 if len(colored_all) else 60, 60, 200)
    params = {'min_value': min_value, 'min_saturation': min_saturation}
    info = {}
    for name in LAMPS:
        if not lit[name]:
            continue
        px = np.concatenate(lit[name])
        colored = px[px[:, 1] >= min_saturation]
        if len(colored) < 3:
            info[name] = 'мало цветных пикселей: лампа пересвечена или рамка не на лампе'
            continue
        key = name.split('_')[1] + '_hue'
        if name == 'light_red':
            params[key] = red_range(colored[:, 0], LAMP_HUE_MARGIN)
        else:
            params[key] = [clip(pct(colored[:, 0], 2) - LAMP_HUE_MARGIN, 0, 179),
                           clip(pct(colored[:, 0], 98) + LAMP_HUE_MARGIN, 0, 179)]
        info[name] = f'{len(lit[name])} рамок, цветных {len(colored)} из {len(px)} пикселей'
    params['min_area'] = round(max(3.0, 0.3 * min(areas)), 1)
    params['max_area'] = round(max(4.0 * max(areas), 3 * params['min_area']), 1)
    cx, cy, low = zip(*centers)
    # Низ области должен быть ниже всех ламп, но не ниже горизонта: там далёкая жёлтая лента.
    bottom = min(max(cy) + 0.12, max(horizon + 0.01, max(low) + 0.02))
    params['roi'] = [round(max(0.0, min(cx) - 0.12), 2), round(max(0.0, min(cy) - 0.12), 2),
                     round(min(1.0, max(cx) + 0.12), 2), round(min(1.0, bottom), 2)]
    # Если тона разных ламп пересекаются, об этом надо сообщить.
    names = ('red_hue', 'yellow_hue', 'green_hue')
    hues = {k: params.get(k, list(getattr(old, k))) for k in names}
    for a, b in ((names[0], names[1]), (names[1], names[2]), (names[0], names[2])):
        sa, sb = set(), set()
        for lo, hi in zip(hues[a][::2], hues[a][1::2]):
            sa.update(range(lo, hi + 1))
        for lo, hi in zip(hues[b][::2], hues[b][1::2]):
            sb.update(range(lo, hi + 1))
        if sa & sb:
            info[f'{a}/{b}'] = f'тона пересекаются: {sorted(sa & sb)}'
    return params, info


def trim(hsv):
    """Убрать из рамки пиксели, которые сильно отличаются от остальных."""
    # Остаются те, что не дальше трёх сигм от медианы. Сигма оценивается по медианному
    # отклонению (MAD), на него выбросы не влияют.
    if len(hsv) < 5:
        return hsv, 1.0
    values = hsv.astype(int)
    med = np.median(values, axis=0)
    dev = np.abs(values - med)
    dev[:, 0] = np.minimum(dev[:, 0], 180 - dev[:, 0])  # тон замкнут в круг
    limit = np.maximum(3 * 1.4826 * np.median(dev, axis=0), (4, 15, 20))
    keep = (dev <= limit).all(axis=1)
    return hsv[keep], float(keep.mean())


def collect(frames, boxes):
    """Собрать пиксели каждого класса со всех кадров и сведения о рамках."""
    parts = {name: [] for name in labels_module.CLASSES}
    info = []
    for frame, classes in boxes.items():
        hsv = cv2.cvtColor(frames[frame], cv2.COLOR_BGR2HSV)
        for name, rects in classes.items():
            for rect in rects:
                px = labels_module.pixels(hsv, [rect])
                # Выбросы убираются только у ровных поверхностей. Лампы, блики и фон пёстрые.
                px, kept = trim(px) if name in KIND or name in UNIFORM else (px, 1.0)
                med = np.median(px, axis=0).astype(int).tolist() if len(px) else None
                info.append({'frame': frame, 'class': name, 'rect': rect, 'median': med,
                             'kept': kept, 'pixels': px, 'odd': False})
    for name in parts:
        mine = [b for b in info if b['class'] == name and b['median'] is not None]
        center = np.median([b['median'] for b in mine], axis=0) if mine else None
        for b in mine:
            d = np.abs(np.array(b['median']) - center)
            d[0] = min(d[0], 180 - d[0])
            b['odd'] = bool(d[0] > 10 or d[1] > 50 or d[2] > 60)
            # Если рамок хотя бы три, непохожая на остальные не учитывается.
            if not (b['odd'] and len(mine) >= 3):
                parts[name].append(b['pixels'])
    samples = {name: np.concatenate(p) if p else np.zeros((0, 3), np.uint8)
               for name, p in parts.items()}
    return samples, info


def odd_boxes(info):
    """Предупреждения о рамках, которые не похожи на другие или обведены неровно."""
    notes = []
    for b in info:
        if b['odd']:
            mine = [x for x in info if x['class'] == b['class'] and x['median'] is not None]
            used = 'не учтена' if len(mine) >= 3 else 'учтена (рамок меньше трёх)'
            notes.append(f'{b["class"]}: рамка {b["rect"]} на {b["frame"]} — HSV {b["median"]}, '
                         f'не похожа на остальные рамки класса, {used}: та ли это поверхность?')
        if b['kept'] < 0.6:
            notes.append(f'{b["class"]}: рамка {b["rect"]} на {b["frame"]} неоднородная, '
                         f'в расчёт пошло {b["kept"] * 100:.0f}% пикселей')
    return notes


def params_from(fits, lamps, old, contrast=None):
    """Перевести пороги в параметры узлов: {(узел, группа): {имя: значение}}."""
    out = {}

    def put(node, group, name, value):
        out.setdefault((node, group), {})[name] = value

    t = fits.get('lane_yellow')
    if t:
        put('lane_controller', '', 'yellow_lower', t['threshold']['lower'])
        put('lane_controller', '', 'yellow_upper', t['threshold']['upper'])
    t = fits.get('lane_white')
    if t:
        put('lane_controller', '', 'white_lower', [0, 0, t['threshold']['min_v']])
        put('lane_controller', '', 'white_upper', [179, t['threshold']['max_s'], 255])
    if lamps:
        for name in ('roi', 'min_value', 'min_saturation', 'red_hue', 'yellow_hue', 'green_hue',
                     'min_area', 'max_area'):
            if name in lamps:
                put('mission', 'light', name, lamps[name])
    t = fits.get('parking_blue')
    if t:
        put('mission', 'parking', 'blue_lower', t['threshold']['lower'])
        put('mission', 'parking', 'blue_upper', t['threshold']['upper'])
    t = fits.get('island_floor')
    if t:
        put('mission', 'parking', 'floor_light',
            [t['threshold']['max_s'], t['threshold']['min_v']])
    t = fits.get('stop_line')
    if t:
        put('mission', 'gate', 'white_min_value', t['threshold']['min_v'])
        put('mission', 'gate', 'white_max_saturation', t['threshold']['max_s'])
    t = fits.get('boom_red')
    if t:
        put('mission', 'gate', 'red_hue', t['threshold']['hue'])
        put('mission', 'gate', 'red_min_saturation', t['threshold']['min_s'])
        put('mission', 'gate', 'red_min_value', t['threshold']['min_v'])
    # Если клетки финиша не размечены, порог берётся от стоп-линии или белой ленты. Клетка
    # сравнивается ещё и со своей строкой, поэтому порог яркости можно сильно опустить на
    # случай тёмного кадра.
    t = fits.get('checker_white') or fits.get('stop_line') or fits.get('lane_white')
    if t:
        put('mission', 'finish', 'white_min_value', clip(0.6 * t['threshold']['min_v'], 60, 200))
        put('mission', 'finish', 'white_max_saturation', t['threshold']['max_s'])
    if contrast is not None:
        put('mission', 'finish', 'min_contrast', contrast)
    t = fits.get('finish_zone')
    if t:
        put('mission', 'finish', 'zone_lower', t['threshold']['lower'])
        put('mission', 'finish', 'zone_upper', t['threshold']['upper'])
    return out


def old_value(cfg, node, group, name):
    if node == 'lane_controller':
        value = getattr(cfg['lane'], name)
    else:
        value = getattr(cfg[group], name)
    return list(value) if isinstance(value, tuple) else value


def yaml_value(value):
    if isinstance(value, bool):
        return 'true' if value else 'false'
    if isinstance(value, float):
        return repr(float(value))
    if isinstance(value, (list, tuple)):
        return '[' + ', '.join(yaml_value(v) for v in value) + ']'
    return str(value)


def fragment(values, cfg, source, frames):
    """Текст yaml с новыми параметрами. Загружается поверх robocar.yaml."""
    stamp = datetime.datetime.now().strftime('%Y-%m-%d %H:%M')
    lines = [f'# пороги цветов по разметке {source} ({frames} кадров), {stamp}',
             '# tools/calib/fit.py; запуск стека с ними поверх robocar.yaml:',
             '#   ros2 launch robocar_bringup robocar_lane.launch.py platform:=robot '
             'calib:=<этот файл>']
    for node in ('lane_controller', 'mission'):
        groups = [g for (n, g) in values if n == node]
        if not groups:
            continue
        lines += [f'{node}:', '  ros__parameters:']
        for group in sorted(groups):
            indent = '    '
            if group:
                lines.append(f'    {group}:')
                indent = '      '
            for name, value in values[(node, group)].items():
                was = yaml_value(old_value(cfg, node, group, name))
                lines.append(f'{indent}{name}: {yaml_value(value)}  # было {was}')
    return '\n'.join(lines) + '\n'


def new_configs(cfg, values):
    """Подставить новые значения в настройки и проверить, что они допустимы."""
    out = dict(cfg)
    for (node, group), items in values.items():
        key = 'lane' if node == 'lane_controller' else group
        conv = {k: tuple(v) if isinstance(v, list) else v for k, v in items.items()}
        out[key] = replace(out[key], **conv)
        out[key].validate()
    return out


def describe(name, fit):
    t = fit['threshold']
    if fit['kind'] == 'box':
        rule = f'HSV {t["lower"]}..{t["upper"]}'
    elif fit['kind'] == 'white':
        rule = f'S <= {t["max_s"]}, V >= {t["min_v"]}'
    else:
        rule = f'H {t["hue"]}, S >= {t["min_s"]}, V >= {t["min_v"]}'
    over = ', '.join(f'{k} {v * 100:.1f}%' for k, v in fit['overlap'].items()) or 'нет разметки'
    watch = ', '.join(f'{k} {v * 100:.1f}%' for k, v in fit['watch'].items())
    text = (f'{name:14s} {rule}; запас {fit["margin"]:.2f}, покрытие {fit["coverage"] * 100:.0f}%'
            f' из {fit["pixels"]} пикс.; фон: {over}')
    if watch:
        text += f'; к сведению: {watch}'
    if any(v > MAX_OVERLAP for v in fit['overlap'].values()):
        text += '  <-- НЕ РАЗДЕЛЯЕТСЯ с фоном даже без запаса'
    return text


def load_frames(folder, names):
    frames = {}
    for name in names:
        image = cv2.imread(os.path.join(folder, name), cv2.IMREAD_COLOR)
        if image is None:
            raise SystemExit(f'нет кадра {os.path.join(folder, name)}')
        frames[name] = image
    return frames


def run(labels_path, out, configs=(stack.DEFAULT_CONFIG,), frames_dir=None, previews=True):
    boxes, folder = labels_module.load(labels_path)
    folder = frames_dir or folder
    if not boxes:
        raise SystemExit(f'{labels_path}: нет разметки')
    frames = load_frames(folder, boxes)
    cfg = stack.configs(configs)
    samples, info = collect(frames, boxes)
    fits = {name: fit_class(name, samples) for name in KIND if len(samples[name])}
    lamps, lamp_info = fit_lamps(frames, boxes, cfg['light'], cfg['finish'])
    # Порог контраста для клеток — треть разницы яркости между белой клеткой и асфальтом.
    contrast = None
    if len(samples['checker_white']) and len(samples['asphalt']):
        contrast = clip(0.3 * (pct(samples['checker_white'][:, 2], 10)
                               - pct(samples['asphalt'][:, 2], 90)), 20, 100)
    values = params_from(fits, lamps, cfg, contrast)
    new = new_configs(cfg, values)
    os.makedirs(out, exist_ok=True)
    text = fragment(values, cfg, labels_path, len(frames))
    with open(os.path.join(out, 'calib.yaml'), 'w', encoding='utf-8') as f:
        f.write(text)
    report = [describe(name, fit) for name, fit in fits.items()]
    if lamps:
        report.append(f'светофор      V >= {lamps["min_value"]}, S >= {lamps["min_saturation"]}, '
                      f'площадь {lamps["min_area"]}..{lamps["max_area"]}, roi {lamps["roi"]}')
        report += [f'  {k}: {v}' for k, v in lamp_info.items()]
    missing = [n for n in list(KIND) + list(LAMPS) if not len(samples[n])]
    if missing:
        report.append('без разметки (пороги прежние): ' + ', '.join(missing))
    report += odd_boxes(info)
    with open(os.path.join(out, 'report.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(report) + '\n')
    if previews:
        folder_out = os.path.join(out, 'masks')
        os.makedirs(folder_out, exist_ok=True)
        for name, image in frames.items():
            tile = preview.mosaic(image, new, boxes.get(name))
            cv2.imwrite(os.path.join(folder_out, os.path.splitext(name)[0] + '.jpg'), tile,
                        [cv2.IMWRITE_JPEG_QUALITY, 88])
    return text, report, new


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('labels', help='файл разметки (labels.py)')
    parser.add_argument('--out', required=True, help='папка результата')
    parser.add_argument('--frames', help='папка кадров (если не та, что в разметке)')
    parser.add_argument('--config', action='append',
                        help='robocar.yaml (по умолчанию из репозитория); можно несколько')
    parser.add_argument('--no-previews', action='store_true')
    args = parser.parse_args()
    text, report, _ = run(args.labels, args.out, args.config or [stack.DEFAULT_CONFIG],
                          args.frames, not args.no_previews)
    print('\n'.join(report))
    print()
    print(text)
    print(f'фрагмент: {os.path.join(args.out, "calib.yaml")}, превью: '
          f'{os.path.join(args.out, "masks")}')


if __name__ == '__main__':
    main()
