"""Разметка кадров: обвести на них мышью ленты, лампы, клетки и сохранить рамки в YAML.

    python3 tools/calib/labels.py ~/calib/frames --labels ~/calib/labels.yaml
"""

import argparse
import os

import cv2
import numpy as np
import yaml

# Класс: (клавиша, цвет рамки BGR, что обводить). Подписи латиницей, кириллицы в шрифте OpenCV
# нет.
CLASSES = {
    'lane_yellow': ('y', (0, 220, 255), 'yellow lane tape'),
    'lane_white': ('w', (255, 255, 255), 'white lane tape'),
    'stop_line': ('l', (200, 200, 255), 'white stop line at the gate'),
    'checker_white': ('c', (255, 200, 255), 'white squares of the start/finish stripe'),
    'island_floor': ('i', (180, 180, 180), 'light floor of the island between lanes'),
    'parking_blue': ('b', (255, 80, 0), 'blue parking cells'),
    'finish_zone': ('z', (60, 160, 0), 'run-up zone after the start (dark green)'),
    'boom_red': ('r', (0, 0, 200), 'red stripes of the gate boom'),
    'light_red': ('1', (0, 0, 255), 'lit RED lamp (tight box)'),
    'light_yellow': ('2', (0, 255, 255), 'lit YELLOW lamp (tight box)'),
    'light_green': ('3', (0, 255, 0), 'lit GREEN lamp (tight box)'),
    'asphalt': ('a', (90, 60, 40), 'background: lane asphalt'),
    'brake_zone': ('t', (0, 80, 140), 'background: brake zone'),
    'glare': ('g', (255, 255, 0), 'background: glare on asphalt'),
    'background': ('x', (128, 0, 128), 'background: walls, windows, people, carpet'),
}
KEYS = {key: name for name, (key, _, _) in CLASSES.items()}


def load(path):
    """Прочитать разметку {кадр: {класс: [[x0, y0, x1, y1], ...]}} и папку с кадрами."""
    if not os.path.exists(path):
        return {}, None
    with open(path, encoding='utf-8') as f:
        data = yaml.safe_load(f) or {}
    folder = data.get('frames')
    if folder and not os.path.isabs(folder):
        folder = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(path)), folder))
    boxes = {}
    for frame, classes in (data.get('labels') or {}).items():
        for name, rects in (classes or {}).items():
            if name not in CLASSES:
                raise ValueError(f'{path}: неизвестный класс {name} у {frame}')
            for rect in rects:
                add(boxes, frame, name, rect)
    return boxes, folder


def add(boxes, frame, name, rect):
    x0, y0, x1, y1 = (int(round(v)) for v in rect)
    rect = [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)]
    if rect[2] > rect[0] and rect[3] > rect[1]:
        boxes.setdefault(frame, {}).setdefault(name, []).append(rect)
    return rect


def save(path, boxes, folder):
    rel = os.path.relpath(folder, os.path.dirname(os.path.abspath(path)))
    lines = ['# рамки [x0, y0, x1, y1] в пикселях кадра; классы — tools/calib/labels.py',
             f'frames: {rel}', 'labels:']
    for frame in sorted(boxes):
        classes = {k: v for k, v in boxes[frame].items() if v}
        if not classes:
            continue
        lines.append(f'  {frame}:')
        for name in sorted(classes):
            rects = ', '.join(f'[{", ".join(str(v) for v in r)}]' for r in classes[name])
            lines.append(f'    {name}: [{rects}]')
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')


def pixels(image, rects):
    """Собрать пиксели из всех рамок в один массив (N, 3)."""
    parts = [image[max(0, y0):y1, max(0, x0):x1].reshape(-1, 3) for x0, y0, x1, y1 in rects]
    return np.concatenate(parts) if parts else np.zeros((0, 3), np.uint8)


def draw(image, classes, scale=1.0, thickness=1):
    out = image.copy()
    for name, rects in classes.items():
        color = CLASSES[name][1]
        for x0, y0, x1, y1 in rects:
            p0 = (int(x0 * scale), int(y0 * scale))
            p1 = (int(x1 * scale) - 1, int(y1 * scale) - 1)
            cv2.rectangle(out, p0, p1, color, thickness)
            cv2.putText(out, name, (p0[0], max(10, p0[1] - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                        color, 1, cv2.LINE_AA)
    return out


HELP = ['mouse: box of the current class, u: undo last box on this frame',
        'n / space: next frame, p: previous, s: save, q: save and quit']


def legend(current):
    rows = [f'{key}  {name}: {text}' + ('   <==' if name == current else '')
            for name, (key, _, text) in CLASSES.items()]
    height = 18 * (len(rows) + len(HELP) + 1)
    panel = np.zeros((height, 560, 3), np.uint8)
    for i, text in enumerate(HELP + [''] + rows):
        color = (0, 255, 255) if text.endswith('<==') else (220, 220, 220)
        cv2.putText(panel, text, (6, 14 + 18 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1,
                    cv2.LINE_AA)
    return panel


def interactive(folder, path, scale):
    """Показывать кадры по очереди. Рамки рисуются мышью, класс выбирается клавишей."""
    boxes, _ = load(path)
    names = sorted(n for n in os.listdir(folder)
                   if n.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')))
    if not names:
        raise SystemExit(f'в {folder} нет кадров')
    state = {'i': 0, 'class': 'lane_yellow', 'drag': None, 'now': None}
    history = []

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            state['drag'] = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and state['drag'] is not None:
            state['now'] = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and state['drag'] is not None:
            (x0, y0), state['drag'], state['now'] = state['drag'], None, None
            rect = add(boxes, names[state['i']], state['class'],
                       [x0 / scale, y0 / scale, x / scale, y / scale])
            if rect[2] > rect[0] and rect[3] > rect[1]:
                history.append((names[state['i']], state['class']))

    cv2.namedWindow('frame')
    cv2.setMouseCallback('frame', on_mouse)
    cv2.namedWindow('classes')
    while True:
        name = names[state['i']]
        image = cv2.imread(os.path.join(folder, name))
        view = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
        view = draw(view, boxes.get(name, {}), scale)
        if state['drag'] and state['now']:
            cv2.rectangle(view, state['drag'], state['now'], CLASSES[state['class']][1], 1)
        cv2.putText(view, f'{state["i"] + 1}/{len(names)} {name}', (6, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.imshow('frame', view)
        cv2.imshow('classes', legend(state['class']))
        key = cv2.waitKey(30) & 0xFF
        if key == 255:
            continue
        char = chr(key)
        if char in KEYS:
            state['class'] = KEYS[char]
        elif char in ('n', ' '):
            state['i'] = min(state['i'] + 1, len(names) - 1)
        elif char == 'p':
            state['i'] = max(state['i'] - 1, 0)
        elif char == 'u':
            mine = [k for k, (frame, _) in enumerate(history) if frame == name]
            if mine:
                frame, label = history.pop(mine[-1])
                boxes[frame][label].pop()
        elif char == 's':
            save(path, boxes, folder)
            print(f'сохранено: {path}')
        elif char == 'q' or key == 27:
            save(path, boxes, folder)
            print(f'сохранено: {path}')
            break
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('frames', help='папка кадров (frames.py --out)')
    parser.add_argument('--labels', required=True, help='файл разметки YAML')
    parser.add_argument('--scale', type=float, default=1.5, help='увеличение окна')
    args = parser.parse_args()
    interactive(args.frames, args.labels, args.scale)


if __name__ == '__main__':
    main()
