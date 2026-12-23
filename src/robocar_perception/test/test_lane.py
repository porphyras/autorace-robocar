from dataclasses import replace

import cv2
import numpy as np
import pytest
from robocar_perception.lane import detect, DetectorConfig, projection

# Камера robocar, полоса 65 см, ленты ищем по контрасту.
CFG = replace(DetectorConfig(), camera_height=0.103, camera_hfov=2.0071286, min_width_m=0.30,
              max_width_m=0.95, lane_width_m=0.60, single_line=True, masks='contrast')
# Цвета с настоящего баннера, BGR.
ASPHALT, WHITE, YELLOW = (94, 85, 77), (167, 183, 206), (88, 190, 230)
ISLAND, OUTLINE = (198, 198, 193), (45, 38, 34)
# Пол рисуем видом сверху с шагом 2 мм: 1.5 м вперёд от камеры и по 1.2 м в стороны.
STEP, AHEAD, HALF = 0.002, 1.5, 1.2


def floor():
    return np.full((int(AHEAD / STEP), int(2 * HALF / STEP), 3), ASPHALT, np.uint8)


def box(ahead, right):
    """Перевести прямоугольник на полу (метры от камеры) в срезы картинки."""
    rows = slice(int(ahead[0] / STEP), int(ahead[1] / STEP))
    return rows, slice(int((right[0] + HALF) / STEP), int((right[1] + HALF) / STEP))


def tape(ground, color, right, ahead=(0.0, AHEAD), width=0.03):
    ground[box(ahead, (right - width / 2, right + width / 2))] = color


def lane(ground):
    """Нарисовать жёлтую ленту слева и белую справа, робот посередине полосы 65 см."""
    tape(ground, YELLOW, -0.34)
    tape(ground, WHITE, 0.34)
    return ground


def shine(ground, ahead, right, level):
    """Нарисовать блик: прибавить level ко всем каналам прямоугольника."""
    area = box(ahead, right)
    ground[area] = np.clip(ground[area].astype(int) + level, 0, 255)


def view(ground, cfg=CFG, gain=1.0, balance=(1.0, 1.0, 1.0)):
    """Кадр камеры 640x480: пол в перспективе, выше горизонта синяя стена."""
    corners = np.float32([[0.2, -0.5], [0.2, 0.5], [1.0, 0.5], [1.0, -0.5]])
    source = np.float32([[(r + HALF) / STEP, a / STEP] for a, r in corners])
    target = np.float32([projection(640, 480, np.hypot(a, r), np.arctan2(r, a), cfg)
                         for a, r in corners])
    image = cv2.warpPerspective(ground, cv2.getPerspectiveTransform(source, target),
                                (640, 480), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=(110, 78, 43))
    scaled = image.astype(float) * gain * np.array(balance[::-1])
    return np.clip(scaled, 0, 255).astype(np.uint8)


def pixel(ahead, right, cfg=CFG):
    x, y = projection(640, 480, np.hypot(ahead, right), np.arctan2(right, ahead), cfg)
    return int(round(y)), int(round(x))


@pytest.mark.parametrize('gain', [1.0, 0.45, 1.2])
def test_lane_is_found_at_any_brightness(gain):
    image = view(lane(floor()), gain=gain)
    road = detect(image, CFG)
    assert road.mode == 'pair' and abs(road.error) < 0.03
    assert len(road.pairs) >= 20
    assert road.white[pixel(0.4, 0.34)] == 255 and road.yellow[pixel(0.4, -0.34)] == 255
    assert road.white[pixel(0.4, 0.0)] == 0 and road.yellow[pixel(0.4, 0.0)] == 0


def test_absolute_thresholds_lose_the_real_white_tape():
    # На настоящей трассе у белой ленты V = 206, а порог HSV в robocar.yaml требует 228.
    hsv = replace(CFG, masks='hsv', yellow_lower=(15, 110, 140), white_lower=(0, 0, 228))
    image = view(lane(floor()))
    assert detect(image, hsv).mode != 'pair'
    assert detect(image, CFG).mode == 'pair'


def test_wide_glare_is_not_a_tape():
    clean = detect(view(lane(floor())), CFG)
    ground = lane(floor())
    # Три блика: внутри полосы, поверх белой ленты и поверх жёлтой.
    shine(ground, (0.30, 0.60), (-0.15, 0.15), 110)
    shine(ground, (0.45, 0.80), (0.20, 0.60), 90)
    shine(ground, (0.25, 0.40), (-0.60, -0.20), 60)
    road = detect(view(ground), CFG)
    assert road.mode == 'pair' and abs(road.error - clean.error) < 0.03
    assert len(road.pairs) >= len(clean.pairs) - 2
    # Внутри пятна масок нет, а ленты под бликом сохранили свой цвет.
    assert road.white[pixel(0.45, 0.0)] == 0 and road.yellow[pixel(0.45, 0.0)] == 0
    assert road.white[pixel(0.60, 0.34)] == 255 and road.yellow[pixel(0.60, 0.34)] == 0
    assert road.yellow[pixel(0.32, -0.34)] == 255 and road.white[pixel(0.32, -0.34)] == 0


def test_glare_brighter_than_tape_does_not_move_the_lane():
    ground = lane(floor())
    # Такой яркий блик засвечивает асфальт, и лента под ним пропадает. Главное, чтобы она не
    # нашлась в другом месте.
    shine(ground, (0.30, 0.50), (-0.10, 0.50), 200)
    road = detect(view(ground), CFG)
    assert road.error is not None and abs(road.error) < 0.06


def test_thin_fold_is_ignored():
    clean = detect(view(lane(floor())), CFG)
    ground = lane(floor())
    # Складка баннера: яркая линия 8 мм наискось через полосу.
    for i in range(150):
        shine(ground, (0.25 + i * STEP, 0.25 + (i + 1) * STEP),
              (-0.15 + i * STEP, -0.142 + i * STEP), 90)
    road = detect(view(ground), CFG)
    assert road.mode == 'pair' and abs(road.error - clean.error) < 0.02
    assert road.white[pixel(0.40, 0.004)] == 0


def island(ground, outline):
    """Нарисовать светлое поле за белой лентой и тёмную обводку между ними."""
    ground[box((0.0, AHEAD), (0.355, 0.355 + outline))] = OUTLINE
    ground[box((0.0, AHEAD), (0.355 + outline, HALF))] = ISLAND
    return ground


def test_white_tape_next_to_light_field():
    clean = detect(view(lane(floor())), CFG)
    # Обводка 10 мм видна, поэтому лента находится отдельно от поля.
    road = detect(view(island(lane(floor()), 0.010)), CFG)
    assert road.mode == 'pair' and abs(road.error - clean.error) < 0.03
    assert road.white[pixel(0.4, 0.34)] == 255
    # Само поле слишком широкое и лентой не считается.
    assert road.white[pixel(0.6, 0.70)] == 0
    # Обводки нет, и лента слилась с полем. От неё осталась кромка (128), а с кромки цепочка не
    # начинается, поэтому ведём по жёлтой ленте.
    merged = detect(view(island(lane(floor()), 0.0)), CFG)
    assert merged.white[pixel(0.4, 0.34)] == 128
    assert merged.mode == 'left' and abs(merged.error - clean.error) < 0.10


def test_edge_continues_a_tape_but_does_not_start_one():
    ground = lane(floor())
    # Обводка видна только рядом с роботом, дальше лента сливается с полем.
    island(ground, 0.0)
    ground[box((0.0, 0.45), (0.355, 0.365))] = OUTLINE
    road = detect(view(ground), CFG)
    full = detect(view(lane(floor())), CFG)
    assert road.mode == 'pair' and abs(road.error - full.error) < 0.03
    # Дальше цепочка идёт по кромке до конца просмотра.
    assert len(road.pairs) >= len(full.pairs) - 2
    # Если рядом нет ленты, кромка блика — не граница полосы.
    ground = floor()
    tape(ground, YELLOW, -0.34)
    shine(ground, (0.0, AHEAD), (0.20, 0.90), 100)
    road = detect(view(ground), CFG)
    assert road.mode == 'left'


def test_edge_starts_a_chain_only_where_the_lane_was():
    ground = floor()
    tape(ground, WHITE, 0.34)
    alone = detect(view(ground), CFG)
    assert alone.mode == 'right'
    # Лента слилась с полем по всей длине, и уверенно начать цепочку не с чего.
    island(ground, 0.0)
    image = view(ground)
    assert detect(image, CFG).error is None
    # В прошлом кадре полоса была здесь же, поэтому хватает и кромки.
    kept = detect(image, CFG, hint=alone.angle)
    assert kept.mode == 'right' and abs(kept.error - alone.error) < 0.05
    # Прошлый кадр вёл в другую сторону, и кромка не считается.
    assert detect(image, CFG, hint=alone.angle + 0.3).error is None
    strict = replace(CFG, hint_keep=0.0)
    assert detect(image, strict, hint=alone.angle + 0.02).error is None


def test_warm_light_and_glare_keep_tape_colors():
    # В тёплом свете ламп белая лента желтеет, но остаётся белой.
    road = detect(view(lane(floor()), gain=0.6, balance=(1.08, 1.0, 0.88)), CFG)
    assert road.mode == 'pair' and abs(road.error) < 0.03
    assert road.white[pixel(0.4, 0.34)] == 255 and road.yellow[pixel(0.4, 0.34)] == 0
    # Жёлтая лента под бликом бледнеет, но белой не становится.
    ground = lane(floor())
    shine(ground, (0.0, AHEAD), (-0.60, -0.10), 90)
    road = detect(view(ground), CFG)
    assert road.mode == 'pair' and abs(road.error) < 0.03
    assert road.yellow[pixel(0.4, -0.34)] == 255 and road.white[pixel(0.4, -0.34)] == 0


def test_short_mark_does_not_steal_the_single_line():
    ground = floor()
    tape(ground, WHITE, 0.34, ahead=(0.30, AHEAD))
    alone = detect(view(ground), CFG)
    assert alone.mode == 'right'
    # Белая стрелка в полосе начинается ближе к роботу, чем видна лента.
    tape(ground, WHITE, -0.05, ahead=(0.22, 0.42), width=0.04)
    marked = detect(view(ground), CFG)
    assert marked.mode == 'right' and abs(marked.error - alone.error) < 0.03
    assert len(marked.pairs) == len(alone.pairs)


def test_aim_far_from_the_previous_frame_is_a_lost_lane():
    image = view(lane(floor()))
    # Подсказка не мешает, если цель рядом с прошлой. Если полосы нет, она её не придумывает.
    assert detect(image, CFG, hint=0.3).mode == 'pair'
    assert detect(view(floor()), CFG, hint=0.1).error is None
    # Цель ушла от прошлой больше чем на hint_jump, значит, полоса потеряна.
    assert detect(image, CFG, hint=0.6).error is None
    assert detect(image, replace(CFG, hint_jump=1.0), hint=0.6).mode == 'pair'
    ground = floor()
    tape(ground, WHITE, 0.34, ahead=(0.30, AHEAD))
    alone = detect(view(ground), CFG)
    assert alone.mode == 'right' and alone.angle is not None
    assert detect(view(ground), CFG, hint=alone.angle + 0.6).error is None


def test_glare_on_bluish_asphalt_is_told_from_white_paint():
    tinted = replace(CFG, white_tint=0.06)
    ground = floor()
    tape(ground, WHITE, 0.34, ahead=(0.30, AHEAD))
    alone = detect(view(ground), tinted)
    assert alone.mode == 'right'
    # Полоса блика шириной с ленту: к синеватому асфальту прибавился белый свет.
    shine(ground, (0.0, AHEAD), (0.13, 0.17), 110)
    road = detect(view(ground), tinted)
    assert road.mode == 'right' and abs(road.error - alone.error) < 0.03
    assert road.white[pixel(0.4, 0.15)] != 255 and road.white[pixel(0.4, 0.34)] == 255
    # Белая лента без оттенка и лента под бликом остаются лентой.
    ground = floor()
    tape(ground, YELLOW, -0.34)
    tape(ground, (200, 200, 200), 0.34)
    shine(ground, (0.45, 0.80), (0.20, 0.60), 60)
    road = detect(view(ground), tinted)
    assert road.mode == 'pair' and abs(road.error) < 0.03
    assert road.white[pixel(0.35, 0.34)] == 255 and road.white[pixel(0.60, 0.34)] == 255
    # Тусклый кадр в тёплом свете.
    dim = detect(view(lane(floor()), gain=0.6, balance=(1.08, 1.0, 0.88)), tinted)
    assert dim.mode == 'pair' and dim.white[pixel(0.4, 0.34)] == 255


def test_band_across_the_road_is_not_a_boundary():
    # Полоса поперёк дороги прямо по курсу — это блик или дальний кусок ленты. Рядом с роботом
    # границы нет, и поворачивать по одной этой полосе нельзя.
    ground = floor()
    tape_across = box((0.55, 0.58), (-0.60, 0.60))
    ground[tape_across] = WHITE
    assert detect(view(ground), CFG).error is None
    # Та же полоса вместе с лентой справа от робота — внешняя граница левого поворота.
    tape(ground, WHITE, 0.34, ahead=(0.0, 0.55))
    road = detect(view(ground), CFG)
    assert road.mode == 'right'


def test_contrast_parameters_are_validated():
    CFG.validate()
    for bad in ({'masks': 'auto'}, {'tape_width_m': 0.0}, {'ridge_scale': 1.0},
                {'thin_scale': 1.0}, {'long_scale': 0.5}, {'white_contrast': 0.0},
                {'yellow_relative': 1.0}, {'hint_jump': 0.0}, {'hint_keep': 0.6},
                {'white_tint': 2.0},
                {'white_max_yellow': 0.6, 'yellow_min_yellow': 0.5}):
        with pytest.raises(ValueError):
            replace(CFG, **bad).validate()
