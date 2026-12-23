"""Ручные баланс белого и выдержка USB-камеры через OpenCV."""

# На автоматике цвет лент плавает от света из окон, поэтому обе настройки закрепляем.
# Подбирает их tools/robot/cam_controls.py.
import cv2
import numpy as np

# Так режимы выдержки обозначены в V4L2.
MANUAL_EXPOSURE = 1
AUTO_EXPOSURE = 3


def apply(cap, white_balance=0, exposure=0):
    """
    Закрепить баланс белого (К) и выдержку (в 0.1 мс), 0 — не трогать.

    Возвращает строку для журнала: что камера приняла, а что нет.
    """
    notes = []
    for name, value, mode, manual, prop in (
            ('баланс белого', white_balance, cv2.CAP_PROP_AUTO_WB, 0,
             cv2.CAP_PROP_WB_TEMPERATURE),
            ('выдержка', exposure, cv2.CAP_PROP_AUTO_EXPOSURE, MANUAL_EXPOSURE,
             cv2.CAP_PROP_EXPOSURE)):
        if value <= 0:
            continue
        cap.set(mode, manual)
        cap.set(prop, value)
        got = cap.get(prop)
        if abs(got - value) <= 0.05 * value:
            notes.append(f'{name} {value}')
        else:
            notes.append(f'{name} {value} НЕ ПРИНЯТ, у камеры {got:.0f}')
    return ', '.join(notes)


def automatic(cap):
    """Включить обратно автоматические баланс белого и выдержку."""
    cap.set(cv2.CAP_PROP_AUTO_WB, 1)
    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, AUTO_EXPOSURE)


def floor_colour(image):
    """Цвет пола перед роботом: (синий / красный, яркость)."""
    height, width = image.shape[:2]
    floor = image[int(0.55 * height):int(0.9 * height), width // 4:3 * width // 4]
    blue, _, red = np.median(floor.reshape(-1, 3), axis=0)
    return float(blue) / max(float(red), 1.0), float(np.median(floor.max(axis=2)))


def measure(cap, skip=6, count=5):
    """Пропустить skip кадров и взять медиану floor_colour по следующим count, или None."""
    values = []
    for i in range(skip + count):
        ok, image = cap.read()
        if ok and i >= skip:
            values.append(floor_colour(image))
    return tuple(np.median(values, axis=0)) if values else None


def fit(cap, temperatures, exposures, log=print):
    """Подобрать баланс белого и выдержку, при которых пол такой же, как на автоматике."""
    automatic(cap)
    target = measure(cap, skip=90, count=20)
    if target is None:
        raise RuntimeError('камера не отдаёт кадры')
    log(f'автоматика: синий/красный {target[0]:.3f}, яркость {target[1]:.0f}')
    best = []
    # Сначала подбираем баланс белого, выдержка пока автоматическая. Потом её саму.
    for index, values in enumerate((temperatures, exposures)):
        errors = []
        for value in values:
            note = apply(cap, *((value, 0) if index == 0 else (best[0], value)))
            if 'НЕ ПРИНЯТ' in note:
                continue
            got = measure(cap)
            if got is None:
                continue
            errors.append((abs(got[index] / max(target[index], 1e-3) - 1), value))
            log(f'{note}: синий/красный {got[0]:.3f}, яркость {got[1]:.0f}')
        best.append(min(errors)[1] if errors else 0)
    apply(cap, *best)
    return tuple(best)
