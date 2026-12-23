"""Перевод кадра ROS в массив BGR для распознавания."""

import math

import cv2
import numpy as np


def to_bgr(msg, rows=None):
    """Вернуть кадр rgb8 или bgr8 как массив BGR; rows — взять только столько верхних строк."""
    if msg.encoding not in ('rgb8', 'bgr8'):
        raise ValueError(f'кодировка {msg.encoding} не поддерживается')
    rows = msg.height if rows is None else max(1, min(rows, msg.height))
    data = np.frombuffer(msg.data, np.uint8, count=rows * msg.step)
    image = data.reshape(rows, msg.step)[:, :msg.width * 3].reshape(rows, msg.width, 3)
    # Срез [..., ::-1] не подходит: массив получается несмежным, и cv2 считает по нему неверно.
    if msg.encoding == 'rgb8':
        return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    return np.ascontiguousarray(image)


def top_bgr(msg, fraction):
    return to_bgr(msg, int(math.ceil(fraction * msg.height)))
