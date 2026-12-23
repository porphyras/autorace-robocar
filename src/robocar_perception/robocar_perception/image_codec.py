"""Перевод цветных кадров ROS в массив BGR и обратно; лишние байты в конце строк убираются."""

import cv2
import numpy as np


FORMATS = {
    'rgb8': (3, cv2.COLOR_RGB2BGR),
    'bgr8': (3, None),
    'rgba8': (4, cv2.COLOR_RGBA2BGR),
    'bgra8': (4, cv2.COLOR_BGRA2BGR),
}


def to_bgr(message):
    try:
        channels, conversion = FORMATS[message.encoding.lower()]
    except KeyError as exc:
        raise ValueError(f'unsupported color encoding {message.encoding}') from exc
    row_width = message.width * channels
    if (message.height < 1 or row_width < channels or message.step < row_width
            or len(message.data) != message.height * message.step):
        raise ValueError('invalid image dimensions or stride')
    rows = np.frombuffer(message.data, dtype=np.uint8).reshape(message.height, message.step)
    image = rows[:, :row_width].reshape(message.height, message.width, channels)
    return cv2.cvtColor(image, conversion) if conversion is not None else image


def from_bgr(image, header=None):
    from sensor_msgs.msg import Image

    frame = Image()
    frame.height, frame.width = image.shape[:2]
    frame.encoding, frame.step = 'bgr8', frame.width * 3
    frame.data = image.tobytes()
    if header is not None:
        frame.header = header
    return frame


def covered(image, min_contrast):
    """Закрыт ли объектив: на кадре почти нет разницы между светлым и тёмным."""
    # Одной темноты мало: камера сама поднимает яркость, и ладонь выходит серой.
    gray = cv2.cvtColor(image[::8, ::8], cv2.COLOR_BGR2GRAY)
    dark, light = np.percentile(gray, (5, 95))
    return bool(light - dark < min_contrast)
