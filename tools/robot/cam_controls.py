#!/usr/bin/env python3
"""Подобрать постоянные баланс белого и выдержку камеры."""
# cam_controls.py       — подобрать и напечатать строки для track.yaml. Робот стоит на полосе,
#                         в кадре асфальт
# cam_controls.py auto  — вернуть автоматику. Без этого камера помнит значения до отключения
# Узел камеры в это время не должен работать. Кадры до и после сохраняются в /tmp/cam_auto.jpg
# и /tmp/cam_manual.jpg.
import sys

import cv2
from robocar_perception import camera_controls as controls


def main():
    cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
    if not cap.isOpened():
        sys.exit('/dev/video0 не открылась: стек или track_capture.sh ещё работает')
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.read()
    controls.automatic(cap)
    controls.measure(cap, skip=60, count=1)
    if sys.argv[1:] == ['auto']:
        print('автоматика включена')
        return
    cv2.imwrite('/tmp/cam_auto.jpg', cap.read()[1])
    white_balance, exposure = controls.fit(
        cap, range(2800, 6600, 200), (20, 30, 40, 50, 65, 80, 100, 125, 160, 200, 250, 300))
    controls.measure(cap)
    cv2.imwrite('/tmp/cam_manual.jpg', cap.read()[1])
    if not (white_balance or exposure):
        sys.exit('камера не принимает ручные значения, оставить автоматику')
    print('\nв track.yaml, camera: ros__parameters:')
    print(f'    white_balance: {white_balance}\n    exposure: {exposure}')
    controls.automatic(cap)


if __name__ == '__main__':
    main()
