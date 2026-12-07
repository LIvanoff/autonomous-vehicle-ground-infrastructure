"""Две небольшие функции для практики по NDT."""

import numpy as np


def make_initial_pose(x, y, z, yaw_degrees):
    """Вернуть T_map_base размером 4×4. Положительный yaw — вокруг оси +Z.

    x, y, z заданы в метрах, yaw_degrees — в градусах.
    Roll и pitch начального приближения равны нулю.
    """
    # TODO 1. Создайте единичную матрицу 4×4, заполните перенос и поворот
    # вокруг Z. Переведите угол в радианы перед использованием sin/cos.
    raise NotImplementedError("Заполните make_initial_pose в student.py")


def localize_scan(matcher, points, initial_pose):
    """Вернуть результат NDT: словарь с transform, converged, iterations и др.

    points — точки скана в base_link; карта уже загружена в matcher.
    initial_pose переводит base_link в map.
    Доступный метод matcher.align(points, initial_pose) запускает PCL NDT.
    """
    # TODO 2. Запустите совмещение с переданным начальным приближением
    # и верните полный результат matcher.align.
    raise NotImplementedError("Заполните localize_scan в student.py")
