"""Проверка двух функций студента без загрузки PCD и запуска NDT."""

import argparse
from pathlib import Path

import numpy as np

from ndt import validate_pose
from run import load_student


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--implementation", type=Path, default=Path(__file__).with_name("student.py"))
    args = parser.parse_args()
    implementation = load_student(args.implementation)
    try:
        pose = validate_pose(implementation.make_initial_pose(10, 20, 3, 90))
        np.testing.assert_allclose(pose @ [1, 0, 0, 1], [10, 21, 3, 1], atol=1e-8)
        identity = implementation.make_initial_pose(0, 0, 0, 0)
        np.testing.assert_allclose(identity, np.eye(4), atol=1e-8)
        points = np.arange(120, dtype=float).reshape(40, 3)
        response = {"transform": pose, "converged": True, "iterations": 7,
                    "likelihood": 1.0, "seconds": 0.1}

        class Matcher:
            called = False

            def align(self, supplied_points, supplied_pose):
                np.testing.assert_array_equal(supplied_points, points)
                np.testing.assert_array_equal(supplied_pose, pose)
                self.called = True
                return response

        matcher = Matcher()
        result = implementation.localize_scan(matcher, points.copy(), pose.copy())
        assert matcher.called, "Функция должна вызвать matcher.align"
        assert result is response, "Верните полный результат вызова matcher.align"
    except (ValueError, NotImplementedError, AssertionError) as error:
        parser.exit(2, f"Проверка остановлена: {error}\n")
    print("Обе функции проверены: координаты, градусы, направление поворота и вызов matcher.align.")


if __name__ == "__main__":
    main()
