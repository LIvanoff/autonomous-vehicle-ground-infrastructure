"""Python-интерфейс к стандартному NDT из Point Cloud Library."""

import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np


def validate_pose(pose):
    pose = np.asarray(pose, dtype=float)
    if pose.shape != (4, 4) or not np.isfinite(pose).all():
        raise ValueError("Ожидалась конечная матрица 4×4")
    rotation = pose[:3, :3]
    if (not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-5)
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-3)
            or not np.isclose(np.linalg.det(rotation), 1, atol=1e-3)):
        raise ValueError("Матрица должна задавать жёсткое преобразование SE(3)")
    return pose


def downsample(points, voxel_size):
    """Одна исходная точка на воксель. Используется только для входного скана."""
    keys = np.floor(points / voxel_size).astype(np.int64)
    _, indices = np.unique(keys, axis=0, return_index=True)
    return points[np.sort(indices)]


def prepare_scan(points, voxel_size=0.3):
    distance = np.linalg.norm(points[:, :2], axis=1)
    keep = (distance > 2.5) & (distance < 50) & (points[:, 2] > -2.5) & (points[:, 2] < 8)
    return downsample(points[keep], voxel_size)


class NDT:
    def __init__(self, map_path, resolution=1.0, max_iterations=50, step_size=0.2, epsilon=0.001):
        self.temporary = tempfile.TemporaryDirectory(prefix="ndt-lab-")
        self.scan_path = Path(self.temporary.name) / "scan.bin"
        command = [os.environ.get("NDT_WORKER", "ndt_worker"), str(Path(map_path).resolve()),
                   str(resolution), str(epsilon), str(step_size), str(max_iterations), "0.2"]
        started = time.perf_counter()
        try:
            self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
            line = self.process.stdout.readline()
            if not line:
                raise RuntimeError("NDT не смог загрузить карту; проверьте сообщение PCL выше")
            self.info = json.loads(line)
            self.info["map_load_seconds"] = time.perf_counter() - started
        except Exception:
            self.close()
            raise

    def align(self, points, initial_pose):
        pose = validate_pose(initial_pose)
        points = np.asarray(points, dtype="<f4")
        if points.ndim != 2 or points.shape[1] != 3 or len(points) < 30 or not np.isfinite(points).all():
            raise ValueError("Нужен массив минимум из 30 конечных точек XYZ")
        points.tofile(self.scan_path)
        request = {"scan": str(self.scan_path), "initial": pose.ravel().tolist()}
        self.process.stdin.write(json.dumps(request, allow_nan=False) + "\n")
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("Процесс PCL NDT завершился во время расчёта")
        result = json.loads(line)
        if "error" in result:
            raise ValueError(result["error"])
        result["transform"] = validate_pose(np.array(result["transform"]).reshape(4, 4))
        return result

    def close(self):
        process = getattr(self, "process", None)
        if process is not None:
            if process.stdin:
                process.stdin.close()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.terminate()
                process.wait(timeout=5)
            if process.stdout:
                process.stdout.close()
        self.temporary.cleanup()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
