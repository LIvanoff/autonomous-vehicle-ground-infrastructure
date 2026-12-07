"""Чтение выбранных ROS 2 сообщений из MCAP без установки ROS."""

from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np
from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory
from scipy.spatial.transform import Rotation, Slerp
import yaml

LIDAR_TOPIC = "/sensing/lidar/concatenated/pointcloud"
REFERENCE_TOPIC = "/localization/kinematic_state"


@dataclass
class Recording:
    clouds: list
    timestamps_ns: np.ndarray
    reference: np.ndarray
    frame_indices: np.ndarray
    source: str


def mcap_files(path):
    path = Path(path).resolve()
    if path.is_file() and path.suffix.lower() == ".mcap":
        return [path]
    metadata = path / "metadata.yaml"
    if metadata.is_file():
        info = yaml.safe_load(metadata.read_text(encoding="utf-8"))
        names = info["rosbag2_bagfile_information"]["relative_file_paths"]
        files = [path / name for name in names]
    else:
        files = sorted(path.glob("*.mcap"), key=lambda p: [
            int(part) if part.isdigit() else part
            for part in re.split(r"(\d+)", p.name)
        ])
    if not files:
        raise ValueError(f"Нет файлов MCAP в {path}")
    for file in files:
        if not file.is_file():
            raise FileNotFoundError(f"Отсутствует сегмент записи: {file}")
    return files


def messages(path, topics):
    for file in mcap_files(path):
        with file.open("rb") as stream:
            reader = make_reader(stream, decoder_factories=[DecoderFactory()])
            for schema, channel, raw, message in reader.iter_decoded_messages(topics=topics):
                yield channel.topic, message


def stamp_ns(header):
    return header.stamp.sec * 1_000_000_000 + header.stamp.nanosec


def pointcloud_xyz(message):
    """Учитываем смещения полей, типы, порядок байтов и заполнение строк."""
    fields = {field.name: field for field in message.fields}
    types = {1: "i1", 2: "u1", 3: "i2", 4: "u2", 5: "i4", 6: "u4", 7: "f4", 8: "f8"}
    endian = ">" if message.is_bigendian else "<"
    formats, offsets = [], []
    for name in ("x", "y", "z"):
        if name not in fields or fields[name].count != 1:
            raise ValueError(f"Нужны скалярные поля x/y/z, проблема с {name}")
        formats.append(endian + types[fields[name].datatype])
        offsets.append(fields[name].offset)
    dtype = np.dtype({"names": ["x", "y", "z"], "formats": formats,
                      "offsets": offsets, "itemsize": message.point_step})
    raw = bytes(message.data)
    if len(raw) < message.row_step * message.height:
        raise ValueError("Повреждённое сообщение PointCloud2: не хватает байтов")
    rows = np.ndarray((message.height, message.width), dtype=dtype, buffer=raw,
                      strides=(message.row_step, message.point_step))
    xyz = np.column_stack([rows[name].ravel() for name in ("x", "y", "z")])
    return xyz[np.isfinite(xyz).all(axis=1)].astype(np.float64)


def pose_matrix(pose):
    result = np.eye(4)
    q, p = pose.orientation, pose.position
    result[:3, :3] = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
    result[:3, 3] = [p.x, p.y, p.z]
    return result


def load_recording(path, start=0, frames=301):
    clouds, times, indices, references, reference_times = [], [], [], [], []
    cloud_frame, reference_frames = None, None
    count = 0
    for topic, message in messages(path, [LIDAR_TOPIC, REFERENCE_TOPIC]):
        if topic == REFERENCE_TOPIC:
            pair = (message.header.frame_id, message.child_frame_id)
            if reference_frames is not None and pair != reference_frames:
                raise ValueError("Система координат опорной траектории меняется внутри записи")
            reference_frames = pair
            reference_times.append(stamp_ns(message.header))
            references.append(pose_matrix(message.pose.pose))
        else:
            selected = count >= start and (frames == 0 or count < start + frames)
            if selected:
                if cloud_frame is not None and cloud_frame != message.header.frame_id:
                    raise ValueError("Система координат облаков меняется внутри записи")
                cloud_frame = message.header.frame_id
                clouds.append(pointcloud_xyz(message))
                times.append(stamp_ns(message.header))
                indices.append(count)
            count += 1
    if len(clouds) < 2 or len(references) < 2:
        raise ValueError("Нужно хотя бы два облака и две опорные позы в выбранной записи")
    if frames and len(clouds) != frames:
        raise ValueError(f"Запрошено {frames} облаков от {start}, доступно {len(clouds)}. Уменьшите --frames или задайте 0 для всех.")
    if cloud_frame != reference_frames[1]:
        raise ValueError(f"Облака в {cloud_frame}, опорная поза для {reference_frames[1]}. Сначала требуется преобразование TF.")
    times = np.asarray(times, dtype=np.int64)
    reference_times = np.asarray(reference_times, dtype=np.int64)
    if np.any(np.diff(times) <= 0) or np.any(np.diff(reference_times) <= 0):
        raise ValueError("Метки header.stamp должны строго возрастать. Проверьте порядок сегментов и сброс времени симулятора.")
    covered = (times >= reference_times[0]) & (times <= reference_times[-1])
    if not covered.all():
        raise ValueError("Опорная траектория не покрывает время выбранных облаков. Сместите --start или уменьшите --frames.")
    reference_times_s = (reference_times - reference_times[0]) * 1e-9
    times_s = (times - reference_times[0]) * 1e-9
    references = np.asarray(references)
    aligned = np.tile(np.eye(4), (len(times), 1, 1))
    aligned[:, :3, :3] = Slerp(reference_times_s, Rotation.from_matrix(references[:, :3, :3]))(times_s).as_matrix()
    for axis in range(3):
        aligned[:, axis, 3] = np.interp(times_s, reference_times_s, references[:, axis, 3])
    # Опорные позы остаются в глобальной системе map.
    return Recording(clouds, times, aligned, np.asarray(indices), str(Path(path).resolve()))
