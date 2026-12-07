"""Локализация скана на карте Town01 стандартным PCL NDT."""

import argparse
import csv
import importlib.util
import json
from pathlib import Path
import time

import numpy as np
from scipy.spatial.transform import Rotation

from bag_io import load_recording
from ndt import NDT, prepare_scan, validate_pose

ROOT = Path(__file__).resolve().parent


def load_student(path):
    spec = importlib.util.spec_from_file_location("student_implementation", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def pose_error(pose, reference):
    distance = float(np.linalg.norm(pose[:3, 3] - reference[:3, 3]))
    angle = float(np.rad2deg(Rotation.from_matrix(reference[:3, :3].T @ pose[:3, :3]).magnitude()))
    return distance, angle


def make_start(implementation, settings, case_name):
    nominal, case = settings["nominal_pose"], settings["cases"][case_name]
    return validate_pose(implementation.make_initial_pose(
        nominal["x"] + case["dx"], nominal["y"] + case["dy"], nominal["z"],
        nominal["yaw_degrees"] + case["yaw_degrees"],
    ))


def evaluate(matcher, implementation, points, initial, reference):
    started = time.perf_counter()
    result = implementation.localize_scan(matcher, points.copy(), initial.copy())
    elapsed = time.perf_counter() - started
    transform = validate_pose(result["transform"])
    before, before_angle = pose_error(initial, reference)
    after, after_angle = pose_error(transform, reference)
    row = {"initial_difference_m": before, "initial_angle_deg": before_angle,
           "final_difference_m": after, "final_angle_deg": after_angle,
           "converged": bool(result["converged"]), "iterations": int(result["iterations"]),
           "likelihood": result["likelihood"], "ndt_seconds": float(result["seconds"]),
           "call_seconds": elapsed}
    return transform, row


def predict_pose(poses, times):
    if len(poses) == 1:
        return poses[-1].copy()
    motion = np.linalg.inv(poses[-2]) @ poses[-1]
    ratio = (times[-1] - times[-2]) / (times[-2] - times[-3])
    increment = np.eye(4)
    increment[:3, :3] = Rotation.from_rotvec(Rotation.from_matrix(motion[:3, :3]).as_rotvec() * ratio).as_matrix()
    increment[:3, 3] = motion[:3, 3] * ratio
    return poses[-1] @ increment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["preview", "single", "sweep", "trajectory"], default="single")
    parser.add_argument("--case", choices=["near", "medium", "far"], default="near")
    parser.add_argument("--resolution", type=float, default=1.0, help="размер ячейки NDT, м")
    parser.add_argument("--scan-voxel", type=float, default=0.3, help="прореживание входного скана, м")
    parser.add_argument("--max-iterations", type=int, default=50)
    parser.add_argument("--step-size", type=float, default=0.2)
    parser.add_argument("--bag", type=Path, default=ROOT / "data/lesson.mcap")
    parser.add_argument("--map", type=Path, default=ROOT / "data/Town01.pcd")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--frames", type=int, default=301)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--implementation", type=Path, default=ROOT / "student.py")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.frames < 2 or args.start < 0 or args.stride < 1 or args.max_iterations < 1:
        parser.error("Нужны frames >= 2, start >= 0, stride >= 1, max-iterations >= 1")
    if not np.isfinite([args.resolution, args.scan_voxel, args.step_size]).all() or min(args.resolution, args.scan_voxel, args.step_size) <= 0:
        parser.error("Размеры ячеек и шаг должны быть положительными конечными числами")
    output = args.output or ROOT / "output" / f"{args.mode}_{args.case}_r{args.resolution:g}"
    if output.exists() and any(output.iterdir()):
        parser.error(f"Каталог {output} занят. Задайте новое имя через --output.")
    output.mkdir(parents=True, exist_ok=True)
    try:
        recording = load_recording(args.bag, args.start, args.frames)
        print(f"Прочитано {len(recording.clouds)} облаков из MCAP", flush=True)
        settings = json.loads((ROOT / "cases.json").read_text(encoding="utf-8"))
        preview = np.load(ROOT / "data/map_preview.npz", allow_pickle=False)["points"]
        points = prepare_scan(recording.clouds[0], args.scan_voxel)
        from visualization import report
        if args.mode == "preview":
            report(output, preview, points, recording.reference[0], None, [], None)
            print("Откройте", output / "report.html")
            return
        implementation = load_student(args.implementation)
        initial = make_start(implementation, settings, args.case)
        selected = np.arange(0, len(recording.clouds), args.stride)
        if args.mode == "trajectory" and len(selected) < 2:
            raise ValueError("После --stride должно остаться минимум два кадра")
        rows, example, trajectory = [], None, None
        resolutions = [0.5, 1.0, 2.0] if args.mode == "sweep" else [args.resolution]
        engine_info = []
        for resolution in resolutions:
            print(f"Загрузка PCD и построение NDT, ячейка {resolution:g} м...", flush=True)
            with NDT(args.map, resolution, args.max_iterations, args.step_size) as matcher:
                # Первый align лениво подготавливает структуры PCL. Учитываем
                # этот вызов отдельно, чтобы сравнивать время самих совмещений.
                warmup = implementation.localize_scan(matcher, points.copy(), initial.copy())
                matcher.info["warmup_ndt_seconds"] = float(warmup["seconds"])
                engine_info.append(matcher.info)
                if args.mode == "trajectory":
                    poses, times = [], []
                    for counter, index in enumerate(selected):
                        times.append(int(recording.timestamps_ns[index]))
                        if poses:
                            initial = predict_pose(poses, times)
                        scan = prepare_scan(recording.clouds[index], args.scan_voxel)
                        pose, row = evaluate(matcher, implementation, scan, initial, recording.reference[index])
                        row.update(frame=int(index), resolution_m=resolution, case=args.case)
                        if example is None:
                            example = (initial.copy(), pose.copy())
                        poses.append(pose)
                        rows.append(row)
                        if counter % 25 == 0 or counter == len(selected) - 1:
                            print(f"  кадр {index}: расхождение {row['final_difference_m']:.3f} м, итераций {row['iterations']}", flush=True)
                    trajectory = {"poses": np.asarray(poses), "reference": recording.reference[selected],
                                  "timestamps_ns": recording.timestamps_ns[selected]}
                    np.savez_compressed(output / "trajectory.npz", **trajectory)
                else:
                    names = list(settings["cases"]) if args.mode == "sweep" else [args.case]
                    for name in names:
                        initial = make_start(implementation, settings, name)
                        pose, row = evaluate(matcher, implementation, points, initial, recording.reference[0])
                        row.update(frame=0, resolution_m=resolution, case=name)
                        rows.append(row)
                        np.savez_compressed(output / f"{name}_r{resolution:g}.npz", initial=initial, pose=pose,
                                            reference=recording.reference[0], points=points)
                        if example is None or (name == "near" and resolution == 1):
                            example = (initial.copy(), pose.copy())
                        print(f"  {name}: {row['initial_difference_m']:.2f} → {row['final_difference_m']:.3f} м; converged={row['converged']}", flush=True)
        with (output / "results.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        report(output, preview, points, example[0], example[1], rows, trajectory)
        payload = {"mode": args.mode, "engine": "PCL NormalDistributionsTransform", "engine_info": engine_info,
                   "rows": rows, "reference": "/localization/kinematic_state (Autoware)",
                   "scan_voxel_m": args.scan_voxel, "max_iterations": args.max_iterations, "step_size": args.step_size}
        if trajectory:
            errors = np.array([row["final_difference_m"] for row in rows])
            payload.update(position_rmse_m=float(np.sqrt(np.mean(errors ** 2))),
                           max_position_difference_m=float(errors.max()),
                           unconverged=sum(not row["converged"] for row in rows))
        (output / "metrics.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        print("Откройте", output / "report.html")
    except (ValueError, FileNotFoundError, NotImplementedError, RuntimeError) as error:
        parser.exit(2, f"Ошибка: {error}\n")


if __name__ == "__main__":
    main()
