"""Sparse Structure-from-Motion (SfM) helpers wrapping COLMAP 4.2.x CLI."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Callable


def load_camera_calibration(calibration_path: Path) -> tuple[str | None, str | None]:
    """Load optional camera model and comma-separated params from a JSON file.

    Expected JSON schema::

        {
            "camera_model": "OPENCV",
            "camera_params": [fx, fy, cx, cy, k1, k2, p1, p2]
        }
    """
    data = json.loads(calibration_path.read_text(encoding="utf-8"))
    model = data.get("camera_model")
    raw_params = data.get("camera_params")
    if isinstance(raw_params, list):
        params_str = ",".join(str(v) for v in raw_params)
    elif isinstance(raw_params, str):
        params_str = raw_params
    else:
        params_str = None
    return (str(model) if model else None), params_str


def parse_model_analyzer_output(text: str) -> dict[str, Any]:
    """Parse key reconstruction statistics from ``colmap model_analyzer`` output."""
    patterns: dict[str, tuple[str, type]] = {
        "cameras": (r"Cameras:\s*(\d+)", int),
        "images": (r"Images:\s*(\d+)", int),
        "registered_images": (r"Registered images:\s*(\d+)", int),
        "points3d": (r"Points:\s*(\d+)", int),
        "observations": (r"Observations:\s*(\d+)", int),
        "mean_track_length": (r"Mean track length:\s*([\d.]+)", float),
        "mean_observations_per_image": (r"Mean observations per image:\s*([\d.]+)", float),
        "mean_reprojection_error": (r"Mean reprojection error:\s*([\d.]+)px", float),
    }
    stats: dict[str, Any] = {}
    for key, (pattern, cast) in patterns.items():
        match = re.search(pattern, text)
        if match:
            stats[key] = cast(match.group(1))
    return stats


def select_best_sparse_model(sparse_dir: Path) -> Path | None:
    """Return the sub-model directory inside ``sparse_dir`` with the most images."""
    if not sparse_dir.exists():
        return None
    candidates = [
        p
        for p in sorted(sparse_dir.iterdir())
        if p.is_dir() and ((p / "images.bin").exists() or (p / "images.txt").exists())
    ]
    if not candidates:
        return None
    if len(candidates) == 1:
        return candidates[0]

    # Prefer the largest images.bin/images.txt file as a fast, reliable proxy
    return max(
        candidates,
        key=lambda p: (
            (p / "images.bin").stat().st_size
            if (p / "images.bin").exists()
            else (p / "images.txt").stat().st_size
        ),
    )


def run_sparse_pipeline(
    colmap_exe: Path,
    image_dir: Path,
    database_path: Path,
    sparse_dir: Path,
    log_dir: Path,
    run_cmd: Callable[[list[str], Path], tuple[float, str]],
    *,
    camera_model: str = "SIMPLE_RADIAL",
    single_camera: bool = True,
    camera_params: str | None = None,
    feature_type: str = "SIFT",
    max_num_features: int = 8192,
    max_image_size: int = -1,
    matching_mode: str = "exhaustive",
    sequential_overlap: int = 10,
    use_gpu: bool = True,
    random_seed: int = 0,
) -> dict[str, Any]:
    """Run feature extraction, matching, incremental mapper, and model analyzer."""
    if matching_mode not in {"exhaustive", "sequential"}:
        raise ValueError(
            f"Unsupported matching_mode: {matching_mode!r} (expected 'exhaustive' or 'sequential')"
        )

    database_path.parent.mkdir(parents=True, exist_ok=True)
    sparse_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    gpu_flag = "1" if use_gpu else "0"
    timings: dict[str, float] = {}

    extract_cmd = [
        str(colmap_exe),
        "feature_extractor",
        "--database_path",
        str(database_path),
        "--image_path",
        str(image_dir),
        "--default_random_seed",
        str(random_seed),
        "--ImageReader.camera_model",
        camera_model,
        "--ImageReader.single_camera",
        "1" if single_camera else "0",
        "--FeatureExtraction.type",
        feature_type,
        "--FeatureExtraction.use_gpu",
        gpu_flag,
        "--SiftExtraction.max_num_features",
        str(max_num_features),
    ]
    if max_image_size > 0:
        extract_cmd.extend(["--FeatureExtraction.max_image_size", str(max_image_size)])
    if camera_params:
        extract_cmd.extend(["--ImageReader.camera_params", camera_params])

    t_extract, _ = run_cmd(extract_cmd, log_dir / "01_feature_extractor.log")
    timings["feature_extraction_sec"] = round(t_extract, 3)

    if matching_mode == "exhaustive":
        match_cmd = [
            str(colmap_exe),
            "exhaustive_matcher",
            "--database_path",
            str(database_path),
            "--default_random_seed",
            str(random_seed),
            "--FeatureMatching.use_gpu",
            gpu_flag,
        ]
    else:
        match_cmd = [
            str(colmap_exe),
            "sequential_matcher",
            "--database_path",
            str(database_path),
            "--default_random_seed",
            str(random_seed),
            "--FeatureMatching.use_gpu",
            gpu_flag,
            "--SequentialMatching.overlap",
            str(sequential_overlap),
        ]

    t_match, _ = run_cmd(match_cmd, log_dir / "02_feature_matcher.log")
    timings["feature_matching_sec"] = round(t_match, 3)

    mapper_cmd = [
        str(colmap_exe),
        "mapper",
        "--database_path",
        str(database_path),
        "--image_path",
        str(image_dir),
        "--output_path",
        str(sparse_dir),
        "--default_random_seed",
        str(random_seed),
    ]
    t_mapper, _ = run_cmd(mapper_cmd, log_dir / "03_mapper.log")
    timings["mapper_sec"] = round(t_mapper, 3)

    best_model = select_best_sparse_model(sparse_dir)
    analysis: dict[str, Any] = {}
    if best_model is not None:
        analyze_cmd = [
            str(colmap_exe),
            "model_analyzer",
            "--path",
            str(best_model),
        ]
        t_analyze, out_text = run_cmd(analyze_cmd, log_dir / "04_model_analyzer.log")
        timings["model_analyzer_sec"] = round(t_analyze, 3)
        analysis = parse_model_analyzer_output(out_text)

    return {
        "best_model_dir": str(best_model) if best_model is not None else None,
        "timings": timings,
        "stats": analysis,
    }
