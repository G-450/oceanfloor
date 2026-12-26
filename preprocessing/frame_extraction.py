"""Video frame extraction and filtering for underwater photogrammetry.

Supports two frame-sampling strategies:
- ``interval``: Fixed time interval (seconds) between candidate frames.
- ``change``: Adaptive visual-change sampling based on mean absolute difference
  between consecutive downscaled grayscale frames.

Optional quality gates filter out:
- Motion-blurred frames via Laplacian variance threshold.
- Near-duplicate frames via normalized visual-change threshold.
- Severely underexposed, overexposed, or clipped frames.

Output images are saved with sequential zero-padded filenames
(e.g., ``frame_00000.png``) inside ``output_dir`` with no non-image files
mixed in, so COLMAP can consume the directory directly. Logs (CSV and JSON)
are written to ``metadata_dir``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from preprocessing.image_quality import compute_blur_score, compute_exposure_stats


def compute_visual_change(
    prev_gray: np.ndarray,
    curr_gray: np.ndarray,
    downscale_width: int = 320,
) -> float:
    """Return normalized mean absolute difference in [0, 1] between two frames."""
    if prev_gray.shape[1] > downscale_width:
        scale = downscale_width / float(prev_gray.shape[1])
        new_size = (downscale_width, max(1, int(round(prev_gray.shape[0] * scale))))
        prev_small = cv2.resize(prev_gray, new_size, interpolation=cv2.INTER_AREA)
        curr_small = cv2.resize(curr_gray, new_size, interpolation=cv2.INTER_AREA)
    else:
        prev_small = prev_gray
        curr_small = curr_gray

    diff = cv2.absdiff(prev_small, curr_small)
    return float(np.mean(diff) / 255.0)


def check_exposure(
    exposure_stats: dict[str, float],
    min_brightness: float = 15.0,
    max_brightness: float = 240.0,
    max_dark_ratio: float = 0.5,
    max_bright_ratio: float = 0.35,
) -> tuple[bool, str | None]:
    """Check whether frame exposure falls within acceptable bounds."""
    mean_b = exposure_stats["mean_brightness"]
    dark_r = exposure_stats["dark_clip_ratio"]
    bright_r = exposure_stats["bright_clip_ratio"]

    if mean_b < min_brightness:
        return False, "underexposed"
    if mean_b > max_brightness:
        return False, "overexposed"
    if dark_r > max_dark_ratio:
        return False, "dark_clipping"
    if bright_r > max_bright_ratio:
        return False, "bright_clipping"
    return True, None


def extract_frames(
    video_path: Path,
    output_dir: Path,
    metadata_dir: Path | None = None,
    mode: str = "interval",
    interval_seconds: float = 0.25,
    change_threshold: float = 0.04,
    min_frame_gap: int = 5,
    min_blur_score: float | None = None,
    duplicate_threshold: float | None = 0.005,
    filter_exposure: bool = True,
    min_brightness: float = 15.0,
    max_brightness: float = 240.0,
    max_dark_ratio: float = 0.5,
    max_bright_ratio: float = 0.35,
    image_format: str = "png",
    jpeg_quality: int = 95,
    clean_output: bool = False,
) -> dict[str, object]:
    """Extract clean, overlapping frames from ``video_path``.

    Parameters
    ----------
    video_path:
        Path to the input underwater video file.
    output_dir:
        Directory where selected frames are saved (images only).
    metadata_dir:
        Directory for ``extraction_log.csv`` and ``extraction_summary.json``.
        Defaults to ``output_dir.parent / "_logs" / output_dir.name``.
    mode:
        ``"interval"`` (fixed time spacing) or ``"change"`` (visual change).
    interval_seconds:
        Seconds between candidate frames when ``mode == "interval"``.
    change_threshold:
        Minimum normalized frame difference to trigger extraction in
        ``mode == "change"``.
    min_frame_gap:
        Minimum raw frame gap between consecutive candidates in ``mode == "change"``.
    min_blur_score:
        Minimum Laplacian variance required to keep a frame (``None`` disables).
    duplicate_threshold:
        Minimum normalized visual difference from the last saved frame to avoid
        near-duplicates (``None`` disables).
    filter_exposure:
        If ``True``, reject underexposed, overexposed, or heavily clipped frames.
    image_format:
        Output image format (``"png"`` recommended for lossless E0-E3 comparison,
        or ``"jpg"``).
    jpeg_quality:
        JPEG quality (1-100) when ``image_format == "jpg"``.
    clean_output:
        If ``True``, remove existing image files in ``output_dir`` before writing.
    """
    if mode not in {"interval", "change"}:
        raise ValueError(f"Unsupported extraction mode: {mode!r} (expected 'interval' or 'change')")

    fmt = image_format.lower().lstrip(".")
    if fmt not in {"png", "jpg", "jpeg"}:
        raise ValueError(f"Unsupported image format: {image_format!r} (expected 'png' or 'jpg')")
    if fmt == "jpeg":
        fmt = "jpg"

    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    if clean_output:
        for old_file in output_dir.iterdir():
            if old_file.is_file() and old_file.suffix.lower() in {".png", ".jpg", ".jpeg"}:
                old_file.unlink()

    if metadata_dir is None:
        metadata_dir = output_dir.parent / "_logs" / output_dir.name
    metadata_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS))
    total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration_sec = (total_video_frames / fps) if fps > 0 else 0.0
    frame_step = max(1, int(round(fps * interval_seconds))) if fps > 0 else 1

    write_params = [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)] if fmt == "jpg" else []

    frame_idx = 0
    saved_idx = 0
    candidates_evaluated = 0
    last_saved_gray: np.ndarray | None = None
    last_candidate_idx = -min_frame_gap
    drop_counts: dict[str, int] = {}
    records: list[dict[str, object]] = []

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            curr_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            visual_change: float | None = None
            is_candidate = False

            if mode == "interval":
                is_candidate = frame_idx % frame_step == 0
                if is_candidate and last_saved_gray is not None:
                    visual_change = compute_visual_change(last_saved_gray, curr_gray)
            else:
                if last_saved_gray is None:
                    is_candidate = True
                elif (frame_idx - last_candidate_idx) >= min_frame_gap:
                    visual_change = compute_visual_change(last_saved_gray, curr_gray)
                    is_candidate = visual_change >= change_threshold

            if not is_candidate:
                frame_idx += 1
                continue

            candidates_evaluated += 1
            last_candidate_idx = frame_idx
            timestamp_sec = (frame_idx / fps) if fps > 0 else 0.0
            blur_score = compute_blur_score(frame)
            exposure = compute_exposure_stats(frame)

            drop_reason: str | None = None
            if (
                duplicate_threshold is not None
                and last_saved_gray is not None
                and visual_change is not None
                and visual_change < duplicate_threshold
            ):
                drop_reason = "duplicate"
            elif min_blur_score is not None and min_blur_score > 0 and blur_score < min_blur_score:
                drop_reason = "blur"
            elif filter_exposure:
                exp_ok, exp_reason = check_exposure(
                    exposure,
                    min_brightness=min_brightness,
                    max_brightness=max_brightness,
                    max_dark_ratio=max_dark_ratio,
                    max_bright_ratio=max_bright_ratio,
                )
                if not exp_ok:
                    drop_reason = exp_reason

            saved_name: str | None = None
            status = "kept"
            if drop_reason is not None:
                status = "dropped"
                drop_counts[drop_reason] = drop_counts.get(drop_reason, 0) + 1
            else:
                saved_name = f"frame_{saved_idx:05d}.{fmt}"
                out_path = output_dir / saved_name
                if not cv2.imwrite(str(out_path), frame, write_params):
                    raise RuntimeError(f"Failed to write frame: {out_path}")
                last_saved_gray = curr_gray
                saved_idx += 1

            records.append(
                {
                    "source_frame_idx": frame_idx,
                    "timestamp_sec": round(timestamp_sec, 4),
                    "status": status,
                    "drop_reason": drop_reason or "",
                    "saved_filename": saved_name or "",
                    "blur_score": round(blur_score, 4),
                    "mean_brightness": round(exposure["mean_brightness"], 4),
                    "std_contrast": round(exposure["std_contrast"], 4),
                    "dark_clip_ratio": round(exposure["dark_clip_ratio"], 6),
                    "bright_clip_ratio": round(exposure["bright_clip_ratio"], 6),
                    "visual_change": round(visual_change, 6) if visual_change is not None else "",
                }
            )
            frame_idx += 1
    finally:
        cap.release()

    log_df = pd.DataFrame(records)
    log_csv = metadata_dir / "extraction_log.csv"
    log_df.to_csv(log_csv, index=False)

    kept_df = log_df[log_df["status"] == "kept"] if not log_df.empty else log_df
    summary: dict[str, object] = {
        "video": str(video_path),
        "output_dir": str(output_dir),
        "metadata_dir": str(metadata_dir),
        "fps": round(fps, 3),
        "total_video_frames": frame_idx,
        "resolution": f"{width}x{height}",
        "duration_sec": round(duration_sec, 3),
        "mode": mode,
        "parameters": {
            "interval_seconds": interval_seconds if mode == "interval" else None,
            "frame_step": frame_step if mode == "interval" else None,
            "change_threshold": change_threshold if mode == "change" else None,
            "min_frame_gap": min_frame_gap if mode == "change" else None,
            "min_blur_score": min_blur_score,
            "duplicate_threshold": duplicate_threshold,
            "filter_exposure": filter_exposure,
            "min_brightness": min_brightness if filter_exposure else None,
            "max_brightness": max_brightness if filter_exposure else None,
            "max_dark_ratio": max_dark_ratio if filter_exposure else None,
            "max_bright_ratio": max_bright_ratio if filter_exposure else None,
            "image_format": fmt,
        },
        "candidates_evaluated": candidates_evaluated,
        "frames_kept": saved_idx,
        "frames_dropped": candidates_evaluated - saved_idx,
        "drop_counts": drop_counts,
        "kept_stats": {
            "blur_mean": round(float(kept_df["blur_score"].mean()), 4) if not kept_df.empty else None,
            "blur_min": round(float(kept_df["blur_score"].min()), 4) if not kept_df.empty else None,
            "blur_max": round(float(kept_df["blur_score"].max()), 4) if not kept_df.empty else None,
            "brightness_mean": (
                round(float(kept_df["mean_brightness"].mean()), 4) if not kept_df.empty else None
            ),
            "contrast_mean": (
                round(float(kept_df["std_contrast"].mean()), 4) if not kept_df.empty else None
            ),
        },
    }

    summary_json = metadata_dir / "extraction_summary.json"
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract clean, overlapping frames from underwater videos."
    )
    parser.add_argument("--video", type=Path, required=True, help="Input video file path.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Output directory for extracted image files.",
    )
    parser.add_argument(
        "--metadata-dir",
        type=Path,
        default=None,
        help="Directory for CSV/JSON extraction logs (defaults to sibling _logs/<scene>).",
    )
    parser.add_argument(
        "--mode",
        choices=["interval", "change"],
        default="interval",
        help="Sampling mode: fixed time interval or visual change.",
    )
    parser.add_argument(
        "--interval-seconds",
        type=float,
        default=0.25,
        help="Seconds between candidate frames in interval mode.",
    )
    parser.add_argument(
        "--change-threshold",
        type=float,
        default=0.04,
        help="Normalized mean abs difference threshold in change mode.",
    )
    parser.add_argument(
        "--min-frame-gap",
        type=int,
        default=5,
        help="Minimum raw frames between consecutive candidates in change mode.",
    )
    parser.add_argument(
        "--min-blur-score",
        type=float,
        default=None,
        help="Minimum Laplacian variance to keep a frame (omit to disable).",
    )
    parser.add_argument(
        "--duplicate-threshold",
        type=float,
        default=0.005,
        help="Drop frame if normalized change from last kept frame is below this value.",
    )
    parser.add_argument(
        "--no-exposure-filter",
        action="store_true",
        help="Disable under/overexposure and clipping checks.",
    )
    parser.add_argument("--min-brightness", type=float, default=15.0)
    parser.add_argument("--max-brightness", type=float, default=240.0)
    parser.add_argument("--max-dark-ratio", type=float, default=0.5)
    parser.add_argument("--max-bright-ratio", type=float, default=0.35)
    parser.add_argument(
        "--format",
        dest="image_format",
        choices=["png", "jpg"],
        default="png",
        help="Output image format (png recommended for lossless comparisons).",
    )
    parser.add_argument("--jpeg-quality", type=int, default=95)
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Delete existing image files in output-dir before extraction.",
    )
    return parser


def main() -> None:
    """CLI entry point for video frame extraction."""
    args = _build_parser().parse_args()
    summary = extract_frames(
        video_path=args.video,
        output_dir=args.output_dir,
        metadata_dir=args.metadata_dir,
        mode=args.mode,
        interval_seconds=args.interval_seconds,
        change_threshold=args.change_threshold,
        min_frame_gap=args.min_frame_gap,
        min_blur_score=args.min_blur_score,
        duplicate_threshold=args.duplicate_threshold,
        filter_exposure=not args.no_exposure_filter,
        min_brightness=args.min_brightness,
        max_brightness=args.max_brightness,
        max_dark_ratio=args.max_dark_ratio,
        max_bright_ratio=args.max_bright_ratio,
        image_format=args.image_format,
        jpeg_quality=args.jpeg_quality,
        clean_output=args.clean,
    )
    print(
        f"[{args.video.name}] kept {summary['frames_kept']}/{summary['candidates_evaluated']} "
        f"candidates ({summary['resolution']}, {summary['fps']} fps, {summary['duration_sec']} s) "
        f"| dropped={summary['drop_counts']}"
    )
    print(f"  Output: {summary['output_dir']}")
    print(f"  Logs:   {summary['metadata_dir']}")


if __name__ == "__main__":
    main()
