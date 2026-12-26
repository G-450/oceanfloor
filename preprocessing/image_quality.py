"""Image quality assessment and dataset validation utilities.

Computes per-image and per-directory statistics for underwater photogrammetry:
- Image readability and dimension consistency checks.
- Per-channel RGB statistics (mean, standard deviation).
- Blur score via Laplacian variance.
- Brightness, contrast, and clipped-pixel exposure ratios.
- Underwater image quality metrics: UCIQE (Yang & Sowmya, 2015) and
  UIQM (Panetta et al., 2016).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def list_images(image_dir: Path, recursive: bool = False) -> list[Path]:
    """Return sorted image file paths inside ``image_dir``."""
    pattern = "**/*" if recursive else "*"
    return sorted(
        p
        for p in image_dir.glob(pattern)
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def compute_blur_score(image_bgr: np.ndarray) -> float:
    """Compute focus/sharpness score as the variance of the grayscale Laplacian."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def compute_exposure_stats(
    image_bgr: np.ndarray,
    low_thresh: int = 10,
    high_thresh: int = 245,
) -> dict[str, float]:
    """Compute brightness, contrast, and dark/bright clipping ratios."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    total_pixels = float(gray.size)
    return {
        "mean_brightness": float(np.mean(gray)),
        "std_contrast": float(np.std(gray)),
        "dark_clip_ratio": float(np.count_nonzero(gray <= low_thresh) / total_pixels),
        "bright_clip_ratio": float(np.count_nonzero(gray >= high_thresh) / total_pixels),
    }


def compute_rgb_stats(image_bgr: np.ndarray) -> dict[str, float]:
    """Compute per-channel RGB mean and standard deviation from a BGR image."""
    b, g, r = cv2.split(image_bgr)
    return {
        "r_mean": float(np.mean(r)),
        "g_mean": float(np.mean(g)),
        "b_mean": float(np.mean(b)),
        "r_std": float(np.std(r)),
        "g_std": float(np.std(g)),
        "b_std": float(np.std(b)),
    }


def compute_uciqe(image_bgr: np.ndarray) -> float:
    """Compute Underwater Color Image Quality Evaluation (UCIQE).

    Reference: Yang & Sowmya (2015), IEEE TIP.
    ``UCIQE = c1 * sigma_c + c2 * con_l + c3 * mu_s``
    """
    c1, c2, c3 = 0.4680, 0.2745, 0.2576
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB).astype(np.float64)
    l_chan, a_chan, b_chan = cv2.split(lab)

    # Normalize LAB channels consistently to [0, 1] scale
    l_norm = l_chan / 255.0
    a_centered = (a_chan - 128.0) / 255.0
    b_centered = (b_chan - 128.0) / 255.0

    chroma = np.sqrt(np.square(a_centered) + np.square(b_centered))
    sigma_c = float(np.std(chroma))

    # Luminance contrast: difference between top 1% and bottom 1%
    l_flat = l_norm.ravel()
    p1, p99 = np.percentile(l_flat, [1.0, 99.0])
    con_l = float(p99 - p1)

    # Saturation mean (chroma / sqrt(chroma^2 + l^2), guarded against zero)
    saturation = chroma / np.maximum(np.sqrt(np.square(chroma) + np.square(l_norm)), 1e-6)
    mu_s = float(np.mean(saturation))

    return float(c1 * sigma_c + c2 * con_l + c3 * mu_s)


def _compute_uicm(image_rgb: np.ndarray, alpha: float = 0.1) -> float:
    """Compute Underwater Image Colorfulness Measure (UICM)."""
    r = image_rgb[:, :, 0]
    g = image_rgb[:, :, 1]
    b = image_rgb[:, :, 2]

    rg = (r - g).ravel()
    yb = (0.5 * (r + g) - b).ravel()

    n = rg.size
    t_low = int(np.floor(alpha * n / 2.0))
    t_high = int(np.floor(n - alpha * n / 2.0))
    if t_high <= t_low:
        t_low, t_high = 0, n

    rg_sorted = np.sort(rg)[t_low:t_high]
    yb_sorted = np.sort(yb)[t_low:t_high]

    mu_rg = float(np.mean(rg_sorted))
    mu_yb = float(np.mean(yb_sorted))
    var_rg = float(np.var(rg_sorted))
    var_yb = float(np.var(yb_sorted))

    return float(-0.0268 * np.sqrt(mu_rg**2 + mu_yb**2) + 0.1586 * np.sqrt(var_rg + var_yb))


def _compute_eme(channel: np.ndarray, block_size: int = 8) -> float:
    """Compute Enhancement Measure Estimation (EME) over non-overlapping blocks."""
    h, w = channel.shape
    h_blocks = h // block_size
    w_blocks = w // block_size
    if h_blocks == 0 or w_blocks == 0:
        return 0.0

    cropped = channel[: h_blocks * block_size, : w_blocks * block_size]
    blocks = cropped.reshape(h_blocks, block_size, w_blocks, block_size)
    blocks = blocks.transpose(0, 2, 1, 3)

    b_max = blocks.max(axis=(2, 3))
    b_min = blocks.min(axis=(2, 3))
    valid = (b_min > 0) & (b_max > b_min)
    if not np.any(valid):
        return 0.0

    ratios = np.log(b_max[valid] / b_min[valid])
    return float((2.0 / (h_blocks * w_blocks)) * np.sum(ratios))


def _compute_uism(image_rgb: np.ndarray, block_size: int = 8) -> float:
    """Compute Underwater Image Sharpness Measure (UISM) using Sobel + EME."""
    weights = (0.299, 0.587, 0.114)
    uism = 0.0
    for idx, weight in enumerate(weights):
        chan = image_rgb[:, :, idx]
        sobel_x = cv2.Sobel(chan, cv2.CV_64F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(chan, cv2.CV_64F, 0, 1, ksize=3)
        sobel_mag = np.hypot(sobel_x, sobel_y)
        edge_map = chan * sobel_mag
        uism += weight * _compute_eme(edge_map, block_size=block_size)
    return float(uism)


def _compute_uiconm(image_rgb: np.ndarray, block_size: int = 8) -> float:
    """Compute Underwater Image Contrast Measure (UIConM) via AMEE."""
    gray = 0.299 * image_rgb[:, :, 0] + 0.587 * image_rgb[:, :, 1] + 0.114 * image_rgb[:, :, 2]
    h, w = gray.shape
    h_blocks = h // block_size
    w_blocks = w // block_size
    if h_blocks == 0 or w_blocks == 0:
        return 0.0

    cropped = gray[: h_blocks * block_size, : w_blocks * block_size]
    blocks = cropped.reshape(h_blocks, block_size, w_blocks, block_size)
    blocks = blocks.transpose(0, 2, 1, 3)

    b_max = blocks.max(axis=(2, 3))
    b_min = blocks.min(axis=(2, 3))
    denom = b_max + b_min
    valid = (denom > 0) & (b_max > b_min)
    if not np.any(valid):
        return 0.0

    contrast = (b_max[valid] - b_min[valid]) / denom[valid]
    return float((1.0 / (h_blocks * w_blocks)) * np.sum(contrast * np.log(contrast))) * -1.0


def compute_uiqm(image_bgr: np.ndarray, block_size: int = 8) -> float:
    """Compute Underwater Image Quality Measure (UIQM).

    Reference: Panetta, Gao & Agaian (2016), IEEE JOE.
    ``UIQM = c1 * UICM + c2 * UISM + c3 * UIConM``
    """
    c1, c2, c3 = 0.0282, 0.2953, 3.5753
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float64)
    uicm = _compute_uicm(image_rgb)
    uism = _compute_uism(image_rgb, block_size=block_size)
    uiconm = _compute_uiconm(image_rgb, block_size=block_size)
    return float(c1 * uicm + c2 * uism + c3 * uiconm)


def check_dimension_consistency(image_paths: Iterable[Path]) -> dict[str, object]:
    """Check whether all readable images share identical width and height."""
    size_counts: dict[str, int] = {}
    unreadable: list[str] = []

    for path in image_paths:
        img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if img is None:
            unreadable.append(path.name)
            continue
        h, w = img.shape[:2]
        key = f"{w}x{h}"
        size_counts[key] = size_counts.get(key, 0) + 1

    return {
        "consistent": len(size_counts) == 1 and len(unreadable) == 0,
        "unique_dimensions": size_counts,
        "unreadable_files": unreadable,
    }


def evaluate_image(
    image_path: Path,
    compute_underwater_metrics: bool = True,
) -> dict[str, object]:
    """Compute quality metrics for a single image file."""
    img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if img is None:
        return {
            "filename": image_path.name,
            "readable": False,
            "width": None,
            "height": None,
            "channels": None,
        }

    h, w, c = img.shape
    record: dict[str, object] = {
        "filename": image_path.name,
        "readable": True,
        "width": int(w),
        "height": int(h),
        "channels": int(c),
        "blur_score": round(compute_blur_score(img), 4),
    }
    record.update({k: round(v, 4) for k, v in compute_exposure_stats(img).items()})
    record.update({k: round(v, 4) for k, v in compute_rgb_stats(img).items()})

    if compute_underwater_metrics:
        record["uciqe"] = round(compute_uciqe(img), 4)
        record["uiqm"] = round(compute_uiqm(img), 4)

    return record


def evaluate_image_dir(
    image_dir: Path,
    compute_underwater_metrics: bool = True,
    recursive: bool = False,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Validate all images in ``image_dir`` and return (per_image_df, summary_dict)."""
    image_paths = list_images(image_dir, recursive=recursive)
    if not image_paths:
        raise FileNotFoundError(f"No supported images found in: {image_dir}")

    records = [
        evaluate_image(path, compute_underwater_metrics=compute_underwater_metrics)
        for path in tqdm(image_paths, desc=f"Evaluating {image_dir.name}", unit="img")
    ]
    df = pd.DataFrame(records)
    readable_df = df[df["readable"]].copy()

    size_series = readable_df.apply(lambda row: f"{int(row['width'])}x{int(row['height'])}", axis=1)
    size_counts = {str(k): int(v) for k, v in size_series.value_counts().items()}
    unreadable_files = df.loc[~df["readable"], "filename"].tolist()

    def _stats(col: str) -> dict[str, float]:
        vals = readable_df[col].astype(float)
        return {
            "mean": round(float(vals.mean()), 4),
            "std": round(float(vals.std(ddof=0)), 4),
            "min": round(float(vals.min()), 4),
            "max": round(float(vals.max()), 4),
        }

    metric_cols = [
        "blur_score",
        "mean_brightness",
        "std_contrast",
        "dark_clip_ratio",
        "bright_clip_ratio",
        "r_mean",
        "g_mean",
        "b_mean",
    ]
    if compute_underwater_metrics:
        metric_cols.extend(["uciqe", "uiqm"])

    summary: dict[str, object] = {
        "directory": str(image_dir),
        "total_images": int(len(df)),
        "readable_images": int(len(readable_df)),
        "unreadable_files": unreadable_files,
        "dimensions_consistent": len(size_counts) == 1 and len(unreadable_files) == 0,
        "unique_dimensions": size_counts,
        "metrics": {col: _stats(col) for col in metric_cols if col in readable_df.columns},
    }
    return df, summary


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate image dimensions and compute quality metrics for underwater scenes."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        nargs="+",
        required=True,
        help="One or more image directories to evaluate.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional directory to save per-image CSV and summary JSON reports.",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Recursively search for images inside each input directory.",
    )
    parser.add_argument(
        "--no-underwater-metrics",
        action="store_true",
        help="Skip UCIQE and UIQM computation for faster validation.",
    )
    return parser


def main() -> None:
    """CLI entry point for image quality validation."""
    args = _build_parser().parse_args()
    all_summaries: list[dict[str, object]] = []

    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)

    for img_dir in args.input_dir:
        df, summary = evaluate_image_dir(
            image_dir=img_dir,
            compute_underwater_metrics=not args.no_underwater_metrics,
            recursive=args.recursive,
        )
        all_summaries.append(summary)

        label = img_dir.parent.name if img_dir.name == "images_wb" else img_dir.name
        print(
            f"\n[{label}] {summary['readable_images']}/{summary['total_images']} readable | "
            f"dims={summary['unique_dimensions']} | consistent={summary['dimensions_consistent']}"
        )
        metrics = summary["metrics"]
        print(
            f"  blur={metrics['blur_score']['mean']:.2f} (min {metrics['blur_score']['min']:.2f}) | "
            f"brightness={metrics['mean_brightness']['mean']:.1f} | "
            f"contrast={metrics['std_contrast']['mean']:.1f} | "
            f"RGB=({metrics['r_mean']['mean']:.1f}, {metrics['g_mean']['mean']:.1f}, {metrics['b_mean']['mean']:.1f})"
        )
        if "uciqe" in metrics and "uiqm" in metrics:
            print(
                f"  UCIQE={metrics['uciqe']['mean']:.4f} | UIQM={metrics['uiqm']['mean']:.4f}"
            )

        if args.output_dir is not None:
            csv_path = args.output_dir / f"{label}_quality.csv"
            json_path = args.output_dir / f"{label}_summary.json"
            df.to_csv(csv_path, index=False)
            json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if args.output_dir is not None:
        combined_path = args.output_dir / "all_summaries.json"
        combined_path.write_text(json.dumps(all_summaries, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
