"""Dense Multi-View Stereo (MVS) and Poisson meshing helpers for COLMAP 4.2.x."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable


def run_dense_pipeline(
    colmap_exe: Path,
    image_dir: Path,
    sparse_model_dir: Path,
    dense_dir: Path,
    log_dir: Path,
    run_cmd: Callable[[list[str], Path], tuple[float, str]],
    *,
    max_image_size: int = 1600,
    geom_consistency: bool = True,
    input_type: str = "geometric",
    run_mesh: bool = True,
    poisson_depth: int = 11,
    poisson_trim: float = 10.0,
) -> dict[str, Any]:
    """Run image undistortion, PatchMatch stereo, stereo fusion, and optional Poisson mesh."""
    dense_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    timings: dict[str, float] = {}
    fused_ply = dense_dir / "fused.ply"
    meshed_ply = dense_dir / "meshed-poisson.ply"

    undistort_cmd = [
        str(colmap_exe),
        "image_undistorter",
        "--image_path",
        str(image_dir),
        "--input_path",
        str(sparse_model_dir),
        "--output_path",
        str(dense_dir),
        "--output_type",
        "COLMAP",
    ]
    if max_image_size > 0:
        undistort_cmd.extend(["--max_image_size", str(max_image_size)])
    t_undist, _ = run_cmd(undistort_cmd, log_dir / "05_image_undistorter.log")
    timings["undistort_sec"] = round(t_undist, 3)

    pm_cmd = [
        str(colmap_exe),
        "patch_match_stereo",
        "--workspace_path",
        str(dense_dir),
        "--workspace_format",
        "COLMAP",
        "--PatchMatchStereo.geom_consistency",
        "1" if geom_consistency else "0",
    ]
    if max_image_size > 0:
        pm_cmd.extend(["--PatchMatchStereo.max_image_size", str(max_image_size)])
    t_pm, _ = run_cmd(pm_cmd, log_dir / "06_patch_match_stereo.log")
    timings["patch_match_stereo_sec"] = round(t_pm, 3)

    fusion_input = input_type if geom_consistency else "photometric"
    fusion_cmd = [
        str(colmap_exe),
        "stereo_fusion",
        "--workspace_path",
        str(dense_dir),
        "--workspace_format",
        "COLMAP",
        "--input_type",
        fusion_input,
        "--output_type",
        "PLY",
        "--output_path",
        str(fused_ply),
    ]
    if max_image_size > 0:
        fusion_cmd.extend(["--StereoFusion.max_image_size", str(max_image_size)])
    t_fuse, _ = run_cmd(fusion_cmd, log_dir / "07_stereo_fusion.log")
    timings["stereo_fusion_sec"] = round(t_fuse, 3)

    outputs: dict[str, str | None] = {
        "fused_ply": str(fused_ply) if fused_ply.exists() else None,
        "meshed_ply": None,
    }

    if run_mesh and fused_ply.exists():
        mesh_cmd = [
            str(colmap_exe),
            "poisson_mesher",
            "--input_path",
            str(fused_ply),
            "--output_path",
            str(meshed_ply),
            "--PoissonMeshing.depth",
            str(poisson_depth),
            "--PoissonMeshing.trim",
            str(poisson_trim),
        ]
        t_mesh, _ = run_cmd(mesh_cmd, log_dir / "08_poisson_mesher.log")
        timings["poisson_mesher_sec"] = round(t_mesh, 3)
        outputs["meshed_ply"] = str(meshed_ply) if meshed_ply.exists() else None

    return {
        "outputs": outputs,
        "timings": timings,
    }
