"""End-to-end COLMAP reconstruction runner for controlled E0-E3 experiments.

Resolves the COLMAP executable dynamically (no hardcoded machine paths):
1. Explicit ``--colmap-exe`` argument
2. ``COLMAP_EXE`` environment variable
3. ``<repo_root>/tools/colmap/COLMAP.bat`` (local Windows CUDA release)
4. ``colmap`` on system ``PATH``
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from reconstruction.dense_reconstruction import run_dense_pipeline
from reconstruction.export_model import (
    export_mesh_to_obj,
    export_sparse_model,
    verify_mesh,
    verify_point_cloud,
)
from reconstruction.sparse_reconstruction import (
    load_camera_calibration,
    run_sparse_pipeline,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def resolve_colmap_executable(explicit: Path | None = None) -> Path:
    """Locate the COLMAP executable without hardcoding user-specific paths."""
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(explicit)
    env_exe = os.environ.get("COLMAP_EXE")
    if env_exe:
        candidates.append(Path(env_exe))
    candidates.append(REPO_ROOT / "tools" / "colmap" / "COLMAP.bat")

    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()

    on_path = shutil.which("colmap")
    if on_path:
        return Path(on_path).resolve()

    raise FileNotFoundError(
        "Could not locate COLMAP executable. Install COLMAP to tools/colmap/COLMAP.bat, "
        "set COLMAP_EXE, or pass --colmap-exe."
    )


def run_colmap_command(cmd: list[str], log_path: Path) -> tuple[float, str]:
    """Execute a COLMAP command, save combined output to ``log_path``, and time it."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    elapsed = time.perf_counter() - start
    output = proc.stdout or ""
    log_path.write_text(
        f"$ {' '.join(cmd)}\n\n{output}\n\n[exit_code={proc.returncode} elapsed={elapsed:.3f}s]\n",
        encoding="utf-8",
    )
    if proc.returncode != 0:
        tail = "\n".join(output.splitlines()[-25:])
        raise RuntimeError(
            f"COLMAP command failed (exit {proc.returncode}). Log: {log_path}\n{tail}"
        )
    return elapsed, output


def get_colmap_version(colmap_exe: Path) -> str:
    """Return the first line of ``colmap -h`` identifying version and build."""
    proc = subprocess.run(
        [str(colmap_exe), "-h"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    for line in (proc.stdout or "").splitlines():
        if "COLMAP" in line:
            return line.strip()
    return "unknown"


def run_reconstruction(
    image_dir: Path,
    workspace_dir: Path,
    *,
    colmap_exe: Path | None = None,
    camera_model: str = "SIMPLE_RADIAL",
    single_camera: bool = True,
    camera_params: str | None = None,
    calibration_json: Path | None = None,
    feature_type: str = "SIFT",
    max_num_features: int = 8192,
    max_image_size: int = -1,
    matching_mode: str = "exhaustive",
    sequential_overlap: int = 10,
    use_gpu: bool = True,
    run_dense: bool = True,
    dense_max_image_size: int = 1600,
    geom_consistency: bool = True,
    run_mesh: bool = True,
    poisson_depth: int = 11,
    poisson_trim: float = 10.0,
    random_seed: int = 0,
    clean_workspace: bool = False,
) -> dict[str, Any]:
    """Run the full SfM -> MVS -> export -> verify workflow and save a manifest."""
    exe = resolve_colmap_executable(colmap_exe)
    if not image_dir.exists():
        raise FileNotFoundError(f"Image directory not found: {image_dir}")

    if calibration_json is not None:
        cal_model, cal_params = load_camera_calibration(calibration_json)
        if cal_model:
            camera_model = cal_model
        if cal_params:
            camera_params = cal_params

    if clean_workspace and workspace_dir.exists():
        shutil.rmtree(workspace_dir)

    workspace_dir.mkdir(parents=True, exist_ok=True)
    database_path = workspace_dir / "database.db"
    sparse_dir = workspace_dir / "sparse"
    dense_dir = workspace_dir / "dense"
    export_dir = workspace_dir / "export"
    log_dir = workspace_dir / "logs"

    manifest: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "colmap_exe": str(exe),
        "colmap_version": get_colmap_version(exe),
        "image_dir": str(image_dir),
        "workspace_dir": str(workspace_dir),
        "parameters": {
            "camera_model": camera_model,
            "single_camera": single_camera,
            "camera_params": camera_params,
            "calibration_json": str(calibration_json) if calibration_json else None,
            "feature_type": feature_type,
            "max_num_features": max_num_features,
            "max_image_size": max_image_size,
            "matching_mode": matching_mode,
            "sequential_overlap": sequential_overlap if matching_mode == "sequential" else None,
            "use_gpu": use_gpu,
            "run_dense": run_dense,
            "dense_max_image_size": dense_max_image_size if run_dense else None,
            "geom_consistency": geom_consistency if run_dense else None,
            "run_mesh": run_mesh if run_dense else None,
            "poisson_depth": poisson_depth if (run_dense and run_mesh) else None,
            "poisson_trim": poisson_trim if (run_dense and run_mesh) else None,
            "random_seed": random_seed,
        },
        "status": "running",
    }

    total_start = time.perf_counter()
    try:
        sparse_result = run_sparse_pipeline(
            colmap_exe=exe,
            image_dir=image_dir,
            database_path=database_path,
            sparse_dir=sparse_dir,
            log_dir=log_dir,
            run_cmd=run_colmap_command,
            camera_model=camera_model,
            single_camera=single_camera,
            camera_params=camera_params,
            feature_type=feature_type,
            max_num_features=max_num_features,
            max_image_size=max_image_size,
            matching_mode=matching_mode,
            sequential_overlap=sequential_overlap,
            use_gpu=use_gpu,
            random_seed=random_seed,
        )
        manifest["sparse"] = sparse_result

        best_model_str = sparse_result.get("best_model_dir")
        if not best_model_str:
            manifest["status"] = "failed_sparse"
            raise RuntimeError(f"No sparse reconstruction produced in {sparse_dir}")

        best_model = Path(best_model_str)
        exports = export_sparse_model(
            colmap_exe=exe,
            sparse_model_dir=best_model,
            export_dir=export_dir,
            log_dir=log_dir,
            run_cmd=run_colmap_command,
        )
        verification: dict[str, Any] = {
            "sparse_ply": verify_point_cloud(Path(exports["sparse_ply"])),
        }

        if run_dense:
            dense_result = run_dense_pipeline(
                colmap_exe=exe,
                image_dir=image_dir,
                sparse_model_dir=best_model,
                dense_dir=dense_dir,
                log_dir=log_dir,
                run_cmd=run_colmap_command,
                max_image_size=dense_max_image_size,
                geom_consistency=geom_consistency,
                run_mesh=run_mesh,
                poisson_depth=poisson_depth,
                poisson_trim=poisson_trim,
            )
            manifest["dense"] = dense_result

            fused_str = dense_result["outputs"].get("fused_ply")
            if fused_str:
                exports["fused_ply"] = fused_str
                verification["fused_ply"] = verify_point_cloud(Path(fused_str))

            meshed_str = dense_result["outputs"].get("meshed_ply")
            if meshed_str:
                meshed_ply = Path(meshed_str)
                exports["meshed_ply"] = meshed_str
                verification["meshed_ply"] = verify_mesh(meshed_ply)
                meshed_obj = export_mesh_to_obj(meshed_ply, export_dir / "meshed-poisson.obj")
                exports["meshed_obj"] = str(meshed_obj)
                verification["meshed_obj"] = verify_mesh(meshed_obj)

        manifest["exports"] = exports
        manifest["verification"] = verification
        manifest["status"] = "completed"
    except Exception as exc:
        if manifest["status"] == "running":
            manifest["status"] = "failed"
        manifest["error"] = str(exc)
        raise
    finally:
        manifest["total_elapsed_sec"] = round(time.perf_counter() - total_start, 3)
        manifest_path = workspace_dir / "run_manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return manifest


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run COLMAP SfM/MVS reconstruction pipeline and export verified models."
    )
    parser.add_argument("--image-dir", type=Path, required=True, help="Input image folder.")
    parser.add_argument("--workspace-dir", type=Path, required=True, help="Output workspace.")
    parser.add_argument("--colmap-exe", type=Path, default=None, help="Path to COLMAP binary/.bat.")
    parser.add_argument("--camera-model", type=str, default="SIMPLE_RADIAL")
    parser.add_argument("--multi-camera", action="store_true", help="Do not share one camera.")
    parser.add_argument("--camera-params", type=str, default=None)
    parser.add_argument("--calibration-json", type=Path, default=None)
    parser.add_argument("--feature-type", type=str, default="SIFT")
    parser.add_argument("--max-num-features", type=int, default=8192)
    parser.add_argument("--max-image-size", type=int, default=-1)
    parser.add_argument(
        "--matching-mode",
        choices=["exhaustive", "sequential"],
        default="exhaustive",
    )
    parser.add_argument("--sequential-overlap", type=int, default=10)
    parser.add_argument("--cpu", action="store_true", help="Disable GPU acceleration.")
    parser.add_argument("--skip-dense", action="store_true", help="Run sparse SfM only.")
    parser.add_argument("--dense-max-image-size", type=int, default=1600)
    parser.add_argument("--photometric-only", action="store_true")
    parser.add_argument("--skip-mesh", action="store_true", help="Skip Poisson mesh step.")
    parser.add_argument("--poisson-depth", type=int, default=11)
    parser.add_argument("--poisson-trim", type=float, default=10.0)
    parser.add_argument("--random-seed", type=int, default=0)
    parser.add_argument("--clean", action="store_true", help="Delete existing workspace first.")
    return parser


def main() -> None:
    """CLI entry point for end-to-end COLMAP reconstruction."""
    args = _build_parser().parse_args()
    manifest = run_reconstruction(
        image_dir=args.image_dir,
        workspace_dir=args.workspace_dir,
        colmap_exe=args.colmap_exe,
        camera_model=args.camera_model,
        single_camera=not args.multi_camera,
        camera_params=args.camera_params,
        calibration_json=args.calibration_json,
        feature_type=args.feature_type,
        max_num_features=args.max_num_features,
        max_image_size=args.max_image_size,
        matching_mode=args.matching_mode,
        sequential_overlap=args.sequential_overlap,
        use_gpu=not args.cpu,
        run_dense=not args.skip_dense,
        dense_max_image_size=args.dense_max_image_size,
        geom_consistency=not args.photometric_only,
        run_mesh=not args.skip_mesh,
        poisson_depth=args.poisson_depth,
        poisson_trim=args.poisson_trim,
        random_seed=args.random_seed,
        clean_workspace=args.clean,
    )
    stats = manifest.get("sparse", {}).get("stats", {})
    print(
        f"[{manifest['status']}] {manifest['total_elapsed_sec']:.1f}s | "
        f"reg={stats.get('registered_images')}/{stats.get('images')} | "
        f"pts3D={stats.get('points3d')} | "
        f"reproj={stats.get('mean_reprojection_error')}px"
    )
    for name, info in manifest.get("verification", {}).items():
        if "num_points" in info:
            print(f"  {name}: readable={info['readable']} points={info['num_points']}")
        elif "num_triangles" in info:
            print(
                f"  {name}: readable={info['readable']} "
                f"verts={info['num_vertices']} tris={info['num_triangles']}"
            )


if __name__ == "__main__":
    main()
