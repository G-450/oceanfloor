"""Model export and Open3D verification helpers for COLMAP reconstructions."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import open3d as o3d


def export_sparse_model(
    colmap_exe: Path,
    sparse_model_dir: Path,
    export_dir: Path,
    log_dir: Path,
    run_cmd: Callable[[list[str], Path], tuple[float, str]],
) -> dict[str, str]:
    """Export sparse COLMAP model to TXT and PLY formats."""
    txt_dir = export_dir / "sparse_txt"
    txt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    sparse_ply = export_dir / "sparse.ply"

    run_cmd(
        [
            str(colmap_exe),
            "model_converter",
            "--input_path",
            str(sparse_model_dir),
            "--output_path",
            str(txt_dir),
            "--output_type",
            "TXT",
        ],
        log_dir / "09_export_sparse_txt.log",
    )
    run_cmd(
        [
            str(colmap_exe),
            "model_converter",
            "--input_path",
            str(sparse_model_dir),
            "--output_path",
            str(sparse_ply),
            "--output_type",
            "PLY",
        ],
        log_dir / "10_export_sparse_ply.log",
    )
    return {
        "sparse_txt_dir": str(txt_dir),
        "sparse_ply": str(sparse_ply),
    }


def export_mesh_to_obj(meshed_ply: Path, output_obj: Path) -> Path:
    """Convert a PLY mesh to OBJ using Open3D for broad viewer compatibility."""
    mesh = o3d.io.read_triangle_mesh(str(meshed_ply))
    if mesh.is_empty():
        raise RuntimeError(f"Loaded empty mesh from {meshed_ply}")
    output_obj.parent.mkdir(parents=True, exist_ok=True)
    ok = o3d.io.write_triangle_mesh(str(output_obj), mesh)
    if not ok:
        raise RuntimeError(f"Failed to write OBJ mesh to {output_obj}")
    return output_obj


def verify_point_cloud(ply_path: Path) -> dict[str, Any]:
    """Verify a point cloud loads cleanly in Open3D and return summary stats."""
    if not ply_path.exists():
        return {"path": str(ply_path), "exists": False, "readable": False}
    pcd = o3d.io.read_point_cloud(str(ply_path))
    n_pts = len(pcd.points)
    if n_pts == 0:
        return {"path": str(ply_path), "exists": True, "readable": False, "num_points": 0}
    bbox = pcd.get_axis_aligned_bounding_box()
    return {
        "path": str(ply_path),
        "exists": True,
        "readable": True,
        "num_points": int(n_pts),
        "has_colors": bool(pcd.has_colors()),
        "has_normals": bool(pcd.has_normals()),
        "bbox_extent": [round(float(x), 4) for x in bbox.get_extent()],
    }


def verify_mesh(mesh_path: Path) -> dict[str, Any]:
    """Verify a triangle mesh loads cleanly in Open3D and return summary stats."""
    if not mesh_path.exists():
        return {"path": str(mesh_path), "exists": False, "readable": False}
    mesh = o3d.io.read_triangle_mesh(str(mesh_path))
    n_verts = len(mesh.vertices)
    n_tris = len(mesh.triangles)
    if n_verts == 0 or n_tris == 0:
        return {
            "path": str(mesh_path),
            "exists": True,
            "readable": False,
            "num_vertices": int(n_verts),
            "num_triangles": int(n_tris),
        }
    bbox = mesh.get_axis_aligned_bounding_box()
    return {
        "path": str(mesh_path),
        "exists": True,
        "readable": True,
        "num_vertices": int(n_verts),
        "num_triangles": int(n_tris),
        "has_vertex_colors": bool(mesh.has_vertex_colors()),
        "bbox_extent": [round(float(x), 4) for x in bbox.get_extent()],
    }
