#!/usr/bin/env python3

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


def parse_header(path: Path):
    header = []
    vertex_count = None
    properties = []
    with path.open("r", encoding="ascii", errors="replace") as f:
        for i, line in enumerate(f):
            stripped = line.rstrip("\n")
            header.append(stripped)
            if stripped.startswith("element vertex "):
                vertex_count = int(stripped.split()[2])
            elif stripped.startswith("property "):
                toks = stripped.split()
                if len(toks) == 3:
                    properties.append((toks[1], toks[2]))
            elif stripped == "end_header":
                return header, i + 1, vertex_count, properties
    raise ValueError("PLY header is missing end_header")


def load_ascii_vertex_block(path: Path, skiprows: int, vertex_count: int, columns):
    return np.loadtxt(
        path,
        skiprows=skiprows,
        max_rows=vertex_count,
        usecols=columns,
        dtype=np.float32,
    )


def recompute_normals(points: np.ndarray, reference_normals: np.ndarray, k: int, batch_size: int):
    tree = cKDTree(points)
    normals = np.empty_like(points, dtype=np.float32)
    for start in range(0, len(points), batch_size):
        end = min(start + batch_size, len(points))
        batch = points[start:end]
        _, neighbors = tree.query(batch, k=k, workers=-1)
        if neighbors.ndim == 1:
            neighbors = neighbors[:, None]
        neighbor_points = points[neighbors]
        centers = neighbor_points.mean(axis=1, keepdims=True)
        centered = neighbor_points - centers
        cov = np.einsum("bni,bnj->bij", centered, centered) / np.maximum(centered.shape[1] - 1, 1)
        _, eigvecs = np.linalg.eigh(cov)
        batch_normals = eigvecs[:, :, 0]
        if reference_normals is not None:
            dots = np.einsum("ij,ij->i", batch_normals, reference_normals[start:end])
            batch_normals[dots < 0.0] *= -1.0
        else:
            centroid = points.mean(axis=0)
            dirs = batch - centroid
            dots = np.einsum("ij,ij->i", batch_normals, dirs)
            batch_normals[dots < 0.0] *= -1.0
        lengths = np.linalg.norm(batch_normals, axis=1, keepdims=True)
        lengths[lengths == 0.0] = 1.0
        normals[start:end] = (batch_normals / lengths).astype(np.float32)
        print(f"processed {end}/{len(points)}")
    return normals


def write_ascii_ply(path: Path, points: np.ndarray, normals: np.ndarray):
    with path.open("w", encoding="ascii") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write("comment Recomputed normals with scripts/recompute_normals_ascii_ply.py\n")
        f.write(f"element vertex {len(points)}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("property float nx\n")
        f.write("property float ny\n")
        f.write("property float nz\n")
        f.write("end_header\n")
        for p, n in zip(points, normals):
            f.write(f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f} {n[0]:.6f} {n[1]:.6f} {n[2]:.6f}\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--k", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=50000)
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    header, skiprows, vertex_count, properties = parse_header(input_path)
    if vertex_count is None:
        raise ValueError("PLY missing element vertex")
    names = [name for _, name in properties]
    if names[:6] != ["x", "y", "z", "nx", "ny", "nz"]:
        raise ValueError(f"Expected first six properties x y z nx ny nz, got {names[:6]}")

    data = load_ascii_vertex_block(input_path, skiprows, vertex_count, (0, 1, 2, 3, 4, 5))
    points = data[:, :3]
    ref_normals = data[:, 3:6]
    print(f"loaded {len(points)} points")
    normals = recompute_normals(points, ref_normals, args.k, args.batch_size)
    write_ascii_ply(output_path, points, normals)
    print(f"wrote {output_path}")


if __name__ == "__main__":
    main()
