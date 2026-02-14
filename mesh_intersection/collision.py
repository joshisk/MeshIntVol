import numpy as np
import time

from .sdf import build_sdf_accel, orient_mesh_outward, points_for_overlap_grid, signed_distance_to_mesh
from .backend import get_warp_device, has_cuda, has_warp, resolve_device, wp
from .bvh import BVHNode, build_bvh, collision_bvh_cpu as _collision_bvh_cpu

try:
    from .warp_kernels import collision_bruteforce_kernel, collision_bvh_leafpair_kernel, sdf_collision_kernel
except Exception:  # pragma: no cover
    collision_bruteforce_kernel = None
    collision_bvh_leafpair_kernel = None
    sdf_collision_kernel = None


def _downsample_tris_for_benchmark(tris: np.ndarray, max_tris: int | None) -> np.ndarray:
    if max_tris is None or max_tris <= 0 or tris.shape[0] <= max_tris:
        return tris
    idx = np.linspace(0, tris.shape[0] - 1, num=max_tris, dtype=np.int64)
    return tris[idx]


def collision_sdf_cpu(tris_a: np.ndarray, tris_b: np.ndarray, grid: int = 48) -> bool:
    """SDF-based approximate collision test by sampling overlap AABB."""
    tris_a = orient_mesh_outward(np.asarray(tris_a, dtype=np.float32))
    tris_b = orient_mesh_outward(np.asarray(tris_b, dtype=np.float32))
    accel_a = build_sdf_accel(tris_a)
    accel_b = build_sdf_accel(tris_b)
    points, _, _ = points_for_overlap_grid(tris_a, tris_b, grid)
    if points.shape[0] == 0:
        return False
    for p in points:
        if signed_distance_to_mesh(p, tris_a, accel=accel_a) <= 0.0 and signed_distance_to_mesh(p, tris_b, accel=accel_b) <= 0.0:
            return True
    return False


def collision_bvh_cpu(tris_a: np.ndarray, tris_b: np.ndarray, leaf_size: int = 8) -> bool:
    """Exact triangle collision using BVH broad-phase + tri-tri narrow-phase."""
    return _collision_bvh_cpu(tris_a, tris_b, leaf_size=leaf_size)


def _collect_bvh_leaves(node: BVHNode, out: list[np.ndarray]) -> None:
    if node.is_leaf:
        assert node.tri_indices is not None
        out.append(node.tri_indices.astype(np.int32, copy=False))
        return
    assert node.left is not None and node.right is not None
    _collect_bvh_leaves(node.left, out)
    _collect_bvh_leaves(node.right, out)


def _flatten_bvh_leaves(tris: np.ndarray, leaf_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    root = build_bvh(tris, leaf_size=leaf_size)
    leaf_tris: list[np.ndarray] = []
    _collect_bvh_leaves(root, leaf_tris)
    if not leaf_tris:
        return (
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0,), dtype=np.int32),
            np.zeros((0,), dtype=np.int32),
            np.zeros((0,), dtype=np.int32),
        )

    mins = np.empty((len(leaf_tris), 3), dtype=np.float32)
    maxs = np.empty((len(leaf_tris), 3), dtype=np.float32)
    offsets = np.empty((len(leaf_tris),), dtype=np.int32)
    counts = np.empty((len(leaf_tris),), dtype=np.int32)
    tri_indices = np.concatenate(leaf_tris).astype(np.int32, copy=False)

    off = 0
    for i, idx in enumerate(leaf_tris):
        verts = tris[idx].reshape(-1, 3)
        mins[i] = verts.min(axis=0)
        maxs[i] = verts.max(axis=0)
        cnt = int(idx.shape[0])
        offsets[i] = off
        counts[i] = cnt
        off += cnt

    return mins, maxs, offsets, counts, tri_indices


def collision_exact_warp(tris_a: np.ndarray, tris_b: np.ndarray, device: str = "cuda") -> bool:
    """Exact triangle collision on Warp via BVH leaf broad-phase + tri-tri narrow-phase."""
    if not has_warp():
        raise RuntimeError("warp-lang is not installed; cannot run Warp backend")
    if collision_bvh_leafpair_kernel is None and collision_bruteforce_kernel is None:
        raise RuntimeError("warp exact-collision kernels are unavailable")

    tris_a = np.asarray(tris_a, dtype=np.float32)
    tris_b = np.asarray(tris_b, dtype=np.float32)
    if tris_a.shape[0] == 0 or tris_b.shape[0] == 0:
        return False

    dev, _ = get_warp_device(device)
    a = wp.array(tris_a.reshape(-1, 3), dtype=wp.vec3, device=dev)
    b = wp.array(tris_b.reshape(-1, 3), dtype=wp.vec3, device=dev)
    out_hit = wp.zeros(1, dtype=int, device=dev)

    if collision_bvh_leafpair_kernel is not None:
        leaf_min_a, leaf_max_a, leaf_off_a, leaf_count_a, leaf_tri_idx_a = _flatten_bvh_leaves(tris_a, leaf_size=8)
        leaf_min_b, leaf_max_b, leaf_off_b, leaf_count_b, leaf_tri_idx_b = _flatten_bvh_leaves(tris_b, leaf_size=8)
        if leaf_min_a.shape[0] == 0 or leaf_min_b.shape[0] == 0:
            return False

        lmin_a = wp.array(leaf_min_a, dtype=wp.vec3, device=dev)
        lmax_a = wp.array(leaf_max_a, dtype=wp.vec3, device=dev)
        loff_a = wp.array(leaf_off_a, dtype=int, device=dev)
        lcnt_a = wp.array(leaf_count_a, dtype=int, device=dev)
        lidx_a = wp.array(leaf_tri_idx_a, dtype=int, device=dev)

        lmin_b = wp.array(leaf_min_b, dtype=wp.vec3, device=dev)
        lmax_b = wp.array(leaf_max_b, dtype=wp.vec3, device=dev)
        loff_b = wp.array(leaf_off_b, dtype=int, device=dev)
        lcnt_b = wp.array(leaf_count_b, dtype=int, device=dev)
        lidx_b = wp.array(leaf_tri_idx_b, dtype=int, device=dev)

        pair_count = int(leaf_min_a.shape[0]) * int(leaf_min_b.shape[0])
        wp.launch(
            kernel=collision_bvh_leafpair_kernel,
            dim=pair_count,
            inputs=[
                a,
                b,
                lmin_a,
                lmax_a,
                loff_a,
                lcnt_a,
                lidx_a,
                lmin_b,
                lmax_b,
                loff_b,
                lcnt_b,
                lidx_b,
                leaf_min_b.shape[0],
                out_hit,
            ],
            device=dev,
        )
    else:
        total = int(tris_a.shape[0]) * int(tris_b.shape[0])
        wp.launch(
            kernel=collision_bruteforce_kernel,
            dim=total,
            inputs=[a, b, tris_a.shape[0], tris_b.shape[0], out_hit],
            device=dev,
        )
    return bool(int(out_hit.numpy()[0]))


def collision_sdf_warp(tris_a: np.ndarray, tris_b: np.ndarray, grid: int = 64, device: str = "auto") -> bool:
    if not has_warp():
        raise RuntimeError("warp-lang is not installed; cannot run Warp backend")
    if sdf_collision_kernel is None:
        raise RuntimeError("warp sdf_collision_kernel is unavailable")

    points, _, _ = points_for_overlap_grid(tris_a, tris_b, grid)
    if points.shape[0] == 0:
        return False

    tris_a = orient_mesh_outward(np.asarray(tris_a, dtype=np.float32))
    tris_b = orient_mesh_outward(np.asarray(tris_b, dtype=np.float32))

    dev, _ = get_warp_device(device)
    p = wp.array(points, dtype=wp.vec3, device=dev)
    a = wp.array(tris_a.reshape(-1, 3), dtype=wp.vec3, device=dev)
    b = wp.array(tris_b.reshape(-1, 3), dtype=wp.vec3, device=dev)
    out_hit = wp.zeros(1, dtype=int, device=dev)

    wp.launch(
        kernel=sdf_collision_kernel,
        dim=points.shape[0],
        inputs=[p, a, b, tris_a.shape[0], tris_b.shape[0], out_hit],
        device=dev,
    )
    return bool(int(out_hit.numpy()[0]))


def collision_auto(
    tris_a: np.ndarray,
    tris_b: np.ndarray,
    approach: str = "exact",
    grid: int = 64,
    leaf_size: int = 8,
) -> tuple[bool, str]:
    """
    Prefer CUDA Warp path when available; fallback to CPU if unavailable or failing.
    approach:
      - exact: Warp tri-tri brute-force (CUDA), fallback CPU BVH
      - approx: Warp SDF (auto device), fallback CPU SDF
    Returns (collision_hit, path_used).
    """
    mode = approach.strip().lower()
    if mode not in ("exact", "approx"):
        raise ValueError("approach must be one of: exact, approx")

    if mode == "exact":
        if not has_cuda():
            return collision_bvh_cpu(tris_a, tris_b, leaf_size=leaf_size), "cpu-bvh-exact"
        try:
            return collision_exact_warp(tris_a, tris_b, device="cuda"), "warp-cuda-exact"
        except Exception:
            return collision_bvh_cpu(tris_a, tris_b, leaf_size=leaf_size), "cpu-bvh-exact"

    try:
        warp_device = resolve_device("auto")
        return collision_sdf_warp(tris_a, tris_b, grid=grid, device="auto"), f"warp-{warp_device}-approx"
    except Exception:
        return collision_sdf_cpu(tris_a, tris_b, grid=grid), "cpu-sdf-approx"


def benchmark_collision(
    tris_a: np.ndarray,
    tris_b: np.ndarray,
    approach: str = "exact",
    grid: int = 64,
    max_tris: int | None = 12000,
    leaf_size: int = 8,
) -> dict[str, float]:
    """Timing helper for collision on the selected approach/path."""
    tris_a_bench = _downsample_tris_for_benchmark(tris_a, max_tris)
    tris_b_bench = _downsample_tris_for_benchmark(tris_b, max_tris)

    t0 = time.perf_counter()
    _, path = collision_auto(
        tris_a_bench,
        tris_b_bench,
        approach=approach,
        grid=grid,
        leaf_size=leaf_size,
    )
    return {f"{path}_collision_sec": time.perf_counter() - t0}
