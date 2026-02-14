import time
import numpy as np

from .backend import get_warp_device, has_warp, resolve_device, wp
from .geometry import aabb
from .sdf import build_sdf_accel, orient_mesh_outward, points_for_overlap_grid, signed_distance_to_mesh

try:
    from .warp_kernels import points_inside_halfspaces_kernel, sdf_intersection_count_kernel
except Exception:  # pragma: no cover
    points_inside_halfspaces_kernel = None
    sdf_intersection_count_kernel = None


EPS = 1e-7


def _downsample_tris_for_volume(tris: np.ndarray, max_tris: int | None) -> np.ndarray:
    if max_tris is None or max_tris <= 0 or tris.shape[0] <= max_tris:
        return tris
    idx = np.linspace(0, tris.shape[0] - 1, num=max_tris, dtype=np.int64)
    return tris[idx]


def _overlap_aabb(tris_a: np.ndarray, tris_b: np.ndarray) -> tuple[np.ndarray | None, np.ndarray | None]:
    min_a, max_a = aabb(tris_a)
    min_b, max_b = aabb(tris_b)
    min_v = np.maximum(min_a, min_b)
    max_v = np.minimum(max_a, max_b)
    if np.any(min_v >= max_v):
        return None, None
    return min_v, max_v


def _cell_volume_from_overlap(min_v: np.ndarray, max_v: np.ndarray, grid: int) -> float:
    step = (max_v - min_v) / float(grid - 1)
    cell_volume = float(step[0] * step[1] * step[2])
    return cell_volume if cell_volume > 0.0 else 0.0


def _planes_from_mesh_convex(tris: np.ndarray, eps: float = EPS) -> np.ndarray:
    tris = np.asarray(tris, dtype=np.float64)
    verts_all = tris.reshape(-1, 3)
    center = verts_all.mean(axis=0)
    planes: list[np.ndarray] = []

    for tri in tris:
        v0, v1, v2 = tri
        n = np.cross(v1 - v0, v2 - v0)
        n_norm = np.linalg.norm(n)
        if n_norm < eps:
            continue
        n = n / n_norm
        d = -float(np.dot(n, v0))
        # For convex meshes centroid should be inside; enforce inside as n.x + d <= 0.
        if float(np.dot(n, center) + d) > 0.0:
            n = -n
            d = -d
        planes.append(np.array([n[0], n[1], n[2], d], dtype=np.float64))

    if not planes:
        raise ValueError("mesh has no valid triangle planes")

    p = np.vstack(planes)
    # Convexity guard: every vertex must satisfy every face half-space.
    signed = verts_all @ p[:, :3].T + p[:, 3][None, :]
    if np.max(signed) > 5e-4:
        raise ValueError("exact volume currently requires convex, closed meshes")
    return p.astype(np.float32)


def _candidate_vertices_from_planes(planes: np.ndarray, eps: float = EPS) -> np.ndarray:
    planes64 = np.asarray(planes, dtype=np.float64)
    n = planes64.shape[0]
    pts: list[np.ndarray] = []
    for i in range(n - 2):
        a0 = planes64[i, :3]
        d0 = planes64[i, 3]
        for j in range(i + 1, n - 1):
            a1 = planes64[j, :3]
            d1 = planes64[j, 3]
            for k in range(j + 1, n):
                a2 = planes64[k, :3]
                d2 = planes64[k, 3]
                m = np.stack([a0, a1, a2], axis=0)
                det = float(np.linalg.det(m))
                if abs(det) < 1e-10:
                    continue
                rhs = -np.array([d0, d1, d2], dtype=np.float64)
                x = np.linalg.solve(m, rhs)
                if np.all((planes64[:, :3] @ x + planes64[:, 3]) <= eps):
                    pts.append(x)
    if not pts:
        return np.zeros((0, 3), dtype=np.float32)
    pts_arr = np.asarray(pts, dtype=np.float64)
    uniq = np.unique(np.round(pts_arr, decimals=7), axis=0)
    return uniq.astype(np.float32)


def _inside_halfspaces_cpu(points: np.ndarray, planes: np.ndarray, eps: float = EPS) -> np.ndarray:
    if points.shape[0] == 0:
        return np.zeros((0,), dtype=bool)
    signed = points.astype(np.float64) @ planes[:, :3].astype(np.float64).T + planes[:, 3].astype(np.float64)[None, :]
    return np.all(signed <= eps, axis=1)


def _inside_halfspaces_warp(points: np.ndarray, planes: np.ndarray, device: str = "cuda", eps: float = EPS) -> np.ndarray:
    if not has_warp():
        raise RuntimeError("warp-lang is not installed; cannot run Warp backend")
    if points_inside_halfspaces_kernel is None:
        raise RuntimeError("warp points_inside_halfspaces_kernel is unavailable")
    if points.shape[0] == 0:
        return np.zeros((0,), dtype=bool)

    dev, _ = get_warp_device(device)
    p = wp.array(np.asarray(points, dtype=np.float32), dtype=wp.vec3, device=dev)
    pl = wp.array(np.asarray(planes, dtype=np.float32), dtype=wp.vec4, device=dev)
    out_mask = wp.zeros(points.shape[0], dtype=int, device=dev)
    wp.launch(
        kernel=points_inside_halfspaces_kernel,
        dim=points.shape[0],
        inputs=[p, pl, planes.shape[0], float(eps), out_mask],
        device=dev,
    )
    return out_mask.numpy().astype(bool)


def _convex_hull_volume(points: np.ndarray, eps: float = EPS) -> float:
    pts = np.asarray(points, dtype=np.float64)
    m = pts.shape[0]
    if m < 4:
        return 0.0

    faces: dict[tuple[int, ...], tuple[np.ndarray, list[int]]] = {}

    for i in range(m - 2):
        p0 = pts[i]
        for j in range(i + 1, m - 1):
            p1 = pts[j]
            for k in range(j + 1, m):
                p2 = pts[k]
                n = np.cross(p1 - p0, p2 - p0)
                n_norm = float(np.linalg.norm(n))
                if n_norm < eps:
                    continue
                n = n / n_norm
                d = -float(np.dot(n, p0))
                side = pts @ n + d
                if np.any(side > eps) and np.any(side < -eps):
                    continue
                if np.all(side <= eps):
                    n_out = n
                    d_out = d
                else:
                    n_out = -n
                    d_out = -d
                    side = -side
                on = np.where(np.abs(side) <= 1e-5)[0]
                if on.shape[0] < 3:
                    continue
                key = tuple(sorted(int(x) for x in on.tolist()))
                if key not in faces:
                    faces[key] = (np.array([n_out[0], n_out[1], n_out[2], d_out], dtype=np.float64), list(on))

    if not faces:
        return 0.0

    vol = 0.0
    for plane, idx in faces.values():
        n = plane[:3]
        poly = pts[np.asarray(idx, dtype=np.int32)]
        c = poly.mean(axis=0)
        axis = int(np.argmax(np.abs(n)))
        coords = np.delete(poly, axis, axis=1)
        cc = np.delete(c, axis)
        ang = np.arctan2(coords[:, 1] - cc[1], coords[:, 0] - cc[0])
        order = np.argsort(ang)
        poly = poly[order]
        if poly.shape[0] < 3:
            continue
        tri_n = np.cross(poly[1] - poly[0], poly[2] - poly[0])
        if np.dot(tri_n, n) < 0.0:
            poly = poly[::-1]
        v0 = poly[0]
        for i in range(1, poly.shape[0] - 1):
            v1 = poly[i]
            v2 = poly[i + 1]
            vol += float(np.dot(v0, np.cross(v1, v2))) / 6.0

    return abs(vol)


def intersection_volume_exact_cpu(
    tris_a: np.ndarray,
    tris_b: np.ndarray,
) -> float:
    """
    Exact intersection volume for convex, closed meshes:
    build intersection polyhedron from half-space constraints and compute volume.
    """
    # Exact volume relies on a closed convex surface representation.
    # Uniform face subsampling can break closure/watertightness, so we
    # intentionally ignore max_tris for the exact pipeline.
    tris_a = np.asarray(tris_a, dtype=np.float32)
    tris_b = np.asarray(tris_b, dtype=np.float32)

    min_v, max_v = _overlap_aabb(tris_a, tris_b)
    if min_v is None or max_v is None:
        return 0.0

    planes_a = _planes_from_mesh_convex(tris_a)
    planes_b = _planes_from_mesh_convex(tris_b)
    planes = np.vstack([planes_a, planes_b]).astype(np.float32)

    candidates = _candidate_vertices_from_planes(planes)
    if candidates.shape[0] == 0:
        return 0.0
    inside = _inside_halfspaces_cpu(candidates, planes)
    verts = candidates[inside]
    return _convex_hull_volume(verts)


def intersection_volume_exact_warp(
    tris_a: np.ndarray,
    tris_b: np.ndarray,
    device: str = "cuda",
) -> float:
    """
    Exact intersection volume for convex, closed meshes.
    Uses Warp to classify candidate vertices against intersection half-spaces.
    """
    # Exact volume relies on a closed convex surface representation.
    # Uniform face subsampling can break closure/watertightness, so we
    # intentionally ignore max_tris for the exact pipeline.
    tris_a = np.asarray(tris_a, dtype=np.float32)
    tris_b = np.asarray(tris_b, dtype=np.float32)

    min_v, max_v = _overlap_aabb(tris_a, tris_b)
    if min_v is None or max_v is None:
        return 0.0

    planes_a = _planes_from_mesh_convex(tris_a)
    planes_b = _planes_from_mesh_convex(tris_b)
    planes = np.vstack([planes_a, planes_b]).astype(np.float32)
    candidates = _candidate_vertices_from_planes(planes)
    if candidates.shape[0] == 0:
        return 0.0

    inside = _inside_halfspaces_warp(candidates, planes, device=device)
    verts = candidates[inside]
    return _convex_hull_volume(verts)


def intersection_volume_approx_cpu(
    tris_a: np.ndarray,
    tris_b: np.ndarray,
    grid: int = 56,
    max_tris: int | None = 12000,
) -> float:
    tris_a = orient_mesh_outward(_downsample_tris_for_volume(tris_a, max_tris))
    tris_b = orient_mesh_outward(_downsample_tris_for_volume(tris_b, max_tris))
    accel_a = build_sdf_accel(tris_a)
    accel_b = build_sdf_accel(tris_b)
    points, min_v, max_v = points_for_overlap_grid(tris_a, tris_b, grid)
    if points.shape[0] == 0:
        return 0.0
    cell_volume = _cell_volume_from_overlap(min_v, max_v, grid)
    if cell_volume == 0.0:
        return 0.0

    count_inside = 0
    for p in points:
        if signed_distance_to_mesh(p, tris_a, accel=accel_a) <= 0.0 and signed_distance_to_mesh(p, tris_b, accel=accel_b) <= 0.0:
            count_inside += 1
    return float(count_inside) * cell_volume


def intersection_volume_approx_warp(
    tris_a: np.ndarray,
    tris_b: np.ndarray,
    grid: int = 56,
    device: str = "cuda",
    max_tris: int | None = 12000,
) -> float:
    if not has_warp():
        raise RuntimeError("warp-lang is not installed; cannot run Warp backend")
    if sdf_intersection_count_kernel is None:
        raise RuntimeError("warp sdf_intersection_count_kernel is unavailable")

    tris_a = orient_mesh_outward(_downsample_tris_for_volume(tris_a, max_tris))
    tris_b = orient_mesh_outward(_downsample_tris_for_volume(tris_b, max_tris))
    points, min_v, max_v = points_for_overlap_grid(tris_a, tris_b, grid)
    if points.shape[0] == 0:
        return 0.0
    cell_volume = _cell_volume_from_overlap(min_v, max_v, grid)
    if cell_volume == 0.0:
        return 0.0

    dev, _ = get_warp_device(device)
    p = wp.array(np.asarray(points, dtype=np.float32), dtype=wp.vec3, device=dev)
    a = wp.array(np.asarray(tris_a, dtype=np.float32).reshape(-1, 3), dtype=wp.vec3, device=dev)
    b = wp.array(np.asarray(tris_b, dtype=np.float32).reshape(-1, 3), dtype=wp.vec3, device=dev)
    out_count = wp.zeros(1, dtype=int, device=dev)
    wp.launch(
        kernel=sdf_intersection_count_kernel,
        dim=points.shape[0],
        inputs=[p, a, b, tris_a.shape[0], tris_b.shape[0], out_count],
        device=dev,
    )
    return float(int(out_count.numpy()[0])) * cell_volume


def intersection_volume(
    tris_a: np.ndarray,
    tris_b: np.ndarray,
    approach: str = "exact",
    grid: int = 56,
    approx_max_tris: int | None = 12000,
) -> tuple[float, str]:
    """
    Warp-first volume pipeline similar to collision_auto.
    approach:
      - exact: Warp exact (auto device) -> CPU exact fallback
      - approx: Warp SDF (auto device) -> CPU SDF fallback
    Returns (volume, path_used).
    """
    mode = approach.strip().lower()
    if mode not in ("exact", "approx"):
        raise ValueError("approach must be one of: exact, approx")

    if mode == "exact":
        try:
            warp_device = resolve_device("auto")
            v = intersection_volume_exact_warp(tris_a, tris_b, device="auto")
            return v, f"warp-{warp_device}-exact"
        except Exception:
            v = intersection_volume_exact_cpu(tris_a, tris_b)
            return v, "cpu-exact"

    try:
        warp_device = resolve_device("auto")
        v = intersection_volume_approx_warp(tris_a, tris_b, grid=grid, device="auto", max_tris=approx_max_tris)
        return v, f"warp-{warp_device}-approx"
    except Exception:
        v = intersection_volume_approx_cpu(tris_a, tris_b, grid=grid, max_tris=approx_max_tris)
        return v, "cpu-approx"


def benchmark_intersection_volume(
    tris_a: np.ndarray,
    tris_b: np.ndarray,
    approach: str = "exact",
    grid: int = 56,
    approx_max_tris: int | None = 12000,
) -> dict[str, float]:
    """Timing helper for volume on the selected approach/path."""
    t0 = time.perf_counter()
    _, path = intersection_volume(
        tris_a,
        tris_b,
        approach=approach,
        grid=grid,
        approx_max_tris=approx_max_tris,
    )
    return {f"{path}_volume_sec": time.perf_counter() - t0}


def intersection_points_sdf_cpu(
    tris_a: np.ndarray,
    tris_b: np.ndarray,
    grid: int = 32,
    max_points: int | None = None,
) -> np.ndarray:
    tris_a = orient_mesh_outward(np.asarray(tris_a, dtype=np.float32))
    tris_b = orient_mesh_outward(np.asarray(tris_b, dtype=np.float32))
    accel_a = build_sdf_accel(tris_a)
    accel_b = build_sdf_accel(tris_b)
    points, _, _ = points_for_overlap_grid(tris_a, tris_b, grid)
    if points.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float32)

    if max_points is not None and max_points <= 0:
        return np.zeros((0, 3), dtype=np.float32)

    selected: list[np.ndarray] = []
    for p in points:
        if signed_distance_to_mesh(p, tris_a, accel=accel_a) <= 0.0 and signed_distance_to_mesh(p, tris_b, accel=accel_b) <= 0.0:
            selected.append(p)
            if max_points is not None and len(selected) >= max_points:
                break

    if not selected:
        return np.zeros((0, 3), dtype=np.float32)
    return np.asarray(selected, dtype=np.float32)
