import numpy as np
from dataclasses import dataclass

from .bvh import BVHNode, build_bvh
from .geometry import aabb

EPS = 1e-8
INSIDE_THRESHOLD = 2.0 * np.pi
SOLID_ANGLE_UNCERTAINTY = 0.35 * np.pi


@dataclass(slots=True)
class SDFAccel:
    tris: np.ndarray
    bvh: BVHNode | None


def _clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x


def _point_aabb_distance_sq(p: np.ndarray, min_v: np.ndarray, max_v: np.ndarray) -> float:
    d = np.maximum(0.0, np.maximum(min_v - p, p - max_v))
    return float(np.dot(d, d))


def build_sdf_accel(tris: np.ndarray, leaf_size: int = 8) -> SDFAccel:
    t = np.asarray(tris, dtype=np.float32)
    if t.shape[0] == 0:
        return SDFAccel(tris=t, bvh=None)
    return SDFAccel(tris=t, bvh=build_bvh(t, leaf_size=leaf_size))


def point_triangle_distance(p: np.ndarray, tri: np.ndarray) -> float:
    """Distance between point and triangle (Real-Time Collision Detection)."""
    a, b, c = tri
    ab = b - a
    ac = c - a
    ap = p - a

    d1 = np.dot(ab, ap)
    d2 = np.dot(ac, ap)
    if d1 <= 0.0 and d2 <= 0.0:
        return float(np.linalg.norm(ap))

    bp = p - b
    d3 = np.dot(ab, bp)
    d4 = np.dot(ac, bp)
    if d3 >= 0.0 and d4 <= d3:
        return float(np.linalg.norm(bp))

    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        v = d1 / (d1 - d3)
        proj = a + v * ab
        return float(np.linalg.norm(p - proj))

    cp = p - c
    d5 = np.dot(ab, cp)
    d6 = np.dot(ac, cp)
    if d6 >= 0.0 and d5 <= d6:
        return float(np.linalg.norm(cp))

    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        w = d2 / (d2 - d6)
        proj = a + w * ac
        return float(np.linalg.norm(p - proj))

    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        u = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        proj = b + u * (c - b)
        return float(np.linalg.norm(p - proj))

    n = np.cross(ab, ac)
    n_norm = np.linalg.norm(n)
    if n_norm < EPS:
        d_ab = np.linalg.norm(p - (a + _clamp(np.dot(p - a, ab) / (np.dot(ab, ab) + EPS), 0.0, 1.0) * ab))
        d_ac = np.linalg.norm(p - (a + _clamp(np.dot(p - a, ac) / (np.dot(ac, ac) + EPS), 0.0, 1.0) * ac))
        bc = c - b
        d_bc = np.linalg.norm(p - (b + _clamp(np.dot(p - b, bc) / (np.dot(bc, bc) + EPS), 0.0, 1.0) * bc))
        return float(min(d_ab, d_ac, d_bc))
    n_unit = n / n_norm
    return float(abs(np.dot(p - a, n_unit)))


def orient_mesh_outward(tris: np.ndarray) -> np.ndarray:
    """
    Orient triangle winding consistently outward using global centroid heuristic.
    This is robust for convex and many near-convex closed meshes.
    """
    t = np.asarray(tris, dtype=np.float32).copy()
    if t.shape[0] == 0:
        return t
    center = t.reshape(-1, 3).mean(axis=0)
    for i in range(t.shape[0]):
        v0, v1, v2 = t[i]
        n = np.cross(v1 - v0, v2 - v0)
        c = (v0 + v1 + v2) / 3.0
        if float(np.dot(n, c - center)) < 0.0:
            t[i, 1], t[i, 2] = t[i, 2].copy(), t[i, 1].copy()
    return t


def _ray_triangle_hit(origin: np.ndarray, direction: np.ndarray, tri: np.ndarray) -> bool:
    t0, t1, t2 = tri
    e1 = t1 - t0
    e2 = t2 - t0
    h = np.cross(direction, e2)
    a = np.dot(e1, h)
    if -EPS < a < EPS:
        return False
    f = 1.0 / a
    s = origin - t0
    u = f * np.dot(s, h)
    if u < -1e-6 or u > 1.0 + 1e-6:
        return False
    q = np.cross(s, e1)
    v = f * np.dot(direction, q)
    if v < -1e-6 or (u + v) > 1.0 + 1e-6:
        return False
    t = f * np.dot(e2, q)
    return t > 1e-8


def point_in_mesh_ray_multi(p: np.ndarray, tris: np.ndarray) -> bool:
    """Multi-direction odd-even ray test used as robust fallback near winding threshold."""
    dirs = (
        np.array([1.0, 0.0, 0.0], dtype=np.float32),
        np.array([0.0, 1.0, 0.0], dtype=np.float32),
        np.array([0.0, 0.0, 1.0], dtype=np.float32),
        np.array([1.0, 1.0, 0.5], dtype=np.float32),
        np.array([0.5, 1.0, 1.0], dtype=np.float32),
    )
    votes_inside = 0
    needed_votes = len(dirs) // 2 + 1
    for i, d in enumerate(dirs):
        d_norm = d / (np.linalg.norm(d) + EPS)
        # Deterministic tiny offset to avoid edge-aligned ray degeneracy.
        origin = p + np.array([1e-6 * (i + 1), -7e-7 * (i + 1), 5e-7 * (i + 1)], dtype=np.float32)
        hits = 0
        for tri in tris:
            if _ray_triangle_hit(origin, d_norm, tri):
                hits += 1
        if (hits & 1) == 1:
            votes_inside += 1
        # Early majority reached.
        if votes_inside >= needed_votes:
            return True
        # Early majority impossible with remaining rays.
        remaining = len(dirs) - (i + 1)
        if votes_inside + remaining < needed_votes:
            return False
    return votes_inside >= needed_votes


def solid_angle_sum(p: np.ndarray, tris: np.ndarray) -> float:
    total = 0.0
    for tri in tris:
        a = tri[0] - p
        b = tri[1] - p
        c = tri[2] - p

        la = np.linalg.norm(a)
        lb = np.linalg.norm(b)
        lc = np.linalg.norm(c)
        if la < EPS or lb < EPS or lc < EPS:
            return 4.0 * np.pi

        numerator = np.dot(a, np.cross(b, c))
        denominator = la * lb * lc + np.dot(a, b) * lc + np.dot(b, c) * la + np.dot(c, a) * lb
        total += 2.0 * np.arctan2(numerator, denominator)
    return float(total)


def point_in_mesh_solid_angle(p: np.ndarray, tris: np.ndarray) -> bool:
    """
    Inside test using signed solid angle sum.
    For closed, consistently-oriented meshes:
      abs(total) ~ 4*pi inside and ~0 outside.
    """
    total = solid_angle_sum(p, tris)
    mag = abs(total)
    if mag > INSIDE_THRESHOLD + SOLID_ANGLE_UNCERTAINTY:
        return True
    if mag < INSIDE_THRESHOLD - SOLID_ANGLE_UNCERTAINTY:
        return False
    return point_in_mesh_ray_multi(p, tris)


def unsigned_distance_to_mesh(p: np.ndarray, tris: np.ndarray, accel: SDFAccel | None = None) -> float:
    if accel is not None and accel.bvh is not None:
        best_sq = np.inf
        stack: list[BVHNode] = [accel.bvh]
        mesh = accel.tris
        while stack:
            node = stack.pop()
            if _point_aabb_distance_sq(p, node.min_v, node.max_v) >= best_sq:
                continue

            if node.is_leaf:
                assert node.tri_indices is not None
                for idx in node.tri_indices:
                    d = point_triangle_distance(p, mesh[idx])
                    if d <= 1e-7:
                        return 0.0
                    d_sq = d * d
                    if d_sq < best_sq:
                        best_sq = d_sq
                continue

            assert node.left is not None and node.right is not None
            d_left = _point_aabb_distance_sq(p, node.left.min_v, node.left.max_v)
            d_right = _point_aabb_distance_sq(p, node.right.min_v, node.right.max_v)
            # Push farther child first so nearer child is processed next (LIFO), improving pruning.
            if d_left < d_right:
                stack.append(node.right)
                stack.append(node.left)
            else:
                stack.append(node.left)
                stack.append(node.right)

        return 0.0 if not np.isfinite(best_sq) else float(np.sqrt(best_sq))

    d = np.inf
    for tri in tris:
        d = min(d, point_triangle_distance(p, tri))
        if d <= 1e-7:
            return 0.0
    return float(d)


def signed_distance_to_mesh(p: np.ndarray, tris: np.ndarray, accel: SDFAccel | None = None) -> float:
    d = unsigned_distance_to_mesh(p, tris, accel=accel)
    if d < 1e-7:
        return 0.0
    return -d if point_in_mesh_solid_angle(p, tris) else d


def points_for_overlap_grid(tris_a: np.ndarray, tris_b: np.ndarray, grid: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create cell-center points in AABB overlap region."""
    if grid < 2:
        raise ValueError("grid must be >= 2")

    min_a, max_a = aabb(tris_a)
    min_b, max_b = aabb(tris_b)
    min_v = np.maximum(min_a, min_b)
    max_v = np.minimum(max_a, max_b)
    if np.any(min_v >= max_v):
        return np.zeros((0, 3), dtype=np.float32), min_v, max_v

    xs = np.linspace(min_v[0], max_v[0], grid, dtype=np.float32)
    ys = np.linspace(min_v[1], max_v[1], grid, dtype=np.float32)
    zs = np.linspace(min_v[2], max_v[2], grid, dtype=np.float32)

    dx = xs[1] - xs[0]
    dy = ys[1] - ys[0]
    dz = zs[1] - zs[0]

    xs = xs[:-1] + 0.5 * dx
    ys = ys[:-1] + 0.5 * dy
    zs = zs[:-1] + 0.5 * dz

    pts = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), axis=-1).reshape(-1, 3)
    return pts.astype(np.float32), min_v, max_v
