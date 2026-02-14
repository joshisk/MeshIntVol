from dataclasses import dataclass
import numpy as np

from .geometry import tri_tri_intersect


@dataclass(slots=True)
class BVHNode:
    min_v: np.ndarray
    max_v: np.ndarray
    left: "BVHNode | None" = None
    right: "BVHNode | None" = None
    tri_indices: np.ndarray | None = None

    @property
    def is_leaf(self) -> bool:
        return self.tri_indices is not None


def _aabb_for_indices(tris: np.ndarray, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    verts = tris[idx].reshape(-1, 3)
    return verts.min(axis=0), verts.max(axis=0)


def _centroids_for_indices(tris: np.ndarray, idx: np.ndarray) -> np.ndarray:
    return tris[idx].mean(axis=1)


def aabb_overlap(min_a: np.ndarray, max_a: np.ndarray, min_b: np.ndarray, max_b: np.ndarray) -> bool:
    return bool(np.all(max_a >= min_b) and np.all(max_b >= min_a))


def build_bvh(tris: np.ndarray, leaf_size: int = 8) -> BVHNode:
    tris = np.asarray(tris, dtype=np.float32)
    if tris.ndim != 3 or tris.shape[1:] != (3, 3):
        raise ValueError("tris must be shaped (N, 3, 3)")
    if tris.shape[0] == 0:
        raise ValueError("tris must contain at least one triangle")
    if leaf_size < 1:
        raise ValueError("leaf_size must be >= 1")

    all_idx = np.arange(tris.shape[0], dtype=np.int32)
    return _build_node(tris, all_idx, leaf_size)


def _build_node(tris: np.ndarray, idx: np.ndarray, leaf_size: int) -> BVHNode:
    min_v, max_v = _aabb_for_indices(tris, idx)
    if idx.shape[0] <= leaf_size:
        return BVHNode(min_v=min_v, max_v=max_v, tri_indices=idx)

    centroids = _centroids_for_indices(tris, idx)
    extents = centroids.max(axis=0) - centroids.min(axis=0)
    axis = int(np.argmax(extents))

    order = np.argsort(centroids[:, axis], kind="mergesort")
    sorted_idx = idx[order]
    mid = sorted_idx.shape[0] // 2
    if mid == 0 or mid == sorted_idx.shape[0]:
        return BVHNode(min_v=min_v, max_v=max_v, tri_indices=idx)

    left = _build_node(tris, sorted_idx[:mid], leaf_size)
    right = _build_node(tris, sorted_idx[mid:], leaf_size)
    return BVHNode(min_v=min_v, max_v=max_v, left=left, right=right)


def collision_bvh_cpu(tris_a: np.ndarray, tris_b: np.ndarray, leaf_size: int = 8) -> bool:
    tris_a = np.asarray(tris_a, dtype=np.float32)
    tris_b = np.asarray(tris_b, dtype=np.float32)
    if tris_a.shape[0] == 0 or tris_b.shape[0] == 0:
        return False

    bvh_a = build_bvh(tris_a, leaf_size=leaf_size)
    bvh_b = build_bvh(tris_b, leaf_size=leaf_size)
    return _bvh_intersect(bvh_a, bvh_b, tris_a, tris_b)


def _bvh_intersect(node_a: BVHNode, node_b: BVHNode, tris_a: np.ndarray, tris_b: np.ndarray) -> bool:
    stack: list[tuple[BVHNode, BVHNode]] = [(node_a, node_b)]
    while stack:
        a, b = stack.pop()
        if not aabb_overlap(a.min_v, a.max_v, b.min_v, b.max_v):
            continue

        if a.is_leaf and b.is_leaf:
            assert a.tri_indices is not None and b.tri_indices is not None
            for ia in a.tri_indices:
                tri_a = tris_a[ia]
                for ib in b.tri_indices:
                    if tri_tri_intersect(tri_a, tris_b[ib]):
                        return True
            continue

        if a.is_leaf:
            assert b.left is not None and b.right is not None
            stack.append((a, b.left))
            stack.append((a, b.right))
            continue

        if b.is_leaf:
            assert a.left is not None and a.right is not None
            stack.append((a.left, b))
            stack.append((a.right, b))
            continue

        assert a.left is not None and a.right is not None and b.left is not None and b.right is not None
        vol_a = float(np.prod(np.maximum(a.max_v - a.min_v, 0.0)))
        vol_b = float(np.prod(np.maximum(b.max_v - b.min_v, 0.0)))
        if vol_a >= vol_b:
            stack.append((a.left, b))
            stack.append((a.right, b))
        else:
            stack.append((a, b.left))
            stack.append((a, b.right))

    return False
