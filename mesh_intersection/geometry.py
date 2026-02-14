import numpy as np

EPS = 1e-8


def aabb(tris: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    verts = np.asarray(tris, dtype=np.float32).reshape(-1, 3)
    return verts.min(axis=0), verts.max(axis=0)


def _on_segment(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> bool:
    return (
        
        min(a[0], c[0]) - EPS <= b[0] <= max(a[0], c[0]) + EPS
        and min(a[1], c[1]) - EPS <= b[1] <= max(a[1], c[1]) + EPS
    )


def _segments_intersect_2d(p0: np.ndarray, p1: np.ndarray, q0: np.ndarray, q1: np.ndarray) -> bool:
    def orient(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    o1 = orient(p0, p1, q0)
    o2 = orient(p0, p1, q1)
    o3 = orient(q0, q1, p0)
    o4 = orient(q0, q1, p1)

    if o1 * o2 < 0.0 and o3 * o4 < 0.0:
        return True
    if abs(o1) < EPS and _on_segment(p0, q0, p1):
        return True
    if abs(o2) < EPS and _on_segment(p0, q1, p1):
        return True
    if abs(o3) < EPS and _on_segment(q0, p0, q1):
        return True
    if abs(o4) < EPS and _on_segment(q0, p1, q1):
        return True
    return False


def _point_in_tri_2d(p: np.ndarray, tri: np.ndarray) -> bool:
    a, b, c = tri
    v0 = c - a
    v1 = b - a
    v2 = p - a

    d00 = float(np.dot(v0, v0))
    d01 = float(np.dot(v0, v1))
    d02 = float(np.dot(v0, v2))
    d11 = float(np.dot(v1, v1))
    d12 = float(np.dot(v1, v2))

    denom = d00 * d11 - d01 * d01
    if abs(denom) < EPS:
        return False
    inv = 1.0 / denom
    u = (d11 * d02 - d01 * d12) * inv
    v = (d00 * d12 - d01 * d02) * inv
    return u >= -EPS and v >= -EPS and (u + v) <= 1.0 + EPS


def segment_triangle_intersect(p0: np.ndarray, p1: np.ndarray, t0: np.ndarray, t1: np.ndarray, t2: np.ndarray) -> bool:
    d = p1 - p0
    e1 = t1 - t0
    e2 = t2 - t0
    h = np.cross(d, e2)
    a = np.dot(e1, h)
    if -EPS < a < EPS:
        return False
    f = 1.0 / a
    s = p0 - t0
    u = f * np.dot(s, h)
    if u < -EPS or u > 1.0 + EPS:
        return False
    q = np.cross(s, e1)
    v = f * np.dot(d, q)
    if v < -EPS or (u + v) > 1.0 + EPS:
        return False
    t = f * np.dot(e2, q)
    return -EPS <= t <= 1.0 + EPS


def tri_tri_intersect(t1: np.ndarray, t2: np.ndarray) -> bool:
    p0, p1, p2 = t1
    q0, q1, q2 = t2

    n1 = np.cross(p1 - p0, p2 - p0)
    n2 = np.cross(q1 - q0, q2 - q0)
    n1_len = np.linalg.norm(n1)
    n2_len = np.linalg.norm(n2)
    if n1_len < EPS or n2_len < EPS:
        return False

    n1 = n1 / n1_len
    n2 = n2 / n2_len

    d1 = -np.dot(n1, p0)
    d2 = -np.dot(n2, q0)

    dq = np.array([np.dot(n1, q0) + d1, np.dot(n1, q1) + d1, np.dot(n1, q2) + d1])
    dp = np.array([np.dot(n2, p0) + d2, np.dot(n2, p1) + d2, np.dot(n2, p2) + d2])

    if np.all(dq > EPS) or np.all(dq < -EPS):
        return False
    if np.all(dp > EPS) or np.all(dp < -EPS):
        return False

    if np.all(np.abs(dq) < 1e-6) and np.all(np.abs(dp) < 1e-6):
        axis = int(np.argmax(np.abs(n1)))
        t1_2d = np.delete(t1, axis, axis=1)
        t2_2d = np.delete(t2, axis, axis=1)

        edges1 = [(t1_2d[i], t1_2d[(i + 1) % 3]) for i in range(3)]
        edges2 = [(t2_2d[i], t2_2d[(i + 1) % 3]) for i in range(3)]

        for a0, a1 in edges1:
            for b0, b1 in edges2:
                if _segments_intersect_2d(a0, a1, b0, b1):
                    return True

        return _point_in_tri_2d(t1_2d[0], t2_2d) or _point_in_tri_2d(t2_2d[0], t1_2d)

    for a, b in ((p0, p1), (p1, p2), (p2, p0)):
        if segment_triangle_intersect(a, b, q0, q1, q2):
            return True
    for a, b in ((q0, q1), (q1, q2), (q2, q0)):
        if segment_triangle_intersect(a, b, p0, p1, p2):
            return True

    return False
