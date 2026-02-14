import warp as wp

EPS = 1e-8


@wp.func
def dot3(a: wp.vec3, b: wp.vec3):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


@wp.func
def cross3(a: wp.vec3, b: wp.vec3):
    return wp.vec3(
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


@wp.func
def clamp01(x: float):
    if x < 0.0:
        return 0.0
    if x > 1.0:
        return 1.0
    return x


@wp.func
def point_segment_distance(p: wp.vec3, a: wp.vec3, b: wp.vec3):
    ab = b - a
    denom = dot3(ab, ab)
    if denom < EPS:
        return wp.length(p - a)
    t = clamp01(dot3(p - a, ab) / denom)
    q = a + t * ab
    return wp.length(p - q)


@wp.func
def point_triangle_distance(p: wp.vec3, a: wp.vec3, b: wp.vec3, c: wp.vec3):
    # Closest-point-on-triangle region tests.
    ab = b - a
    ac = c - a
    ap = p - a

    d1 = dot3(ab, ap)
    d2 = dot3(ac, ap)
    if d1 <= 0.0 and d2 <= 0.0:
        return wp.length(ap)

    bp = p - b
    d3 = dot3(ab, bp)
    d4 = dot3(ac, bp)
    if d3 >= 0.0 and d4 <= d3:
        return wp.length(bp)

    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        v = d1 / (d1 - d3)
        q = a + v * ab
        return wp.length(p - q)

    cp = p - c
    d5 = dot3(ab, cp)
    d6 = dot3(ac, cp)
    if d6 >= 0.0 and d5 <= d6:
        return wp.length(cp)

    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        w = d2 / (d2 - d6)
        q = a + w * ac
        return wp.length(p - q)

    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        u = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        q = b + u * (c - b)
        return wp.length(p - q)

    n = cross3(ab, ac)
    n_len = wp.length(n)
    if n_len < EPS:
        d_ab = point_segment_distance(p, a, b)
        d_ac = point_segment_distance(p, a, c)
        d_bc = point_segment_distance(p, b, c)
        return wp.min(d_ab, wp.min(d_ac, d_bc))

    n = n / n_len
    return wp.abs(dot3(p - a, n))


@wp.func
def signed_distance_mesh(p: wp.vec3, tris: wp.array(dtype=wp.vec3), tri_count: int):
    d = float(1.0e30)
    for i in range(tri_count):
        a = tris[i * 3 + 0]
        b = tris[i * 3 + 1]
        c = tris[i * 3 + 2]
        td = point_triangle_distance(p, a, b, c)
        d = wp.min(d, td)
        if d <= 1.0e-7:
            return float(0.0)

    if d < 1.0e-7:
        return float(0.0)

    # Sign via solid-angle winding number.
    total = float(0.0)
    for i in range(tri_count):
        a = tris[i * 3 + 0]
        b = tris[i * 3 + 1]
        c = tris[i * 3 + 2]
        u = a - p
        v = b - p
        w = c - p

        lu = wp.length(u)
        lv = wp.length(v)
        lw = wp.length(w)
        if lu < EPS or lv < EPS or lw < EPS:
            return -d

        num = dot3(u, cross3(v, w))
        den = lu * lv * lw + dot3(u, v) * lw + dot3(v, w) * lu + dot3(w, u) * lv
        total += 2.0 * wp.atan2(num, den)

    if wp.abs(total) > 6.283185307179586:
        return -d
    return d


@wp.func
def segment_triangle_intersect(p0: wp.vec3, p1: wp.vec3, t0: wp.vec3, t1: wp.vec3, t2: wp.vec3):
    d = p1 - p0
    e1 = t1 - t0
    e2 = t2 - t0
    h = cross3(d, e2)
    a = dot3(e1, h)
    if a > -EPS and a < EPS:
        return False
    f = 1.0 / a
    s = p0 - t0
    u = f * dot3(s, h)
    if u < -EPS or u > 1.0 + EPS:
        return False
    q = cross3(s, e1)
    v = f * dot3(d, q)
    if v < -EPS or u + v > 1.0 + EPS:
        return False
    t = f * dot3(e2, q)
    return t >= -EPS and t <= 1.0 + EPS


@wp.func
def tri_tri_intersect(t1_0: wp.vec3, t1_1: wp.vec3, t1_2: wp.vec3, t2_0: wp.vec3, t2_1: wp.vec3, t2_2: wp.vec3):
    n1 = cross3(t1_1 - t1_0, t1_2 - t1_0)
    n2 = cross3(t2_1 - t2_0, t2_2 - t2_0)
    n1_len = wp.length(n1)
    n2_len = wp.length(n2)
    if n1_len < EPS or n2_len < EPS:
        return False
    n1 = n1 / n1_len
    n2 = n2 / n2_len

    d1 = -dot3(n1, t1_0)
    d2 = -dot3(n2, t2_0)

    dq0 = dot3(n1, t2_0) + d1
    dq1 = dot3(n1, t2_1) + d1
    dq2 = dot3(n1, t2_2) + d1
    if (dq0 > EPS and dq1 > EPS and dq2 > EPS) or (dq0 < -EPS and dq1 < -EPS and dq2 < -EPS):
        return False

    dp0 = dot3(n2, t1_0) + d2
    dp1 = dot3(n2, t1_1) + d2
    dp2 = dot3(n2, t1_2) + d2
    if (dp0 > EPS and dp1 > EPS and dp2 > EPS) or (dp0 < -EPS and dp1 < -EPS and dp2 < -EPS):
        return False

    if segment_triangle_intersect(t1_0, t1_1, t2_0, t2_1, t2_2):
        return True
    if segment_triangle_intersect(t1_1, t1_2, t2_0, t2_1, t2_2):
        return True
    if segment_triangle_intersect(t1_2, t1_0, t2_0, t2_1, t2_2):
        return True
    if segment_triangle_intersect(t2_0, t2_1, t1_0, t1_1, t1_2):
        return True
    if segment_triangle_intersect(t2_1, t2_2, t1_0, t1_1, t1_2):
        return True
    if segment_triangle_intersect(t2_2, t2_0, t1_0, t1_1, t1_2):
        return True

    return False


@wp.func
def aabb_overlap_vec3(min_a: wp.vec3, max_a: wp.vec3, min_b: wp.vec3, max_b: wp.vec3):
    return (
        max_a[0] >= min_b[0]
        and max_b[0] >= min_a[0]
        and max_a[1] >= min_b[1]
        and max_b[1] >= min_a[1]
        and max_a[2] >= min_b[2]
        and max_b[2] >= min_a[2]
    )


@wp.kernel
def collision_bruteforce_kernel(
    tris_a: wp.array(dtype=wp.vec3),
    tris_b: wp.array(dtype=wp.vec3),
    tri_count_a: int,
    tri_count_b: int,
    out_hit: wp.array(dtype=int),
):
    idx = wp.tid()
    total = tri_count_a * tri_count_b
    if idx >= total:
        return
    i = idx // tri_count_b
    j = idx - i * tri_count_b

    a0 = tris_a[i * 3 + 0]
    a1 = tris_a[i * 3 + 1]
    a2 = tris_a[i * 3 + 2]
    b0 = tris_b[j * 3 + 0]
    b1 = tris_b[j * 3 + 1]
    b2 = tris_b[j * 3 + 2]

    if tri_tri_intersect(a0, a1, a2, b0, b1, b2):
        wp.atomic_max(out_hit, 0, 1)


@wp.kernel
def collision_bvh_leafpair_kernel(
    tris_a: wp.array(dtype=wp.vec3),
    tris_b: wp.array(dtype=wp.vec3),
    leaf_min_a: wp.array(dtype=wp.vec3),
    leaf_max_a: wp.array(dtype=wp.vec3),
    leaf_off_a: wp.array(dtype=int),
    leaf_count_a: wp.array(dtype=int),
    leaf_tri_idx_a: wp.array(dtype=int),
    leaf_min_b: wp.array(dtype=wp.vec3),
    leaf_max_b: wp.array(dtype=wp.vec3),
    leaf_off_b: wp.array(dtype=int),
    leaf_count_b: wp.array(dtype=int),
    leaf_tri_idx_b: wp.array(dtype=int),
    leaf_pairs_b_count: int,
    out_hit: wp.array(dtype=int),
):
    idx = wp.tid()
    total = leaf_min_a.shape[0] * leaf_pairs_b_count
    if idx >= total:
        return
    if out_hit[0] != 0:
        return

    ia_leaf = idx // leaf_pairs_b_count
    ib_leaf = idx - ia_leaf * leaf_pairs_b_count

    if not aabb_overlap_vec3(
        leaf_min_a[ia_leaf],
        leaf_max_a[ia_leaf],
        leaf_min_b[ib_leaf],
        leaf_max_b[ib_leaf],
    ):
        return

    a_off = leaf_off_a[ia_leaf]
    a_cnt = leaf_count_a[ia_leaf]
    b_off = leaf_off_b[ib_leaf]
    b_cnt = leaf_count_b[ib_leaf]

    for la in range(a_cnt):
        tri_a_idx = leaf_tri_idx_a[a_off + la]
        a0 = tris_a[tri_a_idx * 3 + 0]
        a1 = tris_a[tri_a_idx * 3 + 1]
        a2 = tris_a[tri_a_idx * 3 + 2]
        for lb in range(b_cnt):
            tri_b_idx = leaf_tri_idx_b[b_off + lb]
            b0 = tris_b[tri_b_idx * 3 + 0]
            b1 = tris_b[tri_b_idx * 3 + 1]
            b2 = tris_b[tri_b_idx * 3 + 2]
            if tri_tri_intersect(a0, a1, a2, b0, b1, b2):
                wp.atomic_max(out_hit, 0, 1)
                return


@wp.kernel
def sdf_intersection_count_kernel(
    points: wp.array(dtype=wp.vec3),
    tris_a: wp.array(dtype=wp.vec3),
    tris_b: wp.array(dtype=wp.vec3),
    tri_count_a: int,
    tri_count_b: int,
    out_count: wp.array(dtype=int),
):
    i = wp.tid()
    p = points[i]
    sd_a = signed_distance_mesh(p, tris_a, tri_count_a)
    if sd_a > 0.0:
        return
    sd_b = signed_distance_mesh(p, tris_b, tri_count_b)
    if sd_b <= 0.0:
        wp.atomic_add(out_count, 0, 1)


@wp.kernel
def sdf_collision_kernel(
    points: wp.array(dtype=wp.vec3),
    tris_a: wp.array(dtype=wp.vec3),
    tris_b: wp.array(dtype=wp.vec3),
    tri_count_a: int,
    tri_count_b: int,
    out_hit: wp.array(dtype=int),
):
    i = wp.tid()
    if out_hit[0] != 0:
        return
    p = points[i]
    sd_a = signed_distance_mesh(p, tris_a, tri_count_a)
    if sd_a > 0.0:
        return
    sd_b = signed_distance_mesh(p, tris_b, tri_count_b)
    if sd_b <= 0.0:
        wp.atomic_max(out_hit, 0, 1)


@wp.kernel
def points_inside_halfspaces_kernel(
    points: wp.array(dtype=wp.vec3),
    planes: wp.array(dtype=wp.vec4),
    plane_count: int,
    eps: float,
    out_mask: wp.array(dtype=int),
):
    i = wp.tid()
    p = points[i]
    out_mask[i] = 1
    for j in range(plane_count):
        pl = planes[j]
        s = pl[0] * p[0] + pl[1] * p[1] + pl[2] * p[2] + pl[3]
        if s > eps:
            out_mask[i] = 0
            return
