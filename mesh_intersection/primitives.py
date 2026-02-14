import numpy as np


def make_cube(center=(0.0, 0.0, 0.0), size=1.0) -> np.ndarray:
    """Create a watertight cube mesh as 12 triangles."""
    cx, cy, cz = center
    h = size * 0.5
    v = np.array(
        [
            [cx - h, cy - h, cz - h],
            [cx + h, cy - h, cz - h],
            [cx + h, cy + h, cz - h],
            [cx - h, cy + h, cz - h],
            [cx - h, cy - h, cz + h],
            [cx + h, cy - h, cz + h],
            [cx + h, cy + h, cz + h],
            [cx - h, cy + h, cz + h],
        ],
        dtype=np.float32,
        
    )
    faces = [
        (0, 1, 2, 3),
        (4, 5, 6, 7),
        (0, 1, 5, 4),
        (2, 3, 7, 6),
        (1, 2, 6, 5),
        (3, 0, 4, 7),
    ]
    tris = []
    for a, b, c, d in faces:
        tris.append([v[a], v[b], v[c]])
        tris.append([v[a], v[c], v[d]])
    return np.asarray(tris, dtype=np.float32)


def make_tetrahedron(center=(0.0, 0.0, 0.0), size=1.0) -> np.ndarray:
    cx, cy, cz = center
    s = float(size)
    v = np.array(
        [
            [cx, cy, cz + s],
            [cx - s, cy - s, cz - s],
            [cx + s, cy - s, cz - s],
            [cx, cy + s, cz - s],
        ],
        dtype=np.float32,
    )
    return np.asarray(
        [
            [v[0], v[1], v[2]],
            [v[0], v[2], v[3]],
            [v[0], v[3], v[1]],
            [v[1], v[3], v[2]],
        ],
        dtype=np.float32,
    )
