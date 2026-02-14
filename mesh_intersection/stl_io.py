import struct
import numpy as np


class STLFormatError(ValueError):
    pass


def _is_ascii_stl(data: bytes) -> bool:
    if not data.startswith(b"solid"):
        return False
    head = data[:1024].lower()
    return b"facet" in head and b"vertex" in head


def load_stl(path: str) -> np.ndarray:
    """Load STL as (N, 3, 3) float32 triangle array."""
    with open(path, "rb") as f:
        data = f.read()
    if _is_ascii_stl(data):
        return _load_ascii_stl(data)
    return _load_binary_stl(data)


def _load_ascii_stl(data: bytes) -> np.ndarray:
    text = data.decode("utf-8", errors="ignore")
    vertices = []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("vertex"):
            parts = line.split()
            if len(parts) == 4:
                vertices.append([float(parts[1]), float(parts[2]), float(parts[3])])
    if len(vertices) % 3 != 0:
        raise STLFormatError("Invalid ASCII STL: vertex count is not divisible by 3")
    return np.asarray(vertices, dtype=np.float32).reshape(-1, 3, 3)


def _load_binary_stl(data: bytes) -> np.ndarray:
    if len(data) < 84:
        raise STLFormatError("Invalid binary STL: file too small")
    tri_count = struct.unpack("<I", data[80:84])[0]
    expected = 84 + tri_count * 50
    if len(data) < expected:
        raise STLFormatError("Invalid binary STL: file appears truncated")

    tris = np.empty((tri_count, 3, 3), dtype=np.float32)
    off = 84
    for i in range(tri_count):
        chunk = data[off : off + 50]
        vals = struct.unpack("<12f", chunk[:48])
        tris[i, 0] = vals[3:6]
        tris[i, 1] = vals[6:9]
        tris[i, 2] = vals[9:12]
        off += 50
    return tris
