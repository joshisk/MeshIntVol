import pytest

from mesh_intersection.collision import (
    benchmark_collision,
    collision_auto,
    collision_bvh_cpu,
    collision_exact_warp,
    collision_sdf_cpu,
    collision_sdf_warp,
)
from mesh_intersection.primitives import make_cube

try:
    import warp as _wp  # noqa: F401
    HAS_WARP = True
except Exception:
    HAS_WARP = False


def test_collision_overlap_true() -> None:
    a = make_cube(center=(0.0, 0.0, 0.0), size=1.0)
    b = make_cube(center=(0.3, 0.0, 0.0), size=1.0)

    assert collision_sdf_cpu(a, b, grid=26)
    assert collision_bvh_cpu(a, b)


def test_collision_no_overlap_false() -> None:
    a = make_cube(center=(0.0, 0.0, 0.0), size=1.0)
    b = make_cube(center=(2.0, 0.0, 0.0), size=1.0)

    assert not collision_sdf_cpu(a, b, grid=20)
    assert not collision_bvh_cpu(a, b)


@pytest.mark.skipif(not HAS_WARP, reason="warp-lang not installed")
def test_collision_warp_cpu_device() -> None:
    a = make_cube(center=(0.0, 0.0, 0.0), size=1.0)
    b = make_cube(center=(0.25, 0.0, 0.0), size=1.0)

    assert collision_sdf_warp(a, b, grid=22, device="cpu")


def test_benchmark_collision_has_bvh_key() -> None:
    a = make_cube(center=(0.0, 0.0, 0.0), size=1.0)
    b = make_cube(center=(0.3, 0.0, 0.0), size=1.0)
    out = benchmark_collision(a, b, approach="exact")
    assert len(out) == 1
    k = next(iter(out))
    assert k.endswith("_collision_sec")
    assert out[k] >= 0.0


def test_collision_auto_exact_falls_back_to_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    a = make_cube(center=(0.0, 0.0, 0.0), size=1.0)
    b = make_cube(center=(0.3, 0.0, 0.0), size=1.0)

    def _boom(*args, **kwargs):
        raise RuntimeError("no cuda")

    monkeypatch.setattr("mesh_intersection.collision.collision_exact_warp", _boom)

    hit, path = collision_auto(a, b, approach="exact", grid=22)
    assert hit
    assert path == "cpu-bvh-exact"


def test_collision_auto_approx_falls_back_to_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    a = make_cube(center=(0.0, 0.0, 0.0), size=1.0)
    b = make_cube(center=(0.3, 0.0, 0.0), size=1.0)

    def _boom(*args, **kwargs):
        raise RuntimeError("no cuda")

    monkeypatch.setattr("mesh_intersection.collision.collision_sdf_warp", _boom)

    hit, path = collision_auto(a, b, approach="approx", grid=22)
    assert hit
    assert path == "cpu-sdf-approx"


@pytest.mark.skipif(not HAS_WARP, reason="warp-lang not installed")
def test_collision_exact_warp_cpu_device() -> None:
    a = make_cube(center=(0.0, 0.0, 0.0), size=1.0)
    b = make_cube(center=(0.25, 0.0, 0.0), size=1.0)

    assert collision_exact_warp(a, b, device="cpu")
