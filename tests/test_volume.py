import pytest

from mesh_intersection.primitives import make_cube
from mesh_intersection.volume import (
    benchmark_intersection_volume,
    intersection_volume,
    intersection_volume_approx_cpu,
    intersection_volume_approx_warp,
    intersection_volume_exact_cpu,
    intersection_volume_exact_warp,
)

try:
    import warp as _wp  # noqa: F401

    HAS_WARP = True
except Exception:
    HAS_WARP = False


def test_intersection_volume_approx_non_overlapping_is_zero() -> None:
    a = make_cube(center=(0.0, 0.0, 0.0), size=1.0)
    b = make_cube(center=(2.0, 0.0, 0.0), size=1.0)
    vol = intersection_volume_approx_cpu(a, b, grid=24)
    assert vol == pytest.approx(0.0, abs=1e-12)


def test_intersection_volume_approx_overlapping_cubes() -> None:
    a = make_cube(center=(0.0, 0.0, 0.0), size=2.0)
    b = make_cube(center=(1.0, 0.0, 0.0), size=2.0)
    vol = intersection_volume_approx_cpu(a, b, grid=44)
    # Analytic overlap: x-overlap=1, y-overlap=2, z-overlap=2 -> 4
    assert vol == pytest.approx(4.0, rel=0.18)


def test_intersection_volume_exact_overlapping_cubes() -> None:
    a = make_cube(center=(0.0, 0.0, 0.0), size=2.0)
    b = make_cube(center=(1.0, 0.0, 0.0), size=2.0)
    vol = intersection_volume_exact_cpu(a, b)
    assert vol == pytest.approx(4.0, rel=0.03)


@pytest.mark.skipif(not HAS_WARP, reason="warp-lang not installed")
def test_intersection_volume_exact_warp_cpu_matches_exact_cpu() -> None:
    a = make_cube(center=(0.0, 0.0, 0.0), size=1.4)
    b = make_cube(center=(0.3, 0.0, 0.0), size=1.4)
    vol_cpu = intersection_volume_exact_cpu(a, b)
    vol_warp = intersection_volume_exact_warp(a, b, device="cpu")
    assert vol_warp == pytest.approx(vol_cpu, rel=1e-6, abs=1e-8)


@pytest.mark.skipif(not HAS_WARP, reason="warp-lang not installed")
def test_intersection_volume_approx_warp_cpu_matches_cpu() -> None:
    a = make_cube(center=(0.0, 0.0, 0.0), size=1.4)
    b = make_cube(center=(0.3, 0.0, 0.0), size=1.4)
    vol_cpu = intersection_volume_approx_cpu(a, b, grid=28)
    vol_warp = intersection_volume_approx_warp(a, b, grid=28, device="cpu")
    assert vol_warp == pytest.approx(vol_cpu, rel=0.08, abs=1e-8)


def test_intersection_volume_auto_exact_returns_path() -> None:
    a = make_cube(center=(0.0, 0.0, 0.0), size=1.2)
    b = make_cube(center=(0.2, 0.0, 0.0), size=1.2)
    vol, path = intersection_volume(a, b, approach="exact")
    assert vol > 0.0
    assert path in ("warp-cuda-exact", "warp-cpu-exact", "cpu-exact")


def test_intersection_volume_auto_approx_returns_path() -> None:
    a = make_cube(center=(0.0, 0.0, 0.0), size=1.2)
    b = make_cube(center=(0.2, 0.0, 0.0), size=1.2)
    vol, path = intersection_volume(a, b, approach="approx", grid=20)
    assert vol > 0.0
    assert path in ("warp-cuda-approx", "warp-cpu-approx", "cpu-approx")


def test_benchmark_intersection_volume_has_exact_or_fallback_key() -> None:
    a = make_cube(center=(0.0, 0.0, 0.0), size=1.0)
    b = make_cube(center=(0.3, 0.0, 0.0), size=1.0)
    out = benchmark_intersection_volume(a, b, approach="exact")
    assert len(out) == 1
    k = next(iter(out))
    assert k.endswith("_volume_sec")


def test_intersection_volume_approx_tracks_exact_on_default_scene() -> None:
    a = make_cube(center=(0.0, 0.0, 0.0), size=1.0)
    b = make_cube(center=(0.0, 0.0, 0.0), size=1.0)
    # Match app default perturbation of the second primitive set.
    b[:, :, 0] += 0.2
    b[:, :, 1] += 0.1

    vol_exact = intersection_volume_exact_cpu(a, b)
    vol_approx = intersection_volume_approx_cpu(a, b, grid=24)
    assert vol_approx == pytest.approx(vol_exact, rel=0.25)
