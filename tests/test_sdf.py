import pytest
import numpy as np

from mesh_intersection.primitives import make_cube
from mesh_intersection.sdf import orient_mesh_outward, signed_distance_to_mesh, solid_angle_sum


def test_sdf_sign_inside_outside() -> None:
    cube = make_cube(center=(0.0, 0.0, 0.0), size=2.0)

    inside = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    outside = np.array([2.0, 2.0, 2.0], dtype=np.float32)
    on_surface = np.array([1.0, 0.0, 0.0], dtype=np.float32)

    assert signed_distance_to_mesh(inside, cube) < 0.0
    assert signed_distance_to_mesh(outside, cube) > 0.0
    assert signed_distance_to_mesh(on_surface, cube) == pytest.approx(0.0, abs=5e-3)


def test_orient_mesh_outward_repairs_flipped_faces() -> None:
    cube = make_cube(center=(0.0, 0.0, 0.0), size=2.0)
    flipped = cube.copy()
    flipped[::2] = flipped[::2][:, [0, 2, 1]]
    fixed = orient_mesh_outward(flipped)

    inside = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    outside = np.array([2.0, 2.0, 2.0], dtype=np.float32)
    assert signed_distance_to_mesh(inside, fixed) < 0.0
    assert signed_distance_to_mesh(outside, fixed) > 0.0


def test_solid_angle_sum_outside_near_zero() -> None:
    cube = make_cube(center=(0.0, 0.0, 0.0), size=2.0)
    p = np.array([3.0, 0.7, -0.2], dtype=np.float32)
    total = solid_angle_sum(p, cube)
    assert abs(total) < 0.4
