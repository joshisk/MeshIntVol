import argparse

from .collision import (
    benchmark_collision,
    collision_auto,
)
from .backend import has_cuda, has_warp
from .primitives import make_cube, make_tetrahedron
from .stl_io import load_stl
from .volume import benchmark_intersection_volume, intersection_points_sdf_cpu, intersection_volume


def _load_mesh(path: str | None, fallback: str):
    if path:
        return load_stl(path)
    if fallback == "cube":
        return make_cube()
    return make_tetrahedron()


def _downsample_tris(tris, max_tris: int | None):
    if max_tris is None or max_tris <= 0 or tris.shape[0] <= max_tris:
        return tris
    import numpy as np

    idx = np.linspace(0, tris.shape[0] - 1, num=max_tris, dtype=np.int64)
    return tris[idx]


def _effective_tris(total: int, max_tris: int | None) -> int:
    if max_tris is None or max_tris <= 0:
        return total
    return min(total, max_tris)


def _maybe_guard_heavy_cpu_volume(args, tris_a_count: int, tris_b_count: int) -> None:
    if args.volume_approach != "approx":
        return
    if has_cuda():
        return

    tris_a_eff = _effective_tris(tris_a_count, args.volume_max_tris)
    tris_b_eff = _effective_tris(tris_b_count, args.volume_max_tris)
    tri_load = tris_a_eff + tris_b_eff
    sample_points = int(args.grid) ** 3
    load_score = sample_points * tri_load

    if has_warp():
        backend_name = "warp-cpu-approx"
        soft_limit = 750_000_000
        hard_limit = 1_800_000_000
    else:
        backend_name = "cpu-approx"
        soft_limit = 250_000_000
        hard_limit = 700_000_000

    if load_score >= soft_limit:
        print(
            "Runtime guard: heavy CPU volume workload detected "
            f"(backend={backend_name}, score={load_score:,}, grid={args.grid}, "
            f"effective tris={tris_a_eff:,}+{tris_b_eff:,})."
        )
        print(
            "Suggestion: lower --grid and/or --volume-max-tris. "
            "Use --allow-heavy-cpu to force execution."
        )

    if load_score >= hard_limit and not args.allow_heavy_cpu:
        raise SystemExit(
            "Runtime guard blocked run: predicted CPU volume workload is too high. "
            "Reduce --grid or --volume-max-tris, or pass --allow-heavy-cpu."
        )


def _print_volume_runtime_estimate(args, tris_a_count: int, tris_b_count: int) -> None:
    if args.volume_approach == "approx":
        tris_a_eff = _effective_tris(tris_a_count, args.volume_max_tris)
        tris_b_eff = _effective_tris(tris_b_count, args.volume_max_tris)
        score = (int(args.grid) ** 3) * (tris_a_eff + tris_b_eff)
        if has_cuda():
            if score < 2_000_000_000:
                band = "likely short (often a few seconds)"
            elif score < 8_000_000_000:
                band = "moderate (often tens of seconds)"
            else:
                band = "heavy (can be 1+ minute)"
            backend_hint = "warp-cuda-approx"
        elif has_warp():
            if score < 300_000_000:
                band = "likely short (often under ~10s)"
            elif score < 900_000_000:
                band = "moderate (often ~10-30s)"
            else:
                band = "heavy (often 30s+)"
            backend_hint = "warp-cpu-approx"
        else:
            if score < 120_000_000:
                band = "moderate (often tens of seconds)"
            else:
                band = "very heavy (can feel hung)"
            backend_hint = "cpu-approx"
        print(
            "Estimated volume runtime: "
            f"{band} | backend hint: {backend_hint} | "
            f"score={score:,} (grid={args.grid}, effective tris={tris_a_eff:,}+{tris_b_eff:,})"
        )
        return

    total = tris_a_count + tris_b_count
    if total <= 2_000:
        band = "often manageable"
    elif total <= 10_000:
        band = "can be slow"
    else:
        band = "often impractical for exact solver"
    print(
        "Estimated volume runtime: "
        f"{band} | exact path uses full meshes (no exact downsampling) | "
        f"tris={tris_a_count:,}+{tris_b_count:,}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Mesh collision and volume using exact/approx pipelines with Warp + CPU fallback")
    parser.add_argument("--mesh-a", type=str, default=None, help="Path to first STL mesh")
    parser.add_argument("--mesh-b", type=str, default=None, help="Path to second STL mesh")
    parser.add_argument("--grid", type=int, default=28, help="Grid resolution for SDF sampling")
    parser.add_argument(
        "--collision-approach",
        type=str,
        default="exact",
        choices=("exact", "approx"),
        help="Collision approach: exact (tri-tri), or approx (SDF sampling)",
    )
    parser.add_argument(
        "--volume-approach",
        type=str,
        default="exact",
        choices=("exact", "approx"),
        help="Intersection-volume approach: exact (polyhedron) or approx (SDF voxels)",
    )
    parser.add_argument(
        "--volume-max-tris",
        type=int,
        default=12000,
        help="Max triangles per mesh used for intersection-volume computation",
    )
    parser.add_argument(
        "--no-viz", action="store_true", help="Disable matplotlib visualization"
    )
    parser.add_argument(
        "--viz-max-tris",
        type=int,
        default=20000,
        help="Max triangles per mesh to render (downsamples for faster plotting)",
    )
    parser.add_argument(
        "--viz-max-points",
        type=int,
        default=5000,
        help="Max intersection points to render (downsamples for faster plotting)",
    )
    parser.add_argument(
        "--viz-sample-grid",
        type=int,
        default=10,
        help="Grid used to compute visualization sample points (lower is faster)",
    )
    parser.add_argument(
        "--allow-heavy-cpu",
        action="store_true",
        help="Allow very heavy CPU volume runs even when runtime guard predicts long runtimes",
    )
    parser.add_argument("--benchmark", action="store_true", help="Print rough timing comparison")
    args = parser.parse_args()

    tris_a = _load_mesh(args.mesh_a, "cube")
    tris_b = _load_mesh(args.mesh_b, "tetra")

    if args.mesh_a is None and args.mesh_b is None:
        tris_b[:, :, 0] += 0.2
        tris_b[:, :, 1] += 0.1

    print("=" * 64)
    print("MeshIntVol")
    print("-" * 64)
    print(
        f"Grid: {args.grid} | Collision approach: {args.collision_approach} | "
        f"Volume approach: {args.volume_approach} | Volume max tris: {args.volume_max_tris}"
    )
    print(f"Triangles mesh A: {tris_a.shape[0]}")
    print(f"Triangles mesh B: {tris_b.shape[0]}")
    if has_warp() and not has_cuda():
        print("Warning: Warp CUDA backend unavailable; using CPU backends (slower for large meshes).")
    _print_volume_runtime_estimate(args, tris_a.shape[0], tris_b.shape[0])
    _maybe_guard_heavy_cpu_volume(args, tris_a.shape[0], tris_b.shape[0])

    print("-" * 64)
    coll_hit, coll_path = collision_auto(
        tris_a,
        tris_b,
        approach=args.collision_approach,
        grid=args.grid,
        leaf_size=8,
    )
    print(f"Collision ({coll_path}): {coll_hit}")

    try:
        vol_intersection, vol_backend = intersection_volume(
            tris_a,
            tris_b,
            approach=args.volume_approach,
            grid=args.grid,
            approx_max_tris=args.volume_max_tris,
        )
    except Exception as exc:
        print(f"Intersection volume ({args.volume_approach}) failed: {exc}")
        raise
    print(f"Intersection volume ({vol_backend}): {vol_intersection:.6f}")

    if args.benchmark:
        print("-" * 64)
        print("Timing (seconds) - collision")
        collision_results = benchmark_collision(
            tris_a,
            tris_b,
            approach=args.collision_approach,
            grid=args.grid,
            max_tris=args.volume_max_tris,
            leaf_size=8,
        )
        for k, v in collision_results.items():
            print(f"  {k:<34} {v:.6f}")

        volume_results = benchmark_intersection_volume(
            tris_a,
            tris_b,
            approach=args.volume_approach,
            grid=args.grid,
            approx_max_tris=args.volume_max_tris,
        )
        print("Timing (seconds) - intersection volume")
        for k, v in volume_results.items():
            print(f"  {k:<34} {v:.6f}")

    if not args.no_viz:
        from .visualize import show_scene

        tris_a_viz = _downsample_tris(tris_a, args.viz_max_tris)
        tris_b_viz = _downsample_tris(tris_b, args.viz_max_tris)
        sample_grid = max(2, args.viz_sample_grid)
        samples = intersection_points_sdf_cpu(
            tris_a_viz,
            tris_b_viz,
            grid=sample_grid,
            max_points=args.viz_max_points,
        )
        show_scene(
            tris_a,
            tris_b,
            samples,
            max_tris=args.viz_max_tris,
            max_points=args.viz_max_points,
        )

    print("=" * 64)


if __name__ == "__main__":
    main()
