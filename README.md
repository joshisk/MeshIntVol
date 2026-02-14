# MeshIntVol

Mesh intersection tool with selectable `exact` and `approx` pipelines for collision and volume.

## What It Does

- Loads two triangle meshes from STL (or falls back to built-in primitives).
- Runs collision detection with either:
  - `exact` (triangle intersection path)
  - `approx` (SDF sampling path)
- Runs intersection volume with either:
  - `exact` (convex half-space intersection)
  - `approx` (voxel/SDF occupancy)
- Uses Warp backends when available and falls back to CPU paths when needed.
- Supports optional runtime benchmarking and visualization.

## Requirements

- Python 3.10+
- `numpy`
- `matplotlib`
- `warp-lang`
- `pytest` (tests)

Install:

```bash
cd /path/to/yourFolder/MeshIntVol
sudo apt install python3-venv
#python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt
```

## CLI

```bash
python3 -m mesh_intersection.app --help
```

Current options:

- `--mesh-a <path>`
- `--mesh-b <path>`
- `--grid <int>`
- `--collision-approach exact|approx`
- `--volume-approach exact|approx`
- `--volume-max-tris <int>`
- `--allow-heavy-cpu`
- `--benchmark`
- `--no-viz`
- `--viz-max-tris <int>`
- `--viz-max-points <int>`
- `--viz-sample-grid <int>`

## Examples

## Default primitives, exact collision + exact volume:

```bash
python3 -m mesh_intersection.app \
  --collision-approach exact \
  --volume-approach exact \
  --grid 24 \
  --benchmark
```

## STLs from samples folder, exact collision + approximate volume:
## GPU path execution commands (CUDA available)

## base case
```bash
python3 -m mesh_intersection.app \
  --collision-approach exact \
  --volume-approach approx \
  --grid 24 \
  --benchmark
```

## medium case
```bash
python3 -m mesh_intersection.app \
  --mesh-a ./samples/statue_a.stl \
  --mesh-b ./samples/statue_b.stl \
  --collision-approach exact \
  --volume-approach approx \
  --volume-max-tris 0 \
  --grid 24 \
  --benchmark \
  --viz-sample-grid 4 \
  --viz-max-tris 8000
  --benchmark
```

## huge case
```bash
python3 -m mesh_intersection.app \
  --mesh-a ./samples/bunny_a.stl \
  --mesh-b ./samples/bunny_b.stl \
  --collision-approach exact \
  --volume-approach approx \
  --volume-max-tris 0 \
  --grid 24 \
  --benchmark \
  --viz-sample-grid 4 \
  --viz-max-tris 8000
  --benchmark
```
## If your system only has CPU
## If gpu is not available, and the process is automatically killed 
## on the cpu because it's too heavy, use flag --allow-heavy-cpu

## medium case
```bash
python3 -m mesh_intersection.app \
  --mesh-a ./samples/statue_a.stl \
  --mesh-b ./samples/statue_b.stl \
  --collision-approach exact \
  --volume-approach approx \
  --volume-max-tris 0 \
  --grid 24 \
  --benchmark \
  --viz-sample-grid 4 \
  --viz-max-tris 8000 \
  --allow-heavy-cpu

```

## huge case
```bash
python3 -m mesh_intersection.app \
  --mesh-a ./samples/bunny_a.stl \
  --mesh-b ./samples/bunny_b.stl \
  --collision-approach exact \
  --volume-approach approx \
  --volume-max-tris 0 \    
  --grid 24 \
  --benchmark \
  --viz-sample-grid 4 \
  --viz-max-tris 8000 \
  --allow-heavy-cpu
```

## Runtime Guard (CPU Approx Volume)

The app includes a guard for heavy CPU workloads when:

- `--volume-approach approx`
- CUDA is unavailable

It computes a load score:

- `score = grid^3 * (effective_tris_a + effective_tris_b)`

Behavior:

- Prints an estimated runtime band before running volume.
- Prints a heavy-load warning above a soft threshold.
- Blocks execution above a hard threshold unless `--allow-heavy-cpu` is passed.

`effective_tris` is capped by `--volume-max-tris` (unless `<= 0`, which means no cap).

## Pipeline Notes

### Collision

- `exact`
  - Preferred: Warp exact path on CUDA when available
  - Fallback: CPU BVH + triangle-triangle tests
- `approx`
  - Preferred: Warp SDF kernel (auto Warp device)
  - Fallback: CPU SDF sampling

### Intersection volume

- `exact`
  - Convex half-space intersection + closed polyhedron volume
  - Requires convex, closed meshes
  - Uses full meshes (no exact downsampling)
  - Preferred: Warp classification (auto Warp device)
  - Fallback: CPU classification
- `approx`
  - Overlap-grid sampling + SDF occupancy
  - `volume = occupied_voxels * cell_volume`
  - Uses `--volume-max-tris` to trade fidelity for speed
  - Preferred: Warp kernel (auto Warp device)
  - Fallback: CPU SDF occupancy

## Why Exact Mode Does Not Downsample

Simple face dropping can break watertightness/manifold connectivity and invalidate exact geometry assumptions.

If exact mode is too slow, use a dedicated watertight simplification/remeshing step before running MeshIntVol exact volume.

## Practical Triangle Guidance

These are rough ranges, not guarantees.

### CPU paths

- Collision `cpu-bvh-exact`
  - Comfortable: ~50k to 200k triangles/mesh
  - Often workable: ~200k to 500k triangles/mesh
- Volume `warp-cpu-approx` (Warp installed, no CUDA)
  - Comfortable: ~10k to 30k triangles/mesh at `--grid 24..32`
  - Heavy: ~30k to 80k triangles/mesh at `--grid 24..32`
- Volume `cpu-approx` (no Warp)
  - Recommended: ~1k to 5k triangles/mesh at `--grid 24..32`

### GPU paths (common RTX gaming laptops, e.g. RTX 3060/4060/4070 mobile)

- Collision `warp-cuda-exact`
  - Comfortable: ~200k to 1M triangles/mesh
- Volume `warp-cuda-approx`
  - Comfortable: ~50k to 250k triangles/mesh at `--grid 32`
  - For `--grid 48..64`, increase load gradually

## Architecture Diagrams

- Data flow:
  - `./docs/data-flow-diagram.md`
- Module architecture:
  - `/.docs/architecture-diagram.md`

## Tests

```bash
cd MeshIntVol
source .venv/bin/activate
pytest -q
```

