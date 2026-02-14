# Data Flow Diagram

```text
[CLI: mesh_intersection.app]
            |
            v
      [Parse Arguments]
            |
            v
   [Load Mesh A / Mesh B]
   (STL files or primitives)
            |
            v
 [Print mesh/runtime estimates]
            |
            v
   [CPU approx guard check]
            |
            v
   +------------------------------+
   |        Collision Stage       |
   | approach=exact               |
   |   CUDA available?            |
   |     yes -> warp-cuda-exact   |
   |     no  -> cpu-bvh-exact     |
   | approach=approx              |
   |   try warp-auto-approx       |
   |   fallback -> cpu-sdf-approx |
   +------------------------------+
            |
            v
      [Collision Output]
            |
            v
   +------------------------------+
   |         Volume Stage         |
   | approach=exact               |
   |   full meshes only           |
   |   try warp-auto-exact        |
   |   fallback -> cpu-exact      |
   | approach=approx              |
   |   downsample by max_tris     |
   |   try warp-auto-approx       |
   |   fallback -> cpu-approx     |
   +------------------------------+
            |
            v
       [Volume Output]
            |
            v
      [Optional Benchmark]
            |
            v
   [Optional Visualization]
            |
            v
            [Exit]
```
