# Architecture Diagram

```text
+------------------------+
| app.py                 |
| CLI orchestration      |
+-----------+------------+
            |
            +---------------------+----------------------+
            |                     |                      |
            v                     v                      v
+-------------------+   +-------------------+   +------------------+
| stl_io.py         |   | collision.py      |   | volume.py        |
| primitives.py     |   | collision paths   |   | volume paths     |
+-------------------+   +---------+---------+   +--------+---------+
                                  |                      |
                       +----------+------+      +--------+---------+
                       |                 |      |                  |
                       v                 v      v                  v
                +-------------+   +-------------+         +----------------+
                | bvh.py      |   | sdf.py      |<--------| geometry.py    |
                | CPU BVH     |   | SDF queries |         | geom predicates|
                +-------------+   +------+------+         +----------------+
                                         |
                                         v
                                 +---------------+
                                 | backend.py    |
                                 | Warp/device   |
                                 +-------+-------+
                                         |
                                         v
                                 +---------------+
                                 | warp_kernels.py|
                                 | Warp kernels   |
                                 +---------------+

Visualization path from app.py:
app.py -> volume.intersection_points_sdf_cpu -> visualize.py
```
