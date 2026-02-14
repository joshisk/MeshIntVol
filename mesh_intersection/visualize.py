import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


def _downsample_tris(tris: np.ndarray, max_tris: int | None) -> np.ndarray:
    if max_tris is None or max_tris <= 0 or tris.shape[0] <= max_tris:
        return tris
    rng = np.random.default_rng(0)
    idx = rng.choice(tris.shape[0], size=max_tris, replace=False)
    return tris[idx]


def _downsample_points(points: np.ndarray, max_points: int | None) -> np.ndarray:
    if max_points is None or max_points <= 0 or points.shape[0] <= max_points:
        return points
    rng = np.random.default_rng(1)
    idx = rng.choice(points.shape[0], size=max_points, replace=False)
    return points[idx]


def _plot_mesh(ax, tris: np.ndarray, color: str, alpha: float, draw_edges: bool) -> None:
    poly = Poly3DCollection(tris, alpha=alpha, linewidths=0.2)
    poly.set_facecolor(color)
    if draw_edges:
        poly.set_edgecolor("black")
    else:
        poly.set_edgecolor("none")
        poly.set_linewidth(0.0)
    ax.add_collection3d(poly)


def show_scene(
    tris_a: np.ndarray,
    tris_b: np.ndarray,
    intersection_points: np.ndarray | None = None,
    title: str = "Mesh Intersection",
    max_tris: int | None = 20000,
    max_points: int | None = 5000,
    draw_edges: bool = False,
) -> None:
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")

    plot_tris_a = _downsample_tris(tris_a, max_tris)
    plot_tris_b = _downsample_tris(tris_b, max_tris)

    _plot_mesh(ax, plot_tris_a, color="tab:blue", alpha=0.33, draw_edges=draw_edges)
    _plot_mesh(ax, plot_tris_b, color="tab:orange", alpha=0.33, draw_edges=draw_edges)

    if intersection_points is not None and intersection_points.size > 0:
        points = _downsample_points(intersection_points, max_points)
        ax.scatter(
            points[:, 0],
            points[:, 1],
            points[:, 2],
            c="tab:green",
            s=8,
            label="SDF intersection samples",
        )
        ax.legend(loc="upper left")

    verts = np.vstack([tris_a.reshape(-1, 3), tris_b.reshape(-1, 3)])
    lo = verts.min(axis=0)
    hi = verts.max(axis=0)
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect((hi - lo).tolist())

    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_title(title)
    plt.tight_layout()
    plt.show()
