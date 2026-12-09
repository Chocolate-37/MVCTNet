"""Recover four-view pixel coordinates using the dataset's Matplotlib camera."""

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d.proj3d import proj_transform


VIEW_ANGLES = (0, 180, 270, 90)


def project_sample(path, indices=None):
    points = np.loadtxt(path, usecols=(0, 1, 2), ndmin=2)
    low, high = points.min(axis=0), points.max(axis=0)
    radius = float((high - low).max()) / 2
    if radius <= 0:
        raise ValueError(f'Cannot project a point cloud with zero extent: {path}')
    center = (low + high) / 2
    selection = slice(None) if indices is None else indices
    grids, visible = [], []
    for angle in VIEW_ANGLES:
        fig = Figure(figsize=(6.4, 6.4), dpi=80)
        canvas = FigureCanvasAgg(fig)
        ax = fig.add_subplot(111, projection='3d')
        ax.set_position([0, 0, 1, 1])
        ax.view_init(elev=0, azim=angle)
        ax.set_xlim(center[0] - radius, center[0] + radius)
        ax.set_ylim(center[1] - radius, center[1] + radius)
        ax.set_zlim(center[2] - radius, center[2] + radius)
        ax.set_axis_off()
        canvas.draw()
        u, v, depth = proj_transform(*points.T, ax.get_proj())
        pixels = ax.transData.transform(np.column_stack((u, v)))
        width, height = canvas.get_width_height()
        uv = pixels / [width, height]
        uv[:, 1] = 1 - uv[:, 1]
        inside = ((uv >= 0) & (uv < 1)).all(axis=1)
        rowcol = np.clip((uv * [width, height]).astype(np.int64), [0, 0], [width - 1, height - 1])
        pixel_id = rowcol[:, 1] * width + rowcol[:, 0]
        z_buffer = np.full(height * width, np.inf)
        np.minimum.at(z_buffer, pixel_id[inside], depth[inside])
        front = inside & (depth <= z_buffer[pixel_id] + 0.002)
        grids.append((2 * uv[selection] - 1).astype(np.float32))
        visible.append(front[selection])
        fig.clear()
    return np.stack(grids), np.stack(visible)
