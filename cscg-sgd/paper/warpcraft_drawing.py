"""Map drawing helpers for the paper's WarpCraft figure."""
import numpy as np
from matplotlib.colors import ListedColormap

BLUE = '#2166AC'
TEAL = '#178073'
ORANGE = '#D97913'
LANDMARK_COLORS = ('#C52C23', '#73C566', '#2DA2FC', '#6C7AE7', '#FFE044', '#FF947C')

def outcome_label(result):
    if result['success']:
        return 'Stopped at goal' if result['stopped'] else 'At goal at action limit'
    return 'Stopped away from goal' if result['stopped'] else 'Goal missed at action limit'


def map_bounds(geometry):
    grid = geometry['grid']
    origin, scale = geometry['grid_origin'], float(geometry['cell_scale'])
    walls = ((grid >= ord('a')) & (grid <= ord('t'))) | ((grid >= ord('0')) & (grid <= ord('8')))
    full_bounds = (origin[0], origin[0] + grid.shape[1] * scale, origin[1], origin[1] + grid.shape[0] * scale)
    rows, cols = np.where(~walls)
    bounds = (origin[0] + max(0, cols.min() - 1) * scale,
              origin[0] + min(grid.shape[1], cols.max() + 2) * scale,
              origin[1] + max(0, rows.min() - 1) * scale,
              origin[1] + min(grid.shape[0], rows.max() + 2) * scale)
    return walls, full_bounds, bounds


def floorplan(ax, geometry):
    walls, full_bounds, bounds = map_bounds(geometry)
    origin, scale = geometry['grid_origin'], float(geometry['cell_scale'])
    ax.imshow(walls, cmap=ListedColormap(['#FAFAF8', '#D9DDD9']), vmin=0, vmax=1,
              origin='lower', extent=full_bounds, interpolation='nearest', zorder=0)
    ax.set(xlim=bounds[:2], ylim=bounds[2:], aspect='equal')
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    for index, (row, col) in enumerate(geometry['target_cells']):
        xy = origin + scale * (np.asarray([col, row]) + .5)
        ax.scatter(*xy, marker='s', s=16, color=LANDMARK_COLORS[index % len(LANDMARK_COLORS)],
                   edgecolors='white', linewidths=.3, zorder=1)
    return bounds


def scene_views(views, metadata, trial, trajectory):
    pictures = {kind: trajectory[kind + '_obs'] for kind in ('start', 'goal')}
    with np.load(views, allow_pickle=False) as frames:
        table, ids = frames['unique'], frames['indices']
        for row in metadata['identities']:
            if row['trial_id'] == trial:
                pictures[row['kind']] = table[ids[row['index']]]
    return pictures
