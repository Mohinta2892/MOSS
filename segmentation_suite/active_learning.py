"""Choose a crop from disagreement between the MOSS segmentation views."""

from pathlib import Path

import numpy as np
from PIL import Image


def suggest_crop(heatmap_dir, shape, view, tile_size, excluded):
    """Return (slice index, crop bounds, disagreement fraction) for an unlabeled plane."""
    depth, height, width = shape
    files = sorted(Path(heatmap_dir).glob('heatmap_z*.tif'))
    if [path.name for path in files] != [f'heatmap_z{z:05d}.tif' for z in range(depth)]:
        raise ValueError('Run full-volume segmentation with multiple views to generate a complete heatmap.')

    disagreement = np.empty(shape, dtype=bool)
    for index, path in enumerate(files):
        with Image.open(path) as image:
            votes = np.asarray(image)
        if votes.shape != (height, width) or votes.dtype != np.uint8:
            raise ValueError('The consensus heatmap does not match this project’s XY grid.')
        disagreement[index] = (votes > 0) & (votes < 255)

    if view == 'xz':
        disagreement = disagreement.transpose(1, 0, 2)
    elif view == 'yz':
        disagreement = disagreement.transpose(2, 1, 0)[..., ::-1]
    elif view != 'xy':
        raise ValueError(f'Unsupported annotation view: {view}')

    _, height, width = disagreement.shape
    crop_h, crop_w = min(tile_size, height), min(tile_size, width)
    step = max(1, tile_size // 2)
    ys = [*range(0, height - crop_h, step), height - crop_h]
    xs = [*range(0, width - crop_w, step), width - crop_w]
    best = None
    best_count = 0
    for index, plane in enumerate(disagreement):
        if index in excluded:
            continue
        for y in ys:
            for x in xs:
                count = int(np.count_nonzero(plane[y:y+crop_h, x:x+crop_w]))
                if count > best_count:
                    best_count = count
                    best = (index, (x, y, crop_w, crop_h), count / (crop_w * crop_h))
    return best
