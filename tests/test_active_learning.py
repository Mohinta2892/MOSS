import numpy as np
import pytest
import tifffile

from segmentation_suite.active_learning import suggest_crop


def test_suggest_crop_ranks_disagreement_and_skips_annotated_planes(tmp_path):
    heatmap = np.zeros((8, 8, 8), dtype=np.uint8)
    heatmap[0, 4:, 4:] = 255  # Every view voted foreground.
    heatmap[1, 4:, 4:] = 170
    heatmap[2, :2, :2] = 85
    for index, plane in enumerate(heatmap):
        tifffile.imwrite(tmp_path / f'heatmap_z{index:05d}.tif', plane)

    assert suggest_crop(tmp_path, heatmap.shape, 'xy', 4, set()) == (1, (4, 4, 4, 4), 1.0)
    assert suggest_crop(tmp_path, heatmap.shape, 'xy', 4, {1}) == (2, (0, 0, 4, 4), 0.25)
    assert suggest_crop(tmp_path, heatmap.shape, 'xy', 4, {1, 2}) is None
    assert suggest_crop(tmp_path, heatmap.shape, 'yz', 4, set()) == (4, (4, 4, 4, 4), 0.25)
    assert suggest_crop(tmp_path, heatmap.shape, 'xz', 4, set()) == (4, (4, 0, 4, 4), 0.25)
    with pytest.raises(ValueError, match='complete heatmap'):
        suggest_crop(tmp_path, (9, 8, 8), 'xy', 4, set())
