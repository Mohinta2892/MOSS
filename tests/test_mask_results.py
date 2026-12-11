import json

import numpy as np
import tensorstore as ts
import tifffile

from segmentation_suite.mask_results import MaskResult


def test_exports_cross_view_edits_without_overwriting_other_voxels(tmp_path):
    project = tmp_path / 'project'
    heatmap = project / 'heatmap'
    heatmap.mkdir(parents=True)
    shape = (3, 4, 5)
    manifest = {'size_xyz': [5, 4, 3], 'start_xyz': [9, 13, 20], 'resolution_nm_xyz': [256] * 3}
    (project / 'neuropil_source.json').write_text(json.dumps(manifest))
    votes = np.full(shape, 170, dtype=np.uint8)
    votes[1, 2, 3] = 85
    for z, image in enumerate(votes):
        tifffile.imwrite(heatmap / f'heatmap_z{z:05d}.tif', image)

    result = MaskResult(project)
    yz_before = result.plane('yz', 3)
    yz_after = yz_before.copy()
    yz_after[2, 1] = 255  # source Z=1, Y=2, X=3
    yz_after[1, 0] = 0    # source Z=2, Y=1, X=3
    result.save_plane('yz', 3, yz_before, yz_after)

    xz_before = result.plane('xz', 1)
    assert xz_before[2, 3] == 0  # previously erased in YZ
    xz_after = xz_before.copy()
    xz_after[0, 4] = 0
    result.save_plane('xz', 1, xz_before, xz_after)

    expected = (votes >= 128).astype(np.uint8)
    expected[1, 2, 3] = 1
    expected[2, 1, 3] = 0
    expected[0, 1, 4] = 0
    output = tmp_path / 'export'
    MaskResult(project).export(output)
    np.testing.assert_array_equal(tifffile.imread(output / 'neuropil_mask.tif'), expected)
    precomputed = ts.open({
        'driver': 'neuroglancer_precomputed', 'kvstore': (output / 'precomputed').as_uri() + '/',
    }).result()
    assert precomputed.domain.inclusive_min == (9, 13, 20, 0)
    np.testing.assert_array_equal(precomputed.read().result()[..., 0].T, expected)

    legacy = project / 'masks' / 'yz'
    legacy.mkdir(parents=True)
    tifffile.imwrite(legacy / 'mask_00003.tif', np.zeros((4, 3), dtype=np.uint8))
    legacy_output = tmp_path / 'export_saved'
    MaskResult(project).export(legacy_output, include_saved_masks=True)
    expected[:, :, 3] = 0
    expected[1, 2, 3] = 1  # explicit result edit takes priority over a saved annotation
    np.testing.assert_array_equal(tifffile.imread(legacy_output / 'neuropil_mask.tif'), expected)
