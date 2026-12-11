import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import tensorstore as ts
import tifffile


def test_neuropil_crop_and_mask_preserve_source_coordinates(tmp_path):
    import torch
    import zarr

    from segmentation_suite.models.unet import UNet

    source = tmp_path / "source"
    store = ts.open({
        "driver": "neuroglancer_precomputed", "kvstore": source.as_uri() + "/",
        "multiscale_metadata": {"type": "image", "data_type": "uint8", "num_channels": 1},
        "scale_metadata": {
            "size": [40, 32, 3], "voxel_offset": [4, 8, 12], "resolution": [64, 96, 128],
            "chunk_size": [16, 16, 1], "encoding": "raw",
        },
    }, create=True).result()
    rng = np.random.default_rng(20)
    image = rng.integers(0, 255, (40, 32), dtype="uint8")
    shifted = np.roll(image, 3, axis=0)
    store.write(np.stack([image, shifted, shifted], axis=2)[..., None]).result()

    script = Path(__file__).resolve().parents[1] / "examples/neuropil/workflow.py"

    def run(*arguments):
        subprocess.run([sys.executable, str(script), *map(str, arguments)], check=True)

    project = tmp_path / "project"
    run("prepare", project, "--source", source, "--scale", 0, "--size", 32, 24, 3, "--start", 8, 12, 12)
    raw = zarr.open_group(str(project / "raw_data.zarr"), mode="r")["0"]
    np.testing.assert_array_equal(raw[0], image[4:36, 4:28].T)

    config_path = project / "project.json"
    config = json.loads(config_path.read_text())
    config.update(architecture="unet", tile_size=128)
    config_path.write_text(json.dumps(config))
    model = UNet()
    for param in model.parameters():
        param.detach().zero_()
    model.outc.bias.detach().fill_(1)
    torch.save({"model_state": model.state_dict()}, project / "checkpoint.pth")

    for folder in ("masks", "train_images_128", "train_masks_128"):
        (project / folder).mkdir()
    tifffile.imwrite(project / "masks" / "mask_00000.tif", np.ones_like(raw[0]))
    tifffile.imwrite(project / "train_images_128" / "sample.tif", raw[0])
    tifffile.imwrite(project / "train_masks_128" / "sample.tif", np.ones_like(raw[0]))
    handoff = tmp_path / "handoff"
    run("handoff", project, handoff)
    portable = handoff / "project"
    portable_config = json.loads((portable / "project.json").read_text())
    assert portable_config["raw_images_dir"] == "raw_data.zarr"
    assert portable_config["prediction_architecture"] == "unet"
    assert (handoff / "Neuropil_mask_readme.md").is_file()
    assert (handoff / "moss_source" / "pyproject.toml").is_file()
    assert (portable / "masks" / "mask_00000.tif").is_file()
    np.testing.assert_array_equal(tifffile.imread(portable / "train_images_128" / "sample.tif"), raw[0])
    np.testing.assert_array_equal(tifffile.imread(portable / "train_masks_128" / "sample.tif"), np.ones_like(raw[0]))
    assert (portable / "checkpoint.pth").read_bytes() == (project / "checkpoint.pth").read_bytes()

    review = tmp_path / "review"
    subprocess.run([sys.executable, str(handoff / "workflow.py"), "review", str(portable), str(review)], check=True)
    labels = ts.open({
        "driver": "neuroglancer_precomputed", "kvstore": (review / "precomputed").as_uri() + "/",
    }).result()
    assert labels.domain.inclusive_min == (8, 12, 12, 0)
    np.testing.assert_array_equal(labels.read().result(), np.ones((32, 24, 3, 1), dtype="uint32"))
    with tifffile.TiffFile(review / "neuropil_mask.tif") as tif:
        assert tif.series[0].axes == "ZYX"
        np.testing.assert_array_equal(tif.asarray(), labels.read().result()[..., 0].T)
    assert json.loads((review / "neuropil_source.json").read_text())["start_xyz"] == [8, 12, 12]
    qc = json.loads((review / "qc.json").read_text())
    assert qc["largest_raw_shifts"][0]["source_z"] == 13
    assert abs(qc["largest_raw_shifts"][0]["shift_xy_voxels"][0] - 3) < 0.5
    assert qc["slices"][1]["adjacent_mask_dice"] == 1
    assert (review / "index.html").is_file()

    bundle = tmp_path / "bundle"
    run("bundle", project, bundle)
    weights = torch.load(bundle / "checkpoint.pth", weights_only=True)
    assert set(weights) == set(model.state_dict())


def test_prepare_full_uses_selected_scale_bounds_and_builds_views(tmp_path):
    import zarr

    path = tmp_path / 'source'
    source = {
        'driver': 'neuroglancer_precomputed', 'kvstore': path.as_uri() + '/',
        'multiscale_metadata': {'type': 'image', 'data_type': 'uint8', 'num_channels': 1},
    }
    ts.open({**source, 'scale_metadata': {
        'size': [10, 8, 6], 'resolution': [128, 128, 128],
        'chunk_size': [4, 4, 2], 'encoding': 'raw',
    }}, create=True).result()
    scale = ts.open({**source, 'scale_index': 1, 'scale_metadata': {
        'size': [5, 4, 3], 'voxel_offset': [7, 11, 13], 'resolution': [256, 256, 256],
        'chunk_size': [4, 4, 2], 'encoding': 'raw',
    }}, create=True).result()
    data = np.arange(60, dtype=np.uint8).reshape(5, 4, 3)
    scale.write(data[..., None]).result()

    script = Path(__file__).resolve().parents[1] / 'examples/neuropil/workflow.py'
    project = tmp_path / 'full'
    command = [sys.executable, str(script), 'prepare', str(project), '--source', f'precomputed://{path}',
               '--scale', '1', '--full', '--views']
    subprocess.run(command, check=True)
    manifest = json.loads((project / 'neuropil_source.json').read_text())
    assert manifest['start_xyz'] == [7, 11, 13]
    assert manifest['size_xyz'] == [5, 4, 3]
    assert manifest['resolution_nm_xyz'] == [256, 256, 256]
    assert manifest['scale_index'] == 1

    raw = zarr.open_group(str(project / 'raw_data.zarr'), mode='r')['0']
    xz = zarr.open_group(str(project / 'annotation_views/xz.zarr'), mode='r')['0']
    yz = zarr.open_group(str(project / 'annotation_views/yz.zarr'), mode='r')['0']
    np.testing.assert_array_equal(raw[:], data.transpose(2, 1, 0))
    np.testing.assert_array_equal(xz[:], data.transpose(1, 2, 0))
    np.testing.assert_array_equal(yz[:], data[:, :, ::-1])

    with pytest.raises(subprocess.CalledProcessError):
        subprocess.run([*command, '--start', '0', '0', '0'], check=True)
