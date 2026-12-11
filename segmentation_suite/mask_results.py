"""Read, correct, and export a MOSS binary segmentation on its source grid."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image


def _image(path):
    with Image.open(path) as image:
        return np.array(image)


def _selection(view, index):
    all_pixels = slice(None)
    return {
        'xy': (index, all_pixels, all_pixels),
        'xz': (all_pixels, index, all_pixels),
        'yz': (all_pixels, all_pixels, index),
    }[view]


def _display_plane(plane, view):
    return plane.T[:, ::-1] if view == 'yz' else plane


def _set_plane(volume, view, index, plane):
    volume[_selection(view, index)] = plane[:, ::-1].T if view == 'yz' else plane


class MaskResult:
    """Keep explicit foreground and background edits separate from model votes."""

    def __init__(self, project, working_dir=None):
        self.project = Path(project)
        self.working_dir = Path(working_dir or project)
        manifest = self.project / 'neuropil_source.json'
        if not manifest.is_file():
            raise ValueError('The project needs source voxel metadata (neuropil_source.json).')
        self.metadata = json.loads(manifest.read_text())
        self.shape = tuple(reversed(self.metadata['size_xyz']))
        self.heatmap = sorted((self.working_dir / 'heatmap').glob('heatmap_z*.tif'))
        if [path.name for path in self.heatmap] != [f'heatmap_z{z:05d}.tif' for z in range(self.shape[0])]:
            raise ValueError('Run Segmentation once to create a complete result for this project.')
        self.edits_path = self.working_dir / 'result_edits.zarr'

    def _prediction(self, index):
        image = _image(self.heatmap[index])
        if image.dtype != np.uint8 or image.shape != self.shape[1:]:
            raise ValueError(f'Result slice does not match the source grid: {self.heatmap[index].name}')
        return image >= 128

    def _edits(self, create=False):
        import zarr

        if self.edits_path.is_dir():
            edits = zarr.open_array(str(self.edits_path), mode='r+' if create else 'r')
            if edits.shape != self.shape or edits.dtype != np.uint8:
                raise ValueError('Saved result edits do not match the source grid.')
            return edits
        if create:
            return self._create_edits(self.edits_path)
        return None

    def _create_edits(self, path):
        import zarr

        return zarr.open_array(str(path), mode='w-', shape=self.shape, chunks=(16, 64, 64),
                               dtype='uint8', fill_value=0, zarr_format=2)

    @staticmethod
    def _apply(mask, overrides):
        if overrides is not None:
            mask[overrides != 0] = overrides[overrides != 0] == 2
        return mask

    def plane(self, view, index):
        if view == 'xy':
            mask = self._prediction(index)
        elif view == 'xz':
            mask = np.stack([self._prediction(z)[index, :] for z in range(self.shape[0])])
        else:
            mask = np.stack([self._prediction(z)[:, index] for z in range(self.shape[0])])
        edits = self._edits()
        mask = self._apply(mask, edits[_selection(view, index)] if edits is not None else None)
        return (_display_plane(mask, view) * 255).astype(np.uint8)

    def save_plane(self, view, index, before, after):
        if before.shape != after.shape:
            raise ValueError('Edited mask does not match the result plane.')
        changed = (before > 0) != (after > 0)
        if changed.any():
            edits = self._edits(create=True)
            overrides = _display_plane(edits[_selection(view, index)], view)
            overrides[changed] = np.where(after[changed] > 0, 2, 1)
            _set_plane(edits, view, index, overrides)

    def _include_saved_masks(self, overrides):
        root = self.working_dir / 'masks'
        files = [(view, path) for view in ('xy', 'xz', 'yz')
                 for path in (root if view == 'xy' else root / view).glob('mask_*.tif')]
        for view, path in sorted(files, key=lambda item: (item[1].stat().st_mtime_ns, str(item[1]))):
            index = int(path.stem.removeprefix('mask_'))
            selection = _selection(view, index)
            saved = _image(path)
            if saved.shape != _display_plane(overrides[selection], view).shape:
                raise ValueError(f'Saved mask has an incompatible shape: {path.name}')
            _set_plane(overrides, view, index, np.where(saved > 0, 2, 1).astype(np.uint8))

    def export(self, output, include_saved_masks=False):
        """Write both formats using the cached votes, with no model run."""
        output = Path(output).resolve()
        if output.exists():
            raise FileExistsError(f'Choose a new output folder: {output}')
        output.parent.mkdir(parents=True, exist_ok=True)
        edits = self._edits()
        with TemporaryDirectory(dir=output.parent, prefix='.mask-export-') as temporary:
            temp = Path(temporary)
            legacy = None
            if include_saved_masks:
                legacy = self._create_edits(temp / 'saved_masks.zarr')
                self._include_saved_masks(legacy)

            def planes():
                for z in range(self.shape[0]):
                    mask = self._prediction(z)
                    self._apply(mask, legacy[z] if legacy is not None else None)
                    self._apply(mask, edits[z] if edits is not None else None)
                    yield mask.astype(np.uint8)

            stage = temp / 'output'
            stage.mkdir()
            write_binary_mask(stage, self.metadata, planes())
            stage.rename(output)


def write_binary_mask(output, metadata, planes):
    """Write aligned Precomputed and multipage TIFF from one stream of binary XY planes."""
    import tensorstore as ts
    import tifffile

    output = Path(output).resolve()
    shape = tuple(reversed(metadata['size_xyz']))
    origin = metadata['start_xyz']
    resolution = metadata['resolution_nm_xyz']
    labels = ts.open({
        'driver': 'neuroglancer_precomputed', 'kvstore': (output / 'precomputed').as_uri() + '/',
        'multiscale_metadata': {'type': 'segmentation', 'data_type': 'uint32', 'num_channels': 1},
        'scale_metadata': {
            'size': metadata['size_xyz'], 'voxel_offset': origin, 'resolution': resolution,
            'chunk_size': [64, 64, 1], 'encoding': 'compressed_segmentation',
            'compressed_segmentation_block_size': [8, 8, 1],
        },
    }, create=True).result()

    def export_planes():
        for idx, mask in enumerate(planes):
            if mask.shape != shape[1:]:
                raise ValueError(f'Mask slice {idx} does not match the source grid.')
            labels[:, :, origin[2] + idx, 0].write(mask.T.astype(np.uint32)).result()
            yield np.ascontiguousarray(mask, dtype=np.uint8)

    tifffile.imwrite(output / 'neuropil_mask.tif', export_planes(), shape=shape, dtype='uint8',
                     photometric='minisblack', compression='zlib', bigtiff=np.prod(shape) >= 2**32 - 2**25,
                     metadata={'axes': 'ZYX', 'resolution_nm_xyz': resolution, 'start_xyz': origin})
    (output / 'neuropil_source.json').write_text(json.dumps(metadata, indent=2) + '\n')
