"""Prepare a MOSS neuropil pilot, export masks, and package a training handoff."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

import numpy as np
from PIL import Image

SOURCE = "gs://fly-larva-sf/SAM_3M.n5-derived/clahe"
ARCHITECTURE = "unet_deep_dice_v2"
MANIFEST = "neuropil_source.json"
RAW = "raw_data.zarr"
DEFAULT_CROP_SIZE = (512, 512, 48)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def prepare(args):
    import tensorstore as ts
    import zarr

    from segmentation_suite.project_config import save_project_config

    if args.full and args.start is not None:
        raise ValueError('Use --full to read the scale bounds, or use --start with a crop.')
    source_path = args.source.removeprefix('precomputed://')
    url = urlsplit(source_path)
    if url.scheme == "gs":
        kvstore = f"https://storage.googleapis.com/{url.netloc}{url.path.rstrip('/')}/"
    elif url.scheme == "https":
        kvstore = source_path.rstrip("/") + "/"
    elif not url.scheme or Path(source_path).is_absolute():
        source_path = str(Path(source_path).resolve())
        kvstore = Path(source_path).as_uri() + "/"
    else:
        raise ValueError("Use a public gs:// or HTTPS Precomputed URL, or a local directory.")
    source = ts.open({
        "driver": "neuroglancer_precomputed",
        "kvstore": kvstore,
        "scale_index": args.scale,
    }, read=True).result()
    if source.shape[3:] != (1,) or source.dtype.numpy_dtype != np.dtype("uint8"):
        raise ValueError("This workflow expects single-channel uint8 EM.")
    lower = np.asarray(source.domain.inclusive_min[:3])
    upper = np.asarray(source.domain.exclusive_max[:3])
    size = upper - lower if args.full else np.asarray(args.size or DEFAULT_CROP_SIZE)
    if np.any(size <= 0) or np.any(size > upper - lower):
        raise ValueError(f"Requested size must fit the scale bounds {lower} to {upper}.")
    start = np.asarray(args.start) if args.start is not None else lower + (upper - lower - size) // 2
    stop = start + size
    if np.any(start < lower) or np.any(stop > upper):
        raise ValueError(f"Requested crop is outside the scale bounds {lower} to {upper}.")
    scale = source.spec().to_json()["scale_metadata"]
    if args.views and len(set(scale['resolution'])) != 1:
        raise ValueError('Use an isotropic scale with --views, or prepare XY alone.')
    manifest = {
        "source": source_path, "scale_index": args.scale, "scale_key": scale["key"],
        "resolution_nm_xyz": scale["resolution"], "start_xyz": start.tolist(),
        "size_xyz": size.tolist(), "axes": "ZYX", "input_dtype": "uint8",
    }
    project = args.project.resolve()
    project.mkdir(parents=True)
    raw = zarr.open_group(str(project / RAW), mode="w", zarr_format=2).create_array(
        "0", shape=tuple(reversed(manifest["size_xyz"])), chunks=(1, 256, 256), dtype="uint8",
    )
    x, y, z = (slice(int(a), int(b)) for a, b in zip(start, stop))
    print(f"Reading {size.tolist()} XYZ voxels at {start.tolist()} from scale {scale['key']} "
          f"({scale['resolution']} nm XYZ)", flush=True)
    chunk_depth = scale["chunk_size"][2]
    tile_edge = max(256, int((64 * 1024**2 / chunk_depth) ** 0.5) // 256 * 256)
    for z0 in range(z.start, z.stop, chunk_depth):
        z1 = min(z.stop, z0 + chunk_depth)
        for y0 in range(y.start, y.stop, tile_edge):
            y1 = min(y.stop, y0 + tile_edge)
            for x0 in range(x.start, x.stop, tile_edge):
                x1 = min(x.stop, x0 + tile_edge)
                slab = source[x0:x1, y0:y1, z0:z1, 0].read().result().transpose(2, 1, 0)
                raw[z0-z.start:z1-z.start, y0-y.start:y1-y.start, x0-x.start:x1-x.start] = slab
    Image.fromarray(raw[int(size[2] // 2)]).save(project / "annotation_preview.png")
    write_json(project / MANIFEST, manifest)
    if not save_project_config(project, {
        "project_name": project.name, "raw_images_dir": RAW,
        "architecture": ARCHITECTURE, "prediction_architecture": ARCHITECTURE,
        "checkpoint_path": f"checkpoint_{ARCHITECTURE}.pth", "tile_size": 256,
        "num_epochs": 25, "interactive_mode": True, "total_images": int(size[2]),
        "current_slice_index": int(size[2] // 2),
    }):
        raise RuntimeError("Could not write the MOSS project configuration.")
    if args.views:
        create_annotation_views(project)
    print(f'Project ready: {project}', flush=True)
    if args.open:
        from segmentation_suite.launcher import main as launch_moss

        launch_moss(['--project', str(project)])
    else:
        print(f'moss --project "{project}"')


def model_settings(project, override=None, architecture=None):
    from segmentation_suite.models.unet import get_checkpoint_filename
    from segmentation_suite.project_config import load_project_config, resolve_path

    config = load_project_config(project)
    if config is None:
        raise ValueError(f"No MOSS project configuration in {project}.")
    architecture = architecture or config.get("architecture", ARCHITECTURE)
    tile_size = config["tile_size"]
    checkpoint = override or Path(resolve_path(project, get_checkpoint_filename(architecture)))
    if not checkpoint.is_file():
        raise ValueError(f"Train in MOSS first or pass --checkpoint. No checkpoint at {checkpoint}.")
    return architecture, tile_size, checkpoint


def create_annotation_views(project):
    import zarr

    source = json.loads((project / MANIFEST).read_text())
    if len(set(source['resolution_nm_xyz'])) != 1:
        raise ValueError('Use an isotropic scale to train one 2D model from orthogonal views.')
    target = project / 'annotation_views'
    if target.exists():
        raise ValueError(f'Annotation views already exist at {target}.')
    raw = zarr.open_group(str(project / RAW), mode='r')['0']
    depth, height, width = raw.shape
    with TemporaryDirectory(dir=project, prefix='.annotation-views-') as temporary:
        stage = Path(temporary) / 'views'
        stage.mkdir()
        xz = zarr.open_group(str(stage / 'xz.zarr'), mode='w', zarr_format=2).create_array(
            '0', shape=(height, depth, width), chunks=(1, 128, 128), dtype=raw.dtype,
        )
        yz = zarr.open_group(str(stage / 'yz.zarr'), mode='w', zarr_format=2).create_array(
            '0', shape=(width, height, depth), chunks=(1, 128, 128), dtype=raw.dtype,
        )
        for start in range(0, depth, 128):
            stop = min(start + 128, depth)
            slab = raw[start:stop]
            xz[:, start:stop, :] = slab.transpose(1, 0, 2)
            yz[:, :, depth - stop:depth - start] = slab.transpose(2, 1, 0)[..., ::-1]
        stage.rename(target)


def annotation_views(args):
    project = args.project.resolve()
    create_annotation_views(project)
    print(f'Open {project} in MOSS and choose XY, XZ, or YZ in Ground Truth.')


def read_image(path):
    with Image.open(path) as image:
        return np.array(image)


def mask_dice(a, b):
    count = np.count_nonzero(a) + np.count_nonzero(b)
    return float(2 * np.count_nonzero(a & b) / count) if count else None


def slice_alignment(previous, current, spacing):
    import cv2

    if min(current.shape) < 8 or min(previous.std(), current.std()) < 2:
        return {"shift_xy_voxels": None, "shift_nm": None, "phase_response": None}
    window = cv2.createHanningWindow(current.shape[::-1], cv2.CV_32F)
    shift, response = cv2.phaseCorrelate(previous.astype("float32"), current.astype("float32"), window)
    return {
        "shift_xy_voxels": [round(value, 3) for value in shift],
        "shift_nm": round(float(np.linalg.norm(np.asarray(shift) * spacing)), 2),
        "phase_response": round(response, 4),
    }


def review(args):
    import zarr
    from PyQt6.QtCore import QCoreApplication

    from segmentation_suite.mask_results import write_binary_mask
    from segmentation_suite.workers.predict_worker import PredictWorker

    project = args.project.resolve()
    manifest = json.loads((project / MANIFEST).read_text())
    architecture, tile_size, checkpoint = model_settings(project, args.checkpoint)
    out = args.out.resolve()
    out.mkdir(parents=True)
    raw_dir = project / RAW
    volume = zarr.open_group(str(raw_dir), mode="r")["0"]
    masks = out / "masks"
    app = QCoreApplication([])
    worker = PredictWorker({
        "checkpoint_path": str(checkpoint), "architecture": architecture, "patch_size": tile_size,
        "overlap": tile_size // 4,
        "views": [{"name": "XY", "input_dir": str(raw_dir), "output_dir": str(masks)}],
    })
    result = []
    worker.log.connect(print)
    worker.finished.connect(lambda ok, payload: result.append((ok, payload)))
    worker.run()
    if not result or not result[0][0]:
        raise RuntimeError(f"MOSS prediction failed: {result}")

    mask_files = [masks / f"XY_slice_{z:05d}_pred.tif" for z in range(volume.shape[0])]
    write_binary_mask(out, manifest, (np.asarray(read_image(path) > 0, dtype=np.uint8) for path in mask_files))
    previous_raw = previous_mask = None
    rows = []
    for z in range(manifest["size_xyz"][2]):
        stem = f"slice_{z:05d}"
        raw = volume[z]
        mask = read_image(mask_files[z]) > 0
        source_z = manifest["start_xyz"][2] + z
        row = {"local_z": z, "source_z": source_z, "foreground_fraction": float(mask.mean())}
        if previous_raw is not None:
            row.update(slice_alignment(previous_raw, raw, manifest["resolution_nm_xyz"][:2]))
            row["adjacent_mask_dice"] = mask_dice(previous_mask, mask)
        if args.reference:
            reference_path = args.reference / f"mask_{z:05d}.tif"
            if reference_path.is_file():
                reference = read_image(reference_path)
                if reference.shape != mask.shape:
                    raise ValueError(f"Reference shape mismatch: {reference_path}")
                row["heldout_dice"] = mask_dice(mask, reference > 0)
        rows.append(row)
        previous_raw, previous_mask = raw, mask

        overlay = Image.fromarray(raw).convert("RGB")
        tint = Image.fromarray((mask * 105).astype(np.uint8))
        overlay.paste((0, 230, 185), mask=tint)
        panel = Image.new("RGB", (2 * raw.shape[1], raw.shape[0]))
        panel.paste(Image.fromarray(raw), (0, 0))
        panel.paste(overlay, (raw.shape[1], 0))
        panel.save(out / f"{stem}.png")

    candidates = [r for r in rows if (r.get("phase_response") or 0) >= 0.2]
    write_json(out / "qc.json", {
        "volume": manifest, "checkpoint": checkpoint.name,
        "largest_raw_shifts": sorted(candidates, key=lambda r: -r["shift_nm"])[:10],
        "lowest_adjacent_mask_dice": sorted(
            (r for r in rows if r.get("adjacent_mask_dice") is not None),
            key=lambda r: r["adjacent_mask_dice"],
        )[:10],
        "slices": rows,
    })
    (out / "index.html").write_text("""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Neuropil mask review</title>
<style>body{font:16px system-ui;margin:2rem auto;padding:0 1rem;max-width:1050px}
img{width:100%;height:auto}input{width:min(28rem,60vw)}pre{white-space:pre-wrap}</style>
<h1>Neuropil mask review</h1>
<label>Slice <input id="slice" type="range" min="0" value="0"></label> <output id="label"></output>
<p>Raw EM on the left and predicted neuropil in teal on the right.</p>
<img id="panel" alt="Raw EM and predicted mask side by side">
<pre id="metrics"></pre>
<script>
const rows = """ + json.dumps(rows, allow_nan=False) + ";\n" + """
const slider = document.querySelector('#slice');
slider.max = rows.length - 1;
slider.value = Math.floor(rows.length / 2);
function show() {
  const row = rows[Number(slider.value)];
  document.querySelector('#label').value = `Local z ${row.local_z} · Source z ${row.source_z}`;
  document.querySelector('#panel').src = `slice_${String(row.local_z).padStart(5, '0')}.png`;
  document.querySelector('#metrics').textContent = JSON.stringify(row, null, 2);
}
slider.addEventListener('input', show);
show();
</script></html>\n""")
    print(f"Open {out / 'index.html'}")


def bundle(args):
    import torch

    from segmentation_suite import __version__
    from segmentation_suite.models.unet import get_checkpoint_filename

    project = args.project.resolve()
    architecture, tile_size, checkpoint = model_settings(project, args.checkpoint)
    source = json.loads((project / MANIFEST).read_text())
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = weights.get("model_state", weights)
    filename = get_checkpoint_filename(architecture)
    args.out.mkdir(parents=True)
    torch.save(state, args.out / filename)
    write_json(args.out / "model.json", {
        "moss_version": __version__, "architecture": architecture, "checkpoint": filename,
        "tile_size": tile_size, "overlap": tile_size // 4, "foreground_threshold": 0.5,
        "normalization": "MOSS per-patch min-max", "source": source,
    })
    (args.out / "README.md").write_text(f"""---
library_name: pytorch
tags:
- microscopy
- image-segmentation
---

# MOSS neuropil mask

This binary semantic segmentation model predicts neuropil in CLAHE electron microscopy.
It uses `{architecture}` in MOSS {__version__}. See `model.json` for input scale and inference settings.
Select `{filename}` in MOSS Segmentation, or pass it to `workflow.py review --checkpoint`.

Record the annotation criteria, training and held-out regions, and validation results here before sharing.
""")
    print(f"Hugging Face model folder: {args.out.resolve()}")


def handoff(args):
    from segmentation_suite.project_config import (
        get_training_folder_names, has_subprojects, load_project_config, save_project_config,
    )
    from segmentation_suite.models.unet import get_checkpoint_filename

    source = args.project.resolve()
    architecture, tile_size, checkpoint = model_settings(source, args.checkpoint, args.architecture)
    if has_subprojects(source):
        raise ValueError("The neuropil handoff supports flat MOSS pilot projects.")
    config = load_project_config(source)
    training = get_training_folder_names(tile_size)
    for name in (RAW, "masks", training["images"], training["masks"], MANIFEST):
        if not (source / name).exists():
            raise ValueError(f"Required project data is missing: {source / name}")

    doc = Path(__file__).resolve().with_name("Neuropil_mask_readme.md")
    repo = Path(__file__).resolve().parents[2]
    if not (repo / "segmentation_suite").is_dir() or not doc.is_file():
        raise ValueError("Run handoff from the workflow script in the MOSS checkout.")
    out = args.out.resolve()
    if out == source or source in out.parents:
        raise ValueError("Choose a handoff folder outside the source project.")
    out.mkdir(parents=True)
    project = out / "project"
    project.mkdir()
    training_dirs = sorted(
        path for path in source.iterdir()
        if path.is_dir() and path.name.startswith(("train_images", "train_masks"))
    )
    directories = [source / RAW, source / 'masks', *training_dirs]
    directories.extend(source / name for name in ('annotation_views', 'heatmap', 'result_edits.zarr')
                       if (source / name).is_dir())
    for path in directories:
        shutil.copytree(path, project / path.name, ignore=shutil.ignore_patterns(".DS_Store"))
    checkpoint_name = get_checkpoint_filename(architecture)
    shutil.copy2(checkpoint, project / checkpoint_name)
    shutil.copy2(source / MANIFEST, project / MANIFEST)
    if not save_project_config(project, {
        "project_name": config["project_name"], "raw_images_dir": RAW, "masks_dir": "masks",
        "train_images_dir": training["images"], "train_masks_dir": training["masks"],
        "architecture": architecture, "prediction_architecture": architecture,
        "checkpoint_path": checkpoint_name, "tile_size": tile_size, "interactive_mode": True,
        **{key: config[key] for key in (
            "num_epochs", "batch_size", "learning_rate", "current_slice_index", "total_images", "edit_count",
        )},
        **{key: config[key] for key in ('annotation_view', 'annotation_slices') if key in config},
    }):
        raise RuntimeError("Could not save portable project configuration.")
    shutil.copy2(doc, out / doc.name)
    shutil.copy2(__file__, out / "workflow.py")
    moss = out / "moss_source"
    shutil.copytree(repo / "segmentation_suite", moss / "segmentation_suite",
                    ignore=shutil.ignore_patterns("__pycache__", ".DS_Store", "relay_config.txt"))
    for name in ("pyproject.toml", "README.md", "LICENSE"):
        shutil.copy2(repo / name, moss / name)
    print(f"Portable MOSS handoff: {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    crop = commands.add_parser("prepare", help="Create a MOSS project from a Precomputed scale or crop")
    crop.add_argument("project", type=Path)
    crop.add_argument("--source", default=SOURCE)
    crop.add_argument("--scale", type=int, default=4, help="Zero-based Precomputed scale index")
    crop.add_argument("--start", type=int, nargs=3, metavar="XYZ", help="Crop origin in selected-scale voxels")
    bounds = crop.add_mutually_exclusive_group()
    bounds.add_argument("--size", type=int, nargs=3, metavar="XYZ", help="Crop size (default: 512 512 48)")
    bounds.add_argument('--full', action='store_true', help='Use the entire selected scale and its voxel offset')
    crop.add_argument('--views', action='store_true', help='Prepare XZ and YZ annotation views for an isotropic scale')
    crop.add_argument('--open', action='store_true', help='Open the project directly in MOSS Ground Truth')
    crop.set_defaults(action=prepare)
    views = commands.add_parser('views', help='Add XZ and YZ annotation views to an isotropic project')
    views.add_argument('project', type=Path)
    views.set_defaults(action=annotation_views)
    for command, action in (("review", review), ("bundle", bundle), ("handoff", handoff)):
        sub = commands.add_parser(command)
        sub.add_argument("project", type=Path)
        sub.add_argument("out", type=Path, help="New output directory")
        sub.add_argument("--checkpoint", type=Path)
        if command == "review":
            sub.add_argument("--reference", type=Path, help="Directory containing only held-out MOSS masks")
        if command == "handoff":
            sub.add_argument("--architecture", help="Architecture of the checkpoint to share")
        sub.set_defaults(action=action)
    args = parser.parse_args()
    try:
        args.action(args)
    except (ValueError, OSError, RuntimeError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
