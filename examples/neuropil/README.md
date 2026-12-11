# Neuropil masking with MOSS

The fly larva CLAHE layer is a Neuroglancer Precomputed pyramid. The pilot uses scale 4 (128 nm isotropic) to test whether neuropil is distinguishable at that scale. Each crop saves its source scale, XYZ origin, and voxel size in `neuropil_source.json`. Use the same physical sampling when applying a trained checkpoint to another volume.

## Prepare and annotate

From the MOSS checkout, with MOSS installed in your Python environment:

```bash
python examples/neuropil/workflow.py prepare /tmp/larva-neuropil
moss
```

To prepare a different public Precomputed layer and open **Ground Truth** directly, pass its layer root with `--source`:

```bash
python examples/neuropil/workflow.py prepare /tmp/new-volume --source "gs://YOUR_BUCKET/PATH/TO/LAYER" --scale 5 --full --views --open
```

`--full` uses the selected scale's bounds. Use `--start` and `--size` for a crop, and omit `--views` for anisotropic scales. On a headless server, omit `--open` and later run `moss --project /tmp/new-volume` from a graphical session.

To see the full XY section in this dataset at scale 5 (256 nm), use `prepare /tmp/larva-s5 --scale 5 --size 336 469 48` with the same script.

For an isotropic project, run `python examples/neuropil/workflow.py views /tmp/larva-s5` to add XZ and YZ to the **View** dropdown in Ground Truth. Full-slice masks are kept per orientation. Captured crops from every view go into the same training set for the 2D model. In **Segmentation**, select XY, XZ, and YZ to run that checkpoint in each orientation and inspect the consensus heatmap.

Choose **Suggest Crop** in Ground Truth to rank unlabeled crops using disagreement from that heatmap. The [handoff guide](Neuropil_mask_readme.md) covers brush size, outline fill, suggested crops, and checkpoint transfer to a GPU server.

Choose **Load Existing Project**, select the project directory, and open **Ground Truth**. Paint filled neuropil regions on several separated slices, including clear examples of the neuropil boundary and nearby tissue you want classified as background. Press **Tab** to capture each completed training crop. MOSS treats unpainted pixels inside a captured crop as background. Complete the annotation within that crop before capturing it. Use **Save Project** to retain the slice masks.

Keep a few fully annotated slices or a separate block for validation. For a held-out slice in the pilot project, save its mask without capturing a training crop there. Before review, place only those held-out masks in a separate reference folder with MOSS's `mask_00000.tif` naming, where the number is the zero-based local slice index.

Click **Start Training**. The initial project uses a 2D Deep Dice v2 U-Net, 256-pixel crops, and 25 epochs. MOSS saves a checkpoint after each completed epoch. Press **S** to toggle the live prediction overlay and stop training before running the review or bundling weights.

For other public Precomputed datasets, use `--source`, `--scale`, `--start X Y Z`, and `--size X Y Z`. Coordinates refer to the selected scale's voxel grid. The default crop is centered in that scale. The project and review output directories must be new.

## Inspect the prediction

```bash
python examples/neuropil/workflow.py review /tmp/larva-neuropil /tmp/larva-review
```

Open `index.html` from the review directory and scrub through the raw EM and mask overlay. Use `--reference /path/to/held-out-masks` to include Dice against the reference masks, or `--checkpoint` to apply an existing MOSS checkpoint. For a different architecture or training tile size, match the new project's `project.json` to the bundle's `model.json` before review.

The output includes individual binary TIFFs, a `neuropil_mask.tif` stack, an aligned Precomputed segmentation with label `1` for neuropil, and `qc.json`. For an agent reviewing multiple runs, start with the ranked raw-image XY shifts and ranked mask Dice drops, then open the indicated slice pair and record the source coordinates and findings. A large raw shift with strong phase-correlation response suggests a possible section alignment problem. A mask Dice drop with little corresponding raw displacement warrants checking the overlay for a missed boundary or legitimate anatomy. Low-texture pairs return no shift estimate. The ranking uses a phase response of 0.2 as a provisional filter. Adjacent-slice checks can miss local deformation and require visual review. Use held-out masks to measure segmentation accuracy.

## Share a fine-tuning project

```bash
python examples/neuropil/workflow.py handoff /tmp/larva-neuropil ./dist/larva-handoff
```

This creates a portable project with the raw EM, saved masks, captured training pairs, and checkpoint. It also copies the MOSS code and `Neuropil_mask_readme.md`. Use `--architecture` and `--checkpoint` to select a different checkpoint if the project config references another model. To include a reference prediction, run `workflow.py review` on the packaged project and save the output as `current_prediction` before zipping the handoff folder.

## Share the model

```bash
python examples/neuropil/workflow.py bundle /tmp/larva-neuropil /tmp/larva-hf-model
hf upload OWNER/REPO /tmp/larva-hf-model . --private
```

Fill in the generated model card with your annotation criteria, held-out results, and the model's license before upload. The folder contains MOSS-loadable model weights and reproducible input and inference settings. Install the Hugging Face CLI and sign in with `hf auth login` before uploading. Share the private model repository with your collaborators, or choose public visibility if appropriate.
