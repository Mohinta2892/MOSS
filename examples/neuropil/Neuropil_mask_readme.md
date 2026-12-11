# Fly larva neuropil mask handoff

MOSS was originally developed by the Kornfeld Lab, with contributions from Nelson Medina. Samia Mohinta at the Cardona Lab adapted this version to improve multi-view annotation, active learning, checkpoint saving, and mask export.

This archive contains a MOSS project for fine-tuning a binary neuropil mask on CLAHE electron microscopy. The starting checkpoint is **UNet Deep Dice v2 (Stable)**. It was trained for 120 optimizer steps using eight captured crops. The mean Dice of 0.90 on four painted training slices measures fit to the annotations. Generalization still needs a held-out evaluation.

| Path | Contents |
| --- | --- |
| `project/raw_data.zarr` | The EM stack for annotation and inference |
| `project/annotation_views/` | XZ and YZ annotation views when included |
| `project/masks/` | All saved painted ground-truth slices in MOSS format |
| `project/train_images*/` and `project/train_masks*/` | Paired captured crops, including the context variants saved by MOSS |
| `project/checkpoint_unet_deep_dice_v2.pth` | Starting Deep Dice v2 model weights for fine-tuning |
| `project/neuropil_source.json` | Source layer, scale, voxel size, crop origin, and shape |
| `moss_source/` and `workflow.py` | MOSS source and the CLI used to produce the exports |
| `project/heatmap/` | The last multi-view consensus used by **Suggest Crop**, when included |
| `project/result_edits.zarr` | Explicit foreground and background corrections across views, created when you edit a saved result |
| `current_prediction/` | The starting model's masks, browser overlay, and quality checks, when included |

The source is `gs://fly-larva-sf/SAM_3M.n5-derived/clahe` in Neuroglancer Precomputed format. The project uses scale 5 at 256 nm isotropic. The full-volume handoff covers `(336, 469, 563)` voxels in XYZ order with origin `(0, 0, 0)`. In the pilot handoff, the 48-slice crop starts at source Z 257. `project/neuropil_source.json` gives the exact grid for your copy.

## Install Python and MOSS

Extract the ZIP first. The folder you work in should contain `moss_source`, `project`, and `workflow.py`. The steps below use uv to install Python 3.11 and create a `.venv` environment for MOSS. [uv installation guide](https://docs.astral.sh/uv/getting-started/installation/) · [Installing Python with uv](https://docs.astral.sh/uv/guides/install-python/)

### macOS

Open Terminal and run the uv installer. Open a new Terminal window afterward so it can find `uv`.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

In the new window, use `cd` to enter the extracted folder. You can type `cd ` and drag the folder from Finder into Terminal to paste its path. Run:

```bash
uv python install 3.11
uv venv --managed-python --python 3.11 --seed .venv
source .venv/bin/activate
python --version
python -m pip install -e ./moss_source
moss
```

### Windows

Open **Command Prompt** and install uv with WinGet. Open a new Command Prompt afterward so it can find `uv`.

```bat
winget install --id=astral-sh.uv -e
```

In File Explorer, open the extracted folder, type `cmd` in the address bar, and press Enter to open Command Prompt in that folder. Run:

```bat
uv python install 3.11
uv venv --managed-python --python 3.11 --seed .venv
.venv\Scripts\activate.bat
python --version
python -m pip install -e .\moss_source
moss
```

On either platform, `python --version` should report `Python 3.11.x`. When returning to the project in a new terminal, enter the extracted folder and repeat the activation command for your platform before running `moss` or `python workflow.py`.

If you already have a working server handoff, close MOSS and extract the code-only update ZIP into the folder that contains `moss_source` and `project`. The update includes the application files and this guide. Keep using your existing `project/` with its checkpoint, annotations, and results. Restart MOSS from the same environment after updating.

## Work through MOSS

| Page | What you use it for |
| --- | --- |
| **Home** | Use **Load Existing Project** and select the extracted `project` folder. |
| **Ground Truth** | Annotate, fine-tune, or use **Edit Result** to correct an existing segmentation. |
| **Segmentation** | **Run Inference** applies a saved checkpoint and combines the selected views. |
| **Export** | Save the corrected volume as TIFF and Precomputed, or copy the checkpoint. |

### Choose an annotation view

In **Ground Truth**, choose **XY**, **XZ**, or **YZ** in the **View** dropdown. In XY, moving between slices changes Z. In XZ it changes Y, and in YZ it changes X. Use the slice slider or **A / D** to navigate, and scroll to zoom. Each view keeps its own editable slice masks. A crop captured from any view goes into the same 2D training set and updates the same model when you train.

### Paint, erase, and capture ground truth

1. Select **UNet Deep Dice v2 (Stable)** under **Predict** and **Train**, and keep the **256 px** crop size for the supplied checkpoint. **Show** or **S** displays the live prediction in green. Click **Accept** to copy the visible prediction into a red, editable mask. You can also start a fresh mask by painting with **Brush**. If **Tab** says **No mask loaded**, create an editable mask first or confirm a background-only suggested crop as described below.
2. Use the **Brush** slider, **[** and **]**, or **Shift + scroll** to change the brush size. Draw a closed outline and click **Fill** inside it, or hold **F** while clicking inside. MOSS blocks a fill that reaches the image edge. Use **Eraser** or right-drag over red pixels to remove them. Turn off **Show** if the green overlay obscures your edits. Press **Ctrl+Z** to undo an edit.
3. Use the crop box to frame tissue you have reviewed, including the boundary and nearby background. Click its handle to lock or unlock it. Press **Tab** to save the image–mask pair inside the box. MOSS treats all unpainted pixels inside that crop as background. Click **Save** separately to keep the full-slice annotation.
4. If you correct a crop you already captured, use **Review Crops** to inspect the saved pairs. **Discard (Space)** moves the obsolete pair to the project's `discarded/` folder. Capture the corrected crop with **Tab** so the next training run sees the new label.

To reserve a few independent XY slices for validation, paint them and click **Save**. Leave those slices out of the training captures. Copy just those mask TIFFs into `heldout_masks/`, retaining names such as `mask_00010.tif` with zero-based local slice indices.

### Use active learning to choose the next crop

1. Choose an orientation and click **Suggest Crop** in **Ground Truth**. This uses `project/heatmap/` from the last multi-view segmentation. MOSS ranks candidate boxes by the proportion of pixels where some views voted foreground and others voted background. It skips annotated or previously captured planes and their neighbors. The suggested crop opens as a locked box with an editable mask and a disagreement percentage.
2. Paint or erase directly, then click **Save Crop & Next**. MOSS saves the corrections and adds the reviewed box to the training set before opening another suggestion. For a background-only crop, erase any foreground inside the box before saving. Click **Suggest Crop** to move on without adding a training pair. **Tab** still captures a crop when you want to stay on the current slice.
3. To refresh the ranking after fine-tuning, select **XY**, **XZ**, and **YZ** in **Segmentation** and click **Run Inference**. The resulting heatmap refreshes the suggestions. Use independently chosen validation slices to check for mistakes the views agree on.

### Fine-tune and keep a copy of the checkpoint

Click **Start Training** in **Ground Truth** to resume from `project/checkpoint_unet_deep_dice_v2.pth`. MOSS saves at the end of each completed epoch. **Stop Training** also saves batches that completed within an interrupted epoch. Wait for **Checkpoint saved** before copying or replacing the file. The epoch setting is a total target, so increase it if the checkpoint has already reached that target.

Use **Export → Save Checkpoint Copy** to save the `.pth` to Dropbox or a versioned folder. For someone who will continue annotating or fine-tuning, share the project with the EM stack, the saved masks, the captured training pairs, and the MOSS source.

### Run full-volume multi-view segmentation

In **Segmentation**, choose **MOSS**, confirm the checkpoint under **Trained Model**, and select **XY**, **XZ**, and **YZ**. Use **Browse** to choose another checkpoint. **Run Inference** uses those saved weights as they are. The shared model predicts in each orientation, MOSS maps the results onto the original XY grid, and it averages their votes into `project/heatmap/`. With three views, a heatmap value of 0, 85, 170, or 255 corresponds to zero, one, two, or three foreground votes. The live green overlay in **Ground Truth** shows the prediction for the current view.

### Correct and export the saved result

1. After inference, click **Edit Result** in **Export**, or check **Edit Result** below the image in **Ground Truth**. MOSS opens the saved consensus as an editable mask. Paint or erase in XY, XZ, or YZ. Edits affect only the changed voxels and are visible across views. Click **Save** to keep them in `project/result_edits.zarr`.
2. Click **Export Mask** in **Ground Truth**, or open **Export** directly. Choose **Save TIFF + Precomputed** and select the parent folder. MOSS creates a new `mask_export/` folder with `neuropil_mask.tif`, `precomputed/`, and `neuropil_source.json`. The export uses the saved votes and your edits. It performs zero training and zero inference runs.
3. For corrections you saved as annotations in an older MOSS build, **Use saved annotation masks as whole-slice replacements** imports them at export time. Check it only when those masks cover their entire planes, including the background. If saved planes intersect, the newest saved plane takes priority, followed by explicit **Edit Result** edits.

### Move training to a GPU server

Copy the full handoff ZIP to the server, extract it to a local working directory, and create a fresh Python 3.11 environment there. On Linux, the macOS `uv` and environment-activation commands also apply. In that environment, install the GPU-enabled PyTorch build appropriate for your server before installing MOSS. Use a remote desktop or an X11 session for the MOSS GUI. [PyTorch installation selector](https://pytorch.org/get-started/locally/)

```bash
python -c "import torch; print(torch.cuda.is_available())"
python -m pip install -e ./moss_source
moss
```

On an NVIDIA server, check that the first command prints `True`. Open the extracted `project` in MOSS and train as usual. After MOSS confirms the save, you can bring `checkpoint_unet_deep_dice_v2.pth` back to the Mac. Close MOSS on the Mac, keep a copy of the older weights, and place the server checkpoint at `project/checkpoint_unet_deep_dice_v2.pth` in the matching project. Reopen it and select **UNet Deep Dice v2 (Stable)**. The weights can be loaded on either machine. To continue fine-tuning on the Mac with annotations made on the server, bring back the saved `masks/` and paired `train_images*/` and `train_masks*/` directories as well.

#### Qt cannot load the `xcb` platform plugin

If Qt reports that `xcb-cursor0` is required, install the cursor library on the server. On Ubuntu or Debian, run the first command block. On Fedora, run the second. On a managed cluster, ask an administrator to install the package. Install it inside the container if that is where MOSS runs. [Qt’s X11 runtime requirements](https://doc.qt.io/qt-6/linux-requirements.html) · [Ubuntu package](https://packages.ubuntu.com/noble/libxcb-cursor0) · [Fedora package](https://packages.fedoraproject.org/pkgs/xcb-util-cursor/xcb-util-cursor/)

```bash
sudo apt-get update
sudo apt-get install libxcb-cursor0
```

```bash
sudo dnf install xcb-util-cursor
```

Then run `moss` again in your activated environment. If the X11 display variable is empty (`echo "$DISPLAY"`), launch from a remote desktop or a working X11-forwarded SSH session. If the plugin still fails, run `QT_DEBUG_PLUGINS=1 moss` and look for the named `.so` file Qt could not load.

To run inference and export an existing checkpoint from an SSH session without a graphical display, use `QT_QPA_PLATFORM=offscreen python workflow.py review project gpu_prediction` from the extracted folder.

## Export and inspect a mask

The `review` command runs the checkpoint on the XY stack and exports a binary mask. The multi-view run in the GUI saves its consensus as a vote heatmap. Run the command below from the extracted folder, using a new output directory each time:

```bash
python workflow.py review project finetuned_prediction
```

Add `--reference heldout_masks` to score Dice against separately saved evaluation masks. Open `index.html` and use the slice slider to inspect the raw EM and overlay at the source coordinates.

- `precomputed/` is a Neuroglancer segmentation layer with background label `0`, neuropil label `1`, and the original voxel resolution and XYZ offset. Serve the directory as a Precomputed source and open it alongside the EM layer.
- `neuropil_mask.tif` is a multipage uint8 binary stack in ZYX order with labels `0` and `1`. `neuropil_source.json` alongside it records the source offset and resolution for alignment in other software.
- `masks/` contains individual XY mask TIFFs compatible with MOSS's batch prediction output.

Use `qc.json` to choose slices for review. **Largest raw shifts** ranks estimated XY translations between neighboring raw EM sections in nanometers. **Lowest adjacent mask Dice** ranks abrupt changes in the predicted mask. A raw shift can point to section alignment, while a mask change can reflect anatomy or a prediction mistake. Inspect both slices in the overlay. **Held-out Dice**, when supplied, measures agreement with manually labeled references.

### Open a new Precomputed volume for annotation

From the extracted handoff folder, point `--source` to the layer root that contains `info`. Use a public `gs://` or HTTPS URL, a local Precomputed directory, or the same URL prefixed with `precomputed://` as in Neuroglancer. Pick the zero-based scale index from the layer's `info` file. Scale 0 is the first listed scale.

To download the entire selected scale into a new project and start annotating:

```bash
python workflow.py prepare new_volume_s5 --source "gs://YOUR_BUCKET/PATH/TO/LAYER" --scale 5 --full --views --open
```

`--full` reads the size and XYZ voxel offset from that scale's metadata. `--views` builds the XZ and YZ annotation views for an isotropic scale. Omit it for an anisotropic source to open the XY view. `--open` opens **Ground Truth** after preparation. It requires a desktop or X11 session. On a headless server, omit it and later run `moss --project new_volume_s5` from a desktop session, or use **Home → Load Existing Project** in an open MOSS window.

To download a crop instead, give the start and size as XYZ voxel coordinates **at the selected scale**, using values inside that layer's bounds. This example takes a 512 × 512 × 48 crop:

```bash
python workflow.py prepare new_crop --source "gs://YOUR_BUCKET/PATH/TO/LAYER" --scale 5 --start 128 192 64 --size 512 512 48 --views --open
```

For a full-volume test with the supplied SAM EM layer and the fine-tuned checkpoint, run:

```bash
python workflow.py prepare full_s5 --source "gs://fly-larva-sf/SAM_3M.n5-derived/clahe" --scale 5 --full --views
moss --project full_s5
python workflow.py review full_s5 full_s5_prediction --checkpoint project/checkpoint_unet_deep_dice_v2.pth
```

Choose a scale with matching physical sampling when reusing a checkpoint. The supplied neuropil model was trained at 256 nm isotropic. Start with a crop if you want to check the tissue and resolution before downloading the entire scale.

### Package weights for Hugging Face

Use `python workflow.py bundle project hf_model` to make a model-only folder with the weights, model metadata, and a model card. Add the annotation criteria and held-out results to the card before sharing. Use the full project archive when the recipient needs the existing annotations and training crops.

### Tests

Currently tested on a Mac. The Windows setup steps have not been tested with this handoff.
