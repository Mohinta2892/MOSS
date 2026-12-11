---
title: MOSS Neuropil Web Trial
sdk: docker
app_port: 7860
---

# MOSS neuropil web trial

Open the host's web address to annotate SAM larval EM. The host streams tiles and can paint proposed corrections. Your browser trains a small experimental texture classifier using TensorFlow.js and keeps your model and brush labels together. MOSS was originally developed by Nelson Medina and Joergen M. R. Kornfeld. Samia Mohinta, Cardona Lab, adapted MOSS for the neuropil workflow.

## Try one annotation round

1. Open the page in a desktop browser. The footer identifies the source, scale, dimensions and voxel spacing. The default is SAM CLAHE s5 at 256 nm isotropic. Use **Plane** to switch between XY, XZ and YZ. Choose a zero-based **Slice**, tile **Column** and **Row**, then **Open tile**.
2. Brush a few examples of **Neuropil** and **Background**. Cyan and orange mark those labels. Adjust **Radius** for fine boundaries. **Erase label** returns a pixel to unknown. To teach a false positive, paint it as **Background**. Brush strokes save automatically on release.
3. Click **Train on painted pixels**. Green shows predicted neuropil. Compare **Prediction**, **Raw EM** and **Uncertainty**. Each training round uses labels from all annotated views. The status confirms when the browser has saved the weights.
4. Click **Find uncertain tile**. It samples up to eight unseen tiles in the current plane and opens the tile with the highest mean pixel entropy. Inspect amber regions against the raw EM. Paint corrections directly or choose a review method and click **Preview correction**.
5. The default **Gap fill · server** proposes small enclosed ambiguous holes. **Gap fill · browser Python** runs the same rule locally using Pyodide. A configured vision model can also review the EM and draw a draft on the server. Pink marks proposed neuropil, violet marks proposed background. **Apply draft** adds the proposal to your reviewed labels. **Discard** drops it. You can edit accepted pixels and train again.
6. **Download session** makes a portable JSON containing brush labels, source geometry and model weights. A colleague can open the same volume and scale, choose **Restore session…**, inspect the labels and continue training. Reopening the same browser and origin restores the last autosave. Downloads provide a backup when browser storage is cleared, blocked or full.

The trial's model learns from intensity and local texture. It starts with your first brush strokes. The desktop Deep Dice v2 checkpoint uses a different PyTorch architecture. The [execution plan](PLAN.md) describes how to connect it, evaluate the new workflow and add whole-volume TIFF and Precomputed export. The web trial currently saves a training session and predicts individual tiles.

## Host the trial

**For the lab pilot**, create a private Hugging Face Docker Space and copy the *contents* of this directory into the root of the Space repository. Keep the YAML header above. The Dockerfile starts the tile service on port 7860. Give colleagues access to the Space URL. A CPU host suffices for streaming and the geometric reviewer. The browser supplies compute for training. Docker on a lab server is another option. [Hugging Face Docker Spaces](https://huggingface.co/docs/hub/spaces-sdks-docker)

From this folder, the host operator can run:

```sh
docker build -t moss-neuropil-web .
docker run --rm -p 127.0.0.1:7860:7860 moss-neuropil-web
```

Open [the local trial](http://127.0.0.1:7860). For access outside the host, use the lab's authenticated HTTPS reverse proxy. The app serves one configured image layer to everyone with access.

For development from the MOSS checkout with TensorStore, NumPy and Pillow installed:

```sh
cd examples/neuropil_web
../../.venv/bin/python server.py
```

To point a deployment at another volume, set the host variables `MOSS_SOURCE` to the Precomputed layer directory containing `info` and `MOSS_SCALE` to its zero-based scale index. Restart the service. Public GCS, HTTPS and a locally mounted Precomputed directory work with the tile reader. Use a single-channel uint8 EM source. Each source and scale has its own browser session. Example for Docker:

```sh
docker run --rm -p 127.0.0.1:7860:7860 \
  -e MOSS_SOURCE=gs://fly-larva-sf/SAM_3M.n5-derived/clahe \
  -e MOSS_SCALE=5 moss-neuropil-web
```

**Streamlit** could host a Python dashboard and a custom annotation component. For browser WebGL training and continuous brush interaction, this trial uses a canvas directly. A static site would still need an accessible tile API for this implementation. [Streamlit architecture](https://docs.streamlit.io/develop/concepts/architecture/architecture) · [Hugging Face static Spaces](https://huggingface.co/docs/hub/main/spaces-sdks-static)

**Optional remote reviewer.** On an access-controlled deployment, set `MOSS_JUDGE_URL` to the operator's HTTPS, OpenAI-compatible **chat/completions** endpoint, `MOSS_JUDGE_MODEL` to its deployed vision model ID and, when required, `MOSS_JUDGE_TOKEN` as a server secret. The method selector then shows **Send tile to** that model. Clicking **Preview correction** with this method sends one side-by-side raw EM and overlay image to the provider. Its reply can contain a reason and foreground/background strokes. Choosing the local gap methods requires no model provider. For the HF pilot, provision a vision endpoint that accepts image data URLs and verify its model ID and image support before enabling it. Paid requests use the host account. [Hugging Face Inference Endpoints](https://huggingface.co/docs/inference-endpoints/index)

See the [implementation notes](IMPLEMENTATION.md) for data layout, limitations and tests, and the [plan](PLAN.md) for the proposed judge comparison and scientific validation.
