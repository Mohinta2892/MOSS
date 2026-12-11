# How the web trial works

## From source voxel to painted tile

1. The host opens one operator-configured Neuroglancer Precomputed scale through TensorStore. `GET /api/info` returns source identity, XYZ sizes, absolute voxel offsets, resolution in nm, tile edge and enabled judge. The live SAM s5 metadata reports 336 × 469 × 563 voxels at 256 nm, with sharded JPEG chunks.
2. `GET /api/tile?view=XY&slice=281&col=1&row=1` returns a row-major array of uint8 intensities. One request reads a maximum of 128 × 128 pixels in the requested plane. TensorStore handles the underlying shard indices and chunk decompression. The byte limit refers to the browser response. Reading it can require several storage chunks.
3. The browser keeps up to twelve tiles and their feature arrays in memory. Labels survive eviction. Navigation uses zero-based coordinates relative to the configured scale's lower bound. In XY, columns increase with X and rows with Y. In XZ, columns increase with X and rows with Z. In YZ, columns increase as Z decreases, rows increase with Y, matching the desktop orientation. The slice axis is respectively Z, Y or X. Edge tiles are clipped to the data extent.
4. Each brush stroke writes a local uint8 label map. Values 0, 1 and 2 mean unknown, neuropil and background. Class labels are specific to a view and tile. Different views contribute examples to the same classifier. The trial currently leaves cross-plane label conflicts for the annotator to resolve.

## Training and saving

`static/model.js` computes intensity plus the mean and standard deviation in clipped 5 × 5 and 17 × 17 windows. These five features feed a 16-unit ReLU layer and a sigmoid output. Per-class reservoir sampling keeps up to 2,048 pixels per class across all labelled tiles. Training balances both classes, shuffles, and runs eight epochs of binary cross-entropy with Adam per click. Pixels labelled unknown are ignored. TensorFlow.js selects the available backend and the header reports it. Reopening or importing a session continues from the saved weights with a fresh optimizer. Visual boundaries at tile edges may change when context is clipped. [TensorFlow.js backends](https://www.tensorflow.org/js/guide/platform_environment)

IndexedDB stores labels and weights together in a transaction after each completed stroke, applied draft and training round. A revision check detects conflicting saves from multiple tabs. `Download session` serializes the same data as portable JSON. The format ID fixes the feature definition, architecture and label encoding. The dataset key includes source, scale, bounds and spacing. Restore checks that key, tile coordinates, label dimensions and weight shapes. The session contains sufficient metadata to refetch the EM tiles. The volume itself stays on its source host. Store a downloaded copy for sharing or moving between domains.

## Uncertainty and active learning

For a predicted neuropil probability `p`, the viewer computes binary entropy `-p log2(p) - (1-p) log2(1-p)`, with zero at either endpoint. The uncertainty overlay emphasizes the highest values in amber. The queue ranks up to eight randomly sampled unseen tiles from the selected plane by mean entropy. It skips tiles with labels and tiles visited during this page session. This prioritizes ambiguous model outputs. The value has units of bits. Expert validation is needed to estimate whether it predicts an actual segmentation error. This prototype uses one model, with no calibrated epistemic/aleatoric decomposition or physical registration estimate.

## Server-side painting and optional browser Python

`POST /api/proposal` takes the current tile coordinates and two base64 byte maps containing quantized probabilities and reviewed labels. It returns a tile-sized sparse draft and a short observation. Request size is bounded. The server independently reads the raw tile from the configured source.

- **Gap fill** uses four-connected components of predicted background. A component must be enclosed within the tile, cover at most 64 pixels, contain at least one ambiguous pixel with quantized probability between 90 and 127, and contain no reviewed background. These are trial defaults at s5. Large tears, open contours and confident missing branches need human or model review.
- **Browser Python** loads pinned Pyodide 0.27.7 on first use in a dedicated worker and executes the same `gaps.py`. It needs network access to the Pyodide CDN. Ordinary training and the server reviewer use bundled JavaScript and host Python. This keeps the native TensorStore reader on the host while letting us compare Python review algorithms on either side. Pyodide supports pure Python and compatible WebAssembly wheels. [Pyodide packages](https://pyodide.org/en/stable/usage/loading-packages.html) · [Web workers](https://pyodide.org/en/stable/usage/webworker.html)
- **Vision review** sends one PNG containing the raw tile and a colored prediction/label overlay to the configured endpoint. The protocol requests a reason and at most 12 polylines, each containing 1–32 integer points in single-tile pixel coordinates. The server validates and rasterizes the strokes and protects reviewed labels. A malformed response raises an error. An empty proposal is a valid abstention. The browser previews the draft and saves only edits the annotator applies. The trial keeps accepted pixel labels and model weights. Persistent provider provenance and longitudinal reviewer evaluation are proposed in [the plan](PLAN.md).

## Files and verification

| File | Responsibility |
| --- | --- |
| `server.py` | WSGI routes, bounded tile reads, provider request, coordinate validation, server paint rasterization |
| `gaps.py`, `static/python-worker.js` | Identical gap rule for host Python and optional browser Python |
| `static/app.js` | Canvas editing, session storage and transfer, candidate selection, draft review |
| `static/model.js` | Texture features, supervised training, inference, weights and entropy |
| `static/vendor/` | Pinned TensorFlow.js 4.22.0 browser bundle and upstream Apache 2.0 license |
| `Dockerfile`, `requirements.txt` | Hugging Face Docker Space or lab service |
| `test_trial.py` | Nonzero source offsets, clipped edges in three views, gap rules, mocked vision response and protected labels |

Run `python -m unittest -v test_trial` from this folder with the host dependencies. To check a new deployment in a browser, paint both classes, train, download a session, reopen the page, and restore the file in another fresh browser profile on the same volume. Check the same tile for matching labels and prediction. Run both gap methods on the same tile and compare the proposed pixels. Configure a real provider separately and check its abstention and stroke alignment against a reviewed reference. The CPU container streams and rasterizes. It requires a separate GPU worker if you add Deep Dice v2 training or full-volume inference.
