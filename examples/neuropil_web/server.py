"""Tile streaming and bounded paint proposals for a single configured volume."""
import base64
from functools import lru_cache
import io
import json
import logging
import mimetypes
import os
from pathlib import Path
from urllib.parse import parse_qs
from urllib.request import Request, urlopen
from wsgiref.simple_server import make_server

import numpy as np
import tensorstore as ts
from PIL import Image, ImageDraw

from gaps import suggest_gaps

ROOT = Path(__file__).resolve().parent
SOURCE = os.getenv("MOSS_SOURCE", "gs://fly-larva-sf/SAM_3M.n5-derived/clahe")
SCALE = int(os.getenv("MOSS_SCALE", "5"))
EDGE = 128
# Horizontal, vertical and slice axes. YZ displays decreasing Z to the right as in MOSS.
AXES = {"XY": (0, 1, 2), "XZ": (0, 2, 1), "YZ": (2, 1, 0)}
MODEL = os.getenv("MOSS_JUDGE_MODEL", "")
ENDPOINT = os.getenv("MOSS_JUDGE_URL", "")
STATIC = {"", "index.html", "app.js", "style.css", "model.js", "python-worker.js", "vendor/tf.min.js", "vendor/LICENSE"}


@lru_cache(maxsize=1)
def volume():
    path = SOURCE.removeprefix("precomputed://").rstrip("/")
    if path.startswith("gs://"):
        path = "https://storage.googleapis.com/" + path[5:]
    elif "://" not in path:
        path = Path(path).resolve().as_uri()
    store = ts.open({"driver": "neuroglancer_precomputed", "kvstore": path + "/",
                     "scale_index": SCALE}, read=True).result()
    if store.dtype.numpy_dtype != np.uint8 or store.shape[3:] != (1,):
        raise ValueError("Select a single-channel uint8 EM layer")
    return store


def info():
    store = volume()
    return dict(source=SOURCE, scale=SCALE, size=list(store.shape[:3]),
                offset=list(store.domain.inclusive_min[:3]), edge=EDGE,
                resolution=store.spec().to_json()["scale_metadata"]["resolution"],
                judge=MODEL if MODEL and ENDPOINT else None)


def tile(view, section, col, row):
    if view not in AXES:
        raise ValueError("Unknown view")
    u, v, n = AXES[view]
    store = volume()
    size = store.shape
    lo = store.domain.inclusive_min
    x, y = col * EDGE, row * EDGE
    if not (0 <= x < size[u] and 0 <= y < size[v] and 0 <= section < size[n]):
        raise ValueError("Tile outside volume")
    stop = min(size[u], x + EDGE)
    start, end = (size[u] - stop, size[u] - x) if view == "YZ" else (x, stop)
    sel = [None, None, None, 0]
    sel[u] = slice(lo[u] + start, lo[u] + end)
    sel[v] = slice(lo[v] + y, lo[v] + min(size[v], y + EDGE))
    sel[n] = lo[n] + section
    data = store[tuple(sel)].read().result()
    if u < v:
        data = data.T
    return data[:, ::-1] if view == "YZ" else data


def provider_draft(raw, probs, labels):
    height, width = raw.shape
    overlay = np.repeat(raw[:, :, None], 3, axis=2)
    foreground = (probs >= 128) & (labels == 0) | (labels == 1)
    overlay[foreground] = overlay[foreground] // 2 + [0, 110, 60]
    overlay[labels == 2] = overlay[labels == 2] // 2 + [110, 45, 0]
    pair = Image.new("RGB", (2 * width, height))
    pair.paste(Image.fromarray(raw), (0, 0))
    pair.paste(Image.fromarray(overlay), (width, 0))
    buf = io.BytesIO()
    pair.save(buf, format="PNG")
    prompt = (
        "Review this fly larval EM tile for neuropil. Left is raw EM, right is the same "
        "tile with predicted neuropil in green and reviewed background in orange. "
        "Look for cortex, cell bodies, gaps and boundary leaks. Abstain when context is "
        "insufficient. Return JSON only: {\u0022reason\u0022:\u0022short observation\u0022,"
        "\u0022strokes\u0022:[{\u0022label\u0022:\u0022neuropil or background\u0022,\u0022points\u0022:[[x,y], ...]}]}. "
        f"Use integer coordinates in ONE {width} by {height} panel, origin top left. "
        "At most 12 polylines of at most 32 points. Empty strokes means abstain."
    )
    content = [{"type": "text", "text": prompt}, {"type": "image_url", "image_url": {
        "url": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()}}]
    body = json.dumps(dict(model=MODEL, messages=[dict(role="user", content=content)],
                           max_tokens=900)).encode()
    headers = {"Content-Type": "application/json"}
    if os.getenv("MOSS_JUDGE_TOKEN"):
        headers["Authorization"] = "Bearer " + os.environ["MOSS_JUDGE_TOKEN"]
    with urlopen(Request(ENDPOINT, data=body, headers=headers), timeout=45) as response:
        reply = json.load(response)["choices"][0]["message"]["content"]
    result = json.loads(reply.strip().removeprefix("```json").removeprefix("```").removesuffix("```"))
    return rasterize(result, labels)


def rasterize(result, labels):
    height, width = labels.shape
    strokes, reason = result["strokes"], result["reason"]
    if not isinstance(reason, str) or not isinstance(strokes, list) or len(strokes) > 12:
        raise ValueError("Invalid reviewer response")
    draft = Image.new("L", (width, height))
    draw = ImageDraw.Draw(draft)
    for stroke in strokes:
        value = {"neuropil": 1, "background": 2}[stroke["label"]]
        points = stroke["points"]
        if not isinstance(points, list) or not 1 <= len(points) <= 32:
            raise ValueError("Invalid reviewer stroke")
        for x, y in points:
            if type(x) is not int or type(y) is not int or not (0 <= x < width and 0 <= y < height):
                raise ValueError("Reviewer painted outside the tile")
        points = [tuple(p) for p in points]
        draw.line(points + [points[-1]], fill=value, width=3)
        draw.point(points[-1], fill=value)
    return np.where(labels == 0, np.asarray(draft), 0).astype("uint8").tobytes(), reason[:600]


def proposal(data):
    raw = tile(*data["tile"])
    height, width = raw.shape
    probs, labels = [base64.b64decode(data[key], validate=True) for key in ("probability", "labels")]
    if len(probs) != raw.size or len(labels) != raw.size or max(labels) > 2:
        raise ValueError("Invalid tile maps")
    if data["mode"] == "gaps":
        mask = suggest_gaps(probs, labels, width, height)
        reason = "Enclosed gaps with ambiguous pixels"
    elif data["mode"] == "judge" and MODEL and ENDPOINT:
        arrays = [np.frombuffer(s, np.uint8).reshape(raw.shape) for s in (probs, labels)]
        mask, reason = provider_draft(raw, *arrays)
    else:
        raise ValueError("Unknown or unconfigured reviewer")
    return {"draft": base64.b64encode(mask).decode(), "reason": reason}


def app(env, respond):
    path, method = env["PATH_INFO"].lstrip("/"), env["REQUEST_METHOD"]
    status = "200 OK"
    mime = "application/json"
    try:
        if method == "GET" and path == "api/info":
            body = json.dumps(info()).encode()
        elif method == "GET" and path == "api/tile":
            q = parse_qs(env["QUERY_STRING"])
            raw = tile(q["view"][0], *(int(q[k][0]) for k in ("slice", "col", "row")))
            body, mime = raw.tobytes(), "application/octet-stream"
        elif method == "POST" and path == "api/proposal":
            length = int(env.get("CONTENT_LENGTH") or 0)
            if not 0 < length <= 60000 or env.get("CONTENT_TYPE") != "application/json":
                raise ValueError("Expected a small JSON tile request")
            body = json.dumps(proposal(json.loads(env["wsgi.input"].read(length)))).encode()
        elif method == "GET" and (path in STATIC or path == "gaps.py"):
            file = ROOT / "gaps.py" if path == "gaps.py" else ROOT / "static" / (path or "index.html")
            body, mime = file.read_bytes(), mimetypes.guess_type(file)[0] or "text/plain"
        else:
            status, body = "404 Not Found", b'{"error":"Unknown endpoint"}'
    except (ValueError, KeyError, TypeError, IndexError) as exc:
        status, body = "400 Bad Request", json.dumps({"error": str(exc)[:200]}).encode()
    except Exception:
        logging.exception("Request failed for %s", path)
        status, body = "502 Bad Gateway", b'{"error":"Volume or review service unavailable. Check host logs."}'
    respond(status, [("Content-Type", mime), ("Content-Length", str(len(body))),
                     ("Cache-Control", "no-store"), ("X-Content-Type-Options", "nosniff")])
    return [body]


if __name__ == "__main__":
    with make_server("127.0.0.1", int(os.getenv("PORT", "7860")), app) as http:
        print("Trial at http://%s:%s" % http.server_address, flush=True)
        http.serve_forever()
