"""SAM 3.1 through Meta's Model API: an RGB image and a noun phrase in, instance masks out.

Docs: https://dev.meta.ai/docs/sam/overview. POST https://api.meta.ai/v1/responses, model ``sam-3.1``,
``Authorization: Bearer <key>``. The key is read from ``$MODEL_API_KEY`` or ``~/.config/sam3/api_key``.
Masks come back in Meta's segmentation grammar and are decoded with ``meta_sam_parser``.
"""
from __future__ import annotations

import base64
import io
import json
import os
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

URL = "https://api.meta.ai/v1/responses"
MODEL = "sam-3.1"


def _key() -> str:
    key = os.environ.get("MODEL_API_KEY", "").strip()
    if not key:
        path = Path.home() / ".config" / "sam3" / "api_key"
        key = path.read_text().strip() if path.exists() else ""
    if not key:
        raise RuntimeError("no SAM 3.1 API key: set MODEL_API_KEY or write it to ~/.config/sam3/api_key")
    return key


def _data_url(rgb: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(np.asarray(rgb, dtype=np.uint8)[..., :3]).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _output_text(body: dict) -> str:
    if isinstance(body.get("output_text"), str):
        return body["output_text"]
    parts = []
    for item in body.get("output", []):
        for c in item.get("content", []) or []:
            if c.get("type") in ("output_text", "text") and isinstance(c.get("text"), str):
                parts.append(c["text"])
    return "".join(parts)


def segment(rgb: np.ndarray, query: str, timeout: float = 60.0) -> list[dict]:
    """Every instance of ``query`` in ``rgb``: ``[{"mask": bool[H, W], "box": (x1, y1, x2, y2), "score": float}]``,
    best first. ``query`` is one short noun phrase (the API rejects lists)."""
    import meta_sam_parser as msp

    h, w = np.asarray(rgb).shape[:2]
    req = {
        "model": MODEL,
        "input": [{"type": "message", "role": "user", "content": [
            {"type": "input_text", "text": query},
            {"type": "input_image", "image_url": _data_url(rgb)}]}],
        "metadata": {"include_confidence": "true"},
        "store": False,
    }
    http = urllib.request.Request(URL, data=json.dumps(req).encode(), method="POST", headers={
        "Authorization": f"Bearer {_key()}", "Content-Type": "application/json"})
    with urllib.request.urlopen(http, timeout=timeout) as resp:
        body = json.loads(resp.read())
    text = _output_text(body)
    if not text.strip():
        return []
    parser = msp.image_segmentation_format().create_parser()
    parser.push(text)
    result = parser.finish(msp.CompletedOutcome()).result
    found = []
    for rec in msp.records_of_kind(result.records, "mask"):
        m, b = rec.mask, rec.bounds
        raster = np.frombuffer(msp.decode_mask_to_raster(m), dtype=np.uint8).reshape(m.height, m.width) > 0
        # The raster is the crop inside its bounds, not the whole frame.
        full = np.zeros((h, w), dtype=bool)
        hh, ww = min(m.height, h - b.top), min(m.width, w - b.left)
        full[b.top:b.top + hh, b.left:b.left + ww] = raster[:hh, :ww]
        found.append({"mask": full, "box": (b.left, b.top, b.right, b.bottom),
                      "score": float(rec.confidence or 0.0), "id": rec.object_id})
    return sorted(found, key=lambda f: -f["score"])


def segment_prompted(rgb: np.ndarray, points=(), box=None, timeout: float = 60.0) -> list[dict]:
    """The one object at ``points`` (pixel (x, y), positive) and/or inside ``box`` (left, top, right, bottom)."""
    import meta_sam_parser as msp

    h, w = np.asarray(rgb).shape[:2]
    frame = msp.FramePrompt(frame=0, box=msp.PromptBox(*[int(round(v)) for v in box]) if box else None,
                            points=[msp.PromptPoint(int(round(x)), int(round(y))) for x, y in points])
    text = msp.build_object_prompt(size=(w, h), objects=[msp.PromptObject(id=1, prompts=[frame])])
    return segment(rgb, text, timeout=timeout)


def project(points_world, cam_pose: dict, K) -> np.ndarray:
    """World points -> pixels for a camera reported as {position, rotation(wxyz)}, +z forward, +y down."""
    from scipy.spatial.transform import Rotation as R

    p, q = cam_pose["position"], cam_pose["rotation"]
    t = np.array([p["x"], p["y"], p["z"]], float)
    rot = R.from_quat([q["x"], q["y"], q["z"], q["w"]])
    local = rot.inv().apply(np.atleast_2d(points_world) - t)
    K = np.asarray(K, float).reshape(3, 3)
    return np.c_[K[0, 0] * local[:, 0] / local[:, 2] + K[0, 2], K[1, 1] * local[:, 1] / local[:, 2] + K[1, 2]]
