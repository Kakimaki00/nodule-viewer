#!/usr/bin/env python3
"""
CT Nodule Viewer — Flask app
============================
Serves slice images on demand via HTTP; no Streamlit caching issues.

Run:
    cd /home/werner/nodule-segmentation
    LD_PRELOAD=/home/werner/miniconda/envs/nodule-seg/lib/libstdc++.so.6 \
    /home/werner/miniconda/envs/nodule-seg/bin/python scripts/viewer_app.py \
        --config hparam_search/best_config_medium.yaml \
        --checkpoint stage2_nodule/checkpoints_medium/best_model.pth
    Then open http://localhost:5000
"""

import argparse
import datetime
import io
import json
import logging
import os
import sys
from pathlib import Path
from threading import Lock

import numpy as np
import torch
import yaml
from flask import Flask, jsonify, request, send_file
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from stage2_nodule.model import build_model
from stage2_nodule.transforms import get_val_transforms
from utils.dataset import NoduleVolumeDataset, get_all_filenames, get_random_split

# fine-model imports — used when --model_type fine
from stage2_fine.model       import build_model       as build_fine_model
from stage2_fine.transforms  import get_val_transforms as get_fine_val_transforms
from stage2_fine.dataset     import NoduleFineCropDataset, build_splits as build_fine_splits

# ── global model / dataset (loaded once at startup) ───────────────────────────
# Each entry: {"type": "fine"|"nodule", "path": str, "epoch": ..., "val_dice": ...,
#              "model_cfg": dict, "_model": torch.nn.Module or None}
# Only one model is in GPU memory at a time (`_active_name`).
_model_specs = {}
_active_name = None
_default_name = None       # what we pick at startup if nothing else is selected
_default_type = "nodule"   # used only when --checkpoint specifies just a path
_device  = None
_ds      = None
_files   = None
_cfg     = None

# ── per-case state (updated on /api/load) ─────────────────────────────────────
# pred/prob are arrays from the currently active model. Switching the active
# model re-runs inference on the current case.
_state = dict(case_idx=None, ct=None, gt=None, pred=None, prob=None,
              cx=0, cy=0, cz=0, n_slices=0, active=None)
_lock  = Lock()

# ── notes (loaded once at startup, persisted on every write) ───────────────────
_notes        = {}            # {key: {"text": str, "updated": iso8601}}
_notes_path   = None
_notes_lock   = Lock()


def _load_notes(path):
    if path and os.path.exists(path):
        try:
            with open(path) as f:
                data = json.load(f)
            if isinstance(data, dict):
                return data
        except Exception as exc:
            print(f"[viewer] failed to read notes file {path}: {exc}", flush=True)
    return {}


def _save_notes():
    """Persist _notes to disk (atomic write)."""
    if not _notes_path:
        return
    tmp = _notes_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(_notes, f, indent=2, ensure_ascii=False)
    os.replace(tmp, _notes_path)

app = Flask(__name__)


# Silence 409 (stale case) access-log lines — they're expected during
# transitions and clutter the terminal during rapid scrolling.
class _Skip409Filter(logging.Filter):
    def filter(self, record):
        msg = record.getMessage()
        return ' 409 ' not in msg
logging.getLogger("werkzeug").addFilter(_Skip409Filter())


# ── image helpers ──────────────────────────────────────────────────────────────

def _png(arr):
    """numpy array (H,W), (H,W,3), or (H,W,4) → PNG BytesIO."""
    if arr.ndim == 2:
        img = Image.fromarray(arr.astype(np.uint8), mode="L")
    elif arr.shape[2] == 3:
        img = Image.fromarray(arr.astype(np.uint8), mode="RGB")
    else:
        img = Image.fromarray(arr.astype(np.uint8), mode="RGBA")
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=False)
    buf.seek(0)
    return buf


def _gray(sl):
    return (sl.clip(0, 1) * 255).astype(np.uint8)


def _class_rgb(sl):
    palette = np.array([[0,0,0],[65,105,225],[255,99,71]], dtype=np.uint8)
    return palette[sl.clip(0, 2).astype(np.int32)]


def _overlay_rgba(sl, class_id, color_rgb):
    H, W = sl.shape
    rgba = np.zeros((H, W, 4), dtype=np.uint8)
    mask = sl.astype(np.int32) == class_id
    rgba[mask, :3] = color_rgb
    rgba[mask, 3]  = 255
    return rgba


# Pale-coral → deep-red gradient for confidence-shaded nodule predictions.
_CONF_LOW_RGB  = np.array([252, 178, 168], dtype=np.float32)   # pale coral  (p=0.5)
_CONF_HIGH_RGB = np.array([181,  29,  42], dtype=np.float32)   # deep red    (p=1.0)


def _overlay_rgba_conf(prob2d, threshold=0.5):
    """Probability-shaded overlay for the nodule class.

    Pixels with prob >= threshold are drawn. Their colour interpolates
    linearly between pale coral (low conf) and deep red (high conf).
    Pixels below threshold are fully transparent.
    """
    H, W = prob2d.shape
    rgba = np.zeros((H, W, 4), dtype=np.uint8)
    mask = prob2d >= threshold
    t    = np.clip((prob2d - threshold) / max(1.0 - threshold, 1e-6), 0.0, 1.0)
    color = _CONF_LOW_RGB + t[..., None] * (_CONF_HIGH_RGB - _CONF_LOW_RGB)
    rgba[..., :3] = color.astype(np.uint8)
    rgba[..., 3]  = (mask.astype(np.uint8) * 255)
    rgba[~mask, :3] = 0
    return rgba


# ── orientation helpers ────────────────────────────────────────────────────────

def _resize_square(arr2d, size=512):
    """Resize a 2D array to size×size using nearest-neighbour (works for any dtype)."""
    h, w = arr2d.shape
    ri = (np.arange(size) * h / size).astype(int).clip(0, h - 1)
    ci = (np.arange(size) * w / size).astype(int).clip(0, w - 1)
    return arr2d[np.ix_(ri, ci)]


def _orient_axial(arr2d):
    # LIDC volumes need an extra 90° clockwise rotation to match clinical orientation.
    if _state.get("dataset", "") == "lidc_idri":
        return np.rot90(np.fliplr(arr2d), k=-1)
    return np.fliplr(arr2d)


def _orient_coronal(arr2d):
    return np.flipud(arr2d.T)


def _orient_sagittal(arr2d):
    return np.flipud(arr2d.T)


def _get_slice(view, axis, pos, model_name=None):
    """Return PNG BytesIO for the requested view/axis/position."""
    ct   = _state["ct"]
    gt   = _state["gt"]
    pred = _state.get("pred")
    prob = _state.get("prob")

    if axis == "axial":
        orient = _orient_axial
        sl_ct   = orient(ct[:, :, pos])
        sl_gt   = orient(gt[:, :, pos])
        sl_pred = orient(pred[:, :, pos])
        sl_prob = orient(prob[:, :, pos]) if prob is not None else None
    elif axis == "coronal":
        sl_ct   = _resize_square(_orient_coronal(ct[:, pos, :]))
        sl_gt   = _resize_square(_orient_coronal(gt[:, pos, :]))
        sl_pred = _resize_square(_orient_coronal(pred[:, pos, :]))
        sl_prob = (_resize_square(_orient_coronal(prob[:, pos, :]))
                   if prob is not None else None)
    else:  # sagittal
        sl_ct   = _resize_square(_orient_sagittal(ct[pos, :, :]))
        sl_gt   = _resize_square(_orient_sagittal(gt[pos, :, :]))
        sl_pred = _resize_square(_orient_sagittal(pred[pos, :, :]))
        sl_prob = (_resize_square(_orient_sagittal(prob[pos, :, :]))
                   if prob is not None else None)

    sl_gt   = sl_gt.astype(np.int32)
    sl_pred = sl_pred.astype(np.int32)

    if view == "ct":
        return _png(_gray(sl_ct))
    if view == "gt":
        return _png(_class_rgb(sl_gt))
    if view == "pred":
        return _png(_class_rgb(sl_pred))
    if view == "lung":
        return _png(_overlay_rgba(sl_gt,   1, [65, 105, 225]))
    if view == "nodule":
        return _png(_overlay_rgba(sl_gt,   2, [255, 99, 71]))
    if view == "pred_lung":
        return _png(_overlay_rgba(sl_pred, 1, [65, 105, 225]))
    if view == "pred_nodule":
        return _png(_overlay_rgba(sl_pred, 2, [255, 99, 71]))
    if view == "pred_nodule_conf":
        # Falls back to plain binary overlay if no probability map is available
        # (e.g. 3-class nodule model).
        if sl_prob is None:
            return _png(_overlay_rgba(sl_pred, 2, [255, 99, 71]))
        return _png(_overlay_rgba_conf(sl_prob.astype(np.float32), threshold=0.5))
    return None


# ── inference ──────────────────────────────────────────────────────────────────

# ── helpers shared by both inference paths ────────────────────────────────────

def _activate_model(name):
    """Load `name`'s checkpoint into GPU, unloading the previously-active one.
    No-op if `name` is already active."""
    global _active_name
    if name not in _model_specs:
        raise KeyError(f"unknown model: {name}")
    if _active_name == name and _model_specs[name].get("_model") is not None:
        return _model_specs[name]["_model"]

    # Unload the previous model
    if _active_name and _active_name in _model_specs:
        prev = _model_specs[_active_name]
        if prev.get("_model") is not None:
            prev["_model"] = None
    if _device is not None and _device.type == "cuda":
        torch.cuda.empty_cache()

    spec = _model_specs[name]
    ck = torch.load(spec["path"], map_location=_device, weights_only=False)
    # Prefer the architecture saved with the checkpoint; fall back to whatever
    # the current YAML says.
    mcfg = ck.get("config", {}).get("model") or _cfg.get("model")
    builder = build_fine_model if spec["type"] == "fine" else build_model
    m = builder(mcfg).to(_device)
    m.load_state_dict(ck["model_state_dict"])
    m.eval()
    spec["_model"]    = m
    spec["model_cfg"] = mcfg
    _active_name      = name
    print(f"[viewer] active model → '{name}' (type={spec['type']}, "
          f"epoch={spec.get('epoch')}, val_dice={spec.get('val_dice')})", flush=True)
    return m


def _native_load(idx):
    """Load native CT + nodule GT + lung bbox for case idx (display side)."""
    s = _ds.samples[idx]
    raw_ct       = np.load(s["ct_path"])["data"].astype(np.float32)[:1]   # (1,H,W,D)
    raw_seg_full = np.load(s["seg_path"])["data"].astype(np.float32)
    ch = s["seg_channel"]
    if raw_seg_full.ndim == 4 and raw_seg_full.shape[0] > ch:
        raw_seg = raw_seg_full[ch:ch+1]
    else:
        raw_seg = raw_seg_full[:1]
    key = s["key"]
    if key in _ds.bboxes:
        h0, h1, w0, w1, d0, d1 = _ds.bboxes[key]["bbox"]
    else:
        _, H, W, D = raw_ct.shape
        h0, h1, w0, w1, d0, d1 = 0, H, 0, W, 0, D
    ct_native = raw_ct[0,  h0:h1, w0:w1, d0:d1]
    gt_native = (raw_seg[0, h0:h1, w0:w1, d0:d1] > 0.5).astype(np.float32)
    return dict(raw_ct=raw_ct, ct_native=ct_native, gt_native=gt_native,
                bbox=(h0, h1, w0, w1, d0, d1), sample=s)


def _infer_nodule_oldarch(model, native):
    """Run a 3-class (bg, lung, nodule) model on the FULL CT, return the
    nodule-class probability cropped to the display (bbox-native) shape."""
    raw_ct = native["raw_ct"]
    h0, h1, w0, w1, d0, d1 = native["bbox"]

    nod_cfg     = _cfg.get("nodule_pre", {}) or {}
    target_size = tuple(nod_cfg.get("target_size", [128, 128, 128]))

    img_t = torch.from_numpy(raw_ct).unsqueeze(0).to(_device)   # (1,1,H,W,D)
    img_t = torch.nn.functional.interpolate(
        img_t, size=target_size, mode="trilinear", align_corners=False,
    )
    with torch.inference_mode():
        if _device.type == "cuda":
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits = model(img_t)
        else:
            logits = model(img_t)
    # softmax across 3 classes, take channel 2 = nodule
    prob_small = torch.softmax(logits.float(), dim=1)[0, 2].cpu()
    del img_t, logits
    if _device.type == "cuda":
        torch.cuda.empty_cache()

    # Upsample to full CT shape, then crop to bbox region for display
    full_shape = raw_ct.shape[1:]
    prob_full = torch.nn.functional.interpolate(
        prob_small.unsqueeze(0).unsqueeze(0),
        size=full_shape, mode="trilinear", align_corners=False,
    )[0, 0]
    return prob_full[h0:h1, w0:w1, d0:d1].numpy().astype(np.float32)


def _run_inference(idx):
    """Stage 2 Nodule (3-class) — legacy single-model path for users running
    the viewer with --model_type nodule and a single --checkpoint."""
    model = _activate_model(_active_name or _default_name)
    sample = _ds[idx]
    fname  = sample["filename"]

    ct_path  = os.path.join(_ds.ct_dir,  fname)
    seg_path = os.path.join(_ds.seg_dir, fname)
    raw_ct  = np.load(ct_path)["data"][0]
    raw_seg = np.load(seg_path)["data"]

    raw_gt = np.zeros(raw_ct.shape, dtype=np.float32)
    raw_gt[raw_seg[0] > 0.5] = 1.0
    raw_gt[raw_seg[1] > 0.5] = 2.0

    img_np = sample["image"]
    if isinstance(img_np, torch.Tensor):
        img_np = img_np.numpy()
    img_np = np.asarray(img_np, dtype=np.float32)

    with torch.no_grad():
        logits = model(torch.from_numpy(img_np).unsqueeze(0).to(_device))
    pred_small = logits[0].argmax(0).cpu().float()
    pred_up = torch.nn.functional.interpolate(
        pred_small.unsqueeze(0).unsqueeze(0),
        size=raw_ct.shape, mode="nearest",
    )[0, 0].numpy().astype(np.float32)

    nod_vox = np.argwhere(raw_gt > 1.5)
    if len(nod_vox):
        cx, cy, cz = nod_vox.mean(0).astype(int).tolist()
    else:
        cx, cy, cz = [s // 2 for s in raw_ct.shape]

    return raw_ct, raw_gt, pred_up, None, cx, cy, cz


def _run_inference_fine(idx):
    """Run the currently active model, with display always in the native
    bbox-cropped CT space (matching the fine pipeline)."""
    model = _activate_model(_active_name or _default_name)
    spec  = _model_specs[_active_name]

    native    = _native_load(idx)
    ct_native = native["ct_native"]
    gt_native = native["gt_native"]

    if spec["type"] == "fine":
        sample = _ds[idx]
        img = sample["image"]
        if isinstance(img, torch.Tensor):
            img = img.numpy()
        img = np.asarray(img, dtype=np.float32)
        img_t = torch.from_numpy(img).unsqueeze(0).to(_device)
        with torch.inference_mode():
            if _device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logits = model(img_t)
            else:
                logits = model(img_t)
        prob_small = torch.softmax(logits.float(), dim=1)[0, 1].cpu()
        del img_t, logits
        if _device.type == "cuda":
            torch.cuda.empty_cache()
        prob_up = torch.nn.functional.interpolate(
            prob_small.unsqueeze(0).unsqueeze(0),
            size=ct_native.shape, mode="trilinear", align_corners=False,
        )[0, 0].numpy().astype(np.float32)

    elif spec["type"] == "nodule":
        # 3-class model trained on whole-volume input — we only display its
        # nodule channel.
        prob_up = _infer_nodule_oldarch(model, native)

    else:
        raise ValueError(f"unknown model type: {spec['type']!r}")

    pred_up = np.where(prob_up > 0.5, 2.0, 0.0).astype(np.float32)
    raw_gt  = np.where(gt_native > 0.5, 2.0, 0.0).astype(np.float32)

    nod_vox = np.argwhere(raw_gt > 1.5)
    if len(nod_vox):
        cx, cy, cz = nod_vox.mean(0).astype(int).tolist()
    else:
        cx, cy, cz = [d // 2 for d in ct_native.shape]

    return ct_native, raw_gt, pred_up, prob_up, cx, cy, cz


def _do_inference(idx):
    """Dispatch based on the viewer's --model_type. The active model is run.
    For 'fine' mode the inference works for both fine- and nodule-type
    checkpoints (the nodule path returns the nodule probability cropped to
    the bbox display space). For 'nodule' mode we still use the legacy path."""
    if _cfg.get("_viewer_model_type", "nodule") == "fine":
        return _run_inference_fine(idx)
    return _run_inference(idx)


# ── routes ─────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return _HTML


@app.route("/api/cases")
def api_cases():
    names = [(f.replace(".npz", "") if "/" in f else Path(f).stem) for f in _files]
    spec  = _model_specs.get(_active_name, {})
    return jsonify(
        cases=names, keys=list(_files),
        epoch=spec.get("epoch", "?"),
        best_dice=spec.get("val_dice"),
        models=list(_model_specs.keys()),
        models_meta={k: {"type": v["type"], "epoch": v.get("epoch"),
                         "val_dice": v.get("val_dice"), "path": v.get("path")}
                     for k, v in _model_specs.items()},
        active=_active_name,
    )


@app.route("/api/load")
def api_load():
    idx = int(request.args.get("case", 0))
    with _lock:
        if _state["case_idx"] != idx:
            print(f"[viewer] loading case {idx}: {_files[idx]}", flush=True)
            try:
                ct, gt, pred, prob, cx, cy, cz = _do_inference(idx)
            except FileNotFoundError as exc:
                msg = f"missing file for case {idx} ({_files[idx]}): {exc.filename}"
                print(f"[viewer] {msg}", flush=True)
                return jsonify(error=msg), 404
            except Exception as exc:
                msg = f"failed to load case {idx} ({_files[idx]}): {type(exc).__name__}: {exc}"
                print(f"[viewer] {msg}", flush=True)
                return jsonify(error=msg), 500
            ds_name = _files[idx].split("/", 1)[0] if "/" in _files[idx] else ""
            _state.update(case_idx=idx, ct=ct, gt=gt, pred=pred, prob=prob,
                          cx=cx, cy=cy, cz=cz,
                          dataset=ds_name,
                          active=_active_name,
                          n_slices=ct.shape[2],
                          cor_slices=ct.shape[1],
                          sag_slices=ct.shape[0])
    s = _state
    spec = _model_specs.get(_active_name, {})
    return jsonify(n_slices=s["n_slices"], cor_slices=s["cor_slices"], sag_slices=s["sag_slices"],
                   cx=s["cx"], cy=s["cy"], cz=s["cz"],
                   shape=list(_state["ct"].shape),
                   dataset=s.get("dataset", ""),
                   epoch=spec.get("epoch", "?"),
                   best_dice=spec.get("val_dice"),
                   active=_active_name)


@app.route("/api/active_model", methods=["POST"])
def api_set_active_model():
    """Switch to a different model and re-run inference on the currently
    loaded case. Returns when the new model's prediction is ready."""
    payload = request.get_json(silent=True) or {}
    name = (payload.get("name") or "").strip()
    if name not in _model_specs:
        return jsonify(error=f"unknown model: {name!r}"), 400

    with _lock:
        idx = _state.get("case_idx")
        if idx is None:
            # No case loaded yet — just activate the new model lazily
            _activate_model(name)
            return jsonify(ok=True, active=_active_name, reran=False)
        try:
            _activate_model(name)
            ct, gt, pred, prob, cx, cy, cz = _do_inference(idx)
        except Exception as exc:
            msg = f"inference failed for model '{name}': {type(exc).__name__}: {exc}"
            print(f"[viewer] {msg}", flush=True)
            return jsonify(error=msg), 500
        _state.update(ct=ct, gt=gt, pred=pred, prob=prob,
                      cx=cx, cy=cy, cz=cz,
                      active=_active_name,
                      n_slices=ct.shape[2],
                      cor_slices=ct.shape[1],
                      sag_slices=ct.shape[0])
    spec = _model_specs[_active_name]
    return jsonify(ok=True, active=_active_name, reran=True,
                   epoch=spec.get("epoch"), best_dice=spec.get("val_dice"),
                   shape=list(_state["ct"].shape))


@app.route("/api/slice/<view>/<axis>/<int:pos>")
def api_slice(view, axis, pos):
    # Reading numpy arrays is thread-safe; only api_load needs the lock
    ct = _state["ct"]
    if ct is None:
        return ("no case loaded", 503)
    # Reject requests that belong to a different case than the one currently
    # in _state. Without this guard a slice request issued while the server
    # was on case A could be served by the same handler after _state has
    # already swapped to case B, returning case B bytes under a c=A URL — the
    # browser cache then mixes data from multiple cases for the same case.
    requested_c = request.args.get("c", type=int)
    if requested_c is not None and requested_c != _state.get("case_idx"):
        return ("stale case index", 409)
    # Reject out-of-range slice indices cleanly — happens when stale
    # requests from a previous (larger) case arrive after a case switch.
    axis_size = {
        "axial":    ct.shape[2],
        "coronal":  ct.shape[1],
        "sagittal": ct.shape[0],
    }.get(axis)
    if axis_size is None:
        return ("unknown axis", 400)
    if pos < 0 or pos >= axis_size:
        return ("slice out of range", 404)
    buf = _get_slice(view, axis, pos)
    if buf is None:
        return ("unknown view", 400)
    return send_file(buf, mimetype="image/png", max_age=0)


# ── notes API ─────────────────────────────────────────────────────────────────

def _entry_is_empty(v):
    return not v.get("text") and not v.get("flagged")


@app.route("/api/note", methods=["GET"])
def api_note_get():
    key = request.args.get("key", "")
    n = _notes.get(key, {})
    return jsonify(key=key,
                   text=n.get("text", ""),
                   flagged=bool(n.get("flagged", False)),
                   updated=n.get("updated"),
                   has_note=bool(n.get("text")),
                   has_entry=bool(n))


@app.route("/api/note", methods=["POST"])
def api_note_post():
    """
    Body:  {key, text?, flagged?}
    Either field is optional — when omitted, the existing value is preserved.
    """
    payload = request.get_json(silent=True) or {}
    key = (payload.get("key") or "").strip()
    if not key:
        return jsonify(error="missing key"), 400
    with _notes_lock:
        cur = dict(_notes.get(key, {}))
        if "text" in payload:
            cur["text"] = (payload.get("text") or "").rstrip()
        if "flagged" in payload:
            cur["flagged"] = bool(payload.get("flagged"))
        cur["updated"] = datetime.datetime.now().isoformat(timespec="seconds")
        if _entry_is_empty(cur):
            _notes.pop(key, None)
        else:
            _notes[key] = cur
        _save_notes()
    return jsonify(ok=True,
                   has_note=bool(_notes.get(key, {}).get("text")),
                   flagged=bool(_notes.get(key, {}).get("flagged")),
                   note_count=sum(1 for v in _notes.values() if v.get("text")),
                   flag_count=sum(1 for v in _notes.values() if v.get("flagged")))


@app.route("/api/notes", methods=["GET"])
def api_notes_list():
    items = [
        {"key": k,
         "text": v.get("text", ""),
         "flagged": bool(v.get("flagged", False)),
         "updated": v.get("updated", "")}
        for k, v in _notes.items()
    ]
    items.sort(key=lambda x: x["updated"], reverse=True)
    return jsonify(notes=items,
                   note_count=sum(1 for x in items if x["text"]),
                   flag_count=sum(1 for x in items if x["flagged"]))


# ── HTML (single-page app) ─────────────────────────────────────────────────────

_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>CT Nodule Viewer</title>
<style>
* { box-sizing: border-box; margin: 0; padding: 0; }
body { background: #0e1117; color: #eee; font-family: sans-serif; overflow-x: hidden; }

#topbar {
  display: flex; align-items: center; gap: 14px; flex-wrap: wrap;
  padding: 8px 14px; border-bottom: 1px solid #2a2a2a; font-size: 13px;
}
#topbar h1 { font-size: 15px; font-weight: 600; white-space: nowrap; }
select {
  background: #1e2127; color: #eee; border: 1px solid #444;
  padding: 4px 8px; border-radius: 4px; font-size: 13px; max-width: 480px;
}
#meta { font-size: 11px; color: #777; }

#controls {
  display: flex; align-items: center; gap: 16px; flex-wrap: wrap;
  padding: 6px 14px; border-bottom: 1px solid #1e1e1e; font-size: 12px; color: #bbb;
}
#controls input[type=range] { width: 100px; accent-color: #4472C4; }
label { cursor: pointer; display: flex; align-items: center; gap: 4px; }
#slice-counter { margin-left: auto; font-size: 11px; color: #555; }

#viewer {
  padding: 14px 120px 8px 14px;   /* extra breathing room on the right */
  max-width: 1700px;              /* keep grid from stretching too wide on big screens */
  margin: 0 auto;                 /* centre the whole image grid */
}

/* label column fixed, three equal image columns */
.col-headers {
  display: grid; grid-template-columns: 68px 1fr 1fr 1fr;
  gap: 22px; margin-bottom: 8px;
}
.col-headers span { text-align: center; font-size: 11px; color: #666; font-weight: 600; }

.view-row {
  display: grid; grid-template-columns: 68px 1fr 1fr 1fr;
  align-items: center; gap: 22px; margin-bottom: 14px;
}

/* Compact mode: fixed cell size instead of fill-window */
#viewer.compact .col-headers,
#viewer.compact .view-row,
#viewer.compact .scrollbar-wrap {
  grid-template-columns: 68px 360px 360px 360px;
  justify-content: center;     /* centre the fixed-width grid horizontally */
}
.row-lbl {
  display: flex; align-items: center; justify-content: flex-end;
  padding-right: 6px; font-size: 10px; color: #555; font-style: italic;
}

.cell {
  aspect-ratio: 1;
  background: #000; border: 1px solid #1e1e1e; border-radius: 3px;
  overflow: hidden;
}
.cell img {
  display: block; width: 100%; height: 100%;
  object-fit: contain; image-rendering: auto;
  transform-origin: 50% 50%;
  transition: transform .05s linear;
}
.cell canvas {
  display: block; width: 100%; height: 100%;
  image-rendering: auto; cursor: crosshair;
  transform-origin: 50% 50%;
  transition: transform .05s linear;
}

.scrollbar-wrap {
  display: grid; grid-template-columns: 68px 1fr;
  gap: 22px; margin: 0 0 18px; padding: 0;
}
.scrollbar-lbl { width: 68px; }
.view-scrollbar {
  width: 100%; accent-color: #4472C4;
  height: 14px; cursor: pointer;
}

#hint { padding: 2px 14px 8px; font-size: 10px; color: #3a3a3a; }

#overlay {
  display: none; position: fixed; inset: 0;
  background: rgba(0,0,0,.6); z-index: 10;
  align-items: center; justify-content: center; font-size: 14px; color: #aaa;
}
#overlay.show { display: flex; }
#overlay-box { background: #1a1d23; border: 1px solid #444; padding: 20px 32px; border-radius: 8px; }

/* ── Notes modal ───────────────────────────────────────────────── */
.modal {
  display: none; position: fixed; inset: 0;
  background: rgba(0,0,0,.6); z-index: 20;
  align-items: center; justify-content: center;
}
.modal.show { display: flex; }
.modal-box {
  background: #1a1d23; border: 1px solid #444; border-radius: 8px;
  padding: 18px 22px; min-width: 520px; max-width: 720px; max-height: 80vh;
  display: flex; flex-direction: column; gap: 10px;
  color: #eee;
}
.modal-head {
  display: flex; align-items: center; gap: 10px;
  font-size: 14px; font-weight: 600;
  border-bottom: 1px solid #2a2a2a; padding-bottom: 8px; margin-bottom: 4px;
}
.modal-x {
  background: transparent; color: #888; border: none; font-size: 20px;
  cursor: pointer; line-height: 1; padding: 0 4px;
}
.modal-x:hover { color: #fff; }
.btn-primary {
  background: #4472C4; color: white; border: none;
  padding: 6px 14px; border-radius: 4px; font-size: 12px; cursor: pointer;
}
.btn-primary:hover { background: #5a8de0; }
.btn-secondary {
  background: #1e2127; color: #ccc; border: 1px solid #444;
  padding: 6px 12px; border-radius: 4px; font-size: 12px; cursor: pointer;
}
.btn-secondary:hover { background: #272b32; color: #fff; }

#notes-list {
  overflow-y: auto; max-height: 55vh;
  border: 1px solid #2a2a2a; border-radius: 4px;
}
.note-item {
  padding: 8px 12px; border-bottom: 1px solid #232323;
  cursor: pointer; transition: background .1s;
}
.note-item:hover { background: #232830; }
.note-item:last-child { border-bottom: none; }
.note-item .note-key { font-size: 11px; color: #aaa; word-break: break-all; }
.note-item .note-meta { font-size: 10px; color: #666; margin-top: 2px; }
.note-item .note-text { font-size: 12px; color: #ddd; margin-top: 6px;
  white-space: pre-wrap; max-height: 4.5em; overflow: hidden; }
.has-note { background: #2d2418 !important; border-color: #5a4a1d !important; }
</style>
</head>
<body>

<div id="topbar">
  <h1>CT Nodule Viewer</h1>
  <select id="case-sel"></select>
  <span id="model-wrap" style="display:none">
    <span style="font-size:11px;color:#777;margin:0 4px 0 8px">Model:</span>
    <select id="model-sel" title="Switch which checkpoint's prediction to display"></select>
  </span>
  <span id="meta"></span>
</div>

<div id="controls">
  GT opacity:
  <input type="range" id="gt-opacity" min="0" max="100" value="100">
  <span id="gt-opacity-val">100</span>%
  &nbsp;
  Pred opacity:
  <input type="range" id="pred-opacity" min="0" max="100" value="100">
  <span id="pred-opacity-val">100</span>%
  &nbsp;
  <label title="Toggle GT mask in column 2  [hotkey: 2]"><input type="checkbox" id="show-gt-nodule" checked>
    <span style="color:#ff6347">&#9646;</span> GT nodule <span style="color:#666;font-size:10px">[2]</span></label>
  <label title="Toggle prediction mask in column 3  [hotkey: 3]"><input type="checkbox" id="show-pred-nodule" checked>
    <span style="color:#ff6347">&#9646;</span> Pred nodule <span style="color:#666;font-size:10px">[3]</span></label>
  <label title="Shade prediction by confidence (pale = low, deep red = high)  [hotkey: C]"><input type="checkbox" id="show-pred-conf">
    <span style="background:linear-gradient(90deg,#fcb2a8,#b51d2a);-webkit-background-clip:text;background-clip:text;color:transparent;font-weight:700">&#9646;</span> Pred confidence <span style="color:#666;font-size:10px">[C]</span></label>
  &nbsp;
  <button id="size-toggle" style="background:#1e2127;color:#eee;border:1px solid #444;padding:4px 10px;border-radius:4px;font-size:12px;cursor:pointer">Size: Large</button>
  <button id="flag-btn"    style="background:#1e2127;color:#eee;border:1px solid #444;padding:4px 10px;border-radius:4px;font-size:12px;cursor:pointer" title="Flag this case as important/unusual  [F]">☆ Flag</button>
  <button id="notes-btn"   style="background:#1e2127;color:#eee;border:1px solid #444;padding:4px 10px;border-radius:4px;font-size:12px;cursor:pointer" title="Add or view notes for this case  [N]">📝 Notes</button>
  <span id="slice-counter"></span>
</div>

<div id="viewer">
  <div class="col-headers">
    <span></span>
    <span>CT</span><span>CT + GT</span><span>CT + Pred</span>
  </div>

  <div class="view-row" id="ax-row">
    <div class="row-lbl">Axial</div>
    <div class="cell"><canvas id="ax-ct"></canvas></div>
    <div class="cell"><canvas id="ax-gt"></canvas></div>
    <div class="cell"><canvas id="ax-pred"></canvas></div>
  </div>

  <div class="scrollbar-wrap">
    <div class="scrollbar-lbl"></div>
    <input type="range" id="ax-bar" class="view-scrollbar" min="0" value="0">
  </div>

  <div class="view-row" id="cor-row">
    <div class="row-lbl">Coronal<br><span id="cor-counter" style="font-size:9px;color:#444"></span></div>
    <div class="cell"><canvas id="cor-ct"></canvas></div>
    <div class="cell"><canvas id="cor-gt"></canvas></div>
    <div class="cell"><canvas id="cor-pred"></canvas></div>
  </div>
  <div class="scrollbar-wrap">
    <div class="scrollbar-lbl"></div>
    <input type="range" id="cor-bar" class="view-scrollbar" min="0" value="0">
  </div>

  <div class="view-row" id="sag-row">
    <div class="row-lbl">Sagittal<br><span id="sag-counter" style="font-size:9px;color:#444"></span></div>
    <div class="cell"><canvas id="sag-ct"></canvas></div>
    <div class="cell"><canvas id="sag-gt"></canvas></div>
    <div class="cell"><canvas id="sag-pred"></canvas></div>
  </div>
  <div class="scrollbar-wrap">
    <div class="scrollbar-lbl"></div>
    <input type="range" id="sag-bar" class="view-scrollbar" min="0" value="0">
  </div>
</div>

<div id="hint">scroll over a row to navigate &nbsp;·&nbsp; ctrl+scroll to zoom &nbsp;·&nbsp; double-click to reset zoom &nbsp;·&nbsp; ← → arrow keys navigate axial &nbsp;·&nbsp; <b>2</b>/<b>3</b> toggle GT/Pred mask &nbsp;·&nbsp; <b>C</b> confidence shading &nbsp;·&nbsp; <b>F</b> flag case &nbsp;·&nbsp; <b>N</b> open notes</div>
<div id="overlay"><div id="overlay-box">Loading case…</div></div>

<!-- ── Notes modal ────────────────────────────────────────────────── -->
<div id="notes-modal" class="modal">
  <div class="modal-box">
    <div class="modal-head">
      <span id="notes-title">Notes</span>
      <span style="margin-left:auto;font-size:11px;color:#666" id="notes-count"></span>
      <button class="modal-x" id="notes-close" title="Close">×</button>
    </div>

    <!-- edit view (current case) -->
    <div id="notes-edit">
      <div style="font-size:11px;color:#888;margin-bottom:6px" id="notes-case"></div>
      <label style="display:flex;align-items:center;gap:6px;font-size:12px;color:#ccc;cursor:pointer;margin-bottom:8px">
        <input type="checkbox" id="notes-flag-cb">
        <span>Flag this case as important/unusual ⭐</span>
      </label>
      <textarea id="notes-text" placeholder="Add a note about this case…"
                style="width:100%;height:170px;background:#0e1117;color:#eee;border:1px solid #444;border-radius:4px;padding:8px;font-family:inherit;font-size:13px;resize:vertical"></textarea>
      <div style="display:flex;gap:8px;margin-top:10px;align-items:center">
        <button class="btn-primary" id="notes-save">Save</button>
        <button class="btn-secondary" id="notes-delete">Clear note</button>
        <span style="flex:1"></span>
        <button class="btn-secondary" id="notes-show-list">View all entries →</button>
      </div>
      <div id="notes-status" style="margin-top:6px;font-size:10px;color:#666;min-height:14px"></div>
    </div>

    <!-- list view (all notes) -->
    <div id="notes-list-wrap" style="display:none">
      <div style="display:flex;gap:8px;margin-bottom:8px;align-items:center">
        <button class="btn-secondary" id="notes-show-edit">← Back to current case</button>
        <span style="flex:1"></span>
        <span style="font-size:11px;color:#666">click an entry to load that case</span>
      </div>
      <div id="notes-list"></div>
    </div>
  </div>
</div>

<script>
let caseIdx = 0, nSlices = 0, z = 0, corPos = 0, sagPos = 0;
let corNSlices = 1, sagNSlices = 1;
let currentDataset = "";
let currentModel   = "";
let allModels      = [];   // [{name, epoch, val_dice, path}]
const CANVAS_SIZE = 512;
const PREFETCH_RADIUS = 6;   // active sliding window kept moderate; bulk handled by eagerPrefetchAxial

// ── image cache ───────────────────────────────────────────────────────────────
const _cache = {};   // src -> Image (complete)
const _inflight = {}; // src -> Image (loading)

function preload(src) {
  if (_cache[src] || _inflight[src]) return;
  const img = new Image();
  img.onload  = () => { _cache[src] = img; delete _inflight[src]; };
  img.onerror = () => { delete _inflight[src]; };
  img.src = src;
  _inflight[src] = img;
}

function getImg(src, cb) {
  if (_cache[src]) { cb(_cache[src]); return; }
  const img = _inflight[src] || new Image();
  if (!_inflight[src]) { img.src = src; _inflight[src] = img; }
  const onLoad  = () => { _cache[src] = img; cleanup(); cb(img); };
  const onError = () => { delete _inflight[src]; cleanup(); /* swallow 409/404 */ };
  function cleanup() {
    img.removeEventListener('load',  onLoad);
    img.removeEventListener('error', onError);
  }
  img.addEventListener('load',  onLoad,  { once: true });
  img.addEventListener('error', onError, { once: true });
}

function prefetch(zz) {
  if (_loadingIdx !== null) return;
  for (let d = -PREFETCH_RADIUS; d <= PREFETCH_RADIUS; d++) {
    const z2 = Math.max(0, Math.min(nSlices - 1, zz + d));
    ['ct','nodule','pred_nodule','pred_nodule_conf']
      .forEach(v => preload(url(v, 'axial', z2)));
  }
}

// Eagerly prefetch every axial slice for every overlay view in the background.
// Ordered by distance from `centerZ` so the slices near the focus arrive first.
// Concurrency is limited so the browser's per-origin connection cap doesn't
// stall draw requests when the user starts scrolling.
const PREFETCH_VIEWS = ['ct', 'nodule', 'pred_nodule', 'pred_nodule_conf'];
const PREFETCH_MAX_CONCURRENT = 4;
let _prefetchGen = 0;
function eagerPrefetchAxial(centerZ) {
  if (nSlices <= 1) return;
  const myGen = ++_prefetchGen;
  const caseAtStart = caseIdx;

  // Build queue: nearest-to-centerZ first, then expand outward.
  const positions = [centerZ];
  for (let d = 1; d <= nSlices; d++) {
    if (centerZ + d < nSlices) positions.push(centerZ + d);
    if (centerZ - d >= 0)      positions.push(centerZ - d);
  }
  const queue = [];
  for (const p of positions)
    for (const v of PREFETCH_VIEWS)
      queue.push(url(v, 'axial', p));

  let inFlight = 0;
  function tick() {
    // Abort if a new prefetch round started, or the case was switched.
    if (myGen !== _prefetchGen || caseAtStart !== caseIdx) {
      queue.length = 0; return;
    }
    while (inFlight < PREFETCH_MAX_CONCURRENT && queue.length > 0) {
      const src = queue.shift();
      if (_cache[src] || _inflight[src]) continue;
      inFlight++;
      const img = new Image();
      _inflight[src] = img;
      const done = () => { inFlight--; tick(); };
      img.addEventListener('load',
        () => { _cache[src] = img; delete _inflight[src]; done(); }, { once: true });
      img.addEventListener('error',
        () => { delete _inflight[src]; done(); }, { once: true });
      img.src = src;
    }
  }
  tick();
}

// ── url builder ───────────────────────────────────────────────────────────────
// Pure-CT and GT URLs don't change when the active model changes, so we keep
// them cacheable across model switches. Prediction URLs include a version
// counter that bumps every time the active model is switched, ensuring the
// browser refetches the new model's predictions.
const _PRED_VIEWS = new Set(['pred', 'pred_lung', 'pred_nodule', 'pred_nodule_conf']);
let _modelVer = 0;
function url(view, axis, pos) {
  const base = `/api/slice/${view}/${axis}/${pos}?c=${caseIdx}`;
  if (_PRED_VIEWS.has(view))
    return base + '&v=' + _modelVer;
  return base;
}

// ── canvas draw ───────────────────────────────────────────────────────────────
// overlayUrls: array of overlay PNG URLs (RGBA) to composite on top of CT.
// opacity:     0..1 alpha for each overlay.
function drawCanvas(canvasId, ctUrl, overlayUrls, opacity) {
  const canvas = document.getElementById(canvasId);
  const ctx    = canvas.getContext('2d');

  getImg(ctUrl, ct => {
    const scale = Math.min(CANVAS_SIZE / ct.naturalWidth, CANVAS_SIZE / ct.naturalHeight);
    const dw = ct.naturalWidth  * scale;
    const dh = ct.naturalHeight * scale;
    const dx = (CANVAS_SIZE - dw) / 2;
    const dy = (CANVAS_SIZE - dh) / 2;

    canvas.width  = CANVAS_SIZE;
    canvas.height = CANVAS_SIZE;
    ctx.fillStyle = '#000';
    ctx.fillRect(0, 0, CANVAS_SIZE, CANVAS_SIZE);
    ctx.drawImage(ct, dx, dy, dw, dh);

    if (opacity > 0) {
      overlayUrls.forEach(src => {
        getImg(src, ov => {
          ctx.globalAlpha = opacity;
          ctx.drawImage(ov, dx, dy, dw, dh);
          ctx.globalAlpha = 1.0;
        });
      });
    }
  });
}

function gtOpacity()   { return document.getElementById('gt-opacity').value   / 100; }
function predOpacity() { return document.getElementById('pred-opacity').value / 100; }

// Build the list of overlays for a given source ("gt" or "pred") at axis/pos.
function overlays(source, axis, pos) {
  const cbId = source === 'gt' ? 'show-gt-nodule' : 'show-pred-nodule';
  if (!document.getElementById(cbId).checked) return [];
  if (source === 'gt') return [url('nodule', axis, pos)];
  const conf = document.getElementById('show-pred-conf').checked;
  return [url(conf ? 'pred_nodule_conf' : 'pred_nodule', axis, pos)];
}

// ── axial navigation ──────────────────────────────────────────────────────────
function drawRow(prefix, axis, pos) {
  // Don't even attempt slice requests while a case is loading — every one of
  // them would either race with the loading state on the server or end up
  // 409'd as soon as the load completes. Wait for the load to finish.
  if (_loadingIdx !== null) return;
  const ctUrl = url('ct', axis, pos);
  drawCanvas(prefix + '-ct',   ctUrl, [],                       0);                // CT only
  drawCanvas(prefix + '-gt',   ctUrl, overlays('gt',   axis, pos), gtOpacity());   // CT + GT
  drawCanvas(prefix + '-pred', ctUrl, overlays('pred', axis, pos), predOpacity()); // CT + Pred
}

function setSlice(newZ) {
  z = Math.max(0, Math.min(nSlices - 1, newZ));
  drawRow('ax', 'axial', z);
  document.getElementById('slice-counter').textContent = `slice ${z} / ${nSlices - 1}`;
  document.getElementById('ax-bar').value = z;
  prefetch(z);
}

function setCoronal(newPos) {
  corPos = Math.max(0, Math.min(corNSlices - 1, newPos));
  drawRow('cor', 'coronal', corPos);
  document.getElementById('cor-counter').textContent = `${corPos} / ${corNSlices - 1}`;
  document.getElementById('cor-bar').value = corPos;
}

function setSagittal(newPos) {
  sagPos = Math.max(0, Math.min(sagNSlices - 1, newPos));
  drawRow('sag', 'sagittal', sagPos);
  document.getElementById('sag-counter').textContent = `${sagPos} / ${sagNSlices - 1}`;
  document.getElementById('sag-bar').value = sagPos;
}

function loadFixed() {
  setCoronal(corPos);
  setSagittal(sagPos);
}

// ── case loading ──────────────────────────────────────────────────────────────
// Generation counter — every loadCase call gets a monotonically increasing token.
// If a newer load supersedes us, the older call discards its result. This makes
// rapid case switching safe (no out-of-order cache writes, no flicker between
// CTs when a previous load completes after a newer one).
let _loadGen = 0;
let _loadingIdx = null;

function _cancelInflightImages() {
  // Detach all in-flight Image listeners and abort their requests so their
  // delayed `load` events can't pollute the cache after a case switch.
  for (const k of Object.keys(_inflight)) {
    const img = _inflight[k];
    try {
      img.onload  = null;
      img.onerror = null;
      img.src = '';        // tells the browser to abandon the request
    } catch (e) {}
    delete _inflight[k];
  }
  for (const k of Object.keys(_cache)) delete _cache[k];
}

function _setLoadingOverlay(visible, text) {
  const ov = document.getElementById('overlay');
  if (text) {
    const box = document.getElementById('overlay-box');
    if (box) box.textContent = text;
  }
  if (visible) ov.classList.add('show'); else ov.classList.remove('show');
}

async function loadCase(idx) {
  const myGen = ++_loadGen;
  _loadingIdx = idx;
  _setLoadingOverlay(true, `Loading case ${idx + 1}…`);

  // Drop any cached/in-flight slices from previous case immediately so the
  // canvases don't render stale content while inference runs.
  _cancelInflightImages();

  let res, data;
  try {
    res  = await fetch(`/api/load?case=${idx}`);
    if (myGen !== _loadGen) return;   // a newer loadCase has started
    data = await res.json();
    if (myGen !== _loadGen) return;
  } catch (err) {
    if (myGen !== _loadGen) return;
    _setLoadingOverlay(false);
    console.error('loadCase failed:', err);
    return;
  }

  _setLoadingOverlay(false);

  if (!res.ok) {
    console.error('loadCase server error:', data);
    return;
  }

  // Final cache wipe in case any requests slipped through during the await.
  _cancelInflightImages();

  caseIdx = idx;
  nSlices = data.n_slices; corNSlices = data.cor_slices; sagNSlices = data.sag_slices;
  corPos = data.cy; sagPos = data.cx;
  currentDataset = data.dataset || "";
  document.getElementById('ax-bar').max  = nSlices - 1;
  document.getElementById('cor-bar').max = corNSlices - 1;
  document.getElementById('sag-bar').max = sagNSlices - 1;
  refreshMetaForCurrentModel(data.shape);
  // Clear the loading gate BEFORE the first draw so setSlice / loadFixed
  // are actually allowed to render the new case.
  _loadingIdx = null;

  loadFixed();
  setSlice(data.cz);
  refreshNotesBtn();
  refreshFlagBtn();

  // Remember the case we just loaded so a reload comes back to it.
  try { localStorage.setItem('viewer_last_case', allCaseKeys[idx] || ''); } catch (e) {}

  // Warm the cache for every axial slice in the background. Browser draws of
  // the focus slice already kicked off above; this queue picks up after.
  setTimeout(() => eagerPrefetchAxial(data.cz), 50);
}


// ── controls ──────────────────────────────────────────────────────────────────
['gt-opacity','pred-opacity','show-gt-nodule','show-pred-nodule','show-pred-conf'].forEach(id => {
  const evt = id.endsWith('opacity') ? 'input' : 'change';
  document.getElementById(id).addEventListener(evt, () => {
    if (id === 'gt-opacity')
      document.getElementById('gt-opacity-val').textContent =
        document.getElementById('gt-opacity').value;
    if (id === 'pred-opacity')
      document.getElementById('pred-opacity-val').textContent =
        document.getElementById('pred-opacity').value;
    setSlice(z);
    loadFixed();
  });
});

// Scrollbar drag
document.getElementById('ax-bar').addEventListener('input',  e => setSlice(+e.target.value));

// Canvas click → jump the two orthogonal views to that position
function canvasClickXY(e) {
  const rect = e.target.getBoundingClientRect();
  return {
    cx: Math.round((e.clientX - rect.left) * CANVAS_SIZE / rect.width),
    cy: Math.round((e.clientY - rect.top)  * CANVAS_SIZE / rect.height),
  };
}
const clamp = (v, n) => Math.max(0, Math.min(n - 1, v));

// Image natural dimensions of the axial display for the current dataset.
function axImageDims() {
  // After NSCLC orient (fliplr):     shape stays (sagN, corN)   → w=corN, h=sagN
  // After LIDC  orient (rot90∘fliplr): shape becomes (corN, sagN) → w=sagN, h=corN
  if (currentDataset === 'lidc_idri') return { w: sagNSlices, h: corNSlices };
  return                                      { w: corNSlices, h: sagNSlices };
}

// Convert canvas pixel coords (which are at CANVAS_SIZE×CANVAS_SIZE resolution
// with a centred letterbox) to image-pixel coords for the underlying data.
function canvasToImagePx(cx_canvas, cy_canvas, w, h) {
  const scale = Math.min(CANVAS_SIZE / w, CANVAS_SIZE / h);
  const dx    = (CANVAS_SIZE - w * scale) / 2;
  const dy    = (CANVAS_SIZE - h * scale) / 2;
  return {
    cx: Math.round((cx_canvas - dx) / scale),
    cy: Math.round((cy_canvas - dy) / scale),
  };
}

// Axial click → derive coronal & sagittal coords by inverting the orient pipeline.
// Default (NSCLC etc):  displayed = fliplr(arr)          → cor = W-1-cx, sag = cy
// LIDC:                 displayed = rot90(fliplr(arr),-1) → cor = H-1-cy, sag = W-1-cx
function axClickToCorSag(cxImg, cyImg) {
  if (currentDataset === 'lidc_idri') {
    return {
      cor: clamp(corNSlices - 1 - cyImg, corNSlices),
      sag: clamp(sagNSlices - 1 - cxImg, sagNSlices),
    };
  }
  return {
    cor: clamp(corNSlices - 1 - cxImg, corNSlices),
    sag: clamp(cyImg, sagNSlices),
  };
}

function bindAxialClick(canvasId) {
  document.getElementById(canvasId).addEventListener('click', e => {
    const {cx, cy} = canvasClickXY(e);
    const {w, h}   = axImageDims();
    const img      = canvasToImagePx(cx, cy, w, h);
    const {cor, sag} = axClickToCorSag(img.cx, img.cy);
    setCoronal(cor);
    setSagittal(sag);
  });
}
['ax-ct', 'ax-gt', 'ax-pred'].forEach(bindAxialClick);

// Coronal click → sets axial z (row, flipud-undone on depth) and sagittal (col)
function bindCoronalClick(canvasId) {
  document.getElementById(canvasId).addEventListener('click', e => {
    const {cx, cy} = canvasClickXY(e);
    const zNew   = clamp(nSlices   - 1 - Math.round(cy * nSlices   / CANVAS_SIZE), nSlices);
    const sagNew = clamp(Math.round(cx * sagNSlices / CANVAS_SIZE), sagNSlices);
    setSlice(zNew);
    setSagittal(sagNew);
  });
}
['cor-ct', 'cor-gt', 'cor-pred'].forEach(bindCoronalClick);

// Sagittal click → sets axial z (row, flipud-undone) and coronal (col)
function bindSagittalClick(canvasId) {
  document.getElementById(canvasId).addEventListener('click', e => {
    const {cx, cy} = canvasClickXY(e);
    const zNew   = clamp(nSlices   - 1 - Math.round(cy * nSlices   / CANVAS_SIZE), nSlices);
    const corNew = clamp(Math.round(cx * corNSlices / CANVAS_SIZE), corNSlices);
    setSlice(zNew);
    setCoronal(corNew);
  });
}
['sag-ct', 'sag-gt', 'sag-pred'].forEach(bindSagittalClick);
document.getElementById('cor-bar').addEventListener('input', e => setCoronal(+e.target.value));
document.getElementById('sag-bar').addEventListener('input', e => setSagittal(+e.target.value));

// Per-row zoom (ctrl+wheel) and slice scroll (wheel)
const zoomState = {
  ax:  { zoom: 1, ox: 50, oy: 50 },
  cor: { zoom: 1, ox: 50, oy: 50 },
  sag: { zoom: 1, ox: 50, oy: 50 },
};

function applyZoom(rowId, s) {
  document.querySelectorAll(`#${rowId} .cell > *`).forEach(el => {
    el.style.transformOrigin = `${s.ox}% ${s.oy}%`;
    el.style.transform = `scale(${s.zoom})`;
  });
}

function resetZoom(key) {
  zoomState[key] = { zoom: 1, ox: 50, oy: 50 };
  applyZoom(`${key}-row`, zoomState[key]);
}

function rowWheel(e, key, setter, getPos) {
  e.preventDefault(); e.stopPropagation();
  if (_loadingIdx !== null) return;   // ignore wheel input during a case load
  const s = zoomState[key];
  if (e.ctrlKey) {
    const cell = e.target.closest && e.target.closest('.cell');
    if (cell) {
      const r = cell.getBoundingClientRect();
      s.ox = ((e.clientX - r.left) / r.width)  * 100;
      s.oy = ((e.clientY - r.top)  / r.height) * 100;
    }
    const factor = e.deltaY > 0 ? 1/1.15 : 1.15;
    s.zoom = Math.max(1, Math.min(10, s.zoom * factor));
    applyZoom(`${key}-row`, s);
  } else {
    setter(getPos() + (e.deltaY > 0 ? 1 : -1));
  }
}

document.getElementById('ax-row').addEventListener('wheel',
  e => rowWheel(e, 'ax',  setSlice,    () => z),      { passive: false });
document.getElementById('cor-row').addEventListener('wheel',
  e => rowWheel(e, 'cor', setCoronal,  () => corPos), { passive: false });
document.getElementById('sag-row').addEventListener('wheel',
  e => rowWheel(e, 'sag', setSagittal, () => sagPos), { passive: false });

// Size toggle
document.getElementById('size-toggle').addEventListener('click', () => {
  const v   = document.getElementById('viewer');
  const btn = document.getElementById('size-toggle');
  v.classList.toggle('compact');
  btn.textContent = v.classList.contains('compact') ? 'Size: Compact' : 'Size: Large';
});

// Double-click any row to reset its zoom
['ax','cor','sag'].forEach(key => {
  document.getElementById(`${key}-row`).addEventListener('dblclick', () => resetZoom(key));
});

// (Page scrolling is left alone here — each .view-row's own wheel handler
//  preventDefault's wheel events that occur over an image, so outside the
//  image grid the wheel scrolls the page normally.)

function toggleCheckbox(id) {
  const cb = document.getElementById(id);
  cb.checked = !cb.checked;
  cb.dispatchEvent(new Event('change'));
}

// Only block hotkeys when the user is typing in a text-entry field —
// range sliders and the case dropdown should NOT swallow 2/3/F/N.
function _isTextEntryTarget(el) {
  const t = (el && el.tagName) || '';
  if (t === 'TEXTAREA') return true;
  if (t === 'INPUT') {
    const it = (el.type || 'text').toLowerCase();
    return it === 'text' || it === 'password' || it === 'search' ||
           it === 'email' || it === 'url' || it === 'number' || it === 'tel';
  }
  return false;
}

window.addEventListener('keydown', e => {
  if (_isTextEntryTarget(e.target)) return;

  // Esc closes the notes modal
  if (e.key === 'Escape' && document.getElementById('notes-modal').classList.contains('show')) {
    closeNotesModal(); return;
  }

  if (e.key === 'ArrowRight' || e.key === 'ArrowDown') setSlice(z + 1);
  if (e.key === 'ArrowLeft'  || e.key === 'ArrowUp')   setSlice(z - 1);
  if (e.key === '2') toggleCheckbox('show-gt-nodule');
  if (e.key === '3') toggleCheckbox('show-pred-nodule');
  if (e.key === 'c' || e.key === 'C') toggleCheckbox('show-pred-conf');
  if (e.key === 'n' || e.key === 'N') openNotesModal();
  if (e.key === 'f' || e.key === 'F') toggleFlag();
});

// ── notes & flags ─────────────────────────────────────────────────────────────
let notedKeys   = new Set();   // case keys that have a saved note text
let flaggedKeys = new Set();   // case keys that are flagged ⭐
let allCaseKeys = [];          // populated at init from /api/cases (in same order)
let allCaseNames = [];         // dropdown display names (for ⭐ prefix updating)

function currentCaseKey() {
  return allCaseKeys[caseIdx] || '';
}

function refreshNotesBtn() {
  const btn = document.getElementById('notes-btn');
  const has = notedKeys.has(currentCaseKey());
  btn.textContent = (has ? '📝 Note ✓' : '📝 Notes') + ' (' + notedKeys.size + ')';
  btn.style.background = has ? '#3a3320' : '#1e2127';
}

function refreshFlagBtn() {
  const btn = document.getElementById('flag-btn');
  const flagged = flaggedKeys.has(currentCaseKey());
  btn.textContent = (flagged ? '⭐ Flagged' : '☆ Flag') + ' (' + flaggedKeys.size + ')';
  btn.style.background = flagged ? '#3a3320' : '#1e2127';
  btn.style.borderColor = flagged ? '#7a611d' : '#444';
}

// Decorate the dropdown option with ⭐ prefix when the case is flagged.
function refreshDropdownIcon(key) {
  const idx = allCaseKeys.indexOf(key);
  if (idx < 0) return;
  const sel = document.getElementById('case-sel');
  const opt = sel.options[idx];
  if (!opt) return;
  const base = allCaseNames[idx] || opt.textContent.replace(/^⭐ /, '');
  opt.textContent = (flaggedKeys.has(key) ? '⭐ ' : '') + base;
}

async function refreshNotedKeys() {
  const r = await fetch('/api/notes');
  const d = await r.json();
  notedKeys   = new Set(d.notes.filter(n => n.text).map(n => n.key));
  flaggedKeys = new Set(d.notes.filter(n => n.flagged).map(n => n.key));
  refreshNotesBtn();
  refreshFlagBtn();
  // re-decorate every dropdown option
  allCaseKeys.forEach(k => refreshDropdownIcon(k));
}

async function toggleFlag() {
  const key = currentCaseKey();
  if (!key) return;
  const flagged = !flaggedKeys.has(key);
  const r = await fetch('/api/note', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({key, flagged}),
  });
  const d = await r.json();
  if (d.flagged) flaggedKeys.add(key); else flaggedKeys.delete(key);
  refreshFlagBtn();
  refreshDropdownIcon(key);
  // also reflect in notes-status if the modal happens to be open
  const status = document.getElementById('notes-status');
  if (status) status.textContent = d.flagged ? 'Flagged ⭐' : 'Flag removed';
  // keep the modal checkbox in sync if open
  const cb = document.getElementById('notes-flag-cb');
  if (cb) cb.checked = d.flagged;
}

function openNotesModal() {
  document.getElementById('notes-edit').style.display = '';
  document.getElementById('notes-list-wrap').style.display = 'none';
  document.getElementById('notes-modal').classList.add('show');
  document.getElementById('notes-status').textContent = '';
  loadCurrentNote();
  setTimeout(() => document.getElementById('notes-text').focus(), 50);
}

function closeNotesModal() {
  document.getElementById('notes-modal').classList.remove('show');
}

async function loadCurrentNote() {
  const key = currentCaseKey();
  document.getElementById('notes-case').textContent = key;
  if (!key) return;
  const r = await fetch('/api/note?key=' + encodeURIComponent(key));
  const d = await r.json();
  document.getElementById('notes-text').value    = d.text || '';
  document.getElementById('notes-flag-cb').checked = !!d.flagged;
}

async function saveCurrentNote() {
  const key     = currentCaseKey();
  const text    = document.getElementById('notes-text').value;
  const flagged = document.getElementById('notes-flag-cb').checked;
  const r = await fetch('/api/note', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({key, text, flagged}),
  });
  const d = await r.json();
  if (d.has_note) notedKeys.add(key);  else notedKeys.delete(key);
  if (d.flagged)  flaggedKeys.add(key); else flaggedKeys.delete(key);
  refreshNotesBtn();
  refreshFlagBtn();
  refreshDropdownIcon(key);
  document.getElementById('notes-status').textContent =
    'Saved. ' + d.note_count + ' note' + (d.note_count === 1 ? '' : 's') +
    ', ' + d.flag_count + ' flag' + (d.flag_count === 1 ? '' : 's') + ' total.';
}

async function deleteCurrentNote() {
  document.getElementById('notes-text').value = '';
  // keep flag state intact — only clearing the text
  await saveCurrentNote();
}

async function showNotesList() {
  document.getElementById('notes-edit').style.display = 'none';
  document.getElementById('notes-list-wrap').style.display = '';
  const r = await fetch('/api/notes');
  const d = await r.json();
  const wrap = document.getElementById('notes-list');
  if (d.notes.length === 0) {
    wrap.innerHTML = '<div style="padding:20px;color:#666;text-align:center">No notes yet.</div>';
    return;
  }
  wrap.innerHTML = '';
  d.notes.forEach(n => {
    const div = document.createElement('div');
    div.className = 'note-item';
    const star = n.flagged ? '<span style="color:#f0b340;margin-right:4px">⭐</span>' : '';
    div.innerHTML = `
      <div class="note-key">${star}${escapeHtml(n.key)}</div>
      <div class="note-meta">updated ${escapeHtml(n.updated)}</div>
      ${n.text ? `<div class="note-text">${escapeHtml(n.text)}</div>` : ''}`;
    div.addEventListener('click', () => {
      const idx = allCaseKeys.indexOf(n.key);
      if (idx >= 0) {
        document.getElementById('case-sel').value = idx;
        loadCase(idx);
        closeNotesModal();
      } else {
        document.getElementById('notes-status').textContent =
          '(case "' + n.key + '" not in current dropdown — try a different --split)';
      }
    });
    wrap.appendChild(div);
  });
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, c => ({
    '&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'
  }[c]));
}

document.getElementById('notes-btn').addEventListener('click', openNotesModal);
document.getElementById('notes-close').addEventListener('click', closeNotesModal);
document.getElementById('notes-save').addEventListener('click', saveCurrentNote);
document.getElementById('notes-delete').addEventListener('click', deleteCurrentNote);
document.getElementById('flag-btn').addEventListener('click', toggleFlag);
document.getElementById('notes-show-list').addEventListener('click', showNotesList);
document.getElementById('notes-show-edit').addEventListener('click', () => {
  document.getElementById('notes-list-wrap').style.display = 'none';
  document.getElementById('notes-edit').style.display = '';
});
// Click outside the modal box closes the modal
document.getElementById('notes-modal').addEventListener('click', e => {
  if (e.target.id === 'notes-modal') closeNotesModal();
});

// What "val_dice" actually means depends on the trainer that wrote the
// checkpoint:
//   - 'fine' (2-class): nodule-only Dice
//   - 'nodule' (3-class): mean of lung-Dice and nodule-Dice
// We tag each number with its metric so the values aren't compared blindly.
function _diceMetricTag(type) {
  if (type === 'fine')   return 'nod only';
  if (type === 'nodule') return 'lung+nod avg';
  return '';
}

function refreshMetaForCurrentModel(shape) {
  const m = (allModels || []).find(x => x.name === currentModel) || {};
  const dice = m.val_dice != null ? Number(m.val_dice).toFixed(4) : '—';
  const ep   = (m.epoch != null) ? m.epoch : '?';
  const tag  = _diceMetricTag(m.type);
  document.getElementById('meta').textContent =
    `${currentModel} · epoch ${ep} · best dice ${dice}` +
    (tag ? ` (${tag})` : '') +
    (shape ? ` · shape ${shape.join('×')}` : '');
}

function populateModelDropdown(models, metaMap, activeFromServer) {
  const wrap = document.getElementById('model-wrap');
  const sel  = document.getElementById('model-sel');
  sel.innerHTML = '';
  allModels = (models || []).map(n => Object.assign({name: n}, (metaMap || {})[n] || {}));
  allModels.forEach(m => {
    const opt = document.createElement('option');
    opt.value = m.name;
    const tag = _diceMetricTag(m.type);
    const dice = m.val_dice != null
      ? ` · dice ${Number(m.val_dice).toFixed(3)}${tag ? ' (' + tag + ')' : ''}`
      : '';
    const type = m.type ? ` (${m.type})` : '';
    opt.textContent = `${m.name}${type}${dice}`;
    sel.appendChild(opt);
  });
  if (allModels.length === 0) { wrap.style.display = 'none'; return; }

  // Resume last-used model if still available; else use server's reported active.
  let saved = '';
  try { saved = localStorage.getItem('viewer_last_model') || ''; } catch (e) {}
  currentModel = (allModels.find(m => m.name === saved) ? saved
                : (activeFromServer && allModels.find(m => m.name === activeFromServer)
                   ? activeFromServer : allModels[0].name));
  sel.value = currentModel;
  wrap.style.display = allModels.length > 1 ? '' : 'none';
}

// ── init ──────────────────────────────────────────────────────────────────────
(async () => {
  const res  = await fetch('/api/cases');
  const data = await res.json();
  allCaseKeys  = data.keys  || data.cases.map(n => n + '.npz');
  allCaseNames = data.cases.slice();
  const sel  = document.getElementById('case-sel');
  data.cases.forEach((name, i) => {
    const opt = document.createElement('option');
    opt.value = i; opt.textContent = name; sel.appendChild(opt);
  });
  sel.addEventListener('change', () => loadCase(+sel.value));

  populateModelDropdown(data.models, data.models_meta, data.active);

  // If the user's saved model differs from the server's currently-active one,
  // ask the server to switch *before* loading the first case so the resumed
  // case is rendered with the right model.
  if (currentModel && currentModel !== data.active && allModels.length > 1) {
    try {
      await fetch('/api/active_model', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({name: currentModel}),
      });
    } catch (e) { console.warn('initial model switch failed:', e); }
  }
  document.getElementById('model-sel').addEventListener('change', async e => {
    const newName = e.target.value;
    _setLoadingOverlay(true, `Switching to model '${newName}' (re-running inference)…`);
    try {
      const r = await fetch('/api/active_model', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({name: newName}),
      });
      const j = await r.json();
      if (!r.ok) {
        console.error('active_model failed:', j);
        _setLoadingOverlay(false);
        // Revert dropdown to previous selection
        e.target.value = currentModel;
        return;
      }
      currentModel = newName;
      try { localStorage.setItem('viewer_last_model', currentModel); } catch (e) {}
      refreshMetaForCurrentModel();
      // Invalidate all cached prediction images by bumping the version counter,
      // then drop in-flight ones so the next draw uses the new URLs.
      _modelVer++;
      for (const k of Object.keys(_cache))    if (k.includes('&v=')) delete _cache[k];
      for (const k of Object.keys(_inflight)) if (k.includes('&v=')) {
        try { _inflight[k].src = ''; } catch (err) {}
        delete _inflight[k];
      }
      setSlice(z); loadFixed();
      setTimeout(() => eagerPrefetchAxial(z), 50);
    } catch (err) {
      console.error(err);
    } finally {
      _setLoadingOverlay(false);
    }
  });

  await refreshNotedKeys();   // populates ⭐ and 📝 indicators

  // Resume the case the user was last viewing (if it still exists in this run).
  let startIdx = 0;
  try {
    const saved = localStorage.getItem('viewer_last_case');
    if (saved) {
      const i = allCaseKeys.indexOf(saved);
      if (i >= 0) startIdx = i;
    }
  } catch (e) {}

  if (data.cases.length > 0) {
    sel.value = startIdx;
    loadCase(startIdx);
  }
})();
</script>
</body>
</html>
"""


# ── startup ────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config",     required=True)
    p.add_argument("--checkpoint", required=True, action="append",
                   help="path to .pth checkpoint, optionally prefixed with a "
                        "display name and/or model type: "
                        "'[name=][type:]path' "
                        "(e.g. 'fine:path/best.pth', "
                        "'old=nodule:stage2_nodule/.../best_model.pth'). "
                        "Defaults: name=filename stem; type=--model_type. "
                        "Repeatable for side-by-side model comparison.")
    p.add_argument("--model_type", choices=["nodule", "fine"], default="nodule",
                   help="'nodule' = 3-class stage2_nodule model (default); "
                        "'fine' = 2-class stage2_fine model with bbox-cropped input. "
                        "Used as the default type for --checkpoint entries that "
                        "don't include a 'type:' prefix.")
    p.add_argument("--max_cases",  type=int, default=0)
    p.add_argument("--split",      choices=["val", "train", "all", "test"], default="val",
                   help="'val' = held-out 20%% of training pool; "
                        "'test' = every case the model never trained on "
                        "(val + files beyond max_cases cap)")
    p.add_argument("--nsclc_only", action="store_true",
                   help="exclude LIDC files (UIDs starting with 1.3.6.)")
    p.add_argument("--dataset",    default="",
                   help="(fine only) restrict to one dataset name, e.g. 'lidc_idri'")
    p.add_argument("--limit",      type=int, default=0,
                   help="truncate the final case list to this many (0 = no limit)")
    p.add_argument("--port",       type=int, default=5000)
    p.add_argument("--notes_file", default="notes.json",
                   help="path to JSON file used to persist per-case notes")
    return p.parse_args()


def main():
    global _model_specs, _active_name, _default_name, _default_type
    global _device, _ds, _files, _cfg, _notes, _notes_path

    args = parse_args()
    _default_type = args.model_type
    _notes_path   = args.notes_file
    _notes        = _load_notes(_notes_path)
    print(f"[viewer] notes: {len(_notes)} loaded from {_notes_path}", flush=True)

    with open(args.config) as f:
        _cfg = yaml.safe_load(f)
    # Remember the viewer-side model type (used to dispatch _do_inference).
    _cfg["_viewer_model_type"] = _default_type

    _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Register each --checkpoint as a model spec (metadata only — the model
    # weights are loaded into GPU lazily on first use / activation).
    def _parse_ckpt_spec(raw):
        """Parse '[name=][type:]path' into (name, type, path).
        name and type are optional; falls back to filename stem / default type.
        Note: filesystem paths can contain '=' or ':' so we only treat the
        *first* leading 'name=' and 'type:' patterns specially."""
        s = raw
        explicit_name = None
        # Strip a leading "name=" if present (only if the part before '=' is a
        # simple identifier — avoids interpreting '=' inside paths).
        eq = s.find("=")
        if 0 < eq < 64 and s[:eq].replace("_", "").replace("-", "").isalnum():
            explicit_name = s[:eq]
            s = s[eq + 1:]
        # Strip a leading "type:" if it matches a known model type.
        mtype = _default_type
        col = s.find(":")
        if 0 < col < 16 and s[:col] in ("fine", "nodule"):
            mtype = s[:col]
            s = s[col + 1:]
        return explicit_name, mtype, s

    _model_specs = {}
    seen = {}
    for raw in args.checkpoint:
        explicit_name, mtype, path = _parse_ckpt_spec(raw)
        base = explicit_name or Path(path).stem
        n = seen.get(base, 0)
        name = base if n == 0 else f"{base}#{n+1}"
        seen[base] = n + 1

        # Peek at the file to extract epoch / val_dice without instantiating
        # the model (saves GPU memory at startup).
        ck = torch.load(path, map_location="cpu", weights_only=False)
        epoch = ck.get("epoch", "?")
        val_dice = ck.get("val_dice", float("nan"))
        model_cfg = ck.get("config", {}).get("model")
        del ck   # release the state dict; we'll reload on activation

        _model_specs[name] = dict(
            type=mtype,
            path=path,
            epoch=(int(epoch) if isinstance(epoch, int) else str(epoch)),
            val_dice=(float(val_dice)
                      if not (isinstance(val_dice, float) and np.isnan(val_dice))
                      else None),
            model_cfg=model_cfg,
            _model=None,
        )
        print(f"[viewer] registered '{name}' (type={mtype}, "
              f"epoch={epoch}, val_dice={val_dice}, path={path})", flush=True)

    _default_name = next(iter(_model_specs))
    # Activate the default model now so the first /api/load doesn't pay the
    # cold-load cost on top of the first inference.
    _activate_model(_default_name)

    if _default_type == "fine":
        # Use stage2_fine's per-dataset split (matches training).
        # allow_missing_bbox=True so datasets without precomputed bboxes
        # (e.g. NSCLC locally) fall back to a full-volume crop.
        train_keys, val_keys = build_fine_splits(_cfg, seed=_cfg["training"]["seed"],
                                                 allow_missing_bbox=True)
        full_files = train_keys + val_keys
        train_set  = set(train_keys)
        test_keys  = [k for k in full_files if k not in train_set]   # = val
        _files = {"val":   val_keys,
                  "train": train_keys,
                  "all":   full_files,
                  "test":  test_keys}[args.split]
        if args.dataset:
            _files = [k for k in _files if k.startswith(f"{args.dataset}/")]
        if args.limit:
            _files = _files[:args.limit]
        _ds = NoduleFineCropDataset(
            _cfg["data"]["datasets"], _cfg["data"]["bbox_json"],
            transform=get_fine_val_transforms(_cfg.get("preprocessing", {})),
            filenames=_files,
            allow_missing_bbox=True,
        )
        # Drop samples whose CT or seg file is missing on this machine,
        # so the dropdown only shows cases that can actually be loaded.
        n_before = len(_ds.samples)
        _ds.samples = [s for s in _ds.samples
                       if os.path.exists(s["ct_path"]) and os.path.exists(s["seg_path"])]
        n_dropped = n_before - len(_ds.samples)
        if n_dropped:
            print(f"[viewer] dropped {n_dropped} cases with missing CT/seg files", flush=True)
        _files = [s["key"] for s in _ds.samples]
    else:
        root_dir  = _cfg["data"]["root_dir"]
        ct_dir    = f"{root_dir}/{_cfg['data']['ct_dir']}"
        full_files = get_all_filenames(ct_dir)
        cap = args.max_cases or _cfg["data"].get("max_cases", 0)
        pool_files = full_files[:cap] if cap else full_files

        train_files, val_files = get_random_split(
            pool_files,
            val_ratio=_cfg["data"].get("val_ratio", 0.2),
            seed=_cfg["training"]["seed"],
        )
        train_set = set(train_files)
        test_files = [f for f in full_files if f not in train_set]   # val + unseen
        _files = {"val":   val_files,
                  "train": train_files,
                  "all":   full_files,
                  "test":  test_files}[args.split]
        if args.nsclc_only:
            _files = [f for f in _files if not f.startswith("1.3.6.")]
        if args.limit:
            _files = _files[:args.limit]
        _ds = NoduleVolumeDataset(
            root_dir, _cfg["data"]["ct_dir"], _cfg["data"]["seg_dir"],
            transform=get_val_transforms(_cfg.get("preprocessing", {})),
            filenames=_files,
        )

    print(f"[viewer] model_type={_default_type}  {len(_files)} cases ({args.split} split)  "
          f"device={_device}  port={args.port}  models={list(_model_specs.keys())}")
    app.run(host="0.0.0.0", port=args.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
