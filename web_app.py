"""
Depth Anything V2 — Web UI
Runs on http://localhost:5070
"""

import os
import sys
import io
import base64
import uuid
import struct
import threading
import zipfile

import numpy as np
import cairosvg
import cv2
import matplotlib
from PIL import Image

# Add repo to path
REPO_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Depth-Anything-V2")
sys.path.insert(0, REPO_DIR)

import torch
from flask import Flask, request, jsonify, send_from_directory, send_file
from depth_anything_v2.dpt import DepthAnythingV2

app = Flask(__name__)

DEVICE = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
UPLOAD_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

MODEL_CONFIGS = {
    'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
    'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
    'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]},
}

# Pre-load small model
loaded_models = {}
model_lock = threading.Lock()


def get_model(encoder='vits'):
    with model_lock:
        if encoder in loaded_models:
            return loaded_models[encoder]
        ckpt = os.path.join(REPO_DIR, 'checkpoints', f'depth_anything_v2_{encoder}.pth')
        if not os.path.exists(ckpt):
            return None
        cfg = MODEL_CONFIGS[encoder]
        model = DepthAnythingV2(**cfg)
        model.load_state_dict(torch.load(ckpt, map_location='cpu'))
        model = model.to(DEVICE).eval()
        loaded_models[encoder] = model
        return model


def numpy_to_data_uri(arr, fmt='PNG'):
    img = Image.fromarray(arr)
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    b64 = base64.b64encode(buf.getvalue()).decode()
    mime = 'image/png' if fmt == 'PNG' else 'image/jpeg'
    return f"data:{mime};base64,{b64}"


def decode_uploaded_image(file_storage, target_size=None):
    """Decode an uploaded image file, including SVG support.

    For SVGs, rasterizes at target_size (default 2048px on longest edge)
    to get clean vector-quality edges. Returns a numpy array (BGR or BGRA).
    """
    raw_bytes = file_storage.read()
    filename = file_storage.filename or ''

    if filename.lower().endswith('.svg') or raw_bytes[:5] in (b'<?xml', b'<svg '):
        # Rasterize SVG at high resolution
        render_size = target_size or 2048
        try:
            png_data = cairosvg.svg2png(bytestring=raw_bytes,
                                        output_width=render_size)
        except Exception:
            # Try with default size if width fails
            png_data = cairosvg.svg2png(bytestring=raw_bytes)
        arr = np.frombuffer(png_data, np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
        print(f"[SVG] Rasterized {filename} at {img.shape[1]}x{img.shape[0]}")
        return img

    # Regular raster image
    arr = np.frombuffer(raw_bytes, np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)


def detect_foreground_mask(bgr):
    """Detect foreground via chroma key or border brightness. Returns alpha mask (uint8)."""
    h_img, w_img = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    border_pixels_hsv = np.concatenate([hsv[0, :], hsv[-1, :], hsv[:, 0], hsv[:, -1]])
    sat_mask_border = border_pixels_hsv[:, 1] > 80
    chroma_detected = False

    if sat_mask_border.sum() > 0.6 * len(border_pixels_hsv):
        median_hue = np.median(border_pixels_hsv[sat_mask_border, 0])
        hue_diff = np.minimum(
            np.abs(hsv[:, :, 0].astype(np.int16) - int(median_hue)),
            180 - np.abs(hsv[:, :, 0].astype(np.int16) - int(median_hue))
        )
        chroma_core = (hue_diff < 15) & (hsv[:, :, 1] > 50)
        chroma_fringe = (hue_diff < 25) & (hsv[:, :, 1] > 25)
        fringe_kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        near_core = cv2.dilate(chroma_core.astype(np.uint8), fringe_kern) > 0
        bg_mask = chroma_core | (chroma_fringe & near_core)
        fg_mask = (~bg_mask).astype(np.uint8) * 255
        chroma_detected = True
    else:
        gray_tmp = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        border = np.concatenate([gray_tmp[0, :], gray_tmp[-1, :],
                                 gray_tmp[:, 0], gray_tmp[:, -1]])
        bg_val = float(np.median(border))
        diff = np.abs(gray_tmp.astype(np.float32) - bg_val)
        fg_mask = (diff > 30).astype(np.uint8) * 255

    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kern)
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kern)
    erode_size = 7 if chroma_detected else 5
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_size, erode_size))
    fg_mask = cv2.erode(fg_mask, kernel, iterations=1)
    fg_mask = cv2.GaussianBlur(fg_mask, (5, 5), 1.5)
    return np.where(fg_mask >= 128, 255, 0).astype(np.uint8)


@app.route("/")
def index():
    return HTML_PAGE.replace("__DEVICE_LABEL__", DEVICE.upper())


@app.route("/api/remove_bg", methods=["POST"])
def remove_background():
    """Remove background from an uploaded image using chroma key or border detection."""
    if "image" not in request.files:
        return jsonify(error="No image uploaded"), 400

    session_id = request.form.get("session_id", "default")
    touch_session(session_id)
    file = request.files["image"]
    raw = decode_uploaded_image(file)
    if raw is None:
        return jsonify(error="Could not decode image"), 400

    bgr = raw[:, :, :3] if (raw.ndim == 3 and raw.shape[2] == 4) else (
        raw if raw.ndim == 3 else cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR))
    h_img, w_img = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

    # Try chroma key detection first
    border_pixels_hsv = np.concatenate([
        hsv[0, :], hsv[-1, :], hsv[:, 0], hsv[:, -1]
    ])
    sat_mask_border = border_pixels_hsv[:, 1] > 80
    chroma_detected = False

    if sat_mask_border.sum() > 0.6 * len(border_pixels_hsv):
        # Chroma key background
        median_hue = np.median(border_pixels_hsv[sat_mask_border, 0])
        hue_diff = np.minimum(
            np.abs(hsv[:, :, 0].astype(np.int16) - int(median_hue)),
            180 - np.abs(hsv[:, :, 0].astype(np.int16) - int(median_hue))
        )
        # Core chroma pixels
        chroma_core = (hue_diff < 15) & (hsv[:, :, 1] > 50)
        # Fringe pixels near core
        chroma_fringe = (hue_diff < 25) & (hsv[:, :, 1] > 25)
        fringe_kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        near_core = cv2.dilate(chroma_core.astype(np.uint8), fringe_kern) > 0
        bg_mask = chroma_core | (chroma_fringe & near_core)
        fg_mask = (~bg_mask).astype(np.uint8) * 255
        chroma_detected = True
        method = f"chroma key (hue={median_hue:.0f})"
    else:
        # Border pixel brightness method
        gray_tmp = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        border = np.concatenate([gray_tmp[0, :], gray_tmp[-1, :],
                                 gray_tmp[:, 0], gray_tmp[:, -1]])
        bg_val = float(np.median(border))
        diff = np.abs(gray_tmp.astype(np.float32) - bg_val)
        fg_mask = (diff > 30).astype(np.uint8) * 255
        method = f"border brightness (val={bg_val:.0f})"

    # Morphological cleanup — close small noise gaps but preserve interior holes
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kern)
    # Open to remove small noise specks
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kern)

    alpha = fg_mask

    # Smooth and erode edges for clean fringe removal
    erode_size = 7 if chroma_detected else 5
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_size, erode_size))
    alpha = cv2.erode(alpha, kernel, iterations=1)
    alpha = cv2.GaussianBlur(alpha, (5, 5), 1.5)
    alpha_clean = np.where(alpha >= 128, 255, 0).astype(np.uint8)

    # Build RGBA output
    result = np.zeros((h_img, w_img, 4), dtype=np.uint8)
    result[:, :, :3] = bgr
    result[:, :, 3] = alpha_clean

    # Crop to bounding box of opaque pixels
    rows, cols = np.where(alpha_clean > 0)
    if rows.size > 0:
        y0, y1 = rows.min(), rows.max() + 1
        x0, x1 = cols.min(), cols.max() + 1
        result = result[y0:y1, x0:x1]

    # Store for pipeline (so outline_only can use it without re-upload)
    with depth_store_lock:
        last_bg_removed[session_id] = result.copy()

    # Return as data URI + download blob
    h_out, w_out = result.shape[:2]
    # Convert BGR→RGB for display (OpenCV stores as BGRA)
    display = result.copy()
    display[:, :, :3] = display[:, :, :3][:, :, ::-1]  # BGR→RGB
    result_uri = numpy_to_data_uri(display)

    print(f"[RemoveBG] {h_img}x{w_img} -> {w_out}x{h_out} | {method}")
    return jsonify(
        bg_removed=result_uri,
        width=w_out,
        height=h_out,
        method=method
    )


@app.route("/layers")
def layers_page():
    """Browse and download separated layer files."""
    layers_dir = os.path.join(UPLOAD_DIR, "stunned_layers")
    files = []
    if os.path.isdir(layers_dir):
        for f in sorted(os.listdir(layers_dir)):
            if f.endswith('.png'):
                sz = os.path.getsize(os.path.join(layers_dir, f))
                files.append({"name": f, "size_kb": sz // 1024})
    return f"""<!DOCTYPE html>
<html><head><title>Layer Files</title>
<style>
  body {{ background:#0f172a; color:#e2e8f0; font-family:system-ui; padding:40px; }}
  h1 {{ color:#f1f5f9; }}
  .grid {{ display:flex; flex-wrap:wrap; gap:20px; margin-top:20px; }}
  .card {{ background:#1e293b; border:1px solid #334155; border-radius:12px; padding:16px; text-align:center; }}
  .card img {{ max-width:280px; max-height:280px; border-radius:8px; background:repeating-conic-gradient(#1a1a2e 0% 25%, #16213e 0% 50%) 50%/20px 20px; }}
  .card a {{ display:block; margin-top:8px; color:#38bdf8; text-decoration:none; font-size:14px; }}
  .card a:hover {{ text-decoration:underline; }}
  .card .sz {{ color:#64748b; font-size:12px; }}
  .dl-all {{ background:#4ade80; color:#0f172a; border:none; padding:10px 20px; border-radius:8px; font-size:14px; font-weight:600; cursor:pointer; text-decoration:none; display:inline-block; margin-top:10px; }}
</style></head><body>
<h1>Separated Layers</h1>
<a class="dl-all" href="/layers/download_all">Download All (ZIP)</a>
<div class="grid">
{''.join(f'''<div class="card">
  <img src="/layers/file/{item["name"]}" alt="{item["name"]}">
  <a href="/layers/file/{item["name"]}" download>{item["name"]}</a>
  <span class="sz">{item["size_kb"]} KB</span>
</div>''' for item in files) if files else '<p>No layer files found. Run the separation script first.</p>'}
</div></body></html>"""


@app.route("/layers/file/<filename>")
def layers_file(filename):
    """Serve a single layer file."""
    layers_dir = os.path.join(UPLOAD_DIR, "stunned_layers")
    return send_from_directory(layers_dir, filename)


@app.route("/layers/download_all")
def layers_download_all():
    """Download all layer files as a ZIP."""
    layers_dir = os.path.join(UPLOAD_DIR, "stunned_layers")
    if not os.path.isdir(layers_dir):
        return jsonify(error="No layers found"), 404
    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, 'w', zipfile.ZIP_STORED) as zf:
        for f in sorted(os.listdir(layers_dir)):
            if f.endswith('.png'):
                zf.write(os.path.join(layers_dir, f), f)
    zip_buf.seek(0)
    return send_file(zip_buf, mimetype="application/zip",
                     as_attachment=True, download_name="stunned_layers.zip")


@app.route("/api/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify(error="No image uploaded"), 400

    encoder = request.form.get("model", "vits")
    cmap_name = request.form.get("colormap", "Spectral_r")
    input_size = int(request.form.get("input_size", 518))
    flatten = int(request.form.get("flatten", 0))
    equalize = request.form.get("equalize", "0") == "1"

    model = get_model(encoder)
    if model is None:
        return jsonify(error=f"Model '{encoder}' not available"), 400

    file = request.files["image"]
    file_bytes = np.frombuffer(file.read(), np.uint8)

    # Decode with alpha channel if present
    raw_full = cv2.imdecode(file_bytes, cv2.IMREAD_UNCHANGED)
    if raw_full is None:
        return jsonify(error="Could not decode image"), 400

    # Extract alpha mask if present
    alpha_mask = None
    if raw_full.ndim == 3 and raw_full.shape[2] == 4:
        alpha_mask = raw_full[:, :, 3]  # 0=transparent, 255=opaque
        raw_image = cv2.cvtColor(raw_full, cv2.COLOR_BGRA2BGR)
    else:
        raw_image = raw_full if raw_full.ndim == 3 else cv2.cvtColor(raw_full, cv2.COLOR_GRAY2BGR)

    # Equalize brightness across the image before inference
    # Uses CLAHE (adaptive histogram equalization) on the L channel
    # to remove uneven lighting without destroying color relationships
    if equalize:
        lab = cv2.cvtColor(raw_image, cv2.COLOR_BGR2LAB)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        raw_image = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    # Run inference
    try:
        depth = model.infer_image(raw_image, input_size)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return jsonify(error=f"GPU out of memory at input_size={input_size}. Try a smaller Input Size (Medium or Low)."), 507
    finally:
        if DEVICE == 'cuda':
            torch.cuda.empty_cache()

    # Fix circular black spot artifacts from depth model.
    # These are small isolated regions where the model outputs near-zero depth
    # surrounded by much higher values (caused by specular highlights, etc).
    # Detect them as connected components that are dark outliers, then inpaint.
    if alpha_mask is not None:
        opaque = alpha_mask > 0
        if opaque.any():
            d_median = np.median(depth[opaque])
        else:
            d_median = np.median(depth)
    else:
        d_median = np.median(depth)
    if d_median > 0:
        # Threshold: pixels below 20% of median in regions that should have depth
        spot_thresh = d_median * 0.2
        dark_mask = (depth < spot_thresh).astype(np.uint8)
        if alpha_mask is not None:
            dark_mask[alpha_mask == 0] = 0
        # Find connected components — only fix small blobs (< 1% of image area)
        n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(dark_mask, connectivity=8)
        max_spot_area = depth.shape[0] * depth.shape[1] * 0.01
        spot_mask = np.zeros_like(dark_mask)
        for lbl in range(1, n_labels):
            area = stats[lbl, cv2.CC_STAT_AREA]
            if area < max_spot_area:
                spot_mask[labels == lbl] = 255
        if spot_mask.any():
            depth = cv2.inpaint(depth, spot_mask, inpaintRadius=5,
                                flags=cv2.INPAINT_TELEA)

    # Flatten gradients: subtract a heavily blurred version (low-frequency tilt)
    # to keep only the high-frequency detail. The blur radius controls how
    # aggressively large-scale slopes are removed.
    if flatten > 0:
        blur_sizes = {1: 31, 2: 61, 3: 101}  # light, medium, heavy
        ksize = blur_sizes.get(flatten, 61)
        low_freq = cv2.GaussianBlur(depth, (ksize, ksize), 0)
        depth = depth - low_freq
        # Shift so minimum is 0 (preserve only relative detail)
        depth = depth - depth.min()

    # Zero out transparent regions in depth
    if alpha_mask is not None:
        depth[alpha_mask == 0] = 0

    # Store luminance of original image for optional blending
    luminance = cv2.cvtColor(raw_image, cv2.COLOR_BGR2GRAY).astype(np.float32)

    # Store for STL generation (with mask)
    session_id = request.form.get("session_id", "default")
    touch_session(session_id)
    with depth_store_lock:
        last_depth[session_id] = depth.copy()
        last_luminance[session_id] = luminance.copy()
        if alpha_mask is not None:
            last_alpha[session_id] = alpha_mask.copy()
        else:
            last_alpha.pop(session_id, None)

    # Normalize (only over non-transparent pixels)
    if alpha_mask is not None:
        opaque = alpha_mask > 0
        d_min = depth[opaque].min() if opaque.any() else 0
        d_max = depth[opaque].max() if opaque.any() else 1
    else:
        d_min, d_max = depth.min(), depth.max()
    depth_norm = (depth - d_min) / (d_max - d_min + 1e-8)
    if alpha_mask is not None:
        depth_norm[alpha_mask == 0] = 0

    # Colored depth
    cmap = matplotlib.colormaps.get_cmap(cmap_name)
    colored = (cmap(depth_norm)[:, :, :3] * 255).astype(np.uint8)

    # Apply alpha: make transparent areas actually transparent in output
    if alpha_mask is not None:
        colored_rgba = np.dstack([colored, alpha_mask])
        orig_rgba = np.dstack([cv2.cvtColor(raw_image, cv2.COLOR_BGR2RGB), alpha_mask])
        return jsonify(
            original=numpy_to_data_uri(orig_rgba),
            depth_colored=numpy_to_data_uri(colored_rgba),
            depth_gray=numpy_to_data_uri((depth_norm * 255).astype(np.uint8)),
            depth_min=float(d_min),
            depth_max=float(d_max),
            width=raw_image.shape[1],
            height=raw_image.shape[0],
            has_alpha=True,
        )

    # Grayscale depth
    gray = (depth_norm * 255).astype(np.uint8)

    # Original as RGB for display
    orig_rgb = cv2.cvtColor(raw_image, cv2.COLOR_BGR2RGB)

    return jsonify(
        original=numpy_to_data_uri(orig_rgb),
        depth_colored=numpy_to_data_uri(colored),
        depth_gray=numpy_to_data_uri(gray),
        depth_min=float(d_min),
        depth_max=float(d_max),
        width=raw_image.shape[1],
        height=raw_image.shape[0],
        has_alpha=False,
    )


@app.route("/api/upload_depth", methods=["POST"])
def upload_depth():
    """Upload a pre-made depth map image (grayscale) to use for STL export."""
    if "image" not in request.files:
        return jsonify(error="No image uploaded"), 400

    file = request.files["image"]
    file_bytes = np.frombuffer(file.read(), np.uint8)

    raw_full = cv2.imdecode(file_bytes, cv2.IMREAD_UNCHANGED)
    if raw_full is None:
        return jsonify(error="Could not decode image"), 400

    # Extract alpha if present
    alpha_mask = None
    if raw_full.ndim == 3 and raw_full.shape[2] == 4:
        alpha_mask = raw_full[:, :, 3]
        gray = cv2.cvtColor(raw_full[:, :, :3], cv2.COLOR_BGR2GRAY)
    elif raw_full.ndim == 3:
        gray = cv2.cvtColor(raw_full, cv2.COLOR_BGR2GRAY)
    else:
        gray = raw_full

    depth = gray.astype(np.float32)

    if alpha_mask is not None:
        depth[alpha_mask == 0] = 0

    session_id = request.form.get("session_id", "default")
    touch_session(session_id)
    with depth_store_lock:
        last_depth[session_id] = depth.copy()
        last_luminance[session_id] = gray.astype(np.float32)
        if alpha_mask is not None:
            last_alpha[session_id] = alpha_mask.copy()
        else:
            last_alpha.pop(session_id, None)

    # Build display images
    d_min, d_max = float(depth.min()), float(depth.max())
    depth_norm = (depth - d_min) / (d_max - d_min + 1e-8)
    cmap_name = request.form.get("colormap", "gray")
    cmap = matplotlib.colormaps.get_cmap(cmap_name)
    colored = (cmap(depth_norm)[:, :, :3] * 255).astype(np.uint8)

    if alpha_mask is not None:
        colored_rgba = np.dstack([colored, alpha_mask])
        return jsonify(
            depth_colored=numpy_to_data_uri(colored_rgba),
            depth_gray=numpy_to_data_uri((depth_norm * 255).astype(np.uint8)),
            depth_min=d_min, depth_max=d_max,
            width=gray.shape[1], height=gray.shape[0],
            has_alpha=True,
        )

    return jsonify(
        depth_colored=numpy_to_data_uri(colored),
        depth_gray=numpy_to_data_uri((depth_norm * 255).astype(np.uint8)),
        depth_min=d_min, depth_max=d_max,
        width=gray.shape[1], height=gray.shape[0],
        has_alpha=False,
    )


def filter_degenerate_faces(faces, min_area=1e-8):
    """Remove degenerate (zero-area) triangles from an (N,3,3) faces array.

    Degenerate triangles cause non-manifold geometry, invalid normals, and
    'needs repair' warnings in slicers. This filters them out by computing
    cross-product magnitude (2x triangle area) for each face.
    """
    if faces.shape[0] == 0:
        return faces
    v0 = faces[:, 1] - faces[:, 0]
    v1 = faces[:, 2] - faces[:, 0]
    cross = np.cross(v0, v1)
    area2 = np.linalg.norm(cross, axis=1)
    keep = area2 > min_area
    removed = faces.shape[0] - keep.sum()
    if removed > 0:
        print(f"[mesh] Removed {removed:,} degenerate faces ({removed/faces.shape[0]*100:.1f}%)")
    return faces[keep]


def write_binary_stl(buf, faces):
    """Write binary STL directly from an (N,3,3) faces array.

    ~10-50x faster than numpy-stl for large meshes because it packs
    the entire triangle buffer in one vectorized operation instead of
    iterating per-face in Python.
    """
    faces = filter_degenerate_faces(faces.astype(np.float32))
    n = faces.shape[0]
    if n == 0:
        buf.write(b'\x00' * 80)
        buf.write(struct.pack('<I', 0))
        return
    # Compute face normals via cross product (vectorized)
    v0 = faces[:, 1] - faces[:, 0]
    v1 = faces[:, 2] - faces[:, 0]
    normals = np.cross(v0, v1)
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    lengths[lengths == 0] = 1.0
    normals /= lengths
    # Pack into binary STL record: normal(3f) + v0(3f) + v1(3f) + v2(3f) + attr(u2)
    record_dtype = np.dtype([
        ('normal', '<f4', (3,)),
        ('v0', '<f4', (3,)),
        ('v1', '<f4', (3,)),
        ('v2', '<f4', (3,)),
        ('attr', '<u2'),
    ])
    records = np.zeros(n, dtype=record_dtype)
    records['normal'] = normals
    records['v0'] = faces[:, 0]
    records['v1'] = faces[:, 1]
    records['v2'] = faces[:, 2]
    # Write: 80-byte header + 4-byte count + packed records
    buf.write(b'\x00' * 80)
    buf.write(struct.pack('<I', n))
    buf.write(records.tobytes())


def write_3mf(buf, faces):
    """Write a 3MF file from an (N,3,3) faces array.

    3MF is a zip containing XML mesh data. Much smaller than STL because:
    - Vertices are deduplicated (shared between triangles)
    - XML compresses well in the zip container
    """
    import time as _time
    _t0 = _time.time()
    faces = filter_degenerate_faces(faces.astype(np.float32))
    n = faces.shape[0]

    content_types = ('<?xml version="1.0" encoding="UTF-8"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="model" ContentType='
        '"application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>'
        '<Default Extension="rels" ContentType='
        '"application/vnd.openxmlformats-package.relationships+xml"/>'
        '</Types>')
    rels = ('<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Target="/3D/3dmodel.model" Id="rel0" '
        'Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>'
        '</Relationships>')

    if n == 0:
        with zipfile.ZipFile(buf, 'w', zipfile.ZIP_DEFLATED) as zf:
            zf.writestr('[Content_Types].xml', content_types)
            zf.writestr('3D/3dmodel.model',
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<model xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">'
                '<resources><object id="1" type="model"><mesh>'
                '<vertices/><triangles/></mesh></object></resources>'
                '<build><item objectid="1"/></build></model>')
        return

    # Deduplicate vertices — np.unique with void dtype (C-level sort)
    all_verts = faces.reshape(-1, 3).astype(np.float32)
    # Round to 0.01mm — well below resin printer resolution (~14 microns)
    quantized = np.round(all_verts, 2).astype(np.float32)
    verts_struct = quantized.view(dtype='V12').ravel()
    _, first_idx, inverse = np.unique(verts_struct,
                                       return_index=True, return_inverse=True)
    unique_verts = quantized[first_idx]
    tri_indices = inverse.reshape(-1, 3)

    _t1 = _time.time()

    n_verts = len(unique_verts)
    n_tris = tri_indices.shape[0]

    # Stream XML directly into zip in chunks to avoid building ~1GB string in memory
    CHUNK = 200000
    vert_fmt = '<vertex x="%.2f" y="%.2f" z="%.2f"/>'
    tri_fmt = '<triangle v1="%d" v2="%d" v3="%d"/>'

    with zipfile.ZipFile(buf, 'w', zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
        zf.writestr('[Content_Types].xml', content_types)
        zf.writestr('_rels/.rels', rels)
        with zf.open('3D/3dmodel.model', 'w') as f:
            f.write(b'<?xml version="1.0" encoding="UTF-8"?>\n'
                    b'<model unit="millimeter" '
                    b'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">\n'
                    b'<resources><object id="1" type="model"><mesh>\n'
                    b'<vertices>\n')
            for start in range(0, n_verts, CHUNK):
                cbuf = io.BytesIO()
                np.savetxt(cbuf, unique_verts[start:start+CHUNK],
                           fmt=vert_fmt, delimiter='')
                f.write(cbuf.getvalue())
            f.write(b'</vertices>\n<triangles>\n')
            for start in range(0, n_tris, CHUNK):
                cbuf = io.BytesIO()
                np.savetxt(cbuf, tri_indices[start:start+CHUNK],
                           fmt=tri_fmt, delimiter='')
                f.write(cbuf.getvalue())
            f.write(b'</triangles>\n'
                    b'</mesh></object></resources>\n'
                    b'<build><item objectid="1"/></build>\n'
                    b'</model>')

    _t2 = _time.time()
    print(f"[3MF] verts={n_verts:,} tris={n_tris:,} | "
          f"dedup={_t1-_t0:.3f}s write={_t2-_t1:.3f}s "
          f"total={_t2-_t0:.3f}s", flush=True)


def write_step(buf, faces):
    """Write a STEP file from an (N,3,3) faces array using CadQuery/OCP.

    Builds a proper BREP solid from the triangle mesh by creating a
    triangulated shell and sewing it into a solid.
    """
    import time as _time
    _t0 = _time.time()
    from OCP.gp import gp_Pnt
    from OCP.BRep import BRep_Builder
    from OCP.TopoDS import TopoDS_Shell, TopoDS_Solid
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakePolygon, BRepBuilderAPI_MakeFace, BRepBuilderAPI_Sewing
    from OCP.STEPControl import STEPControl_Writer, STEPControl_AsIs
    from OCP.Interface import Interface_Static

    faces = filter_degenerate_faces(faces.astype(np.float32))
    n = faces.shape[0]
    if n == 0:
        return

    _t1 = _time.time()

    # Sew triangles into a shell
    sewer = BRepBuilderAPI_Sewing(0.01)  # 0.01mm tolerance
    for i in range(n):
        v0 = faces[i, 0]
        v1 = faces[i, 1]
        v2 = faces[i, 2]
        wire = BRepBuilderAPI_MakePolygon(
            gp_Pnt(float(v0[0]), float(v0[1]), float(v0[2])),
            gp_Pnt(float(v1[0]), float(v1[1]), float(v1[2])),
            gp_Pnt(float(v2[0]), float(v2[1]), float(v2[2])),
            True  # close the polygon
        ).Wire()
        face = BRepBuilderAPI_MakeFace(wire, True).Face()
        sewer.Add(face)

    _t2 = _time.time()
    print(f"[STEP] Added {n:,} faces in {_t2-_t1:.2f}s, sewing...", flush=True)

    sewer.Perform()
    sewn_shape = sewer.SewedShape()

    _t3 = _time.time()
    print(f"[STEP] Sewing done in {_t3-_t2:.2f}s, writing STEP...", flush=True)

    # Try to make a solid from the shell
    try:
        from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeSolid
        builder = BRep_Builder()
        shell = TopoDS_Shell()
        builder.MakeShell(shell)
        from OCP.TopExp import TopExp_Explorer
        from OCP.TopAbs import TopAbs_FACE
        explorer = TopExp_Explorer(sewn_shape, TopAbs_FACE)
        while explorer.More():
            builder.Add(shell, explorer.Current())
            explorer.Next()
        solid_maker = BRepBuilderAPI_MakeSolid(shell)
        if solid_maker.IsDone():
            shape = solid_maker.Solid()
        else:
            shape = sewn_shape
    except Exception:
        shape = sewn_shape

    # Write STEP
    Interface_Static.SetCVal_s("write.step.unit", "MM")
    writer = STEPControl_Writer()
    writer.Transfer(shape, STEPControl_AsIs)

    # Write to temp file then read into buffer (STEP writer needs file path)
    import tempfile
    with tempfile.NamedTemporaryFile(suffix='.step', delete=False) as tmp:
        tmp_path = tmp.name
    writer.Write(tmp_path)
    with open(tmp_path, 'rb') as f:
        buf.write(f.read())
    os.unlink(tmp_path)

    _t4 = _time.time()
    print(f"[STEP] faces={n:,} | build={_t2-_t1:.2f}s sew={_t3-_t2:.2f}s "
          f"write={_t4-_t3:.2f}s total={_t4-_t0:.2f}s", flush=True)


def _xy_edge_dist(faces):
    """Compute per-vertex distance from XY edge in mm and normalized 0-1 dist."""
    all_x = faces[:, :, 0]
    all_y = faces[:, :, 1]
    cx = (all_x.min() + all_x.max()) / 2.0
    cy = (all_y.min() + all_y.max()) / 2.0
    rx = (all_x.max() - all_x.min()) / 2.0
    ry = (all_y.max() - all_y.min()) / 2.0
    # Use separate rx, ry so elliptical shapes get correct edge distance
    dx = np.where(rx > 0, (all_x - cx) / rx, 0)
    dy = np.where(ry > 0, (all_y - cy) / ry, 0)
    dist_norm = np.sqrt(dx ** 2 + dy ** 2)  # 0 at center, ~1 at edge
    dist_norm = np.clip(dist_norm, 0, 1)
    max_r = max(rx, ry, 0.001)
    edge_dist_mm = (1.0 - dist_norm) * max_r  # mm from edge, 0 at edge
    return dist_norm, edge_dist_mm


def apply_dome_to_faces(faces, dome_type, dome_height_mm,
                        mirror_bottom=False):
    """Add a smooth dome bump to Z coordinates of mesh vertices (in mm).

    Edges stay unchanged; center gets dome_height_mm extra height.
    Call AFTER z-scaling to mm.
    """
    if dome_height_mm <= 0 or faces.shape[0] == 0:
        return faces

    dome_max_mm = dome_height_mm

    dist_norm, _ = _xy_edge_dist(faces)

    if dome_type == 'gaussian':
        # Wider gaussian that stays high longer before dropping
        bump_profile = np.exp(-2.0 * dist_norm ** 2)
    else:  # cosine — use spherical arc (real dome shape)
        # sqrt(1 - d²) maintains height near edges unlike cosine
        bump_profile = np.sqrt(np.clip(1.0 - dist_norm ** 2, 0, 1))

    bump = dome_max_mm * bump_profile

    z = faces[:, :, 2]
    z_min = z.min()

    if mirror_bottom:
        sign = np.where(z >= 0, 1.0, -1.0)
        faces[:, :, 2] = z + sign * bump
    else:
        is_top = z > (z_min + 0.01)
        faces[:, :, 2] = np.where(is_top, z + bump, z)

    return faces


def apply_ring_to_faces(faces, ring_width_mm, ring_height_mm, mirror_bottom=False):
    """Add a raised edge ring (like a coin rim) to mesh vertices.

    The ring sits at the perimeter with a rounded cross-section profile.
    Call AFTER dome so the ring follows the dome contour.
    """
    if ring_width_mm <= 0 or ring_height_mm <= 0 or faces.shape[0] == 0:
        return faces

    _, edge_dist_mm = _xy_edge_dist(faces)
    z = faces[:, :, 2]
    z_min, z_max = z.min(), z.max()

    # Ring zone: from the edge inward by ring_width_mm
    in_ring = edge_dist_mm < ring_width_mm

    # Normalized position within ring: 0 at outer edge, 1 at inner edge
    ring_t = np.clip(edge_dist_mm / ring_width_mm, 0, 1)

    # Rounded profile: rises with smoothstep at outer edge,
    # flat top in the middle, drops with smoothstep at inner edge.
    # Smoothstep has zero derivative at endpoints — no spikes.
    chamfer_frac = 0.35
    outer_t = np.clip(ring_t / chamfer_frac, 0, 1)
    inner_t = np.clip((1.0 - ring_t) / chamfer_frac, 0, 1)
    outer_smooth = outer_t * outer_t * (3.0 - 2.0 * outer_t)
    inner_smooth = inner_t * inner_t * (3.0 - 2.0 * inner_t)
    ring_profile = np.minimum(outer_smooth, inner_smooth)

    bump = ring_height_mm * ring_profile

    if mirror_bottom:
        sign = np.where(z >= 0, 1.0, -1.0)
        faces[:, :, 2] = np.where(in_ring, z + sign * bump, z)
    else:
        is_top = z > (z_min + 0.01)
        faces[:, :, 2] = np.where(in_ring & is_top, z + bump, z)

    return faces


def _make_surface_faces(gx, gy, relief, inside, flip=False,
                        block_size=16, tol=0.011):
    """Generate triangulated faces for a surface, merging smooth regions.

    Divides the grid into blocks at multiple scales (block_size down to 4).
    Blocks where all vertices are inside the circle AND Z variation <= tol
    are replaced with a center-fan that uses ACTUAL relief Z values at each
    boundary vertex. This preserves surface gradients while dramatically
    reducing triangle count. The center vertex uses the block's mean Z.

    Args:
        gx, gy: Coordinate grids (gs x gs)
        relief: Z-height grid (gs x gs)
        inside: Boolean mask (gs x gs)
        flip: If True, reverse winding order (for bottom surface)
        block_size: Starting block size for merge passes (default 16)
        tol: Z tolerance in mm — blocks with Z range <= tol are merged.
             Default 0.02mm is below typical resin layer height (0.03mm),
             so merged blocks produce identical prints. (default 0.02)

    Returns:
        faces: (N, 3, 3) float32 array of triangle vertices
        kept: (gs-1, gs-1) bool mask of which quads were emitted
    """
    gs = relief.shape[0]
    processed = np.zeros((gs - 1, gs - 1), dtype=bool)
    face_list = []

    def _try_merge(bi, bj, i1, j1):
        """Try to merge a block; if not flat, recurse into sub-blocks."""
        # Skip if already processed or too small
        bw, bh = i1 - bi, j1 - bj
        if bw < 2 or bh < 2:
            return
        if processed[bi:i1, bj:j1].any():
            return
        block_inside = inside[bi:i1 + 1, bj:j1 + 1]
        if not block_inside.all():
            # Partially outside — try sub-blocks if large enough
            if bw >= 8 and bh >= 8:
                mi, mj = bi + bw // 2, bj + bh // 2
                _try_merge(bi, bj, mi, mj)
                _try_merge(bi, mj, mi, j1)
                _try_merge(mi, bj, i1, mj)
                _try_merge(mi, mj, i1, j1)
            return
        block_z = relief[bi:i1 + 1, bj:j1 + 1]
        if block_z.max() - block_z.min() > tol:
            # Not flat enough — try sub-blocks if large enough
            if bw >= 8 and bh >= 8:
                mi, mj = bi + bw // 2, bj + bh // 2
                _try_merge(bi, bj, mi, mj)
                _try_merge(bi, mj, mi, j1)
                _try_merge(mi, bj, i1, mj)
                _try_merge(mi, mj, i1, j1)
            return

        # Merge this block — fan from grid center vertex using ACTUAL
        # relief Z values. Using a real grid vertex (not an interpolated
        # midpoint) ensures clean vertex deduplication in the 3MF writer.
        ci = bi + (i1 - bi) // 2
        cj = bj + (j1 - bj) // 2
        center = np.array([gx[ci, cj], gy[ci, cj], relief[ci, cj]],
                          dtype=np.float32)
        boundary = []
        for j in range(bj, j1 + 1):
            boundary.append([gx[bi, j], gy[bi, j], relief[bi, j]])
        for i in range(bi + 1, i1 + 1):
            boundary.append([gx[i, j1], gy[i, j1], relief[i, j1]])
        for j in range(j1 - 1, bj - 1, -1):
            boundary.append([gx[i1, j], gy[i1, j], relief[i1, j]])
        for i in range(i1 - 1, bi, -1):
            boundary.append([gx[i, bj], gy[i, bj], relief[i, bj]])

        n_bnd = len(boundary)
        if n_bnd < 3:
            return
        boundary = np.array(boundary, dtype=np.float32)
        fan = np.zeros((n_bnd, 3, 3), dtype=np.float32)
        for k in range(n_bnd):
            k_next = (k + 1) % n_bnd
            if flip:
                fan[k] = [center, boundary[k_next], boundary[k]]
            else:
                fan[k] = [center, boundary[k], boundary[k_next]]
        face_list.append(fan)
        processed[bi:i1, bj:j1] = True

    # Hierarchical merge: try large blocks first, subdivide if not flat
    for bi in range(0, gs - 1, block_size):
        for bj in range(0, gs - 1, block_size):
            i1 = min(bi + block_size, gs - 1)
            j1 = min(bj + block_size, gs - 1)
            _try_merge(bi, bj, i1, j1)

    # Pass 2: Emit remaining quads at full resolution (vectorized)
    i_idx = np.arange(gs - 1)
    j_idx = np.arange(gs - 1)
    ii, jj = np.meshgrid(i_idx, j_idx, indexing='ij')
    quad_inside = (inside[ii, jj] & inside[ii, jj + 1] &
                   inside[ii + 1, jj] & inside[ii + 1, jj + 1])
    need_detail = quad_inside & ~processed
    ii_k = ii[need_detail]
    jj_k = jj[need_detail]
    n_detail = ii_k.size

    if n_detail > 0:
        tl = np.column_stack([gx[ii_k, jj_k], gy[ii_k, jj_k], relief[ii_k, jj_k]])
        tr = np.column_stack([gx[ii_k, jj_k+1], gy[ii_k, jj_k+1], relief[ii_k, jj_k+1]])
        bl = np.column_stack([gx[ii_k+1, jj_k], gy[ii_k+1, jj_k], relief[ii_k+1, jj_k]])
        br = np.column_stack([gx[ii_k+1, jj_k+1], gy[ii_k+1, jj_k+1], relief[ii_k+1, jj_k+1]])
        detail_faces = np.zeros((n_detail * 2, 3, 3), dtype=np.float32)
        if flip:
            detail_faces[0::2, 0] = tl; detail_faces[0::2, 1] = bl; detail_faces[0::2, 2] = tr
            detail_faces[1::2, 0] = tr; detail_faces[1::2, 1] = bl; detail_faces[1::2, 2] = br
        else:
            detail_faces[0::2, 0] = tl; detail_faces[0::2, 1] = tr; detail_faces[0::2, 2] = bl
            detail_faces[1::2, 0] = tr; detail_faces[1::2, 1] = br; detail_faces[1::2, 2] = bl
        face_list.append(detail_faces)

    n_merged = processed.sum()
    n_full = n_detail
    print(f"[Surface] merged={n_merged:,} quads into fans, "
          f"full_res={n_full:,} quads, flip={flip}", flush=True)

    if not face_list:
        return np.zeros((0, 3, 3), dtype=np.float32), processed | quad_inside
    return np.concatenate(face_list), processed | quad_inside


def geometric_circle_stl(diameter_mm, thickness_mm, grid_size=1024,
                          num_wall_segments=0, mirror_bottom=False,
                          ring_width_mm=0, ring_height_mm=0,
                          emboss_relief=None):
    """Generate a perfect circle token mesh with smooth trig-based walls.

    The disc surfaces use a rectangular pixel grid (like depth_to_stl) clipped
    to a circle, giving full resolution for emboss detail. Flat regions are
    automatically merged into larger triangles to reduce face count. The walls
    use trig-based smooth segments for a perfect cylindrical edge.

    Args:
        emboss_relief: Optional 2D array (grid_size x grid_size) of Z offsets
                       in mm to add to the top surface. Already positioned/scaled.
    """
    r = diameter_mm / 2.0

    if mirror_bottom:
        z_top = thickness_mm / 2.0
        z_bot = -thickness_mm / 2.0
    else:
        z_top = thickness_mm
        z_bot = 0.0

    # --- Build top/bottom surfaces on a pixel grid clipped to circle ---
    gs = grid_size
    mm_per_px = diameter_mm / gs
    # Coordinate grids in mm
    xs = np.linspace(0, diameter_mm, gs, dtype=np.float32)
    ys = np.linspace(0, diameter_mm, gs, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)

    # Distance from center for each grid point
    dist = np.sqrt((gx - r) ** 2 + (gy - r) ** 2)

    # Circular alpha: inside the circle
    inside = dist <= r

    # Ring Z offset on the grid — built into the relief so the grid mesh
    # produces vertical walls at the ring edges.
    ring_offset = np.zeros((gs, gs), dtype=np.float32)
    if ring_width_mm > 0 and ring_height_mm > 0:
        edge_dist = r - dist  # distance from perimeter
        in_ring = (edge_dist >= 0) & (edge_dist <= ring_width_mm)
        t = np.clip(edge_dist / ring_width_mm, 0, 1)
        chamfer_frac = 0.35
        # Flat top for most of ring, smoothstep drop at inner edge.
        # Smoothstep has zero derivative at endpoints — no spikes.
        inner_zone = t > (1.0 - chamfer_frac)
        inner_t = np.clip((1.0 - t) / chamfer_frac, 0, 1)
        profile = np.where(inner_zone,
                           inner_t * inner_t * (3.0 - 2.0 * inner_t),
                           1.0)
        ring_offset = np.where(in_ring, ring_height_mm * profile, 0)

    # Build relief arrays
    relief_top = np.full((gs, gs), z_top, dtype=np.float32) + ring_offset
    if emboss_relief is not None:
        # Mask emboss to inside ring interior
        if ring_width_mm > 0:
            emboss_mask = (dist <= (r - ring_width_mm)) & inside
        else:
            emboss_mask = inside
        relief_top = np.where(emboss_mask, relief_top + emboss_relief, relief_top)

    if mirror_bottom:
        relief_bot = np.full((gs, gs), z_bot, dtype=np.float32) - ring_offset
        if emboss_relief is not None:
            # Flip emboss horizontally for bottom so it reads correctly from both sides
            emboss_bot = np.fliplr(emboss_relief)
            if ring_width_mm > 0:
                emboss_mask_bot = (dist <= (r - ring_width_mm)) & inside
            else:
                emboss_mask_bot = inside
            relief_bot = np.where(emboss_mask_bot, relief_bot - emboss_bot, relief_bot)
    else:
        relief_bot = np.full((gs, gs), z_bot, dtype=np.float32)

    # Zero out outside circle
    relief_top[~inside] = 0
    relief_bot[~inside] = 0

    # --- Adaptive surface meshing: merge flat blocks, keep detail elsewhere ---
    top_faces, kept_top = _make_surface_faces(gx, gy, relief_top, inside,
                                               flip=False)
    bot_faces, kept_bot = _make_surface_faces(gx, gy, relief_bot, inside,
                                               flip=True)

    # Union of kept quads from both surfaces for wall generation
    kept_grid = kept_top | kept_bot
    wall_face_list = []

    def build_wall_geo(r0, c0, r1, c1, flip=False):
        t0 = np.column_stack([gx[r0, c0], gy[r0, c0], relief_top[r0, c0]])
        t1 = np.column_stack([gx[r1, c1], gy[r1, c1], relief_top[r1, c1]])
        b0 = np.column_stack([gx[r0, c0], gy[r0, c0], relief_bot[r0, c0]])
        b1 = np.column_stack([gx[r1, c1], gy[r1, c1], relief_bot[r1, c1]])
        nn = t0.shape[0]
        w_arr = np.zeros((nn * 2, 3, 3), dtype=np.float32)
        if flip:
            w_arr[0::2, 0] = t0; w_arr[0::2, 1] = b0; w_arr[0::2, 2] = t1
            w_arr[1::2, 0] = t1; w_arr[1::2, 1] = b0; w_arr[1::2, 2] = b1
        else:
            w_arr[0::2, 0] = t0; w_arr[0::2, 1] = t1; w_arr[0::2, 2] = b0
            w_arr[1::2, 0] = t1; w_arr[1::2, 1] = b1; w_arr[1::2, 2] = b0
        return w_arr

    # Edge-based boundary detection (same approach as depth_to_stl)
    kg_pad = np.pad(kept_grid, ((1, 1), (1, 1)), constant_values=False)
    # Horizontal edges
    h_rows = np.arange(gs)
    h_cols = np.arange(gs - 1)
    hr, hc = np.meshgrid(h_rows, h_cols, indexing='ij')
    above = kg_pad[hr, hc + 1]
    below = kg_pad[hr + 1, hc + 1]
    top_b = below & ~above
    bi, bj = np.where(top_b)
    if bi.size > 0:
        wall_face_list.append(build_wall_geo(bi, bj, bi, bj + 1, flip=True))
    bot_b = above & ~below
    bi, bj = np.where(bot_b)
    if bi.size > 0:
        wall_face_list.append(build_wall_geo(bi, bj, bi, bj + 1, flip=False))
    # Vertical edges
    v_rows = np.arange(gs - 1)
    v_cols = np.arange(gs)
    vr, vc = np.meshgrid(v_rows, v_cols, indexing='ij')
    qleft  = kg_pad[vr + 1, vc]
    qright = kg_pad[vr + 1, vc + 1]
    left_b = qright & ~qleft
    bi, bj = np.where(left_b)
    if bi.size > 0:
        wall_face_list.append(build_wall_geo(bi, bj, bi + 1, bj, flip=False))
    right_b = qleft & ~qright
    bi, bj = np.where(right_b)
    if bi.size > 0:
        wall_face_list.append(build_wall_geo(bi, bj, bi + 1, bj, flip=True))

    all_faces = np.concatenate([top_faces, bot_faces] + wall_face_list)

    print(f"[Mesh] top={top_faces.shape[0]:,} bot={bot_faces.shape[0]:,} "
          f"wall={sum(w.shape[0] for w in wall_face_list):,} "
          f"total={all_faces.shape[0]:,}", flush=True)

    # Scale to mm (coordinates are already in mm)
    return all_faces.astype(np.float32)


def depth_to_stl(depth_array, height_div_width=0.5, max_dimension=512, alpha=None,
                 base_height=2.0, smooth_sigma=0.0, invert=False,
                 grid_cols=1, grid_rows=1, mirror_bottom=False,
                 edge_taper=3, depth_contrast=0.0,
                 normalize_tokens=False, peak_clip=100,
                 mirror_flip=False, output_width_mm=0,
                 emboss_map=None, emboss_depth=0.0,
                 emboss_invert=False, emboss_smooth=0.0,
                 emboss_scale=100, emboss_offset_x=0, emboss_offset_y=0,
                 ring_width_mm=0):
    """Convert a 2D depth array to a solid, watertight STL mesh.

    Fully vectorized with numpy. Produces a closed solid with top relief
    surface, flat base at z=0, and four connecting walls.

    Args:
        depth_array: 2D numpy array of depth values.
        height_div_width: Relief height relative to width.
        max_dimension: Downsample longest edge to this before meshing.
        alpha: Optional alpha mask; transparent (0) quads are skipped.
        base_height: Thickness of the flat base plate (in mesh units).
        smooth_sigma: Gaussian sigma for smoothing depth before meshing.
        invert: If True, invert depth so high values become low and vice versa.
    """
    depth = depth_array.astype(np.float32)

    # Flip vertically so image top = mesh top (Y+ direction)
    depth = np.flipud(depth)
    if alpha is not None:
        alpha = np.flipud(alpha.copy())
        # Just threshold — defer all smoothing until after upscale to max_dimension
        alpha = np.where(alpha >= 128, 255, 0).astype(np.uint8)

    # Resize to target resolution
    h, w = depth.shape
    if max(h, w) != max_dimension:
        scale = max_dimension / max(h, w)
        new_h, new_w = int(h * scale), int(w * scale)
        # Use INTER_CUBIC for upscaling, INTER_AREA for downscaling
        interp = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA
        depth = cv2.resize(depth, (new_w, new_h), interpolation=interp)
        if alpha is not None:
            # Use INTER_CUBIC for upscale (smooth edges), INTER_AREA for downscale
            alpha = cv2.resize(alpha, (new_w, new_h),
                               interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA)
            alpha = np.where(alpha >= 128, 255, 0).astype(np.uint8)

    # Smooth alpha boundary at full mesh resolution using Chaikin subdivision.
    # This turns polygon facets from low-res input into smooth curves.
    if alpha is not None:
        pad = max(20, int(max(alpha.shape) * 0.03))
        padded_a = cv2.copyMakeBorder(alpha, pad, pad, pad, pad,
                                      cv2.BORDER_CONSTANT, value=0)
        contours_s, hierarchy_s = cv2.findContours(padded_a, cv2.RETR_CCOMP,
                                                   cv2.CHAIN_APPROX_SIMPLE)
        if contours_s and hierarchy_s is not None:
            smooth_cnts = []
            for cnt in contours_s:
                epsilon = 0.001 * cv2.arcLength(cnt, True)
                approx = cv2.approxPolyDP(cnt, epsilon, True)
                if len(approx) > 3:
                    pts = approx.astype(np.float32).reshape(-1, 2)
                    # Chaikin subdivision: 4 passes doubles points each time
                    for _ in range(4):
                        n = len(pts)
                        q = np.empty((n * 2, 2), dtype=np.float32)
                        nxt = np.roll(pts, -1, axis=0)
                        q[0::2] = 0.75 * pts + 0.25 * nxt
                        q[1::2] = 0.25 * pts + 0.75 * nxt
                        pts = q
                    # Additional smoothing passes
                    for _ in range(10):
                        prev_p = np.roll(pts, 1, axis=0)
                        next_p = np.roll(pts, -1, axis=0)
                        pts = 0.2 * prev_p + 0.6 * pts + 0.2 * next_p
                    approx = pts.reshape(-1, 1, 2).astype(np.int32)
                smooth_cnts.append(approx)
            padded_a = np.zeros_like(padded_a)
            cv2.drawContours(padded_a, smooth_cnts, -1, 255,
                             thickness=cv2.FILLED, hierarchy=hierarchy_s)
        # Blur + threshold to clean up any remaining jaggies from integer rasterization
        blur_k = max(5, int(max(padded_a.shape) * 0.008)) | 1
        padded_a = cv2.GaussianBlur(padded_a, (blur_k, blur_k), 0)
        padded_a = np.where(padded_a >= 128, 255, 0).astype(np.uint8)
        alpha = padded_a[pad:-pad, pad:-pad]

    # Optional smoothing
    if smooth_sigma > 0:
        ksize = int(np.ceil(smooth_sigma * 3)) * 2 + 1
        depth = cv2.GaussianBlur(depth, (ksize, ksize), smooth_sigma)

    # Invert depth if requested (raised detail instead of sunken)
    if invert:
        depth = depth.max() - depth

    # Normalize each token independently so different colors produce
    # identical relief heights for the same pattern features.
    if normalize_tokens and (grid_cols > 1 or grid_rows > 1):
        h_n, w_n = depth.shape
        for gr in range(grid_rows):
            for gc in range(grid_cols):
                y0 = int(round(gr * h_n / grid_rows))
                y1 = int(round((gr + 1) * h_n / grid_rows))
                x0 = int(round(gc * w_n / grid_cols))
                x1 = int(round((gc + 1) * w_n / grid_cols))
                cell = depth[y0:y1, x0:x1]
                if alpha is not None:
                    cell_alpha = alpha[y0:y1, x0:x1]
                    opaque = cell_alpha > 0
                    if opaque.any():
                        c_min = cell[opaque].min()
                        c_max = cell[opaque].max()
                    else:
                        continue
                else:
                    c_min, c_max = cell.min(), cell.max()
                if c_max > c_min:
                    # Normalize opaque pixels to 0-255 range
                    cell_norm = (cell - c_min) / (c_max - c_min) * 255.0
                    if alpha is not None:
                        cell_norm[~opaque] = 0
                    depth[y0:y1, x0:x1] = cell_norm

    # Pre-contrast edge fade: smooth depth to zero over a few pixels at the
    # boundary BEFORE contrast, so the sigmoid gets a gradual input and can't
    # create a cliff between the zeroed boundary and the first interior pixel.
    if edge_taper > 0:
        h_pre, w_pre = depth.shape
        if alpha is not None:
            opaque = (alpha > 0).astype(np.uint8)
            dist_from_edge = cv2.distanceTransform(opaque, cv2.DIST_L2, 5)
        else:
            dist_y = np.minimum(np.arange(h_pre)[:, None], np.arange(h_pre - 1, -1, -1)[:, None])
            dist_x = np.minimum(np.arange(w_pre)[None, :], np.arange(w_pre - 1, -1, -1)[None, :])
            dist_from_edge = np.minimum(dist_y, dist_x).astype(np.float32)
        # Fade depth to zero near boundary. Width scales with image size
        # so the transition is always gradual enough to avoid visible steps.
        fade_width = max(3, min(h_pre, w_pre) // 20)  # ~5% of smallest dimension
        pre_taper = np.clip(dist_from_edge / fade_width, 0, 1)
        pre_taper = pre_taper * pre_taper  # quadratic for smoother curve
        depth = depth * pre_taper

    # Depth contrast: sigmoid curve per grid cell to sharpen transitions.
    # Applied per-cell so each token gets its own median split point,
    # preventing one token from inverting relative to the others.
    if depth_contrast > 0:
        h_c, w_c = depth.shape
        k = depth_contrast * 5
        for gr in range(grid_rows):
            for gc in range(grid_cols):
                y0 = int(round(gr * h_c / grid_rows))
                y1 = int(round((gr + 1) * h_c / grid_rows))
                x0 = int(round(gc * w_c / grid_cols))
                x1 = int(round((gc + 1) * w_c / grid_cols))
                cell = depth[y0:y1, x0:x1]
                c_min, c_max = cell.min(), cell.max()
                if c_max <= c_min:
                    continue
                norm = (cell - c_min) / (c_max - c_min)
                if normalize_tokens:
                    # Fixed midpoint when tokens are normalized — ensures
                    # identical contrast behavior across all tokens
                    mid = 0.5
                elif alpha is not None:
                    cell_alpha = alpha[y0:y1, x0:x1]
                    opaque_vals = norm[cell_alpha > 0]
                    mid = float(np.median(opaque_vals)) if opaque_vals.size > 0 else 0.5
                else:
                    mid = float(np.median(norm))
                norm = 1.0 / (1.0 + np.exp(-k * (norm - mid)))
                norm = (norm - norm.min()) / (norm.max() - norm.min() + 1e-8)
                depth[y0:y1, x0:x1] = norm * (c_max - c_min) + c_min

    # Peak clip: flatten the top N% of depth values per token.
    # Creates flat-topped stamp features instead of sharp peaks.
    if peak_clip < 100:
        h_p, w_p = depth.shape
        for gr in range(grid_rows):
            for gc in range(grid_cols):
                y0 = int(round(gr * h_p / grid_rows))
                y1 = int(round((gr + 1) * h_p / grid_rows))
                x0 = int(round(gc * w_p / grid_cols))
                x1 = int(round((gc + 1) * w_p / grid_cols))
                cell = depth[y0:y1, x0:x1]
                if alpha is not None:
                    cell_alpha = alpha[y0:y1, x0:x1]
                    vals = cell[cell_alpha > 0]
                else:
                    vals = cell.ravel()
                if vals.size > 0:
                    ceiling = np.percentile(vals, peak_clip)
                    cell_clipped = np.minimum(cell, ceiling)
                    depth[y0:y1, x0:x1] = cell_clipped

    h, w = depth.shape

    # Median filter to remove spike artifacts from contrast
    if depth_contrast > 0:
        depth = cv2.medianBlur(depth.astype(np.float32), 5).astype(np.float32)

    # Compute distance-to-edge (used by edge blur and mirror_bottom base taper)
    if alpha is not None:
        opaque = (alpha > 0).astype(np.uint8)
        dist_edge = cv2.distanceTransform(opaque, cv2.DIST_L2, 5)
    else:
        dist_y = np.minimum(np.arange(h)[:, None], np.arange(h - 1, -1, -1)[:, None])
        dist_x = np.minimum(np.arange(w)[None, :], np.arange(w - 1, -1, -1)[None, :])
        dist_edge = np.minimum(dist_y, dist_x).astype(np.float32)

    # Edge blur: smooth the sigmoid cliff near boundaries by blending a
    # gaussian-blurred version of depth near the edge. This creates a
    # gradual ramp from the wall to the interior instead of a sharp step.
    if edge_taper > 0:
        # Zero boundary pixels, then blur the edge zone
        depth[dist_edge < 1] = 0

        blur_radius = max(edge_taper * 3, min(h, w) // 20)
        ksize = blur_radius * 2 + 1
        depth_blurred = cv2.GaussianBlur(depth.astype(np.float32),
                                         (ksize, ksize), 0).astype(np.float32)
        # Keep transparent regions at zero
        if alpha is not None:
            depth_blurred[alpha == 0] = 0

        # Blend: blurred near edge, original in interior
        blend = np.clip((dist_edge - 1) / max(blur_radius, 1), 0, 1)
        depth = depth_blurred * (1 - blend) + depth * blend

        # Re-zero boundary pixels — blur can spread values back in
        depth[dist_edge < 1.5] = 0

    d_max = depth.max()
    if d_max == 0:
        d_max = 1.0

    # Scale depth to relief height
    depth_scaled = w * height_div_width * depth / d_max

    if mirror_bottom:
        if edge_taper > 0:
            base_taper = np.clip(dist_edge / max(edge_taper * 3, 8), 0, 1)
            base_taper = base_taper * base_taper
            base_arr = (base_height / 2.0) * base_taper
        else:
            base_arr = base_height / 2.0
        relief = depth_scaled + base_arr
        if mirror_flip:
            depth_flipped = np.fliplr(depth_scaled)
            if alpha is not None:
                depth_flipped[alpha == 0] = 0
            relief_bot = -(depth_flipped + base_arr)
        else:
            relief_bot = -(depth_scaled + base_arr)
    else:
        if alpha is not None and edge_taper >= 0:
            opaque_u8 = (alpha > 0).astype(np.uint8)
            dist_base = cv2.distanceTransform(opaque_u8, cv2.DIST_L2, 5)
            fade_w = max(3, min(h, w) // 15)
            base_taper = np.clip(dist_base / fade_w, 0, 1)
            relief = depth_scaled + base_height * base_taper
        else:
            relief = depth_scaled + base_height
        relief_bot = None  # flat at z=0

    # --- Edge chamfer applied to relief array ---
    # Round the top (and bottom) edges using distance from alpha boundary.
    # Done here so walls and surface share the same Z values — no gaps.
    if alpha is not None:
        opaque_u8 = (alpha > 0).astype(np.uint8)
        dist_inside = cv2.distanceTransform(opaque_u8, cv2.DIST_L2, 5)
        # Chamfer radius in pixels (~10% of base_height in mesh units)
        chamfer_px = max(2, min(h, w) * 0.01)
        in_chamfer = (dist_inside < chamfer_px) & (dist_inside > 0)
        d = np.clip(dist_inside, 0, chamfer_px)
        # Quarter-circle arc: full height at chamfer_px, curves to 0 at boundary
        arc = np.sqrt(np.clip(chamfer_px ** 2 - (chamfer_px - d) ** 2, 0, None))
        chamfer_factor = np.where(in_chamfer, arc / chamfer_px, 1.0)
        chamfer_factor[alpha == 0] = 0
        relief = relief * chamfer_factor
        if relief_bot is not None:
            relief_bot = relief_bot * chamfer_factor

    # --- Emboss relief from uploaded image ---
    if emboss_map is not None and emboss_depth > 0:
        emb = np.flipud(emboss_map.astype(np.float32))
        if emboss_invert:
            emb = emb.max() - emb
        # Normalize to 0-1
        e_min, e_max = emb.min(), emb.max()
        if e_max > e_min:
            emb = (emb - e_min) / (e_max - e_min)
        else:
            emb = np.zeros_like(emb)
        # Crop to non-zero content (subject only, excluding BG-removed zeros)
        nz_mask = emb > 0.01
        nz_rows = np.where(nz_mask.any(axis=1))[0]
        nz_cols = np.where(nz_mask.any(axis=0))[0]
        if nz_rows.size > 0 and nz_cols.size > 0:
            emb = emb[nz_rows[0]:nz_rows[-1]+1, nz_cols[0]:nz_cols[-1]+1]
        if emboss_smooth > 0:
            ks = int(np.ceil(emboss_smooth * 3)) * 2 + 1
            emb = cv2.GaussianBlur(emb, (ks, ks), emboss_smooth)

        # Determine target area (inside ring or full token)
        if alpha is not None and ring_width_mm > 0 and output_width_mm > 0:
            ring_width_px = ring_width_mm / output_width_mm * w
            inner_mask = dist_inside >= ring_width_px
            tgt_rows = np.where(inner_mask.any(axis=1))[0]
            tgt_cols = np.where(inner_mask.any(axis=0))[0]
        elif alpha is not None:
            inner_mask = None
            tgt_rows = np.where((alpha > 0).any(axis=1))[0]
            tgt_cols = np.where((alpha > 0).any(axis=0))[0]
        else:
            inner_mask = None
            tgt_rows = np.arange(h)
            tgt_cols = np.arange(w)

        if tgt_rows.size > 0 and tgt_cols.size > 0:
            ty0, ty1 = tgt_rows[0], tgt_rows[-1] + 1
            tx0, tx1 = tgt_cols[0], tgt_cols[-1] + 1
            th, tw = ty1 - ty0, tx1 - tx0
            tcy, tcx = ty0 + th // 2, tx0 + tw // 2  # target center

            # Scale emboss: 100% = fit target area, user can adjust
            scale_f = emboss_scale / 100.0
            # Fit to target preserving aspect ratio, then apply user scale
            emb_h, emb_w = emb.shape
            fit_scale = min(tw / max(emb_w, 1), th / max(emb_h, 1))
            final_scale = fit_scale * scale_f
            new_w = max(int(emb_w * final_scale), 1)
            new_h = max(int(emb_h * final_scale), 1)
            emb_scaled = cv2.resize(emb, (new_w, new_h), interpolation=cv2.INTER_AREA)

            # Place at center + user offset (offset is % of target area)
            off_x = int(emboss_offset_x / 100.0 * tw)
            off_y = int(emboss_offset_y / 100.0 * th)
            cx = tcx + off_x
            cy = tcy + off_y
            py0 = cy - new_h // 2
            px0 = cx - new_w // 2

            # Clip to relief bounds
            sy0 = max(0, -py0)
            sx0 = max(0, -px0)
            dy0 = max(0, py0)
            dx0 = max(0, px0)
            copy_h = min(new_h - sy0, h - dy0)
            copy_w = min(new_w - sx0, w - dx0)

            emb_placed = np.zeros((h, w), dtype=np.float32)
            if copy_h > 0 and copy_w > 0:
                emb_placed[dy0:dy0+copy_h, dx0:dx0+copy_w] = \
                    emb_scaled[sy0:sy0+copy_h, sx0:sx0+copy_w]
            emb = emb_placed
        else:
            emb = cv2.resize(emb, (w, h), interpolation=cv2.INTER_AREA)

        # Mask to ring interior and alpha
        if inner_mask is not None:
            emb[~inner_mask] = 0
        if alpha is not None:
            emb[alpha == 0] = 0
        # Convert emboss_depth from mm to mesh units
        # relief is in mesh units; after output_width_mm scaling, 1 mesh unit = output_width_mm/w mm
        if output_width_mm > 0:
            mm_per_unit = output_width_mm / w
            emb_mesh = emboss_depth / mm_per_unit
        else:
            emb_mesh = emboss_depth
        # Apply chamfer taper to emboss too so it fades at edges
        if alpha is not None and 'chamfer_factor' in dir():
            emb = emb * chamfer_factor
        relief = relief + emb * emb_mesh
        if relief_bot is not None:
            # Flip emboss horizontally for bottom so it reads correctly from both sides
            relief_bot = relief_bot - np.fliplr(emb) * emb_mesh

    # --- Sub-pixel boundary smoothing ---
    # Shift boundary vertex positions from integer pixel coords to lie on
    # the smooth alpha contour, eliminating sawtooth staircase artifacts.
    # Build a signed-distance field from the alpha boundary and use its
    # gradient to nudge boundary vertices to the exact sub-pixel edge.
    if alpha is not None:
        # dist_inside already computed above
        dist_outside = cv2.distanceTransform(1 - opaque_u8, cv2.DIST_L2, 5)
        sdf = dist_inside - dist_outside  # positive inside, negative outside
    else:
        sdf = None

    # Coordinate grids — standard orientation (no Y flip here, already flipped data)
    xs = np.arange(w, dtype=np.float32)
    ys = np.arange(h, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)  # shape (h, w)

    # Nudge boundary vertices to sub-pixel positions using SDF gradient
    print(f"[STL mesh] sdf={'yes' if sdf is not None else 'no'} gx_shape={gx.shape} h={h} w={w}")
    if sdf is not None:
        # Compute gradient of SDF (direction toward boundary)
        grad_x = cv2.Sobel(sdf, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(sdf, cv2.CV_64F, 0, 1, ksize=3)
        grad_mag = np.sqrt(grad_x**2 + grad_y**2)
        grad_mag[grad_mag == 0] = 1.0
        # Only shift vertices near the boundary (within ~2px)
        near_boundary = (np.abs(sdf) < 2.5) & (alpha > 0)
        # Shift = -sdf * gradient_direction (move to where sdf=0)
        shift_x = np.where(near_boundary, -sdf * grad_x / grad_mag, 0)
        shift_y = np.where(near_boundary, -sdf * grad_y / grad_mag, 0)
        gx = gx + shift_x
        gy = gy + shift_y

    # Quad indices
    i = np.arange(h - 1)
    j = np.arange(w - 1)
    ii, jj = np.meshgrid(i, j, indexing='ij')  # (h-1, w-1)

    # Alpha mask for quads
    if alpha is not None:
        quad_alpha = np.minimum(
            np.minimum(alpha[ii, jj], alpha[ii, jj + 1]),
            np.minimum(alpha[ii + 1, jj], alpha[ii + 1, jj + 1])
        )
        keep = quad_alpha > 0
    else:
        keep = np.ones(ii.shape, dtype=bool)

    ii_k = ii[keep]
    jj_k = jj[keep]
    n_quads = ii_k.size

    if n_quads == 0:
        return np.zeros((0, 3, 3), dtype=np.float32)

    # --- Top surface (normals face +Z) ---
    # Winding: tl → tr → bl gives (tr-tl)×(bl-tl) = +Z in standard coords
    def pt(r, c, z_arr):
        return np.column_stack([gx[r, c], gy[r, c], z_arr[r, c]])

    tl = pt(ii_k, jj_k, relief)
    tr = pt(ii_k, jj_k + 1, relief)
    bl = pt(ii_k + 1, jj_k, relief)
    br = pt(ii_k + 1, jj_k + 1, relief)

    top_faces = np.zeros((n_quads * 2, 3, 3))
    top_faces[0::2, 0] = tl
    top_faces[0::2, 1] = tr
    top_faces[0::2, 2] = bl
    top_faces[1::2, 0] = tr
    top_faces[1::2, 1] = br
    top_faces[1::2, 2] = bl

    # --- Bottom surface (normals face -Z → reversed winding) ---
    # Mirrored: relief_bot has negative Z values matching top shape
    # Flat: z=0 everywhere
    bot_z = relief_bot if relief_bot is not None else np.zeros_like(relief)

    tl_b = pt(ii_k, jj_k, bot_z)
    tr_b = pt(ii_k, jj_k + 1, bot_z)
    bl_b = pt(ii_k + 1, jj_k, bot_z)
    br_b = pt(ii_k + 1, jj_k + 1, bot_z)

    bot_faces = np.zeros((n_quads * 2, 3, 3))
    bot_faces[0::2, 0] = tl_b
    bot_faces[0::2, 1] = bl_b
    bot_faces[0::2, 2] = tr_b
    bot_faces[1::2, 0] = tr_b
    bot_faces[1::2, 1] = bl_b
    bot_faces[1::2, 2] = br_b

    # --- Side walls (pixel-grid, watertight) ---
    # Wall vertices match surface vertices exactly — guaranteed no gaps.
    # The alpha boundary is already smooth from Chaikin subdivision + SDF nudging.
    kept_grid = np.zeros((h - 1, w - 1), dtype=bool)
    kept_grid[ii_k, jj_k] = True
    wall_face_list = []

    def build_wall(r0, c0, r1, c1, flip=False):
        t0 = np.column_stack([gx[r0, c0], gy[r0, c0], relief[r0, c0]])
        t1 = np.column_stack([gx[r1, c1], gy[r1, c1], relief[r1, c1]])
        b0 = np.column_stack([gx[r0, c0], gy[r0, c0], bot_z[r0, c0]])
        b1 = np.column_stack([gx[r1, c1], gy[r1, c1], bot_z[r1, c1]])
        # Check if ANY segment has a real gap; skip entire wall if none do.
        # Don't filter individual segments — that breaks strip connectivity.
        gap0 = relief[r0, c0] - bot_z[r0, c0]
        gap1 = relief[r1, c1] - bot_z[r1, c1]
        has_gap = (gap0 > 0.01) | (gap1 > 0.01)
        if not np.any(has_gap):
            return None
        nn = t0.shape[0]
        w_arr = np.zeros((nn * 2, 3, 3))
        if flip:
            w_arr[0::2, 0] = t0; w_arr[0::2, 1] = b0; w_arr[0::2, 2] = t1
            w_arr[1::2, 0] = t1; w_arr[1::2, 1] = b0; w_arr[1::2, 2] = b1
        else:
            w_arr[0::2, 0] = t0; w_arr[0::2, 1] = t1; w_arr[0::2, 2] = b0
            w_arr[1::2, 0] = t1; w_arr[1::2, 1] = b1; w_arr[1::2, 2] = b0
        return w_arr

    # Detect boundary edges (not quads) to avoid non-manifold corners.
    # Each boundary edge is between two vertices and belongs to exactly one
    # kept quad. Building walls per-edge guarantees each edge is used once.
    #
    # Horizontal edges: between vertex (r, c) and (r, c+1).
    # An h-edge at row r, col c is the top edge of quad (r, c) and
    # the bottom edge of quad (r-1, c). It's a boundary if exactly one
    # of those quads is kept.
    # Pad kept_grid with False borders for out-of-range neighbors.
    kg_pad = np.pad(kept_grid, ((1, 1), (1, 1)), constant_values=False)
    # kg_pad[i+1, j+1] == kept_grid[i, j]
    # Horizontal edge at vertex-row r, vertex-col c (spans c to c+1):
    #   quad above = kept_grid[r-1, c] = kg_pad[r, c+1]
    #   quad below = kept_grid[r, c]   = kg_pad[r+1, c+1]
    # Edge exists on kept side; flip depends on which quad is kept.
    h_rows = np.arange(h)
    h_cols = np.arange(w - 1)
    hr, hc = np.meshgrid(h_rows, h_cols, indexing='ij')
    above = kg_pad[hr, hc + 1]       # quad (r-1, c)
    below = kg_pad[hr + 1, hc + 1]   # quad (r, c)
    # Top boundary: quad below is kept, quad above is not → wall faces outward (flip=True)
    top_b = below & ~above
    bi, bj = np.where(top_b)
    if bi.size > 0:
        ww = build_wall(bi, bj, bi, bj + 1, flip=True)
        if ww is not None: wall_face_list.append(ww)
    # Bottom boundary: quad above is kept, quad below is not → wall faces outward (flip=False)
    bot_b = above & ~below
    bi, bj = np.where(bot_b)
    if bi.size > 0:
        ww = build_wall(bi, bj, bi, bj + 1, flip=False)
        if ww is not None: wall_face_list.append(ww)

    # Vertical edges: between vertex (r, c) and (r+1, c).
    #   quad left  = kept_grid[r, c-1] = kg_pad[r+1, c]
    #   quad right = kept_grid[r, c]   = kg_pad[r+1, c+1]
    v_rows = np.arange(h - 1)
    v_cols = np.arange(w)
    vr, vc = np.meshgrid(v_rows, v_cols, indexing='ij')
    qleft  = kg_pad[vr + 1, vc]       # quad (r, c-1)
    qright = kg_pad[vr + 1, vc + 1]   # quad (r, c)
    # Left boundary: quad right is kept, quad left is not → wall faces outward (flip=False)
    left_b = qright & ~qleft
    bi, bj = np.where(left_b)
    if bi.size > 0:
        ww = build_wall(bi, bj, bi + 1, bj, flip=False)
        if ww is not None: wall_face_list.append(ww)
    # Right boundary: quad left is kept, quad right is not → wall faces outward (flip=True)
    right_b = qleft & ~qright
    bi, bj = np.where(right_b)
    if bi.size > 0:
        ww = build_wall(bi, bj, bi + 1, bj, flip=True)
        if ww is not None: wall_face_list.append(ww)

    # --- Combine all faces ---
    all_parts = [top_faces, bot_faces] + wall_face_list
    all_faces = np.concatenate(all_parts)

    # Scale to real-world mm if requested
    if output_width_mm > 0:
        # Mesh X spans 0..len(xs) pixels (width of depth array after downsampling).
        mesh_width = float(len(xs))
        if mesh_width > 0:
            scale = output_width_mm / mesh_width
            all_faces = all_faces * scale

    return all_faces


# Store last depth result per session for STL generation
last_depth = {}
last_alpha = {}
last_luminance = {}
last_bg_removed = {}  # RGBA image after background removal
last_emboss = {}  # grayscale emboss heightmap per session
session_last_access = {}  # session_id -> timestamp
depth_store_lock = threading.Lock()

SESSION_TIMEOUT = 1800  # 30 minutes


def touch_session(session_id):
    """Update session timestamp and clean up expired sessions."""
    import time
    now = time.time()
    session_last_access[session_id] = now
    # Clean up expired sessions (check every call, but it's cheap)
    expired = [sid for sid, ts in session_last_access.items() if now - ts > SESSION_TIMEOUT]
    for sid in expired:
        last_depth.pop(sid, None)
        last_alpha.pop(sid, None)
        last_luminance.pop(sid, None)
        last_bg_removed.pop(sid, None)
        last_emboss.pop(sid, None)
        last_alpha_raw.pop(sid, None)
        last_raw_preview_uri.pop(sid, None)
        session_last_access.pop(sid, None)
    if expired:
        import gc
        gc.collect()
        print(f"[cleanup] Expired {len(expired)} session(s): {expired}")


def _extract_alpha_raw(raw_full):
    """Extract raw alpha mask from image (no smoothing)."""
    has_real_alpha = (raw_full.ndim == 3 and raw_full.shape[2] == 4
                      and not (raw_full[:, :, 3] >= 250).all())
    if has_real_alpha:
        return raw_full[:, :, 3]
    # No useful alpha channel — detect background by color.
    if raw_full.ndim == 3:
        gray = cv2.cvtColor(raw_full[:, :, :3], cv2.COLOR_BGR2GRAY)
    else:
        gray = raw_full
    border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    bg_val = float(np.median(border))
    diff = np.abs(gray.astype(np.float32) - bg_val)
    fg_mask = (diff > 30).astype(np.uint8) * 255
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kern)
    contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    alpha_raw = np.zeros_like(fg_mask)
    cv2.drawContours(alpha_raw, contours, -1, 255, thickness=cv2.FILLED)
    return alpha_raw


def _smooth_alpha(alpha_raw, epsilon_factor=0.001, chaikin_passes=4,
                  neighbor_passes=8, blur_iterations=3):
    """Smooth an alpha mask with configurable parameters.

    Args:
        alpha_raw: Input binary alpha mask (uint8, 0 or 255).
        epsilon_factor: Polygon approximation tolerance as fraction of arc length.
            0 = no approximation (keep all points), higher = more simplification.
        chaikin_passes: Number of Chaikin corner-cutting subdivision passes (0-8).
            Each pass rounds corners. 0 = sharp corners preserved.
        neighbor_passes: Number of neighbor-averaging smoothing passes (0-20).
            Higher = smoother curves but may lose detail.
        blur_iterations: Number of Gaussian blur + re-threshold passes (0-5).
            Rounds off remaining angular edges. 0 = no blur rounding.

    Returns:
        Smoothed alpha mask (uint8, 0 or 255), same size as input.
    """
    orig_h, orig_w = alpha_raw.shape[:2]
    min_smooth_dim = 1024
    if max(orig_h, orig_w) < min_smooth_dim:
        up_scale = min_smooth_dim / max(orig_h, orig_w)
        up_h, up_w = int(orig_h * up_scale), int(orig_w * up_scale)
        alpha_work = cv2.resize(alpha_raw, (up_w, up_h), interpolation=cv2.INTER_CUBIC)
        alpha_work = np.where(alpha_work >= 128, 255, 0).astype(np.uint8)
    else:
        alpha_work = alpha_raw
        up_scale = 1.0

    alpha_thresh = np.where(alpha_work >= 128, 255, 0).astype(np.uint8)
    contours, hierarchy = cv2.findContours(alpha_thresh, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    alpha_mask = np.zeros_like(alpha_thresh)
    if contours and hierarchy is not None:
        smoothed_contours = []
        for cnt in contours:
            if epsilon_factor > 0:
                epsilon = epsilon_factor * cv2.arcLength(cnt, True)
                approx = cv2.approxPolyDP(cnt, epsilon, True)
            else:
                approx = cnt
            if len(approx) < 4:
                smoothed_contours.append(approx)
                continue
            pts = approx.astype(np.float32).reshape(-1, 2)
            for _ in range(chaikin_passes):
                n = len(pts)
                q = np.empty((n * 2, 2), dtype=np.float32)
                next_pts = np.roll(pts, -1, axis=0)
                q[0::2] = 0.75 * pts + 0.25 * next_pts
                q[1::2] = 0.25 * pts + 0.75 * next_pts
                pts = q
            for _ in range(neighbor_passes):
                prev_p = np.roll(pts, 1, axis=0)
                next_p = np.roll(pts, -1, axis=0)
                pts = 0.2 * prev_p + 0.6 * pts + 0.2 * next_p
            smoothed_contours.append(pts.reshape(-1, 1, 2).astype(np.int32))
        cv2.drawContours(alpha_mask, smoothed_contours, -1, 255, thickness=cv2.FILLED, hierarchy=hierarchy)

    if blur_iterations > 0:
        pad = max(20, int(max(alpha_mask.shape) * 0.03))
        blur_k = max(15, int(max(alpha_mask.shape) * 0.02)) | 1
        for _ in range(blur_iterations):
            padded = cv2.copyMakeBorder(alpha_mask, pad, pad, pad, pad,
                                        cv2.BORDER_CONSTANT, value=0)
            padded = cv2.GaussianBlur(padded, (blur_k, blur_k), 0)
            padded = np.where(padded >= 128, 255, 0).astype(np.uint8)
            alpha_mask = padded[pad:-pad, pad:-pad]

    if up_scale > 1.0:
        alpha_mask = cv2.resize(alpha_mask, (orig_w, orig_h), interpolation=cv2.INTER_AREA)
        alpha_mask = np.where(alpha_mask >= 128, 255, 0).astype(np.uint8)

    return alpha_mask


def _alpha_to_display(alpha_mask):
    """Convert alpha mask to display images (colored RGBA + gray data URIs)."""
    depth = np.where(alpha_mask > 0, 255.0, 0.0).astype(np.float32)
    cmap = matplotlib.colormaps.get_cmap('gray')
    depth_norm = depth / 255.0
    colored = (cmap(depth_norm)[:, :, :3] * 255).astype(np.uint8)
    colored_rgba = np.dstack([colored, alpha_mask])
    return depth, colored_rgba


def _downscale_for_preview(alpha, max_dim=512):
    """Downscale alpha mask for fast preview if larger than max_dim."""
    h, w = alpha.shape[:2]
    if max(h, w) <= max_dim:
        return alpha
    scale = max_dim / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    small = cv2.resize(alpha, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return np.where(small >= 128, 255, 0).astype(np.uint8)


# Store raw alpha per session so preview can re-smooth without re-uploading
last_alpha_raw = {}
# Cache the raw outline data URI so we don't recompute it every slider change
last_raw_preview_uri = {}


@app.route("/api/outline_preview", methods=["POST"])
def outline_preview():
    """Generate outline preview with configurable smoothing for side-by-side comparison."""
    session_id = request.form.get("session_id", "default")
    touch_session(session_id)
    use_stored = request.form.get("use_stored", "0") == "1"
    include_raw = request.form.get("include_raw", "1") == "1"

    # Smoothing parameters from request
    epsilon_factor = float(request.form.get("epsilon", 0.001))
    chaikin_passes = int(request.form.get("chaikin", 4))
    neighbor_passes = int(request.form.get("neighbor", 8))
    blur_iterations = int(request.form.get("blur", 3))

    # Clamp values
    epsilon_factor = max(0.0, min(0.01, epsilon_factor))
    chaikin_passes = max(0, min(8, chaikin_passes))
    neighbor_passes = max(0, min(20, neighbor_passes))
    blur_iterations = max(0, min(5, blur_iterations))

    # Get or extract raw alpha
    with depth_store_lock:
        alpha_raw = last_alpha_raw.get(session_id)

    if alpha_raw is None:
        # Need to extract from image
        if use_stored:
            with depth_store_lock:
                stored = last_bg_removed.get(session_id)
            if stored is None:
                return jsonify(error="No background-removed image available."), 400
            raw_full = stored.copy()
        elif "image" in request.files:
            file = request.files["image"]
            raw_full = decode_uploaded_image(file, target_size=2048)
            if raw_full is None:
                return jsonify(error="Could not decode image"), 400
        else:
            return jsonify(error="No image provided"), 400

        alpha_raw = _extract_alpha_raw(raw_full)
        with depth_store_lock:
            last_alpha_raw[session_id] = alpha_raw.copy()

    # Use downscaled version for fast preview
    alpha_preview = _downscale_for_preview(alpha_raw)

    result = {}

    # Only generate raw outline on first call (it never changes)
    if include_raw:
        with depth_store_lock:
            cached_raw = last_raw_preview_uri.get(session_id)
        if cached_raw:
            result['raw_outline'] = cached_raw
        else:
            _, raw_rgba = _alpha_to_display(alpha_preview)
            raw_uri = numpy_to_data_uri(raw_rgba)
            with depth_store_lock:
                last_raw_preview_uri[session_id] = raw_uri
            result['raw_outline'] = raw_uri

    # Generate smoothed outline at preview resolution
    alpha_smoothed = _smooth_alpha(alpha_preview, epsilon_factor, chaikin_passes,
                                   neighbor_passes, blur_iterations)
    _, smoothed_rgba = _alpha_to_display(alpha_smoothed)
    result['smoothed_outline'] = numpy_to_data_uri(smoothed_rgba)

    h, w = alpha_raw.shape[:2]
    result['width'] = w
    result['height'] = h
    return jsonify(result)


@app.route("/api/outline_accept", methods=["POST"])
def outline_accept():
    """Accept the current smoothing settings and store the result for mask editing."""
    session_id = request.form.get("session_id", "default")
    touch_session(session_id)

    epsilon_factor = float(request.form.get("epsilon", 0.001))
    chaikin_passes = int(request.form.get("chaikin", 4))
    neighbor_passes = int(request.form.get("neighbor", 8))
    blur_iterations = int(request.form.get("blur", 3))

    epsilon_factor = max(0.0, min(0.01, epsilon_factor))
    chaikin_passes = max(0, min(8, chaikin_passes))
    neighbor_passes = max(0, min(20, neighbor_passes))
    blur_iterations = max(0, min(5, blur_iterations))

    with depth_store_lock:
        alpha_raw = last_alpha_raw.get(session_id)
    if alpha_raw is None:
        return jsonify(error="No outline to accept. Generate a preview first."), 400

    alpha_mask = _smooth_alpha(alpha_raw, epsilon_factor, chaikin_passes,
                               neighbor_passes, blur_iterations)
    depth, colored_rgba = _alpha_to_display(alpha_mask)

    with depth_store_lock:
        last_depth[session_id] = depth.copy()
        last_alpha[session_id] = alpha_mask.copy()
        last_luminance[session_id] = depth.copy()

    h, w = depth.shape
    return jsonify(
        depth_colored=numpy_to_data_uri(colored_rgba),
        depth_gray=numpy_to_data_uri(depth.astype(np.uint8)),
        depth_min=0.0, depth_max=255.0,
        width=w, height=h,
        has_alpha=True,
    )


@app.route("/api/outline_only", methods=["POST"])
def outline_only():
    """Extract alpha outline from image and create flat depth (blank token)."""
    session_id = request.form.get("session_id", "default")
    touch_session(session_id)
    use_stored = request.form.get("use_stored", "0") == "1"

    if use_stored:
        with depth_store_lock:
            stored = last_bg_removed.get(session_id)
        if stored is None:
            return jsonify(error="No background-removed image available. Remove background first."), 400
        raw_full = stored.copy()
    elif "image" in request.files:
        file = request.files["image"]
        raw_full = decode_uploaded_image(file, target_size=2048)
        if raw_full is None:
            return jsonify(error="Could not decode image"), 400
    else:
        return jsonify(error="No image provided"), 400

    alpha_raw = _extract_alpha_raw(raw_full)

    # Store raw alpha for potential later preview use
    with depth_store_lock:
        last_alpha_raw[session_id] = alpha_raw.copy()

    alpha_mask = _smooth_alpha(alpha_raw)
    depth, colored_rgba = _alpha_to_display(alpha_mask)

    with depth_store_lock:
        last_depth[session_id] = depth.copy()
        last_alpha[session_id] = alpha_mask.copy()
        last_luminance[session_id] = depth.copy()

    h, w = depth.shape
    return jsonify(
        depth_colored=numpy_to_data_uri(colored_rgba),
        depth_gray=numpy_to_data_uri(depth.astype(np.uint8)),
        depth_min=0.0, depth_max=255.0,
        width=w, height=h,
        has_alpha=True,
    )


@app.route("/api/export_svg", methods=["POST"])
def export_svg():
    """Export the outline as an SVG file for laser cutting."""
    session_id = request.form.get("session_id", "default")
    touch_session(session_id)
    output_width_mm = float(request.form.get("output_width_mm", 50))

    with depth_store_lock:
        alpha = last_alpha.get(session_id)
    if alpha is None:
        return jsonify(error="No outline available. Generate an outline first."), 400

    alpha_bin = np.where(alpha >= 128, 255, 0).astype(np.uint8)
    h, w = alpha_bin.shape

    # Scale: map pixel coordinates to mm
    scale = output_width_mm / w
    svg_h = h * scale

    # Find contours with hierarchy to support holes (e.g. letter O)
    contours, hierarchy = cv2.findContours(
        alpha_bin, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return jsonify(error="No contours found in outline."), 400

    # Build SVG path data from contours
    paths = []
    for i, cnt in enumerate(contours):
        if len(cnt) < 3:
            continue
        pts = cnt.reshape(-1, 2).astype(np.float64) * scale
        d = f"M {pts[0,0]:.3f},{pts[0,1]:.3f}"
        for p in pts[1:]:
            d += f" L {p[0]:.3f},{p[1]:.3f}"
        d += " Z"
        paths.append(d)

    # Combine all paths into one path element with fill-rule evenodd
    # so holes are properly subtracted
    all_d = " ".join(paths)

    svg = (
        f'<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'width="{output_width_mm:.2f}mm" height="{svg_h:.2f}mm" '
        f'viewBox="0 0 {output_width_mm:.2f} {svg_h:.2f}">\n'
        f'  <path d="{all_d}" fill="none" stroke="black" '
        f'stroke-width="0.1" fill-rule="evenodd"/>\n'
        f'</svg>\n'
    )

    buf = io.BytesIO(svg.encode('utf-8'))
    print(f"[SVG] {len(contours)} contours, {output_width_mm}x{svg_h:.1f}mm, "
          f"{len(svg)} bytes", flush=True)
    return send_file(buf, mimetype="image/svg+xml",
                     as_attachment=True, download_name="outline.svg")


@app.route("/api/export_step_outline", methods=["POST"])
def export_step_outline():
    """Export the outline as a STEP file (2D flat profile) for CAD/laser/CNC."""
    session_id = request.form.get("session_id", "default")
    touch_session(session_id)
    output_width_mm = float(request.form.get("output_width_mm", 50))
    thickness_mm = float(request.form.get("thickness_mm", 0))
    simplify = float(request.form.get("simplify", 0.001))
    # Clamp simplify: 0 = no simplification, up to 0.05 = aggressive
    simplify = max(0.0, min(0.05, simplify))

    with depth_store_lock:
        alpha = last_alpha.get(session_id)
    if alpha is None:
        return jsonify(error="No outline available. Generate an outline first."), 400

    alpha_bin = np.where(alpha >= 128, 255, 0).astype(np.uint8)
    h, w = alpha_bin.shape
    scale = output_width_mm / w
    svg_h = h * scale

    contours, hierarchy = cv2.findContours(
        alpha_bin, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return jsonify(error="No contours found in outline."), 400

    # Simplify contours to reduce point count
    if simplify > 0:
        simplified = []
        for cnt in contours:
            epsilon = simplify * cv2.arcLength(cnt, True)
            simplified.append(cv2.approxPolyDP(cnt, epsilon, True))
        contours = simplified

    total_pts = sum(len(c) for c in contours)
    print(f"[STEP Outline] {len(contours)} contours, {total_pts} total points, "
          f"simplify={simplify}", flush=True)

    import cadquery as cq

    # Build outer wires and hole wires from contour hierarchy
    # hierarchy[0][i] = [next, prev, child, parent]
    outer_wires = []  # list of (outer_pts, [hole_pts, ...])
    if hierarchy is not None:
        hier = hierarchy[0]
        for i, cnt in enumerate(contours):
            if len(cnt) < 3:
                continue
            parent = hier[i][3]
            if parent >= 0:
                continue  # This is a hole, skip (handled by parent)
            pts = cnt.reshape(-1, 2).astype(np.float64) * scale
            # Flip Y so origin is bottom-left (CAD convention)
            pts[:, 1] = svg_h - pts[:, 1]
            holes = []
            child = hier[i][2]
            while child >= 0:
                hcnt = contours[child]
                if len(hcnt) >= 3:
                    hpts = hcnt.reshape(-1, 2).astype(np.float64) * scale
                    hpts[:, 1] = svg_h - hpts[:, 1]
                    holes.append(hpts)
                child = hier[child][0]
            outer_wires.append((pts, holes))

    if not outer_wires:
        return jsonify(error="No valid contours found."), 400

    # Build CadQuery workplane with outer profiles and holes
    result = None
    for outer_pts, holes in outer_wires:
        # Build outer wire
        wp = cq.Workplane("XY")
        edges = []
        for j in range(len(outer_pts)):
            p0 = outer_pts[j]
            p1 = outer_pts[(j + 1) % len(outer_pts)]
            edges.append(
                cq.Edge.makeLine(
                    cq.Vector(float(p0[0]), float(p0[1]), 0),
                    cq.Vector(float(p1[0]), float(p1[1]), 0),
                )
            )
        outer_wire = cq.Wire.assembleEdges(edges)
        face = cq.Face.makeFromWires(outer_wire)

        # Cut holes
        for hpts in holes:
            h_edges = []
            for j in range(len(hpts)):
                p0 = hpts[j]
                p1 = hpts[(j + 1) % len(hpts)]
                h_edges.append(
                    cq.Edge.makeLine(
                        cq.Vector(float(p0[0]), float(p0[1]), 0),
                        cq.Vector(float(p1[0]), float(p1[1]), 0),
                    )
                )
            hole_wire = cq.Wire.assembleEdges(h_edges)
            face = cq.Face.makeFromWires(outer_wire, [hole_wire])

        if thickness_mm > 0:
            # Extrude to make a solid
            solid = cq.Solid.extrudeLinear(face, cq.Vector(0, 0, thickness_mm))
            if result is None:
                result = cq.Workplane("XY").newObject([solid])
            else:
                result = result.add(cq.Workplane("XY").newObject([solid]))
        else:
            # Just the 2D face
            if result is None:
                result = cq.Workplane("XY").newObject([face])
            else:
                result = result.add(cq.Workplane("XY").newObject([face]))

    # Export to STEP
    import tempfile
    with tempfile.NamedTemporaryFile(suffix='.step', delete=False) as tmp:
        tmp_path = tmp.name
    cq.exporters.export(result, tmp_path, exportType="STEP")
    buf = io.BytesIO()
    with open(tmp_path, 'rb') as f:
        buf.write(f.read())
    os.unlink(tmp_path)
    buf.seek(0)

    mode = "3D solid" if thickness_mm > 0 else "2D profile"
    print(f"[STEP Outline] {len(outer_wires)} contour(s), "
          f"{output_width_mm:.1f}x{svg_h:.1f}mm, {mode}, "
          f"{buf.getbuffer().nbytes/1024:.0f}KB", flush=True)
    return send_file(buf, mimetype="application/step",
                     as_attachment=True, download_name="outline.step")


@app.route("/api/upload_original", methods=["POST"])
def upload_original():
    """Upload the original image to store its luminance for detail blending."""
    if "image" not in request.files:
        return jsonify(error="No image uploaded"), 400
    file = request.files["image"]
    file_bytes = np.frombuffer(file.read(), np.uint8)
    raw = cv2.imdecode(file_bytes, cv2.IMREAD_UNCHANGED)
    if raw is None:
        return jsonify(error="Could not decode image"), 400
    if raw.ndim == 3 and raw.shape[2] == 4:
        gray = cv2.cvtColor(raw[:, :, :3], cv2.COLOR_BGR2GRAY)
    elif raw.ndim == 3:
        gray = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
    else:
        gray = raw
    session_id = request.form.get("session_id", "default")
    touch_session(session_id)
    with depth_store_lock:
        last_luminance[session_id] = gray.astype(np.float32)
    return jsonify(uploaded=True, shape=list(gray.shape))


@app.route("/api/upload_emboss", methods=["POST"])
def upload_emboss():
    """Upload an image to use as emboss/relief heightmap on the token surface."""
    if "image" not in request.files:
        return jsonify(error="No image uploaded"), 400
    file = request.files["image"]
    file_bytes = np.frombuffer(file.read(), np.uint8)
    raw = cv2.imdecode(file_bytes, cv2.IMREAD_UNCHANGED)
    if raw is None:
        return jsonify(error="Could not decode image"), 400

    mode = request.form.get("emboss_mode", "brightness")
    session_id = request.form.get("session_id", "default")
    touch_session(session_id)

    # Determine alpha mask: use existing alpha channel or auto-remove BG
    has_alpha = (raw.ndim == 3 and raw.shape[2] == 4
                 and not (raw[:, :, 3] >= 250).all())
    if has_alpha:
        emboss_alpha = raw[:, :, 3]
        bgr = cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR)
    else:
        if raw.ndim == 2:
            bgr = cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
        elif raw.ndim == 3 and raw.shape[2] == 4:
            bgr = cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR)
        else:
            bgr = raw
        # Auto-remove background
        emboss_alpha = detect_foreground_mask(bgr)

    if mode == "depth":
        model = get_model('vits')
        if model is None:
            return jsonify(error="Depth model not available"), 500
        depth_result = model.infer_image(bgr, 518)
        d_min, d_max = depth_result.min(), depth_result.max()
        if d_max > d_min:
            heightmap = ((depth_result - d_min) / (d_max - d_min) * 255).astype(np.float32)
        else:
            heightmap = np.zeros_like(depth_result, dtype=np.float32)
    else:
        heightmap = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)

    # Resize alpha to match heightmap if depth model changed dimensions
    if emboss_alpha.shape != heightmap.shape:
        emboss_alpha = cv2.resize(emboss_alpha, (heightmap.shape[1], heightmap.shape[0]),
                                  interpolation=cv2.INTER_AREA)
        emboss_alpha = np.where(emboss_alpha >= 128, 255, 0).astype(np.uint8)

    # Zero out background in heightmap
    heightmap[emboss_alpha == 0] = 0

    with depth_store_lock:
        last_emboss[session_id] = heightmap
    # Return RGBA preview so the positioning canvas can see the token outline
    # through the sticker's transparent regions.
    gray = heightmap.clip(0, 255).astype(np.uint8)
    preview_rgba = np.dstack([gray, gray, gray, emboss_alpha])
    preview_uri = numpy_to_data_uri(preview_rgba)
    return jsonify(uploaded=True, shape=list(heightmap.shape), preview=preview_uri,
                   mode=mode)


@app.route("/api/clear_emboss", methods=["POST"])
def clear_emboss():
    """Remove the emboss image for this session."""
    session_id = request.form.get("session_id", "default")
    touch_session(session_id)
    with depth_store_lock:
        last_emboss.pop(session_id, None)
    return jsonify(cleared=True)


@app.route("/api/separate_layers", methods=["POST"])
def separate_layers():
    """Separate an image into brightness-based layers for UV printing."""
    import time as _time
    _t_start = _time.time()
    if "image" not in request.files:
        return jsonify(error="No image uploaded"), 400

    num_layers = int(request.form.get("num_layers", 5))
    mode = request.form.get("mode", "brightness")  # brightness or cmyk

    file = request.files["image"]
    file_bytes = np.frombuffer(file.read(), np.uint8)
    raw = cv2.imdecode(file_bytes, cv2.IMREAD_UNCHANGED)
    if raw is None:
        return jsonify(error="Could not decode image"), 400

    # Extract alpha if present (ignore all-opaque alpha channels)
    has_alpha = (raw.ndim == 3 and raw.shape[2] == 4
                 and not (raw[:, :, 3] >= 250).all())
    chroma_detected = False
    if has_alpha:
        alpha = raw[:, :, 3]
        bgr = raw[:, :, :3]
    else:
        bgr = raw[:, :, :3] if (raw.ndim == 3 and raw.shape[2] == 4) else (
            raw if raw.ndim == 3 else cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR))

        # Try chroma key detection first, fall back to border-pixel method
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        h_img, w_img = bgr.shape[:2]
        border_pixels_hsv = np.concatenate([
            hsv[0, :], hsv[-1, :], hsv[:, 0], hsv[:, -1]
        ])
        # Check if border pixels are predominantly a single saturated hue
        sat_mask_border = border_pixels_hsv[:, 1] > 80  # saturation > ~31%
        chroma_detected = False
        if sat_mask_border.sum() > 0.6 * len(border_pixels_hsv):
            # Majority of border is saturated — likely chroma key
            median_hue = np.median(border_pixels_hsv[sat_mask_border, 0])
            # Build mask: pixels matching the chroma hue with decent saturation
            hue_diff = np.minimum(
                np.abs(hsv[:, :, 0].astype(np.int16) - int(median_hue)),
                180 - np.abs(hsv[:, :, 0].astype(np.int16) - int(median_hue))
            )
            # Core chroma: tight hue match with decent saturation
            chroma_core = (hue_diff < 15) & (hsv[:, :, 1] > 50)
            # Fringe/spill: wider hue tolerance, lower saturation threshold
            # catches anti-aliased edge pixels where chroma bleeds into subject
            chroma_fringe = (hue_diff < 25) & (hsv[:, :, 1] > 25)
            # Only count fringe pixels that are near the core chroma region
            # (avoid eating into subject areas that happen to have similar hue)
            fringe_kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
            near_core = cv2.dilate(chroma_core.astype(np.uint8), fringe_kern) > 0
            chroma_bg = chroma_core | (chroma_fringe & near_core)
            fg_mask = (~chroma_bg).astype(np.uint8) * 255
            chroma_detected = True
            print(f"[Layers] Chroma key detected (hue={median_hue:.0f})")
        else:
            # Fallback: detect background from border pixel brightness
            gray_tmp = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            border = np.concatenate([gray_tmp[0, :], gray_tmp[-1, :],
                                     gray_tmp[:, 0], gray_tmp[:, -1]])
            bg_val = float(np.median(border))
            diff = np.abs(gray_tmp.astype(np.float32) - bg_val)
            fg_mask = (diff > 30).astype(np.uint8) * 255

        kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kern)
        contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        alpha = np.zeros_like(fg_mask)
        cv2.drawContours(alpha, contours, -1, 255, thickness=cv2.FILLED)

    # Clean up alpha: erode to remove fringe, then smooth for uniform edges
    alpha_thresh = np.where(alpha >= 128, 255, 0).astype(np.uint8)
    # Erode to cut off anti-aliased / chroma-spill fringe pixels
    erode_size = 7 if chroma_detected else 5
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_size, erode_size))
    alpha_eroded = cv2.erode(alpha_thresh, kernel, iterations=1)
    # Gaussian blur + re-threshold for smooth, uniform edges
    alpha_smooth = cv2.GaussianBlur(alpha_eroded, (7, 7), 2.0)
    alpha_smooth = np.where(alpha_smooth >= 128, 255, 0).astype(np.uint8)
    # Final contour trace for crisp edges — preserve interior holes
    contours, hierarchy = cv2.findContours(alpha_smooth, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    alpha_clean = np.zeros_like(alpha_thresh)
    if contours and hierarchy is not None:
        smoothed_contours = []
        for cnt in contours:
            epsilon = 0.001 * cv2.arcLength(cnt, True)
            smoothed_contours.append(cv2.approxPolyDP(cnt, epsilon, True))
        cv2.drawContours(alpha_clean, smoothed_contours, -1, 255, thickness=cv2.FILLED, hierarchy=hierarchy)
    alpha = alpha_clean

    # Zero out everything outside clean alpha
    bgr[alpha == 0] = 0

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    opaque = alpha > 128

    opaque_vals = gray[opaque]
    if opaque_vals.size == 0:
        return jsonify(error="No opaque pixels found"), 400

    # Crop bounding box around the token outline
    rows_op, cols_op = np.where(opaque)
    crop_y0, crop_y1 = rows_op.min(), rows_op.max() + 1
    crop_x0, crop_x1 = cols_op.min(), cols_op.max() + 1

    def crop(img):
        return img[crop_y0:crop_y1, crop_x0:crop_x1]

    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, 'w', zipfile.ZIP_STORED) as zf:
        if mode == 'color_regions':
            # K-means clustering in LAB color space (perceptually uniform)
            # so close-but-visually-distinct colors get properly separated
            lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
            pixels_lab = lab[opaque].reshape(-1, 3).astype(np.float32)

            # Over-segment with 3x the requested layers, then merge
            n_over = min(num_layers * 3, 24)
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
            _, labels_over_flat, centers_lab = cv2.kmeans(
                pixels_lab, n_over, None, criteria, 10, cv2.KMEANS_PP_CENTERS)

            # Build full label map from over-segmented clusters
            labels_over = np.full(gray.shape, -1, dtype=np.int32)
            labels_over[opaque] = labels_over_flat.flatten()

            # Edge detection — use Canny on the L channel to find boundaries
            l_channel = lab[:, :, 0]
            # Bilateral filter to smooth within regions while preserving edges
            l_smooth = cv2.bilateralFilter(l_channel, 9, 50, 50)
            edges = cv2.Canny(l_smooth, 30, 100)
            # Also detect color edges via gradient magnitude on a/b channels
            a_grad = cv2.Sobel(lab[:, :, 1], cv2.CV_64F, 1, 0, ksize=3)**2 + \
                     cv2.Sobel(lab[:, :, 1], cv2.CV_64F, 0, 1, ksize=3)**2
            b_grad = cv2.Sobel(lab[:, :, 2], cv2.CV_64F, 1, 0, ksize=3)**2 + \
                     cv2.Sobel(lab[:, :, 2], cv2.CV_64F, 0, 1, ksize=3)**2
            color_edge_mag = np.sqrt(a_grad + b_grad)
            color_edges = (color_edge_mag > np.percentile(color_edge_mag[opaque], 85)).astype(np.uint8) * 255
            # Combine luminance and color edges
            combined_edges = cv2.bitwise_or(edges, color_edges)
            # Dilate edges slightly so they form real barriers
            edge_kern = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
            edge_map = cv2.dilate(combined_edges, edge_kern, iterations=1)

            # Merge over-segmented clusters down to num_layers,
            # but penalize merging clusters that have an edge between them
            def edge_penalty(c1, c2):
                """Count edge pixels along the boundary between two clusters."""
                # Dilate each cluster mask by 1px and find overlap = boundary zone
                m1 = (labels_over == c1).astype(np.uint8)
                m2 = (labels_over == c2).astype(np.uint8)
                k = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
                boundary = cv2.dilate(m1, k) & cv2.dilate(m2, k)
                if boundary.sum() == 0:
                    return 0.0
                return float(edge_map[boundary > 0].mean()) / 255.0

            # Compute pairwise LAB distances between cluster centers
            active = list(range(n_over))
            center_map = {i: centers_lab[i].copy() for i in active}
            cluster_sizes = {}
            for i in active:
                cluster_sizes[i] = int((labels_over_flat == i).sum())
            merge_into = {i: i for i in active}  # union-find root

            def find_root(x):
                while merge_into[x] != x:
                    merge_into[x] = merge_into[merge_into[x]]
                    x = merge_into[x]
                return x

            while len(active) > num_layers:
                best_dist = float('inf')
                best_pair = None
                for ii in range(len(active)):
                    for jj in range(ii + 1, len(active)):
                        a_id, b_id = active[ii], active[jj]
                        lab_dist = float(np.linalg.norm(
                            center_map[a_id] - center_map[b_id]))
                        # Edge penalty: scale up distance if edge exists between them
                        ep = edge_penalty(a_id, b_id)
                        dist = lab_dist * (1.0 + ep * 4.0)
                        if dist < best_dist:
                            best_dist = dist
                            best_pair = (a_id, b_id)

                a_id, b_id = best_pair
                # Merge b into a (weighted average center)
                sa, sb = cluster_sizes[a_id], cluster_sizes[b_id]
                center_map[a_id] = (center_map[a_id] * sa + center_map[b_id] * sb) / (sa + sb)
                cluster_sizes[a_id] = sa + sb
                # Update label map: reassign b pixels to a
                labels_over[labels_over == b_id] = a_id
                merge_into[b_id] = a_id
                active.remove(b_id)

            # Remap to consecutive 0..num_layers-1
            labels = np.full(gray.shape, -1, dtype=np.int32)
            final_centers_lab = []
            for new_idx, old_idx in enumerate(active):
                labels[labels_over == old_idx] = new_idx
                final_centers_lab.append(center_map[old_idx])

            # Sort clusters by L (lightness) — darkest = layer 1
            center_lightness = [c[0] for c in final_centers_lab]
            order = np.argsort(center_lightness)

            for rank, cluster_idx in enumerate(order):
                mask = labels == cluster_idx
                layer = np.zeros((*gray.shape, 4), dtype=np.uint8)
                layer[opaque, 3] = 255  # opaque inside token
                layer[mask, :3] = bgr[mask]  # color where printing
                _, png_buf = cv2.imencode('.png', crop(layer))
                zf.writestr(f"layer_{rank+1:02d}_of_{num_layers}.png", png_buf.tobytes())

            print(f"[Layers] LAB k-means: {n_over} clusters merged to {num_layers} "
                  f"(edge penalty active)")

        else:
            # Pyramid layers — each layer is a cumulative subset of the one below.
            # Layer 1 (bottom) = full token. Layer N (top) = only tallest features.
            # "dark_high" means darker pixels are taller (more layers).
            dark_high = request.form.get("dark_high", "1") == "1"
            isolate_center = request.form.get("isolate_center", "0") == "1"
            enhance = request.form.get("enhance_contrast", "0") == "1"

            # Save original gray for center feature isolation
            gray_original = gray.copy()

            # Enhance contrast: apply CLAHE to stretch narrow brightness ranges
            if enhance:
                clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4))
                gray = clahe.apply(gray)
                opaque_vals = gray[opaque]

            val_min = float(opaque_vals.min())
            val_max = float(opaque_vals.max())

            # Build the top-layer mask: if isolate_center is on, find the
            # connected component of the extreme-brightness pixels closest
            # to the token center, and use ONLY that as the top layer.
            top_override = None
            click_x = request.form.get("click_x")
            click_y = request.form.get("click_y")

            if click_x is not None and click_y is not None and num_layers > 1:
                # Threshold + connected component from click point.
                # Each pixel must match the CLICKED pixel's brightness
                # directly (not its neighbor's), so it can't creep through gradients.
                cx_click = int(click_x)
                cy_click = int(click_y)
                cy_click = min(cy_click, gray_original.shape[0] - 1)
                cx_click = min(cx_click, gray_original.shape[1] - 1)

                click_val = float(gray_original[cy_click, cx_click])
                tolerance = max((val_max - val_min) * 0.05, 5)  # tight 5% tolerance
                similar = (np.abs(gray_original.astype(float) - click_val)
                           < tolerance) & opaque

                # Find connected component at the click point
                n_labels, label_map = cv2.connectedComponents(similar.astype(np.uint8))
                clicked_label = label_map[cy_click, cx_click]

                if clicked_label > 0:
                    top_override = label_map == clicked_label

            # Percentile-based thresholds — each layer gets roughly equal
            # pixel count, even when brightness range is narrow
            if dark_high:
                # Dark = tall: percentiles from 100 down to 0
                percentiles = [100 - (100 * i / num_layers) for i in range(num_layers)]
                thresholds = [np.percentile(opaque_vals, p) for p in percentiles]
            else:
                # Bright = tall: percentiles from 0 up to 100
                percentiles = [100 * i / num_layers for i in range(num_layers)]
                thresholds = [np.percentile(opaque_vals, p) for p in percentiles]

            for i in range(num_layers):
                if dark_high:
                    mask = (gray <= thresholds[i]) & opaque
                else:
                    mask = (gray >= thresholds[i]) & opaque

                # Top layer: use isolated center feature if enabled
                if i == num_layers - 1 and top_override is not None:
                    mask = top_override

                # Full color where printing, transparent elsewhere
                layer = np.zeros((*gray.shape, 4), dtype=np.uint8)
                layer[mask, :3] = bgr[mask]
                layer[mask, 3] = 255

                _, png_buf = cv2.imencode('.png', crop(layer))
                zf.writestr(f"layer_{i+1:02d}_of_{num_layers}.png", png_buf.tobytes())

        # Always include original for reference
        if has_alpha:
            _, png_buf = cv2.imencode('.png', crop(raw))
        else:
            _, png_buf = cv2.imencode('.png', crop(bgr))
        zf.writestr("original_reference.png", png_buf.tobytes())

        # White base layer (white inside token, transparent outside)
        base = np.zeros((*gray.shape, 4), dtype=np.uint8)
        base[opaque] = [255, 255, 255, 255]
        _, png_buf = cv2.imencode('.png', crop(base))
        zf.writestr("white_base.png", png_buf.tobytes())

    zip_buf.seek(0)
    print(f"[Layers] {raw.shape} {mode} {num_layers} layers | "
          f"{_time.time()-_t_start:.2f}s, {zip_buf.tell()/1024:.0f}KB")
    return send_file(zip_buf, mimetype="application/zip",
                     as_attachment=True, download_name="uv_layers.zip")


@app.route("/api/save_depth", methods=["POST"])
def save_depth_to_disk():
    """Save the current session's depth map and alpha to disk for debugging."""
    session_id = request.form.get("session_id", "default")
    touch_session(session_id)
    with depth_store_lock:
        depth = last_depth.get(session_id)
        alpha = last_alpha.get(session_id)
    if depth is None:
        return jsonify(error="No depth map in session"), 400
    np.save(os.path.join(UPLOAD_DIR, "debug_depth.npy"), depth)
    if alpha is not None:
        np.save(os.path.join(UPLOAD_DIR, "debug_alpha.npy"), alpha)
    # Also save as viewable PNG
    d = depth.copy()
    d = (d - d.min()) / (d.max() - d.min() + 1e-8) * 255
    cv2.imwrite(os.path.join(UPLOAD_DIR, "debug_depth.png"), d.astype(np.uint8))
    return jsonify(saved=True, shape=list(depth.shape),
                   has_alpha=alpha is not None)


@app.route("/api/apply_paint", methods=["POST"])
def apply_paint():
    """Apply binary mask edits: green pixels = add to mask, red pixels = erase from mask."""
    session_id = request.form.get("session_id", "default")
    touch_session(session_id)
    colormap_name = request.form.get("colormap", "Spectral_r")

    if "paint" not in request.files:
        return jsonify(error="No paint layer uploaded"), 400

    paint_bytes = np.frombuffer(request.files["paint"].read(), np.uint8)
    paint_img = cv2.imdecode(paint_bytes, cv2.IMREAD_UNCHANGED)
    if paint_img is None:
        return jsonify(error="Could not decode paint image"), 400

    with depth_store_lock:
        depth = last_depth.get(session_id)
        alpha = last_alpha.get(session_id)
    if depth is None:
        return jsonify(error="No depth map available."), 400

    depth = depth.copy()
    alpha = alpha.copy() if alpha is not None else np.full(depth.shape, 255, dtype=np.uint8)

    # Resize paint to match depth/alpha
    if paint_img.shape[:2] != depth.shape[:2]:
        paint_img = cv2.resize(paint_img, (depth.shape[1], depth.shape[0]),
                               interpolation=cv2.INTER_NEAREST)

    # Extract channels (OpenCV is BGRA)
    if paint_img.ndim == 3 and paint_img.shape[2] >= 4:
        g_ch = paint_img[:, :, 1].astype(np.float32)  # green = add
        r_ch = paint_img[:, :, 2].astype(np.float32)  # red = subtract
        a_ch = paint_img[:, :, 3].astype(np.float32)  # canvas alpha
    elif paint_img.ndim == 3 and paint_img.shape[2] == 3:
        g_ch = paint_img[:, :, 1].astype(np.float32)
        r_ch = paint_img[:, :, 2].astype(np.float32)
        a_ch = np.maximum(r_ch, g_ch)
    else:
        return jsonify(error="Paint image must have color channels"), 400

    # Where green was painted (add): set alpha to 255, depth to flat value
    add_pixels = (g_ch > 50) & (a_ch > 10)
    alpha[add_pixels] = 255
    # Fill added areas with the mean depth of existing opaque pixels
    opaque = alpha > 0
    fill_val = float(depth[opaque].mean()) if opaque.any() else 255.0
    depth[add_pixels] = fill_val

    # Where red was painted (subtract): set alpha to 0, depth to 0
    sub_pixels = (r_ch > 50) & (a_ch > 10)
    alpha[sub_pixels] = 0
    depth[sub_pixels] = 0

    # Store updated mask and depth
    with depth_store_lock:
        last_depth[session_id] = depth
        last_alpha[session_id] = alpha

    # Generate updated colored depth image
    d_min, d_max = depth.min(), depth.max()
    depth_norm = (depth - d_min) / (d_max - d_min + 1e-8)
    cmap = matplotlib.colormaps.get_cmap(colormap_name)
    colored = (cmap(depth_norm)[:, :, :3] * 255).astype(np.uint8)
    colored_rgba = np.dstack([colored, alpha])

    return jsonify(depth_colored=numpy_to_data_uri(colored_rgba))


@app.route("/api/stl", methods=["POST"])
def generate_stl():
    import time as _time
    _t_start = _time.time()
    session_id = request.form.get("session_id", "default")
    touch_session(session_id)
    height_div_width = float(request.form.get("height_div_width", 0.5))
    max_dim = int(request.form.get("max_dimension", 512))
    base_height = float(request.form.get("base_height", 2.0))
    smooth_sigma = float(request.form.get("smooth_sigma", 0.0))
    invert = request.form.get("invert", "0") == "1"
    dome_type = request.form.get("dome_type", "off")
    dome_height_mm = float(request.form.get("dome_height", 0))
    grid_cols = int(request.form.get("grid_cols", 1))
    grid_rows = int(request.form.get("grid_rows", 1))
    mirror_bottom = request.form.get("mirror_bottom", "0") == "1"
    edge_taper = int(request.form.get("edge_taper", 3))
    depth_contrast = float(request.form.get("depth_contrast", 0.0))
    detail_blend = float(request.form.get("detail_blend", 0.0))
    normalize_tokens = request.form.get("normalize_tokens", "0") == "1"
    peak_clip = float(request.form.get("peak_clip", 100))
    mirror_flip = request.form.get("mirror_flip", "0") == "1"
    output_width_mm = float(request.form.get("output_width_mm", 0))
    token_thickness_mm = float(request.form.get("token_thickness_mm", 0))

    # Emboss params
    emboss_depth_mm = float(request.form.get("emboss_depth", 0))
    emboss_invert = request.form.get("emboss_invert", "0") == "1"
    emboss_smooth = float(request.form.get("emboss_smooth", 0))
    emboss_scale = float(request.form.get("emboss_scale", 100))
    emboss_offset_x = float(request.form.get("emboss_offset_x", 0))
    emboss_offset_y = float(request.form.get("emboss_offset_y", 0))
    # Ring params
    ring_width_mm = float(request.form.get("ring_width", 0))
    ring_height_mm = float(request.form.get("ring_height", 0))

    with depth_store_lock:
        depth = last_depth.get(session_id)
        alpha = last_alpha.get(session_id)
        luminance = last_luminance.get(session_id)
        emboss = last_emboss.get(session_id)
    if depth is None:
        return jsonify(error="No depth map available. Generate a depth map first."), 400

    # Blend original image luminance into depth for surface detail
    if detail_blend > 0 and luminance is not None:
        # Resize luminance to match depth if needed
        if luminance.shape != depth.shape:
            lum = cv2.resize(luminance, (depth.shape[1], depth.shape[0]),
                             interpolation=cv2.INTER_AREA)
        else:
            lum = luminance.copy()
        # Zero out transparent regions in luminance to prevent edge artifacts
        if alpha is not None:
            lum[alpha == 0] = 0
        # Normalize both to 0-1 range (only over opaque pixels) for blending
        if alpha is not None:
            opaque = alpha > 0
            d_min = depth[opaque].min() if opaque.any() else 0
            d_max = depth[opaque].max() if opaque.any() else 1
            l_min = lum[opaque].min() if opaque.any() else 0
            l_max = lum[opaque].max() if opaque.any() else 1
        else:
            d_min, d_max = depth.min(), depth.max()
            l_min, l_max = lum.min(), lum.max()
        depth_norm = (depth - d_min) / (d_max - d_min + 1e-8)
        lum_norm = (lum - l_min) / (l_max - l_min + 1e-8)
        # Zero transparent regions after normalization too
        if alpha is not None:
            depth_norm[~opaque] = 0
            lum_norm[~opaque] = 0
        # Blend and rescale back
        blended = depth_norm * (1 - detail_blend) + lum_norm * detail_blend
        depth = blended * (d_max - d_min) + d_min

    _t_mesh = _time.time()
    print(f"[STL params] dome_type={dome_type} dome_height_mm={dome_height_mm} "
          f"edge_taper={edge_taper} base_height={base_height} h_d_w={height_div_width} "
          f"max_dim={max_dim} has_alpha={alpha is not None} depth_shape={depth.shape} "
          f"output_width_mm={output_width_mm} token_thickness_mm={token_thickness_mm}")
    faces = depth_to_stl(depth, height_div_width, max_dim, alpha=alpha,
                         base_height=base_height, smooth_sigma=smooth_sigma,
                         invert=invert,
                         grid_cols=grid_cols, grid_rows=grid_rows,
                         mirror_bottom=mirror_bottom, edge_taper=edge_taper,
                         depth_contrast=depth_contrast,
                         normalize_tokens=normalize_tokens,
                         peak_clip=peak_clip,
                         mirror_flip=mirror_flip,
                         output_width_mm=output_width_mm,
                         emboss_map=emboss, emboss_depth=emboss_depth_mm,
                         emboss_invert=emboss_invert, emboss_smooth=emboss_smooth,
                         emboss_scale=emboss_scale, emboss_offset_x=emboss_offset_x,
                         emboss_offset_y=emboss_offset_y, ring_width_mm=ring_width_mm)

    # Scale Z to match requested token thickness in mm
    if token_thickness_mm > 0 and faces.shape[0] > 0:
        z_min = faces[:, :, 2].min()
        z_max = faces[:, :, 2].max()
        z_range = z_max - z_min
        if z_range > 0:
            z_scale = token_thickness_mm / z_range
            faces[:, :, 2] = z_min + (faces[:, :, 2] - z_min) * z_scale

    # Apply dome bump AFTER z-scaling: adds extra height at center
    if dome_type in ('cosine', 'gaussian') and dome_height_mm > 0:
        faces = apply_dome_to_faces(faces, dome_type, dome_height_mm,
                                    mirror_bottom=mirror_bottom)

    # Apply raised edge ring AFTER dome so it follows the dome contour
    if ring_width_mm > 0 and ring_height_mm > 0:
        faces = apply_ring_to_faces(faces, ring_width_mm, ring_height_mm,
                                    mirror_bottom=mirror_bottom)

    _t_save = _time.time()

    output_format = request.form.get("format", "stl")
    buf = io.BytesIO()
    if output_format == "3mf":
        write_3mf(buf, faces)
        mimetype = "application/vnd.ms-package.3dmanufacturing-3dmodel+xml"
        filename = "depth_model.3mf"
    elif output_format == "step":
        write_step(buf, faces)
        mimetype = "application/step"
        filename = "depth_model.step"
    else:
        write_binary_stl(buf, faces)
        mimetype = "application/octet-stream"
        filename = "depth_model.stl"
    buf.seek(0)
    _t_done = _time.time()
    print(f"[STL] depth={depth.shape} max_dim={max_dim} faces={faces.shape[0]:,} | "
          f"blend={_t_mesh-_t_start:.3f}s mesh={_t_save-_t_mesh:.3f}s save={_t_done-_t_save:.3f}s "
          f"total={_t_done-_t_start:.3f}s format={output_format}")
    return send_file(buf, mimetype=mimetype,
                     as_attachment=True, download_name=filename)


@app.route("/api/geometric_stl", methods=["POST"])
def geometric_stl():
    """Generate an STL for a geometric shape (circle) with smooth trig walls."""
    session_id = request.form.get("session_id", "default")
    touch_session(session_id)
    diameter_mm = float(request.form.get("diameter_mm", 38))
    thickness_mm = float(request.form.get("thickness_mm", 3))
    dome_type = request.form.get("dome_type", "off")
    dome_height_mm = float(request.form.get("dome_height", 0))
    ring_width_mm = float(request.form.get("ring_width", 0))
    ring_height_mm = float(request.form.get("ring_height", 0))
    mirror_bottom = request.form.get("mirror_bottom", "0") == "1"

    # Emboss params
    emboss_depth_mm = float(request.form.get("emboss_depth", 0))
    emboss_invert = request.form.get("emboss_invert", "0") == "1"
    emboss_smooth = float(request.form.get("emboss_smooth", 0))
    emboss_scale = float(request.form.get("emboss_scale", 100))
    emboss_offset_x = float(request.form.get("emboss_offset_x", 0))
    emboss_offset_y = float(request.form.get("emboss_offset_y", 0))

    grid_size = int(request.form.get("max_dimension", 1024))
    print(f"[Geometric STL] diameter={diameter_mm}mm thickness={thickness_mm}mm grid={grid_size} "
          f"dome={dome_type}/{dome_height_mm} ring={ring_width_mm}/{ring_height_mm} "
          f"mirror={mirror_bottom} emboss_depth={emboss_depth_mm}", flush=True)

    # Build emboss relief grid (same resolution as the disc mesh grid)
    emboss_relief = None
    with depth_store_lock:
        emboss = last_emboss.get(session_id)
    if emboss is not None and emboss_depth_mm > 0:
        emb = emboss.astype(np.float32)
        if emboss_invert:
            emb = emb.max() - emb
        e_min, e_max = emb.min(), emb.max()
        if e_max > e_min:
            emb = (emb - e_min) / (e_max - e_min)
        else:
            emb = np.zeros_like(emb)
        # Crop to non-zero content
        nz_mask = emb > 0.01
        nz_rows = np.where(nz_mask.any(axis=1))[0]
        nz_cols = np.where(nz_mask.any(axis=0))[0]
        if nz_rows.size > 0 and nz_cols.size > 0:
            emb = emb[nz_rows[0]:nz_rows[-1]+1, nz_cols[0]:nz_cols[-1]+1]
        if emboss_smooth > 0:
            ks = int(np.ceil(emboss_smooth * 3)) * 2 + 1
            emb = cv2.GaussianBlur(emb, (ks, ks), emboss_smooth)

        r = diameter_mm / 2.0
        inner_r = r - ring_width_mm if ring_width_mm > 0 else r

        # Scale emboss to fit inner area, preserving aspect ratio
        scale_f = emboss_scale / 100.0
        emb_h, emb_w = emb.shape
        fit_px = int(grid_size * inner_r * 2 / diameter_mm)  # inner area in grid pixels
        fit_scale = fit_px / max(emb_h, emb_w, 1) * scale_f
        scaled_w = max(int(emb_w * fit_scale), 1)
        scaled_h = max(int(emb_h * fit_scale), 1)
        emb_scaled = cv2.resize(emb, (scaled_w, scaled_h), interpolation=cv2.INTER_AREA)

        # Place centered on grid (with user offset)
        emboss_relief = np.zeros((grid_size, grid_size), dtype=np.float32)
        off_x_px = int(emboss_offset_x / 100.0 * fit_px)
        off_y_px = int(emboss_offset_y / 100.0 * fit_px)
        cx_px = grid_size // 2 + off_x_px
        cy_px = grid_size // 2 + off_y_px
        py0 = cy_px - scaled_h // 2
        px0 = cx_px - scaled_w // 2
        sy0, sx0 = max(0, -py0), max(0, -px0)
        dy0, dx0 = max(0, py0), max(0, px0)
        copy_h = min(scaled_h - sy0, grid_size - dy0)
        copy_w = min(scaled_w - sx0, grid_size - dx0)
        if copy_h > 0 and copy_w > 0:
            emboss_relief[dy0:dy0+copy_h, dx0:dx0+copy_w] = \
                emb_scaled[sy0:sy0+copy_h, sx0:sx0+copy_w]
        emboss_relief *= emboss_depth_mm

    if emboss_relief is not None:
        print(f"[Emboss] shape={emboss_relief.shape} "
              f"min={emboss_relief.min():.4f} max={emboss_relief.max():.4f} "
              f"nonzero={np.count_nonzero(emboss_relief):,}", flush=True)
    else:
        print("[Emboss] None — no emboss image uploaded", flush=True)

    faces = geometric_circle_stl(diameter_mm, thickness_mm,
                                  grid_size=grid_size,
                                  mirror_bottom=mirror_bottom,
                                  ring_width_mm=ring_width_mm,
                                  ring_height_mm=ring_height_mm,
                                  emboss_relief=emboss_relief)

    # Apply dome AFTER mesh generation. Ring is already built into the
    # relief grid (gives vertical walls from the grid mesh).
    if dome_type in ('cosine', 'gaussian') and dome_height_mm > 0:
        faces = apply_dome_to_faces(faces, dome_type, dome_height_mm,
                                    mirror_bottom=mirror_bottom)

    output_format = request.form.get("format", "stl")
    buf = io.BytesIO()
    if output_format == "3mf":
        write_3mf(buf, faces)
        mimetype = "application/vnd.ms-package.3dmanufacturing-3dmodel+xml"
        filename = "circle_token.3mf"
    elif output_format == "step":
        write_step(buf, faces)
        mimetype = "application/step"
        filename = "circle_token.step"
    else:
        write_binary_stl(buf, faces)
        mimetype = "application/octet-stream"
        filename = "circle_token.stl"
    file_size = buf.tell()
    buf.seek(0)
    print(f"[Geometric STL] faces={faces.shape[0]:,} size={file_size/1024:.0f}KB "
          f"format={output_format} "
          f"z_range={faces[:,:,2].min():.2f}-{faces[:,:,2].max():.2f}", flush=True)
    return send_file(buf, mimetype=mimetype,
                     as_attachment=True, download_name=filename)


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Depth Anything V2</title>
<style>
* { margin: 0; padding: 0; box-sizing: border-box; }
body {
  font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
  background: #0f172a; color: #e2e8f0; min-height: 100vh;
}
.nav {
  background: #1e293b; padding: 14px 24px;
  display: flex; align-items: center; gap: 12px;
  border-bottom: 1px solid #334155;
}
.nav h1 { font-size: 18px; color: #f1f5f9; font-weight: 700; }
.nav .badge { font-size: 11px; background: #818cf8; color: #0f172a; padding: 2px 8px; border-radius: 10px; font-weight: 600; }
.container { max-width: 1200px; margin: 0 auto; padding: 24px; }

/* Controls */
.controls {
  background: #1e293b; border-radius: 12px; padding: 20px;
  border: 1px solid #334155; margin-bottom: 20px;
  display: flex; flex-wrap: wrap; gap: 16px; align-items: end;
}
.control-group { display: flex; flex-direction: column; gap: 4px; }
.control-group label { font-size: 12px; color: #94a3b8; font-weight: 600; text-transform: uppercase; letter-spacing: 0.5px; }
.control-group select, .control-group input[type=number] {
  background: #0f172a; border: 1px solid #334155; border-radius: 8px;
  color: #e2e8f0; padding: 8px 12px; font-size: 14px; outline: none;
}
.control-group select:focus, .control-group input:focus { border-color: #818cf8; }

/* Drop zone */
.drop-zone {
  border: 2px dashed #334155; border-radius: 12px; padding: 40px;
  text-align: center; cursor: pointer; transition: all 0.2s;
  background: #1e293b;
}
.drop-zone:hover, .drop-zone.dragover { border-color: #818cf8; background: #1e293b99; }
.drop-zone p { color: #94a3b8; font-size: 15px; }
.drop-zone .big { font-size: 36px; margin-bottom: 8px; }
input[type=file] { display: none; }

/* Buttons */
.btn {
  background: #818cf8; color: #0f172a; border: none; border-radius: 8px;
  padding: 10px 20px; font-size: 14px; font-weight: 600; cursor: pointer;
  transition: background 0.2s;
}
.btn:hover { background: #a5b4fc; }
.btn:disabled { background: #475569; cursor: not-allowed; }
.btn-outline {
  background: transparent; border: 1px solid #334155; color: #e2e8f0;
  border-radius: 8px; padding: 8px 16px; font-size: 13px; cursor: pointer;
}
.btn-outline:hover { border-color: #818cf8; color: #818cf8; }

/* Results */
.results { display: none; margin-top: 20px; }
.results.show { display: block; }
.image-grid {
  display: grid; grid-template-columns: 1fr 1fr; gap: 16px;
}
@media (max-width: 768px) { .image-grid { grid-template-columns: 1fr; } }
.image-card {
  background: #1e293b; border-radius: 12px; border: 1px solid #334155;
  overflow: hidden;
}
.image-card .label {
  padding: 10px 16px; font-size: 13px; font-weight: 600; color: #94a3b8;
  border-bottom: 1px solid #334155;
  display: flex; justify-content: space-between; align-items: center;
}
.image-card img { width: 100%; display: block; }

/* Status */
.status {
  text-align: center; padding: 16px; font-size: 14px; color: #94a3b8;
}
.status.processing { color: #818cf8; }
.spinner {
  display: inline-block; width: 18px; height: 18px;
  border: 2px solid #334155; border-top-color: #818cf8;
  border-radius: 50%; animation: spin 0.8s linear infinite;
  vertical-align: middle; margin-right: 8px;
}
@keyframes spin { to { transform: rotate(360deg); } }

.info-bar {
  margin-top: 12px; padding: 12px 16px; background: #1e293b;
  border-radius: 8px; border: 1px solid #334155;
  font-size: 13px; color: #94a3b8;
  display: flex; gap: 24px; flex-wrap: wrap;
}
.info-bar span { white-space: nowrap; }
.outline-mode .depth-only { display: none; }
.outline-mode .outline-only-field { display: flex !important; }
.geometric-mode .depth-only { display: none; }
.geometric-mode .outline-only-field { display: flex !important; }
.geometric-mode .geo-hide { display: none !important; }

/* Tabs */
.tab-bar {
  display: flex; gap: 0; margin-bottom: 20px;
  border-bottom: 2px solid #334155;
}
.tab-btn {
  background: none; border: none; border-bottom: 2px solid transparent;
  margin-bottom: -2px; padding: 10px 20px; font-size: 14px; font-weight: 600;
  color: #64748b; cursor: pointer; transition: all 0.2s;
}
.tab-btn:hover { color: #94a3b8; }
.tab-btn.active { color: #818cf8; border-bottom-color: #818cf8; }
.tab-content { display: none; }
.tab-content.active { display: block; }
</style>
</head>
<body>

<div class="nav">
  <h1>Depth Anything V2</h1>
  <span class="badge">__DEVICE_LABEL__</span>
</div>

<div class="container">
  <!-- Tab bar -->
  <div class="tab-bar">
    <button class="tab-btn active" onclick="switchTab('token')">Token Maker</button>
    <button class="tab-btn" onclick="switchTab('uv')">UV Layer Separation</button>
    <button class="tab-btn" onclick="switchTab('depth')">Depth Map</button>
  </div>

  <!-- ==================== TAB: Token Maker ==================== -->
  <div class="tab-content active" id="tab-token">
  <div id="geoEntryBtn" style="display:none;"></div>

  <!-- Step 0: Upload Image for Token -->
  <div class="drop-zone" id="tokenDropZone" onclick="document.getElementById('tokenFileInput').click()" style="margin-bottom:16px;">
    <div class="big">&#128247;</div>
    <p>Upload your image to create a token</p>
    <p style="font-size:13px; margin-top:4px; color:#64748b;">Drop an image here or click to browse — background will be removed automatically</p>
    <input type="file" id="tokenFileInput" accept="image/*,.svg" style="display:none;">
  </div>

  <div style="text-align:center; margin-bottom:16px; color:#64748b; font-size:14px; font-weight:600; text-transform:uppercase; letter-spacing:1px;">— or —</div>

  <!-- Geometric Token Panel -->
  <div id="geoPanel" class="stl-panel" style="background:#1e293b; border-radius:12px; border:1px solid #334155; padding:20px;">
    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:12px;">
      <h3 style="font-size:15px; color:#f1f5f9;">Geometric Token</h3>
    </div>
    <div style="display:flex; flex-wrap:wrap; gap:16px; align-items:end;">
      <div class="control-group">
        <label>Shape</label>
        <select id="geoShape" style="background:#0f172a; border:1px solid #334155; border-radius:8px; color:#e2e8f0; padding:8px 12px; font-size:14px;">
          <option value="circle">Circle</option>
        </select>
      </div>
      <div class="control-group">
        <label>Diameter (mm)</label>
        <input type="number" id="geoDiameter" value="38" min="5" max="200" step="1" style="background:#0f172a; border:1px solid #334155; border-radius:8px; color:#e2e8f0; padding:8px 12px; font-size:14px; width:100px;">
      </div>
    </div>
  </div>

  </div><!-- /tab-token early close for shared workflow steps -->

  <!-- Shared workflow: visible regardless of active tab -->
  <div class="status" id="status"></div>

  <!-- Step 2: Remove Background -->
  <div id="step2" class="stl-panel" style="display:none; margin-top:16px; background:#1e293b; border-radius:12px; border:1px solid #334155; padding:20px;">
    <h3 style="font-size:15px; color:#f1f5f9; margin-bottom:12px;">Step 1: Remove Background</h3>
    <div style="display:flex; gap:12px; flex-wrap:wrap; align-items:center;">
      <button class="btn" id="removeBgBtn" onclick="removeBgPipeline()">Remove Background</button>
      <button class="btn" id="skipBgBtn" onclick="skipBgPipeline()" style="display:none; background:#818cf8;">Skip — Already Transparent</button>
      <button class="btn-outline" id="downloadBgBtn" onclick="downloadBgRemoved()" style="display:none;">Download BG-Removed Image</button>
    </div>
    <div id="bgPreview" style="display:none; margin-top:16px;">
      <div style="display:flex; gap:16px; justify-content:center; flex-wrap:wrap;">
        <div>
          <p style="font-size:12px; color:#94a3b8; margin-bottom:4px;">Original</p>
          <img id="origImg" style="max-height:300px; border-radius:8px; border:1px solid #334155;">
        </div>
        <div>
          <p style="font-size:12px; color:#94a3b8; margin-bottom:4px;">Background Removed</p>
          <img id="bgResultImg" style="max-height:300px; border-radius:8px; border:1px solid #334155; background:repeating-conic-gradient(#1a1a2e 0% 25%, #16213e 0% 50%) 50%/20px 20px;">
        </div>
      </div>
    </div>
    <div id="step2Next" style="display:none; margin-top:12px; border-top:1px solid #334155; padding-top:12px;">
      <button class="btn" onclick="openOutlinePreview()" style="background:#4ade80; color:#0f172a;">Next: Generate Outline</button>
    </div>
  </div>

  <!-- Step 2.5: Outline Preview & Smoothing Controls -->
  <div id="outlinePreviewStep" class="stl-panel" style="display:none; margin-top:16px; background:#1e293b; border-radius:12px; border:1px solid #334155; padding:20px;">
    <h3 style="font-size:15px; color:#f1f5f9; margin-bottom:12px;">Outline Smoothing</h3>
    <p style="font-size:12px; color:#94a3b8; margin-bottom:16px;">Adjust smoothing to preserve sharp corners or soften edges. Compare original vs smoothed outline.</p>

    <!-- Presets -->
    <div style="display:flex; gap:8px; margin-bottom:16px; flex-wrap:wrap;">
      <button class="btn-outline" onclick="applyOutlinePreset('sharp')" id="presetSharp">Sharp</button>
      <button class="btn-outline" onclick="applyOutlinePreset('medium')" id="presetMedium">Medium</button>
      <button class="btn-outline" onclick="applyOutlinePreset('smooth')" id="presetSmooth" style="border-color:#818cf8; color:#818cf8;">Smooth (default)</button>
      <button class="btn-outline" onclick="applyOutlinePreset('extra-smooth')" id="presetExtraSmooth">Extra Smooth</button>
    </div>

    <!-- Sliders -->
    <div style="display:flex; flex-wrap:wrap; gap:16px; margin-bottom:16px;">
      <div class="control-group" style="min-width:200px; flex:1;">
        <label>Corner Rounding (Chaikin): <span id="chaikinLabel">4</span></label>
        <input type="range" id="chaikinSlider" min="0" max="8" step="1" value="4" style="width:100%; accent-color:#818cf8;" oninput="document.getElementById('chaikinLabel').textContent=this.value; debouncePreview()">
        <div style="display:flex; justify-content:space-between; font-size:10px; color:#64748b;"><span>Sharp</span><span>Rounded</span></div>
      </div>
      <div class="control-group" style="min-width:200px; flex:1;">
        <label>Curve Smoothing: <span id="neighborLabel">8</span></label>
        <input type="range" id="neighborSlider" min="0" max="20" step="1" value="8" style="width:100%; accent-color:#818cf8;" oninput="document.getElementById('neighborLabel').textContent=this.value; debouncePreview()">
        <div style="display:flex; justify-content:space-between; font-size:10px; color:#64748b;"><span>Detailed</span><span>Smooth</span></div>
      </div>
      <div class="control-group" style="min-width:200px; flex:1;">
        <label>Edge Blur Passes: <span id="blurLabel">3</span></label>
        <input type="range" id="blurSlider" min="0" max="5" step="1" value="3" style="width:100%; accent-color:#818cf8;" oninput="document.getElementById('blurLabel').textContent=this.value; debouncePreview()">
        <div style="display:flex; justify-content:space-between; font-size:10px; color:#64748b;"><span>Crisp</span><span>Soft</span></div>
      </div>
      <div class="control-group" style="min-width:200px; flex:1;">
        <label>Simplification: <span id="epsilonLabel">0.001</span></label>
        <input type="range" id="epsilonSlider" min="0" max="0.01" step="0.0005" value="0.001" style="width:100%; accent-color:#818cf8;" oninput="document.getElementById('epsilonLabel').textContent=parseFloat(this.value).toFixed(4); debouncePreview()">
        <div style="display:flex; justify-content:space-between; font-size:10px; color:#64748b;"><span>All points</span><span>Simplified</span></div>
      </div>
    </div>

    <!-- Zoom controls -->
    <div style="display:flex; gap:8px; align-items:center; margin-bottom:8px; justify-content:center;">
      <button class="btn-outline" onclick="previewZoom(-1)" style="padding:4px 12px; font-size:16px;">-</button>
      <span id="previewZoomLabel" style="font-size:12px; color:#94a3b8; min-width:50px; text-align:center;">100%</span>
      <button class="btn-outline" onclick="previewZoom(1)" style="padding:4px 12px; font-size:16px;">+</button>
      <button class="btn-outline" onclick="previewZoomReset()" style="padding:4px 8px; font-size:11px;">Reset</button>
      <span style="font-size:11px; color:#64748b; margin-left:8px;">Scroll to zoom, drag to pan</span>
    </div>

    <!-- Side-by-side comparison -->
    <div style="display:flex; gap:16px; justify-content:center; flex-wrap:wrap; margin-bottom:16px;">
      <div style="flex:1; min-width:200px; text-align:center;">
        <p style="font-size:12px; color:#94a3b8; margin-bottom:4px; font-weight:600;">Original (Raw)</p>
        <div id="previewRawWrap" class="preview-viewport" style="overflow:hidden; height:350px; border-radius:8px; border:2px solid #f87171; background:repeating-conic-gradient(#1a1a2e 0% 25%, #16213e 0% 50%) 50%/20px 20px; cursor:grab; position:relative;">
          <img id="previewRaw" style="transform-origin:0 0; pointer-events:none; max-width:none;">
        </div>
      </div>
      <div style="flex:1; min-width:200px; text-align:center;">
        <p style="font-size:12px; color:#94a3b8; margin-bottom:4px; font-weight:600;">Smoothed (Preview)</p>
        <div id="previewSmoothedWrap" class="preview-viewport" style="overflow:hidden; height:350px; border-radius:8px; border:2px solid #4ade80; background:repeating-conic-gradient(#1a1a2e 0% 25%, #16213e 0% 50%) 50%/20px 20px; cursor:grab; position:relative;">
          <img id="previewSmoothed" style="transform-origin:0 0; pointer-events:none; max-width:none;">
          <div id="previewSpinner" style="display:none; position:absolute; top:50%; left:50%; transform:translate(-50%,-50%); z-index:2;"><span class="spinner"></span></div>
        </div>
      </div>
    </div>

    <div style="display:flex; gap:12px; border-top:1px solid #334155; padding-top:12px;">
      <button class="btn" onclick="acceptOutline()" style="background:#4ade80; color:#0f172a; flex:1;">Accept &amp; Continue to Mask Edit</button>
    </div>
  </div>

  <!-- Step 3: Outline + Mask Edit -->
  <div id="step3" class="stl-panel" style="display:none; margin-top:16px; background:#1e293b; border-radius:12px; border:1px solid #334155; padding:20px;">
    <h3 style="font-size:15px; color:#f1f5f9; margin-bottom:12px;">Step 2: Edit Mask</h3>
    <!-- Mask zoom controls -->
    <div style="display:flex; gap:8px; align-items:center; margin-bottom:8px; justify-content:center;">
      <button class="btn-outline" onclick="maskZoom(-1)" style="padding:4px 12px; font-size:16px;">-</button>
      <span id="maskZoomLabel" style="font-size:12px; color:#94a3b8; min-width:50px; text-align:center;">100%</span>
      <button class="btn-outline" onclick="maskZoom(1)" style="padding:4px 12px; font-size:16px;">+</button>
      <button class="btn-outline" onclick="maskZoomReset()" style="padding:4px 8px; font-size:11px;">Reset</button>
      <span style="font-size:11px; color:#64748b; margin-left:8px;">Scroll to zoom, drag to pan (hold Shift to pan while editing)</span>
    </div>
    <div id="maskViewport" style="overflow:hidden; height:400px; border-radius:8px; border:1px solid #334155; background:repeating-conic-gradient(#1a1a2e 0% 25%, #16213e 0% 50%) 50%/20px 20px; cursor:grab; position:relative; margin-bottom:16px;">
      <div id="maskInner" style="transform-origin:0 0; position:absolute; top:0; left:0; display:inline-block;">
        <img id="depthImg" style="display:block; max-height:400px;" onload="maskZoomReset()">
        <canvas id="paintCanvas" style="position:absolute; top:0; left:0; width:100%; height:100%; cursor:crosshair; display:none;"></canvas>
      </div>
    </div>
    <div id="paintPanel" style="margin-bottom:16px;">
      <div style="display:flex; flex-wrap:wrap; gap:16px; align-items:end;">
        <div class="control-group">
          <label>Brush</label>
          <select id="paintMode" style="background:#0f172a; border:1px solid #334155; border-radius:8px; color:#e2e8f0; padding:8px 12px; font-size:14px;">
            <option value="add">Add (fill)</option>
            <option value="subtract">Subtract (erase)</option>
          </select>
        </div>
        <div class="control-group">
          <label>Brush Size: <span id="brushSizeLabel">20</span>px</label>
          <input type="range" id="paintBrushSize" min="3" max="150" step="1" value="20" style="width:140px; accent-color:#818cf8;" oninput="document.getElementById('brushSizeLabel').textContent=this.value">
        </div>
        <button class="btn" onclick="togglePainting()" id="paintToggleBtn" style="background:#818cf8;">Start Editing</button>
        <button class="btn" onclick="applyPaint()" id="paintApplyBtn" style="background:#4ade80; color:#0f172a; display:none;">Apply</button>
        <button class="btn" onclick="clearPaint()" id="paintClearBtn" style="background:#f87171; color:#0f172a; display:none;">Clear</button>
        <button class="btn" onclick="undoPaint()" id="paintUndoBtn" style="background:#fbbf24; color:#0f172a; display:none;">Undo</button>
      </div>
      <p style="font-size:12px; color:#64748b; margin-top:8px;">Paint to add or remove areas from the mask. Green = add solid area, Red = erase/cut hole.</p>
    </div>
    <div class="info-bar" id="infoBar"></div>
    <div style="margin-top:10px;">
      <button class="btn-outline" onclick="downloadImage('depthImg', 'depth_map.png')" style="font-size:12px;">Download Depth Map Image</button>
    </div>
  </div>

  <!-- Step 4: STL Export (shown after outline is generated) -->
  <div class="results" id="results" style="display:none;">

    <!-- STL Export -->
    <div class="stl-panel" id="stlPanel" style="display:none; margin-top:16px; background:#1e293b; border-radius:12px; border:1px solid #334155; padding:20px;">
      <h3 style="font-size:15px; color:#f1f5f9; margin-bottom:12px;">Export as 3D Model (STL)</h3>
      <div style="display:flex; flex-wrap:wrap; gap:16px; align-items:end;">
        <div class="control-group outline-only-field" style="display:none;">
          <label>Token Thickness (mm)</label>
          <input type="number" id="stlTokenThickness" value="3" min="0.5" max="50" step="0.5" style="background:#0f172a; border:1px solid #334155; border-radius:8px; color:#e2e8f0; padding:8px 12px; font-size:14px; width:100px;">
        </div>
        <div class="control-group depth-only">
          <label>Feature Depth</label>
          <input type="number" id="stlRatio" value="0.05" min="0.005" max="5" step="0.005" style="background:#0f172a; border:1px solid #334155; border-radius:8px; color:#e2e8f0; padding:8px 12px; font-size:14px; width:100px;">
        </div>
        <div class="control-group depth-only">
          <label>Thickness</label>
          <input type="number" id="stlBase" value="0.5" min="0" max="20" step="0.01" style="background:#0f172a; border:1px solid #334155; border-radius:8px; color:#e2e8f0; padding:8px 12px; font-size:14px; width:100px;">
        </div>
        <div class="control-group depth-only">
          <label>Smoothing</label>
          <select id="stlSmooth" style="background:#0f172a; border:1px solid #334155; border-radius:8px; color:#e2e8f0; padding:8px 12px; font-size:14px;">
            <option value="0">None</option>
            <option value="1" selected>Light</option>
            <option value="2">Medium</option>
            <option value="4">Heavy</option>
          </select>
        </div>
        <div class="control-group">
          <label>Max Resolution (px)</label>
          <select id="stlMaxDim" style="background:#0f172a; border:1px solid #334155; border-radius:8px; color:#e2e8f0; padding:8px 12px; font-size:14px;">
            <option value="256">256 (fast, small file)</option>
            <option value="512">512 (balanced)</option>
            <option value="1024" selected>1024 (detailed)</option>
            <option value="2048">2048 (high detail)</option>
            <option value="4096">4096 (ultra, large file)</option>
          </select>
        </div>
        <div class="control-group depth-only">
          <label>Invert Depth</label>
          <select id="stlInvert" style="background:#0f172a; border:1px solid #334155; border-radius:8px; color:#e2e8f0; padding:8px 12px; font-size:14px;">
            <option value="0" selected>No (raised = closer)</option>
            <option value="1">Yes (raised = farther)</option>
          </select>
        </div>
        <div class="control-group">
          <label>Dome Shape</label>
          <select id="stlDomeType" style="background:#0f172a; border:1px solid #334155; border-radius:8px; color:#e2e8f0; padding:8px 12px; font-size:14px;">
            <option value="off">Off</option>
            <option value="cosine">Cosine (smooth dome)</option>
            <option value="gaussian">Gaussian (flat center)</option>
          </select>
        </div>
        <div class="control-group">
          <label>Dome Height (mm)</label>
          <input type="number" id="stlDomeHeight" value="1.0" min="0" max="20" step="0.1" style="background:#0f172a; border:1px solid #334155; border-radius:8px; color:#e2e8f0; padding:8px 12px; font-size:14px; width:70px;">
        </div>
        <div class="control-group">
          <label>Ring Width (mm)</label>
          <input type="number" id="stlRingWidth" value="0" min="0" max="10" step="0.1" style="background:#0f172a; border:1px solid #334155; border-radius:8px; color:#e2e8f0; padding:8px 12px; font-size:14px; width:70px;">
        </div>
        <div class="control-group">
          <label>Ring Height (mm)</label>
          <input type="number" id="stlRingHeight" value="0" min="0" max="5" step="0.05" style="background:#0f172a; border:1px solid #334155; border-radius:8px; color:#e2e8f0; padding:8px 12px; font-size:14px; width:70px;">
        </div>
        <div class="control-group">
          <label>Mirror Bottom</label>
          <select id="stlMirror" style="background:#0f172a; border:1px solid #334155; border-radius:8px; color:#e2e8f0; padding:8px 12px; font-size:14px;">
            <option value="0" selected>No (flat base)</option>
            <option value="1">Yes (same on both sides)</option>
          </select>
        </div>
        <div class="control-group depth-only">
          <label>Flip Bottom</label>
          <select id="stlMirrorFlip" style="background:#0f172a; border:1px solid #334155; border-radius:8px; color:#e2e8f0; padding:8px 12px; font-size:14px;">
            <option value="0" selected>No (same orientation)</option>
            <option value="1">Yes (readable from both sides)</option>
          </select>
        </div>
        <div class="control-group depth-only">
          <label>Edge Rounding</label>
          <select id="stlEdgeTaper" style="background:#0f172a; border:1px solid #334155; border-radius:8px; color:#e2e8f0; padding:8px 12px; font-size:14px;">
            <option value="0">Off</option>
            <option value="1" selected>Clean (vertical wall)</option>
            <option value="5">Slight round</option>
            <option value="10">Medium round</option>
            <option value="20">Wide round</option>
          </select>
        </div>
        <div class="control-group depth-only">
          <label>Depth Contrast</label>
          <select id="stlContrast" style="background:#0f172a; border:1px solid #334155; border-radius:8px; color:#e2e8f0; padding:8px 12px; font-size:14px;">
            <option value="0" selected>Off (smooth hills)</option>
            <option value="1">Light</option>
            <option value="2">Medium</option>
            <option value="3">Sharp</option>
            <option value="4">Very Sharp (stamp-like)</option>
          </select>
        </div>
        <div class="control-group depth-only">
          <label>Detail Blend: <span id="blendLabel">0%</span></label>
          <input type="range" id="stlDetailBlend" min="0" max="1" step="0.01" value="0" style="width:120px; accent-color:#818cf8;" oninput="document.getElementById('blendLabel').textContent=Math.round(this.value*100)+'%'">
        </div>
        <div class="control-group depth-only">
          <label>Peak Clip: <span id="clipLabel">100%</span></label>
          <input type="range" id="stlPeakClip" min="50" max="100" step="1" value="100" style="width:120px; accent-color:#818cf8;" oninput="document.getElementById('clipLabel').textContent=this.value+'%'">
        </div>
        <div class="control-group geo-hide">
          <label>Output Units</label>
          <select id="stlUnits" style="background:#0f172a; border:1px solid #334155; border-radius:8px; color:#e2e8f0; padding:8px 12px; font-size:14px;" onchange="document.getElementById('stlWidthMmGroup').style.display = this.value === 'mm' ? '' : 'none';">
            <option value="relative" selected>Relative (pixels)</option>
            <option value="mm">Millimeters (mm)</option>
          </select>
        </div>
        <div class="control-group geo-hide" id="stlWidthMmGroup" style="display:none;">
          <label>Output Width (mm)</label>
          <input type="number" id="stlWidthMm" value="50" min="1" max="1000" step="1" style="background:#0f172a; border:1px solid #334155; border-radius:8px; color:#e2e8f0; padding:8px 12px; font-size:14px; width:100px;">
        </div>
        <div class="control-group">
          <label>Format</label>
          <select id="stlFormat" style="background:#0f172a; border:1px solid #334155; border-radius:8px; color:#e2e8f0; padding:8px 12px; font-size:14px;">
            <option value="3mf" selected>3MF (compact)</option>
            <option value="stl">STL (universal)</option>
            <option value="step">STEP (CAD editable)</option>
          </select>
        </div>
      </div>

      <!-- Emboss Image Section -->
      <div style="margin-top:16px; border-top:1px solid #334155; padding-top:16px;">
        <h4 style="font-size:14px; color:#94a3b8; margin-bottom:10px;">Surface Emboss (optional)</h4>
        <div style="display:flex; gap:12px; align-items:center; flex-wrap:wrap;">
          <div class="control-group">
            <label>Mode</label>
            <select id="embossMode" style="background:#0f172a; border:1px solid #334155; border-radius:8px; color:#e2e8f0; padding:8px 12px; font-size:14px;">
              <option value="depth" selected>Depth AI (3D relief)</option>
              <option value="brightness">Brightness (flat)</option>
            </select>
          </div>
          <input type="file" id="embossFile" accept="image/*" style="display:none;" onchange="uploadEmboss()">
          <button class="btn" onclick="document.getElementById('embossFile').click()" style="background:#818cf8;">Upload Emboss Image</button>
          <button class="btn-outline" id="clearEmbossBtn" onclick="clearEmboss()" style="display:none;">Clear</button>
          <img id="embossPreview" style="display:none; max-height:60px; border-radius:4px; border:1px solid #334155;">
        </div>
        <div id="embossControls" style="display:none; margin-top:12px; flex-wrap:wrap; gap:16px; align-items:end;">
          <div class="control-group">
            <label>Emboss Depth (mm)</label>
            <input type="number" id="embossDepth" value="0.3" min="0" max="5" step="0.05" style="background:#0f172a; border:1px solid #334155; border-radius:8px; color:#e2e8f0; padding:8px 12px; font-size:14px; width:70px;">
          </div>
          <div class="control-group">
            <label>Scale (%)</label>
            <input type="range" id="embossScale" min="10" max="200" value="100" step="1" style="width:120px;" oninput="updateEmbossPos()">
            <span id="embossScaleVal" style="font-size:12px; color:#94a3b8;">100%</span>
          </div>
          <div class="control-group">
            <label>Invert</label>
            <select id="embossInvert" style="background:#0f172a; border:1px solid #334155; border-radius:8px; color:#e2e8f0; padding:8px 12px; font-size:14px;">
              <option value="0" selected>No (light=raised)</option>
              <option value="1">Yes (dark=raised)</option>
            </select>
          </div>
          <div class="control-group">
            <label>Smoothing</label>
            <select id="embossSmooth" style="background:#0f172a; border:1px solid #334155; border-radius:8px; color:#e2e8f0; padding:8px 12px; font-size:14px;">
              <option value="0" selected>None</option>
              <option value="1">Light</option>
              <option value="2">Medium</option>
              <option value="4">Heavy</option>
            </select>
          </div>
        </div>
        <!-- Emboss positioning canvas -->
        <div id="embossPosPanel" style="display:none; margin-top:12px; text-align:center;">
          <p style="font-size:12px; color:#94a3b8; margin-bottom:4px;">Drag to position emboss on token</p>
          <div id="embossPosContainer" style="position:relative; display:inline-block; border:1px solid #334155; border-radius:8px; overflow:hidden; cursor:grab; background:#0f172a;">
            <canvas id="embossPosCanvas" width="300" height="300"></canvas>
          </div>
          <div style="margin-top:4px;">
            <button class="btn-outline" onclick="resetEmbossPos()" style="font-size:12px; padding:4px 12px;">Reset Position</button>
          </div>
          <input type="hidden" id="embossOffsetX" value="0">
          <input type="hidden" id="embossOffsetY" value="0">
        </div>
      </div>

      <p style="font-size:12px; color:#64748b; margin-top:10px;">Detail Blend mixes the original image's brightness into the depth map for sharper surface detail.</p>

      <!-- Presets -->
      <div style="margin-top:14px; display:flex; flex-wrap:wrap; gap:10px; align-items:end; border-top:1px solid #334155; padding-top:14px;">
        <div class="control-group">
          <label>Presets</label>
          <select id="presetSelect" style="background:#0f172a; border:1px solid #334155; border-radius:8px; color:#e2e8f0; padding:8px 12px; font-size:14px; min-width:160px;">
            <option value="">-- select --</option>
          </select>
        </div>
        <button class="btn-outline" onclick="loadPreset()">Load</button>
        <button class="btn-outline" onclick="deletePreset()">Delete</button>
        <div style="border-left:1px solid #334155; height:32px; margin:0 4px;"></div>
        <div class="control-group">
          <label>Save As</label>
          <input type="text" id="presetName" placeholder="My Token Settings" style="background:#0f172a; border:1px solid #334155; border-radius:8px; color:#e2e8f0; padding:8px 12px; font-size:14px; width:180px;">
        </div>
        <button class="btn-outline" onclick="savePreset()">Save</button>
      </div>

      <!-- Generate button -->
      <div style="margin-top:16px; border-top:1px solid #334155; padding-top:16px; display:flex; gap:12px;">
        <button class="btn" id="stlBtn" onclick="downloadSTL()" style="flex:1; padding:12px; font-size:16px;">Generate</button>
        <button class="btn" id="svgBtn" onclick="downloadSVG()" style="padding:12px 20px; font-size:14px; background:#4ade80; color:#0f172a; display:none;">SVG Outline</button>
        <button class="btn" id="stepBtn" onclick="downloadSTEPOutline()" style="padding:12px 20px; font-size:14px; background:#fbbf24; color:#0f172a; display:none;">STEP Outline</button>
        <div id="stepSimplifyGroup" style="display:none; align-items:center; gap:6px;">
          <label style="white-space:nowrap; font-size:11px;">Detail: <span id="stepSimplifyLabel">0.001</span></label>
          <input type="range" id="stepSimplify" min="0" max="0.02" step="0.001" value="0.001" style="width:100px; accent-color:#fbbf24;" oninput="document.getElementById('stepSimplifyLabel').textContent=parseFloat(this.value).toFixed(3)">
          <span style="font-size:10px; color:#64748b;">Low = more detail, High = smaller file</span>
        </div>
      </div>
    </div>
  </div>

  <!-- ==================== TAB: UV Layer Separation ==================== -->
  <div class="tab-content" id="tab-uv">
  <div class="stl-panel" style="background:#1e293b; border-radius:12px; border:1px solid #334155; padding:20px;">
    <h3 style="font-size:15px; color:#f1f5f9; margin-bottom:12px;">UV Print Layer Separation</h3>
    <div style="display:flex; flex-wrap:wrap; gap:16px; align-items:end;">
      <div class="control-group">
        <label>Image</label>
        <button class="btn-outline" onclick="document.getElementById('uvFileInput').click()" id="uvFileLabel">Select image...</button>
        <input type="file" id="uvFileInput" accept="image/*" style="display:none;" onchange="uvFileSelected(this)">
      </div>
      <div class="control-group">
        <label>Layers</label>
        <input type="number" id="uvNumLayers" value="5" min="2" max="12" step="1" style="background:#0f172a; border:1px solid #334155; border-radius:8px; color:#e2e8f0; padding:8px 12px; font-size:14px; width:60px;">
      </div>
      <div class="control-group">
        <label>Mode</label>
        <select id="uvMode" style="background:#0f172a; border:1px solid #334155; border-radius:8px; color:#e2e8f0; padding:8px 12px; font-size:14px;">
          <option value="brightness">Brightness (pyramid layers)</option>
          <option value="color_regions">Color Regions (similar colors grouped)</option>
        </select>
      </div>
      <div class="control-group">
        <label>Tallest</label>
        <select id="uvDarkHigh" style="background:#0f172a; border:1px solid #334155; border-radius:8px; color:#e2e8f0; padding:8px 12px; font-size:14px;">
          <option value="1">Dark areas (dark = most layers)</option>
          <option value="0">Bright areas (bright = most layers)</option>
        </select>
      </div>
      <div class="control-group">
        <label>Enhance Contrast</label>
        <select id="uvEnhance" style="background:#0f172a; border:1px solid #334155; border-radius:8px; color:#e2e8f0; padding:8px 12px; font-size:14px;">
          <option value="0">Off</option>
          <option value="1">On (stretch low-contrast images)</option>
        </select>
      </div>
      <div class="control-group">
        <label>Top Layer</label>
        <select id="uvIsolateCenter" style="background:#0f172a; border:1px solid #334155; border-radius:8px; color:#e2e8f0; padding:8px 12px; font-size:14px;" onchange="uvTopModeChanged()">
          <option value="0">All matching pixels</option>
          <option value="click">Click to select</option>
        </select>
      </div>
      <button class="btn" onclick="separateLayers()">Download Layers</button>
    </div>
    <!-- Click preview for top layer selection -->
    <div id="uvClickPanel" style="display:none; margin-top:12px; text-align:center;">
      <p style="font-size:13px; color:#94a3b8; margin-bottom:8px;">Click on the feature you want as the top layer:</p>
      <div style="position:relative; display:inline-block;">
        <img id="uvPreviewImg" style="max-height:300px; border-radius:8px; border:1px solid #334155; cursor:crosshair;">
        <div id="uvClickMarker" style="display:none; position:absolute; width:20px; height:20px; border:2px solid #f59e0b; border-radius:50%; transform:translate(-50%,-50%); pointer-events:none;"></div>
      </div>
      <p id="uvClickStatus" style="font-size:12px; color:#64748b; margin-top:6px;">No point selected</p>
    </div>
    <p style="font-size:12px; color:#64748b; margin-top:10px;">Pyramid mode: Layer 1 = full token (base), each layer above is a smaller subset. Click to select lets you pick exactly which feature is the top layer.</p>
  </div>
  </div><!-- /tab-uv -->

  <!-- ==================== TAB: Depth Map ==================== -->
  <div class="tab-content" id="tab-depth">
  <div class="controls" id="advancedControls" style="">
    <div class="control-group">
      <label>Model</label>
      <select id="model">
        <option value="vits">Small (fast)</option>
        <option value="vitb">Base (balanced)</option>
        <option value="vitl">Large (best quality)</option>
      </select>
    </div>
    <div class="control-group">
      <label>Colormap</label>
      <select id="colormap">
        <option value="Spectral_r">Spectral</option>
        <option value="inferno">Inferno</option>
        <option value="magma">Magma</option>
        <option value="viridis">Viridis</option>
        <option value="plasma">Plasma</option>
        <option value="turbo">Turbo</option>
        <option value="gray">Grayscale</option>
      </select>
    </div>
    <div class="control-group">
      <label>Input Size</label>
      <select id="input_size">
        <option value="308">Low (fast)</option>
        <option value="518" selected>Medium</option>
        <option value="784">High</option>
        <option value="1022">Max (slow)</option>
      </select>
    </div>
    <div class="control-group">
      <label>Flatten Gradients</label>
      <select id="flatten">
        <option value="0">Off</option>
        <option value="1">Light</option>
        <option value="2">Medium</option>
        <option value="3">Heavy</option>
      </select>
    </div>
    <div class="control-group">
      <label>Equalize Brightness</label>
      <select id="equalize">
        <option value="0">Off</option>
        <option value="1" selected>On</option>
      </select>
    </div>
    <button class="btn" id="runBtn" onclick="runInference()">Generate Depth Map</button>
  </div>

  <div class="drop-zone" id="dropZone" onclick="document.getElementById('fileInput').click()">
    <div class="big">&#128247;</div>
    <p>Upload your image to generate a depth map</p>
    <p style="font-size:13px; margin-top:8px;">Drop an image here or click to browse</p>
    <p style="font-size:12px; color:#64748b; margin-top:12px;">Or use the <a href="#" onclick="event.stopPropagation(); switchTab('token');" style="color:#818cf8; text-decoration:none;">Token Maker</a> tab to create a geometric token</p>
    <input type="file" id="fileInput" accept="image/*,.svg">
  </div>
  </div><!-- /tab-depth -->
</div>

<script>
let selectedFile = null;
const BASE = window.location.pathname.replace(/\/$/, '');
const sessionId = Math.random().toString(36).slice(2);
let isGeometricMode = true; // Token Maker is the default tab

// --- Tab switching ---
function switchTab(name) {
  document.querySelectorAll('.tab-content').forEach(el => el.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(el => el.classList.remove('active'));
  document.getElementById('tab-' + name).classList.add('active');
  // Highlight the clicked tab button
  document.querySelectorAll('.tab-btn').forEach(el => {
    if (el.textContent.toLowerCase().includes(name === 'token' ? 'token' : name === 'uv' ? 'uv' : 'depth')) {
      el.classList.add('active');
    }
  });
  // Set geometric mode state
  if (name === 'token') {
    isGeometricMode = true;
    enterGeometricMode();
  } else {
    isGeometricMode = false;
    // Hide shared workflow panels when leaving Token Maker,
    // but only if not actively processing
    const statusEl = document.getElementById('status');
    const isProcessing = statusEl.classList.contains('processing');
    if (!isProcessing) {
      const stlPanel = document.getElementById('stlPanel');
      if (stlPanel) stlPanel.style.display = 'none';
      const resultsEl = document.getElementById('results');
      if (resultsEl) { resultsEl.style.display = 'none'; resultsEl.classList.remove('show'); }
      document.getElementById('step2').style.display = 'none';
      document.getElementById('step3').style.display = 'none';
      statusEl.textContent = '';
    }
  }
}

function enterGeometricMode() {
  isGeometricMode = true;
  document.getElementById('geoPanel').style.display = '';
  document.getElementById('svgBtn').style.display = 'none';
  document.getElementById('stepBtn').style.display = 'none';
  // Show STL panel with geometric-mode class
  const stlPanel = document.getElementById('stlPanel');
  if (stlPanel) {
    stlPanel.style.display = '';
    stlPanel.classList.add('geometric-mode');
    stlPanel.classList.add('outline-mode');
  }
  const resultsEl = document.getElementById('results');
  if (resultsEl) {
    resultsEl.style.display = '';
    resultsEl.classList.add('show');
  }
  document.getElementById('status').textContent = 'Configure your geometric token and generate the file.';
}

function exitGeometricMode() {
  // Switch to depth map tab
  switchTab('depth');
}

// --- Drop Zones ---
const dropZone = document.getElementById('dropZone');
const fileInput = document.getElementById('fileInput');

// Token Maker drop zone — shares the same selectFile pipeline
const tokenDropZone = document.getElementById('tokenDropZone');
const tokenFileInput = document.getElementById('tokenFileInput');

['dragenter','dragover'].forEach(e => tokenDropZone.addEventListener(e, ev => { ev.preventDefault(); tokenDropZone.classList.add('dragover'); }));
['dragleave','drop'].forEach(e => tokenDropZone.addEventListener(e, ev => { ev.preventDefault(); tokenDropZone.classList.remove('dragover'); }));
tokenDropZone.addEventListener('drop', ev => {
  const f = ev.dataTransfer.files[0];
  if (f && f.type.startsWith('image/')) selectFile(f);
});
tokenFileInput.addEventListener('change', () => {
  if (tokenFileInput.files[0]) selectFile(tokenFileInput.files[0]);
});

['dragenter','dragover'].forEach(e => dropZone.addEventListener(e, ev => { ev.preventDefault(); dropZone.classList.add('dragover'); }));
['dragleave','drop'].forEach(e => dropZone.addEventListener(e, ev => { ev.preventDefault(); dropZone.classList.remove('dragover'); }));

dropZone.addEventListener('drop', ev => {
  const f = ev.dataTransfer.files[0];
  if (f && f.type.startsWith('image/')) selectFile(f);
});

fileInput.addEventListener('change', () => {
  if (fileInput.files[0]) selectFile(fileInput.files[0]);
});

function selectFile(f) {
  selectedFile = f;
  const url = URL.createObjectURL(f);
  document.getElementById('origImg').src = url;

  // Check which tab is active
  const depthTabActive = document.getElementById('tab-depth').classList.contains('active');

  if (depthTabActive) {
    // Depth Map tab: skip BG removal, go straight to depth inference
    document.getElementById('step2').style.display = 'none';
    document.getElementById('step3').style.display = 'none';
    document.getElementById('results').style.display = 'none';
    document.getElementById('advancedControls').style.display = '';
    document.getElementById('status').textContent = f.name + ' selected — click Generate Depth Map';
    return;
  }

  // Token Maker tab: show BG removal pipeline
  document.getElementById('step2').style.display = 'block';
  document.getElementById('bgPreview').style.display = 'none';
  document.getElementById('step2Next').style.display = 'none';
  document.getElementById('downloadBgBtn').style.display = 'none';
  document.getElementById('skipBgBtn').style.display = 'none';
  document.getElementById('step3').style.display = 'none';
  document.getElementById('results').style.display = 'none';

  // Check if image has transparency — if so, offer to skip BG removal
  const img = new Image();
  img.onload = () => {
    const c = document.createElement('canvas');
    c.width = Math.min(img.width, 256);
    c.height = Math.min(img.height, 256);
    const ctx = c.getContext('2d');
    ctx.drawImage(img, 0, 0, c.width, c.height);
    const data = ctx.getImageData(0, 0, c.width, c.height).data;
    let hasTransparency = false;
    for (let i = 3; i < data.length; i += 16) { // sample every 4th pixel
      if (data[i] < 250) { hasTransparency = true; break; }
    }
    if (hasTransparency) {
      document.getElementById('skipBgBtn').style.display = '';
      document.getElementById('status').textContent = f.name + ' — has transparency. Skip BG removal or re-process.';
    } else {
      document.getElementById('status').textContent = f.name + ' selected — click Remove Background to continue';
    }
  };
  img.src = url;
}

// --- Step 2: Remove Background ---
let bgRemovedDataUri = null;

async function removeBgPipeline() {
  if (!selectedFile) return;
  const statusEl = document.getElementById('status');
  const btn = document.getElementById('removeBgBtn');
  btn.disabled = true;
  statusEl.className = 'status processing';
  statusEl.innerHTML = '<span class="spinner"></span> Removing background...';

  const fd = new FormData();
  fd.append('image', selectedFile);
  fd.append('session_id', sessionId);

  try {
    const r = await fetch(BASE + '/api/remove_bg', { method: 'POST', body: fd });
    const data = await r.json();
    if (data.error) {
      statusEl.className = 'status';
      statusEl.textContent = 'Error: ' + data.error;
      btn.disabled = false;
      return;
    }
    bgRemovedDataUri = data.bg_removed;
    document.getElementById('bgResultImg').src = data.bg_removed;
    document.getElementById('bgPreview').style.display = 'block';
    document.getElementById('downloadBgBtn').style.display = '';
    document.getElementById('step2Next').style.display = 'block';
    statusEl.className = 'status';
    statusEl.textContent = `Background removed (${data.width} x ${data.height}, ${data.method})`;
  } catch (e) {
    statusEl.className = 'status';
    statusEl.textContent = 'Error: ' + e.message;
  }
  btn.disabled = false;
}

function downloadBgRemoved() {
  if (!bgRemovedDataUri) return;
  const a = document.createElement('a');
  a.href = bgRemovedDataUri;
  const baseName = selectedFile ? selectedFile.name.replace(/\.[^.]+$/, '') : 'image';
  a.download = baseName + '_no_bg.png';
  a.click();
}

// --- Outline preview state ---
let outlinePreviewSource = 'stored'; // 'stored' or 'file'
let previewDebounceTimer = null;
let rawOutlineLoaded = false; // track whether raw image is already displayed

const OUTLINE_PRESETS = {
  'sharp':        { chaikin: 0, neighbor: 0, blur: 0, epsilon: 0 },
  'medium':       { chaikin: 2, neighbor: 4, blur: 1, epsilon: 0.0005 },
  'smooth':       { chaikin: 4, neighbor: 8, blur: 3, epsilon: 0.001 },
  'extra-smooth': { chaikin: 6, neighbor: 16, blur: 5, epsilon: 0.003 },
};

function applyOutlinePreset(name) {
  const p = OUTLINE_PRESETS[name];
  if (!p) return;
  document.getElementById('chaikinSlider').value = p.chaikin;
  document.getElementById('chaikinLabel').textContent = p.chaikin;
  document.getElementById('neighborSlider').value = p.neighbor;
  document.getElementById('neighborLabel').textContent = p.neighbor;
  document.getElementById('blurSlider').value = p.blur;
  document.getElementById('blurLabel').textContent = p.blur;
  document.getElementById('epsilonSlider').value = p.epsilon;
  document.getElementById('epsilonLabel').textContent = p.epsilon.toFixed(4);
  // Highlight active preset
  ['Sharp','Medium','Smooth','ExtraSmooth'].forEach(n => {
    document.getElementById('preset'+n).style.borderColor = '#334155';
    document.getElementById('preset'+n).style.color = '#e2e8f0';
  });
  const btnMap = {'sharp':'Sharp','medium':'Medium','smooth':'Smooth','extra-smooth':'ExtraSmooth'};
  document.getElementById('preset'+btnMap[name]).style.borderColor = '#818cf8';
  document.getElementById('preset'+btnMap[name]).style.color = '#818cf8';
  fetchOutlinePreview();
}

function debouncePreview() {
  // Clear active preset highlight when manually adjusting
  ['Sharp','Medium','Smooth','ExtraSmooth'].forEach(n => {
    document.getElementById('preset'+n).style.borderColor = '#334155';
    document.getElementById('preset'+n).style.color = '#e2e8f0';
  });
  if (previewDebounceTimer) clearTimeout(previewDebounceTimer);
  previewDebounceTimer = setTimeout(fetchOutlinePreview, 300);
}

async function fetchOutlinePreview() {
  const spinner = document.getElementById('previewSpinner');
  spinner.style.display = '';
  const fd = new FormData();
  fd.append('session_id', sessionId);
  fd.append('chaikin', document.getElementById('chaikinSlider').value);
  fd.append('neighbor', document.getElementById('neighborSlider').value);
  fd.append('blur', document.getElementById('blurSlider').value);
  fd.append('epsilon', document.getElementById('epsilonSlider').value);
  // Only request raw outline on first call (it never changes)
  fd.append('include_raw', rawOutlineLoaded ? '0' : '1');
  if (outlinePreviewSource === 'stored') {
    fd.append('use_stored', '1');
  } else if (selectedFile && !rawOutlineLoaded) {
    // Only send file on first call; after that the server has it cached
    fd.append('image', selectedFile);
  }
  try {
    const r = await fetch(BASE + '/api/outline_preview', { method: 'POST', body: fd });
    const data = await r.json();
    if (data.error) {
      document.getElementById('status').textContent = 'Error: ' + data.error;
      spinner.style.display = 'none';
      return;
    }
    if (data.raw_outline) {
      document.getElementById('previewRaw').src = data.raw_outline;
      rawOutlineLoaded = true;
    }
    document.getElementById('previewSmoothed').src = data.smoothed_outline;
    spinner.style.display = 'none';
  } catch (e) {
    document.getElementById('status').textContent = 'Error: ' + e.message;
    spinner.style.display = 'none';
  }
}

// Open the outline preview step (from BG removal "Next" button)
async function openOutlinePreview() {
  outlinePreviewSource = 'stored';
  rawOutlineLoaded = false;
  previewZoomReset();
  document.getElementById('outlinePreviewStep').style.display = 'block';
  // Reset to smooth (default) preset
  applyOutlinePreset('smooth');
  const statusEl = document.getElementById('status');
  statusEl.className = 'status processing';
  statusEl.innerHTML = '<span class="spinner"></span> Generating outline preview...';
  await fetchOutlinePreview();
  statusEl.className = 'status';
  statusEl.textContent = 'Adjust smoothing and compare, then accept to continue.';
}

// Accept outline and proceed to mask edit
async function acceptOutline() {
  const statusEl = document.getElementById('status');
  statusEl.className = 'status processing';
  statusEl.innerHTML = '<span class="spinner"></span> Applying outline...';

  document.getElementById('colormap').value = 'gray';
  const fd = new FormData();
  fd.append('session_id', sessionId);
  fd.append('chaikin', document.getElementById('chaikinSlider').value);
  fd.append('neighbor', document.getElementById('neighborSlider').value);
  fd.append('blur', document.getElementById('blurSlider').value);
  fd.append('epsilon', document.getElementById('epsilonSlider').value);

  try {
    const r = await fetch(BASE + '/api/outline_accept', { method: 'POST', body: fd });
    const data = await r.json();
    if (data.error) {
      statusEl.className = 'status';
      statusEl.textContent = 'Error: ' + data.error;
      return;
    }
    document.getElementById('depthImg').src = data.depth_colored;
    document.getElementById('infoBar').innerHTML =
      `<span><b>Size:</b> ${data.width} × ${data.height}</span>` +
      `<span><b>Mode:</b> Outline (blank token)</span>`;
    isGeometricMode = false;
    document.getElementById('step3').style.display = 'block';
    document.getElementById('results').style.display = 'block';
    document.getElementById('stlPanel').style.display = 'block';
    document.getElementById('stlPanel').classList.add('outline-mode');
    document.getElementById('stlPanel').classList.remove('geometric-mode');
    document.getElementById('stlUnits').value = 'mm';
    document.getElementById('stlWidthMmGroup').style.display = '';
    document.getElementById('stlFormat').value = 'stl';
    statusEl.className = 'status';
    statusEl.textContent = 'Outline accepted — edit the mask or export';
    document.getElementById('svgBtn').style.display = '';
    document.getElementById('stepBtn').style.display = '';
    document.getElementById('stepSimplifyGroup').style.display = 'flex';
    // Collapse preview panel
    document.getElementById('outlinePreviewStep').style.display = 'none';
  } catch (e) {
    statusEl.className = 'status';
    statusEl.textContent = 'Error: ' + e.message;
  }
}

// --- Skip BG: send transparent image directly to outline preview ---
async function skipBgPipeline() {
  if (!selectedFile) return;
  outlinePreviewSource = 'file';
  rawOutlineLoaded = false;
  document.getElementById('outlinePreviewStep').style.display = 'block';
  applyOutlinePreset('smooth');
  const statusEl = document.getElementById('status');
  statusEl.className = 'status processing';
  statusEl.innerHTML = '<span class="spinner"></span> Generating outline preview...';
  await fetchOutlinePreview();
  statusEl.className = 'status';
  statusEl.textContent = 'Adjust smoothing and compare, then accept to continue.';
}

// --- Step 3: Generate Outline from stored BG-removed image (legacy, now routes through preview) ---
async function generateOutlinePipeline() {
  await openOutlinePreview();
}

// --- Preview zoom & pan (synced between both images) ---
let pvZoom = 1, pvPanX = 0, pvPanY = 0;
let pvDragging = false, pvDragStartX = 0, pvDragStartY = 0, pvPanStartX = 0, pvPanStartY = 0;

function pvApplyTransform() {
  const t = `translate(${pvPanX}px, ${pvPanY}px) scale(${pvZoom})`;
  document.getElementById('previewRaw').style.transform = t;
  document.getElementById('previewSmoothed').style.transform = t;
  document.getElementById('previewZoomLabel').textContent = Math.round(pvZoom * 100) + '%';
}

function previewZoom(dir) {
  const steps = [0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 8];
  let idx = steps.indexOf(pvZoom);
  if (idx === -1) idx = steps.findIndex(s => s >= pvZoom);
  idx = Math.max(0, Math.min(steps.length - 1, idx + dir));
  pvZoom = steps[idx];
  pvApplyTransform();
}

function previewZoomReset() {
  pvZoom = 1; pvPanX = 0; pvPanY = 0;
  pvApplyTransform();
}

function pvHandleWheel(e) {
  e.preventDefault();
  const rect = e.currentTarget.getBoundingClientRect();
  const mx = e.clientX - rect.left;
  const my = e.clientY - rect.top;
  const oldZoom = pvZoom;
  const factor = e.deltaY < 0 ? 1.15 : 1 / 1.15;
  pvZoom = Math.max(0.25, Math.min(10, pvZoom * factor));
  // Zoom toward cursor position
  pvPanX = mx - (mx - pvPanX) * (pvZoom / oldZoom);
  pvPanY = my - (my - pvPanY) * (pvZoom / oldZoom);
  pvApplyTransform();
}

function pvHandleMouseDown(e) {
  if (e.button !== 0) return;
  pvDragging = true;
  pvDragStartX = e.clientX;
  pvDragStartY = e.clientY;
  pvPanStartX = pvPanX;
  pvPanStartY = pvPanY;
  e.currentTarget.style.cursor = 'grabbing';
}

function pvHandleMouseMove(e) {
  if (!pvDragging) return;
  pvPanX = pvPanStartX + (e.clientX - pvDragStartX);
  pvPanY = pvPanStartY + (e.clientY - pvDragStartY);
  pvApplyTransform();
}

function pvHandleMouseUp(e) {
  pvDragging = false;
  document.querySelectorAll('.preview-viewport').forEach(el => el.style.cursor = 'grab');
}

// Touch support for mobile
let pvTouchDist = 0, pvTouchZoomStart = 1;
function pvGetTouchDist(touches) {
  const dx = touches[0].clientX - touches[1].clientX;
  const dy = touches[0].clientY - touches[1].clientY;
  return Math.sqrt(dx*dx + dy*dy);
}

function pvHandleTouchStart(e) {
  if (e.touches.length === 1) {
    pvDragging = true;
    pvDragStartX = e.touches[0].clientX;
    pvDragStartY = e.touches[0].clientY;
    pvPanStartX = pvPanX;
    pvPanStartY = pvPanY;
  } else if (e.touches.length === 2) {
    e.preventDefault();
    pvDragging = false;
    pvTouchDist = pvGetTouchDist(e.touches);
    pvTouchZoomStart = pvZoom;
  }
}

function pvHandleTouchMove(e) {
  if (e.touches.length === 1 && pvDragging) {
    e.preventDefault();
    pvPanX = pvPanStartX + (e.touches[0].clientX - pvDragStartX);
    pvPanY = pvPanStartY + (e.touches[0].clientY - pvDragStartY);
    pvApplyTransform();
  } else if (e.touches.length === 2) {
    e.preventDefault();
    const dist = pvGetTouchDist(e.touches);
    pvZoom = Math.max(0.25, Math.min(10, pvTouchZoomStart * (dist / pvTouchDist)));
    pvApplyTransform();
  }
}

function pvHandleTouchEnd(e) {
  pvDragging = false;
}

// Attach events to both viewports
document.addEventListener('DOMContentLoaded', () => {
  document.querySelectorAll('.preview-viewport').forEach(vp => {
    vp.addEventListener('wheel', pvHandleWheel, { passive: false });
    vp.addEventListener('mousedown', pvHandleMouseDown);
    vp.addEventListener('mousemove', pvHandleMouseMove);
    vp.addEventListener('mouseup', pvHandleMouseUp);
    vp.addEventListener('mouseleave', pvHandleMouseUp);
    vp.addEventListener('touchstart', pvHandleTouchStart, { passive: false });
    vp.addEventListener('touchmove', pvHandleTouchMove, { passive: false });
    vp.addEventListener('touchend', pvHandleTouchEnd);
  });
});

// --- Advanced mode toggle ---
function toggleAdvanced() {
  const panel = document.getElementById('advancedControls');
  const btn = document.getElementById('advToggleBtn');
  if (panel.style.display === 'none') {
    panel.style.display = 'flex';
    btn.textContent = 'Hide Advanced';
  } else {
    panel.style.display = 'none';
    btn.textContent = 'Show Advanced (Depth Map Mode)';
  }
}

// --- Advanced: Depth inference ---
async function runInference() {
  if (!selectedFile) return;
  const btn = document.getElementById('runBtn');
  const statusEl = document.getElementById('status');
  btn.disabled = true;
  statusEl.className = 'status processing';
  statusEl.innerHTML = '<span class="spinner"></span> Processing... this may take a moment on __DEVICE_LABEL__';

  const fd = new FormData();
  fd.append('image', selectedFile);
  fd.append('model', document.getElementById('model').value);
  fd.append('colormap', document.getElementById('colormap').value);
  fd.append('input_size', document.getElementById('input_size').value);
  fd.append('flatten', document.getElementById('flatten').value);
  fd.append('equalize', document.getElementById('equalize').value);
  fd.append('session_id', sessionId);

  try {
    const t0 = performance.now();
    const r = await fetch(BASE + '/api/predict', { method: 'POST', body: fd });
    const elapsed = ((performance.now() - t0) / 1000).toFixed(1);
    const data = await r.json();
    if (data.error) {
      statusEl.className = 'status';
      statusEl.textContent = 'Error: ' + data.error;
      btn.disabled = false;
      return;
    }
    document.getElementById('origImg').src = data.original;
    document.getElementById('depthImg').src = data.depth_colored;
    document.getElementById('infoBar').innerHTML =
      `<span><b>Size:</b> ${data.width} × ${data.height}</span>` +
      `<span><b>Depth range:</b> ${data.depth_min.toFixed(1)} – ${data.depth_max.toFixed(1)}</span>` +
      `<span><b>Time:</b> ${elapsed}s</span>` +
      `<span><b>Model:</b> ${document.getElementById('model').value}</span>`;
    // Show depth image and info, but no STL export in depth-map-only mode
    document.getElementById('step3').style.display = 'block';
    statusEl.className = 'status';
    statusEl.textContent = 'Done in ' + elapsed + 's';
  } catch (e) {
    statusEl.className = 'status';
    statusEl.textContent = 'Error: ' + e.message;
  }
  btn.disabled = false;
}

function downloadImage(imgId, filename) {
  const img = document.getElementById(imgId);
  const a = document.createElement('a');
  a.href = img.src;
  a.download = filename;
  a.click();
}

function buildSTLFormData() {
  const isOutline = document.getElementById('stlPanel').classList.contains('outline-mode');
  const fd = new FormData();
  fd.append('session_id', sessionId);
  fd.append('max_dimension', document.getElementById('stlMaxDim').value);
  fd.append('smooth_sigma', document.getElementById('stlSmooth').value);
  fd.append('dome_type', document.getElementById('stlDomeType').value);
  fd.append('dome_height', document.getElementById('stlDomeHeight').value);
  fd.append('ring_width', document.getElementById('stlRingWidth').value);
  fd.append('ring_height', document.getElementById('stlRingHeight').value);
  fd.append('emboss_depth', document.getElementById('embossDepth').value);
  fd.append('emboss_invert', document.getElementById('embossInvert').value);
  fd.append('emboss_smooth', document.getElementById('embossSmooth').value);
  fd.append('emboss_scale', document.getElementById('embossScale').value);
  fd.append('emboss_offset_x', document.getElementById('embossOffsetX').value);
  fd.append('emboss_offset_y', document.getElementById('embossOffsetY').value);
  fd.append('grid_cols', '1');
  fd.append('grid_rows', '1');
  fd.append('mirror_bottom', document.getElementById('stlMirror').value);
  const units = document.getElementById('stlUnits').value;
  fd.append('output_width_mm', units === 'mm' ? document.getElementById('stlWidthMm').value : '0');
  if (isOutline) {
    // No edge processing needed — dome handles the shape, walls stay vertical
    fd.append('edge_taper', '0');
    const thickness = parseFloat(document.getElementById('stlTokenThickness').value);
    if (units === 'mm') {
      // In mm mode, thickness is absolute mm. Send as token_thickness_mm
      // and use a standard ratio; the mm scaling handles final size.
      fd.append('token_thickness_mm', thickness.toFixed(4));
      fd.append('height_div_width', '0.05');
      fd.append('base_height', '0.5');
    } else {
      // Relative mode: convert thickness mm to ratio-based values
      const pct = thickness / 100;
      const base = pct * 0.05;
      const ratio = (pct - base) / 2;
      fd.append('height_div_width', ratio.toFixed(6));
      fd.append('base_height', base.toFixed(6));
    }
    fd.append('invert', '0');
    fd.append('normalize_tokens', '0');
    fd.append('mirror_flip', '0');
    fd.append('depth_contrast', '0');
    fd.append('detail_blend', '0');
    fd.append('peak_clip', '100');
  } else {
    fd.append('edge_taper', document.getElementById('stlEdgeTaper').value);
    fd.append('height_div_width', document.getElementById('stlRatio').value);
    fd.append('base_height', document.getElementById('stlBase').value);
    fd.append('invert', document.getElementById('stlInvert').value);
    fd.append('normalize_tokens', '0');
    fd.append('mirror_flip', document.getElementById('stlMirrorFlip').value);
    fd.append('depth_contrast', document.getElementById('stlContrast').value);
    fd.append('detail_blend', document.getElementById('stlDetailBlend').value);
    fd.append('peak_clip', document.getElementById('stlPeakClip').value);
  }
  return fd;
}

let embossImg = null;
let embossDragX = 0, embossDragY = 0, embossDragging = false, embossDragStartX = 0, embossDragStartY = 0;

async function uploadEmboss() {
  const file = document.getElementById('embossFile').files[0];
  if (!file) return;
  const statusEl = document.getElementById('status');
  statusEl.className = 'status processing';
  statusEl.innerHTML = '<span class="spinner"></span> Processing emboss image...';
  const fd = new FormData();
  fd.append('image', file);
  fd.append('session_id', sessionId);
  fd.append('emboss_mode', document.getElementById('embossMode').value);
  try {
    const resp = await fetch(BASE + '/api/upload_emboss', {method:'POST', body:fd});
    const data = await resp.json();
    if (data.error) { alert(data.error); statusEl.className='status'; statusEl.textContent=''; return; }
    document.getElementById('embossPreview').src = data.preview;
    document.getElementById('embossPreview').style.display = 'inline-block';
    document.getElementById('clearEmbossBtn').style.display = 'inline-block';
    document.getElementById('embossControls').style.display = 'flex';
    document.getElementById('embossPosPanel').style.display = 'block';
    // Load emboss image for canvas
    embossImg = new Image();
    embossImg.onload = () => { embossDragX = 0; embossDragY = 0; drawEmbossCanvas(); };
    embossImg.src = data.preview;
    statusEl.className = 'status';
    statusEl.textContent = 'Emboss image loaded — drag to position, use scale slider to resize.';
  } catch(e) { alert('Upload failed: ' + e); statusEl.className='status'; statusEl.textContent=''; }
}

async function clearEmboss() {
  const fd = new FormData();
  fd.append('session_id', sessionId);
  await fetch(BASE + '/api/clear_emboss', {method:'POST', body:fd});
  document.getElementById('embossPreview').style.display = 'none';
  document.getElementById('clearEmbossBtn').style.display = 'none';
  document.getElementById('embossControls').style.display = 'none';
  document.getElementById('embossPosPanel').style.display = 'none';
  document.getElementById('embossFile').value = '';
  embossImg = null;
  embossDragX = 0; embossDragY = 0;
  document.getElementById('embossOffsetX').value = '0';
  document.getElementById('embossOffsetY').value = '0';
}

function drawEmbossCanvas() {
  const canvas = document.getElementById('embossPosCanvas');
  const ctx = canvas.getContext('2d');
  const maxSz = 300;
  // Match canvas aspect ratio to token outline
  const depthEl = document.getElementById('depthImg');
  let cw = maxSz, ch = maxSz;
  if (depthEl.naturalWidth && depthEl.naturalHeight) {
    const ar = depthEl.naturalWidth / depthEl.naturalHeight;
    if (ar >= 1) { cw = maxSz; ch = Math.round(maxSz / ar); }
    else { ch = maxSz; cw = Math.round(maxSz * ar); }
  }
  canvas.width = cw; canvas.height = ch;
  ctx.clearRect(0, 0, cw, ch);
  // Draw token mask as background
  if (depthEl.src) {
    ctx.globalAlpha = 0.3;
    ctx.drawImage(depthEl, 0, 0, cw, ch);
    ctx.globalAlpha = 1.0;
  }
  // Draw emboss image scaled to fit canvas — matches backend logic at web_app.py:1451
  // (fit emboss into the outline's bounding box preserving aspect ratio).
  if (embossImg) {
    const scale = parseFloat(document.getElementById('embossScale').value) / 100;
    const fitScale = Math.min(cw / embossImg.width, ch / embossImg.height);
    const ew = embossImg.width * fitScale * scale;
    const eh = embossImg.height * fitScale * scale;
    const ex = (cw - ew) / 2 + embossDragX;
    const ey = (ch - eh) / 2 + embossDragY;
    ctx.globalAlpha = 0.7;
    ctx.drawImage(embossImg, ex, ey, ew, eh);
    ctx.globalAlpha = 1.0;
    ctx.strokeStyle = '#818cf8';
    ctx.lineWidth = 1;
    ctx.strokeRect(ex, ey, ew, eh);
  }
  // Update hidden offset fields (as % of canvas = % of token)
  document.getElementById('embossOffsetX').value = (embossDragX / cw * 100).toFixed(1);
  document.getElementById('embossOffsetY').value = (embossDragY / ch * 100).toFixed(1);
}

function updateEmbossPos() {
  document.getElementById('embossScaleVal').textContent = document.getElementById('embossScale').value + '%';
  drawEmbossCanvas();
}

function resetEmbossPos() {
  embossDragX = 0; embossDragY = 0;
  document.getElementById('embossScale').value = 100;
  document.getElementById('embossScaleVal').textContent = '100%';
  drawEmbossCanvas();
}

// Drag + scroll-to-scale handling for emboss positioning
(function() {
  let canvas;
  let pinchStartDist = 0;
  let pinchStartScale = 100;
  function getCanvas() { return document.getElementById('embossPosCanvas'); }

  function onDown(e) {
    // Pinch-to-zoom: track two-finger start distance
    if (e.touches && e.touches.length === 2) {
      const dx = e.touches[0].clientX - e.touches[1].clientX;
      const dy = e.touches[0].clientY - e.touches[1].clientY;
      pinchStartDist = Math.sqrt(dx * dx + dy * dy);
      pinchStartScale = parseFloat(document.getElementById('embossScale').value);
      e.preventDefault();
      return;
    }
    embossDragging = true;
    const t = e.touches ? e.touches[0] : e;
    embossDragStartX = t.clientX - embossDragX;
    embossDragStartY = t.clientY - embossDragY;
    e.preventDefault();
  }
  function onMove(e) {
    // Pinch-to-zoom
    if (e.touches && e.touches.length === 2) {
      const dx = e.touches[0].clientX - e.touches[1].clientX;
      const dy = e.touches[0].clientY - e.touches[1].clientY;
      const dist = Math.sqrt(dx * dx + dy * dy);
      if (pinchStartDist > 0) {
        let newScale = Math.round(pinchStartScale * (dist / pinchStartDist));
        newScale = Math.max(10, Math.min(300, newScale));
        document.getElementById('embossScale').value = newScale;
        document.getElementById('embossScaleVal').textContent = newScale + '%';
        drawEmbossCanvas();
      }
      e.preventDefault();
      return;
    }
    if (!embossDragging) return;
    const t = e.touches ? e.touches[0] : e;
    embossDragX = t.clientX - embossDragStartX;
    embossDragY = t.clientY - embossDragStartY;
    drawEmbossCanvas();
    e.preventDefault();
  }
  function onUp() { embossDragging = false; pinchStartDist = 0; }

  // Scroll wheel to scale
  function onWheel(e) {
    e.preventDefault();
    const scaleEl = document.getElementById('embossScale');
    let val = parseFloat(scaleEl.value);
    val += (e.deltaY < 0 ? 5 : -5);
    val = Math.max(10, Math.min(300, Math.round(val)));
    scaleEl.value = val;
    document.getElementById('embossScaleVal').textContent = val + '%';
    drawEmbossCanvas();
  }

  document.addEventListener('DOMContentLoaded', () => {
    canvas = getCanvas();
    canvas.addEventListener('mousedown', onDown);
    canvas.addEventListener('touchstart', onDown, {passive:false});
    canvas.addEventListener('wheel', onWheel, {passive:false});
    window.addEventListener('mousemove', onMove);
    window.addEventListener('touchmove', onMove, {passive:false});
    window.addEventListener('mouseup', onUp);
    window.addEventListener('touchend', onUp);
  });
})();

async function downloadSTL() {
  const btn = document.getElementById('stlBtn');
  const btnText = btn.textContent;
  btn.disabled = true;
  btn.innerHTML = '<span class="spinner"></span> Generating...';

  let endpoint, fd, downloadName;

  if (isGeometricMode) {
    endpoint = BASE + '/api/geometric_stl';
    fd = new FormData();
    fd.append('session_id', sessionId);
    fd.append('diameter_mm', document.getElementById('geoDiameter').value);
    fd.append('thickness_mm', document.getElementById('stlTokenThickness').value);
    fd.append('max_dimension', document.getElementById('stlMaxDim').value);
    fd.append('dome_type', document.getElementById('stlDomeType').value);
    fd.append('dome_height', document.getElementById('stlDomeHeight').value);
    fd.append('ring_width', document.getElementById('stlRingWidth').value);
    fd.append('ring_height', document.getElementById('stlRingHeight').value);
    fd.append('mirror_bottom', document.getElementById('stlMirror').value);
    fd.append('emboss_depth', document.getElementById('embossDepth').value);
    fd.append('emboss_invert', document.getElementById('embossInvert').value);
    fd.append('emboss_smooth', document.getElementById('embossSmooth').value);
    fd.append('emboss_scale', document.getElementById('embossScale') ? document.getElementById('embossScale').value : '100');
    fd.append('emboss_offset_x', document.getElementById('embossOffsetX') ? document.getElementById('embossOffsetX').value : '0');
    fd.append('emboss_offset_y', document.getElementById('embossOffsetY') ? document.getElementById('embossOffsetY').value : '0');
    const fmt = document.getElementById('stlFormat').value;
    fd.append('format', fmt);
    downloadName = 'circle_token.' + fmt;
  } else {
    endpoint = BASE + '/api/stl';
    fd = buildSTLFormData();
    const fmt2 = document.getElementById('stlFormat').value;
    fd.append('format', fmt2);
    const ext = fmt2 === '3mf' ? '.3mf' : fmt2 === 'step' ? '.step' : '.stl';
    downloadName = (selectedFile ? selectedFile.name.replace(/\.[^.]+$/, '') : 'depth_model') + ext;
  }

  try {
    const r = await fetch(endpoint, { method: 'POST', body: fd });
    if (!r.ok) {
      const err = await r.json();
      throw new Error(err.error || 'STL generation failed');
    }
    const blob = await r.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = downloadName;
    a.click();
    URL.revokeObjectURL(url);
    btn.textContent = btnText;
  } catch (e) {
    btn.textContent = 'Error: ' + e.message;
    setTimeout(() => { btn.textContent = btnText; }, 3000);
  }
  btn.disabled = false;
}

async function downloadSVG() {
  const btn = document.getElementById('svgBtn');
  const btnText = btn.textContent;
  btn.disabled = true;
  btn.innerHTML = '<span class="spinner"></span> Generating...';

  const fd = new FormData();
  fd.append('session_id', sessionId);
  const units = document.getElementById('stlUnits').value;
  fd.append('output_width_mm', units === 'mm' ? document.getElementById('stlWidthMm').value : '50');

  try {
    const r = await fetch(BASE + '/api/export_svg', { method: 'POST', body: fd });
    if (!r.ok) {
      const err = await r.json();
      throw new Error(err.error || 'SVG generation failed');
    }
    const blob = await r.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = (selectedFile ? selectedFile.name.replace(/\.[^.]+$/, '') : 'outline') + '.svg';
    a.click();
    URL.revokeObjectURL(url);
    btn.textContent = btnText;
  } catch (e) {
    btn.textContent = 'Error: ' + e.message;
    setTimeout(() => { btn.textContent = btnText; }, 3000);
  }
  btn.disabled = false;
}

async function downloadSTEPOutline() {
  const btn = document.getElementById('stepBtn');
  const btnText = btn.textContent;
  btn.disabled = true;
  btn.innerHTML = '<span class="spinner"></span> Generating...';

  const fd = new FormData();
  fd.append('session_id', sessionId);
  const units = document.getElementById('stlUnits').value;
  fd.append('output_width_mm', units === 'mm' ? document.getElementById('stlWidthMm').value : '50');
  // Use token thickness for extrusion if set, otherwise 2D profile
  const thicknessEl = document.getElementById('stlTokenThickness');
  fd.append('thickness_mm', thicknessEl ? thicknessEl.value : '0');
  fd.append('simplify', document.getElementById('stepSimplify').value);

  try {
    const r = await fetch(BASE + '/api/export_step_outline', { method: 'POST', body: fd });
    if (!r.ok) {
      const err = await r.json();
      throw new Error(err.error || 'STEP generation failed');
    }
    const blob = await r.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = (selectedFile ? selectedFile.name.replace(/\.[^.]+$/, '') : 'outline') + '.step';
    a.click();
    URL.revokeObjectURL(url);
    btn.textContent = btnText;
  } catch (e) {
    btn.textContent = 'Error: ' + e.message;
    setTimeout(() => { btn.textContent = btnText; }, 3000);
  }
  btn.disabled = false;
}

// --- UV Layer Separation ---
let uvClickX = -1, uvClickY = -1;

function uvFileSelected(input) {
  if (input.files[0]) {
    document.getElementById('uvFileLabel').textContent = input.files[0].name;
    // Show preview if click mode is selected
    const url = URL.createObjectURL(input.files[0]);
    document.getElementById('uvPreviewImg').src = url;
    uvTopModeChanged();
  }
}

function uvTopModeChanged() {
  const mode = document.getElementById('uvIsolateCenter').value;
  const panel = document.getElementById('uvClickPanel');
  if (mode === 'click' && document.getElementById('uvFileInput').files[0]) {
    panel.style.display = 'block';
  } else {
    panel.style.display = 'none';
  }
}

document.getElementById('uvPreviewImg').addEventListener('click', function(e) {
  const rect = this.getBoundingClientRect();
  const scaleX = this.naturalWidth / rect.width;
  const scaleY = this.naturalHeight / rect.height;
  uvClickX = Math.round((e.clientX - rect.left) * scaleX);
  uvClickY = Math.round((e.clientY - rect.top) * scaleY);

  // Show marker
  const marker = document.getElementById('uvClickMarker');
  marker.style.left = (e.clientX - rect.left) + 'px';
  marker.style.top = (e.clientY - rect.top) + 'px';
  marker.style.display = 'block';

  document.getElementById('uvClickStatus').textContent =
    'Selected point: (' + uvClickX + ', ' + uvClickY + ')';
});
async function separateLayers() {
  const fileInput = document.getElementById('uvFileInput');
  if (!fileInput.files[0]) { alert('Select an image first'); return; }
  const statusEl = document.getElementById('status');
  statusEl.className = 'status processing';
  statusEl.innerHTML = '<span class="spinner"></span> Separating layers...';

  const fd = new FormData();
  fd.append('image', fileInput.files[0]);
  fd.append('num_layers', document.getElementById('uvNumLayers').value);
  fd.append('mode', document.getElementById('uvMode').value);
  fd.append('dark_high', document.getElementById('uvDarkHigh').value);
  fd.append('isolate_center', document.getElementById('uvIsolateCenter').value);
  fd.append('enhance_contrast', document.getElementById('uvEnhance').value);
  if (document.getElementById('uvIsolateCenter').value === 'click' && uvClickX >= 0) {
    fd.append('click_x', uvClickX);
    fd.append('click_y', uvClickY);
  }

  try {
    const r = await fetch(BASE + '/api/separate_layers', { method: 'POST', body: fd });
    if (!r.ok) {
      const err = await r.json();
      throw new Error(err.error || 'Layer separation failed');
    }
    const blob = await r.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    const baseName = fileInput.files[0].name.replace(/\.[^.]+$/, '');
    a.download = baseName + '_uv_layers.zip';
    a.click();
    URL.revokeObjectURL(url);
    statusEl.className = 'status';
    statusEl.textContent = 'Layers downloaded!';
  } catch (e) {
    statusEl.className = 'status';
    statusEl.textContent = 'Error: ' + e.message;
  }
}

// --- Presets (localStorage) ---
const STL_FIELDS = ['stlRatio','stlBase','stlSmooth','stlMaxDim','stlInvert',
                    'stlDomeType','stlDomeHeight','stlRingWidth','stlRingHeight','embossDepth','embossInvert','embossSmooth','stlMirror','stlMirrorFlip','stlEdgeTaper','stlContrast','stlDetailBlend','stlPeakClip','stlTokenThickness','stlUnits','stlWidthMm','geoDiameter'];
const PRESET_KEY = 'depthmap_stl_presets';

function getPresets() {
  try { return JSON.parse(localStorage.getItem(PRESET_KEY)) || {}; }
  catch { return {}; }
}

function refreshPresetList() {
  const sel = document.getElementById('presetSelect');
  const presets = getPresets();
  sel.innerHTML = '<option value="">-- select --</option>';
  Object.keys(presets).sort().forEach(name => {
    const opt = document.createElement('option');
    opt.value = name; opt.textContent = name;
    sel.appendChild(opt);
  });
}

function savePreset() {
  const name = document.getElementById('presetName').value.trim();
  if (!name) { alert('Enter a preset name'); return; }
  const cfg = {};
  STL_FIELDS.forEach(id => { cfg[id] = document.getElementById(id).value; });
  const presets = getPresets();
  presets[name] = cfg;
  localStorage.setItem(PRESET_KEY, JSON.stringify(presets));
  refreshPresetList();
  document.getElementById('presetSelect').value = name;
  document.getElementById('presetName').value = '';
  document.getElementById('status').textContent = 'Preset "' + name + '" saved';
}

function loadPreset() {
  const name = document.getElementById('presetSelect').value;
  if (!name) { alert('Select a preset first'); return; }
  const presets = getPresets();
  const cfg = presets[name];
  if (!cfg) return;
  STL_FIELDS.forEach(id => {
    const el = document.getElementById(id);
    if (el && cfg[id] !== undefined) el.value = cfg[id];
  });
  // Toggle mm width field visibility based on loaded units
  const unitsVal = document.getElementById('stlUnits').value;
  document.getElementById('stlWidthMmGroup').style.display = unitsVal === 'mm' ? '' : 'none';
  document.getElementById('status').textContent = 'Loaded preset "' + name + '"';
}

function deletePreset() {
  const name = document.getElementById('presetSelect').value;
  if (!name) { alert('Select a preset first'); return; }
  if (!confirm('Delete preset "' + name + '"?')) return;
  const presets = getPresets();
  delete presets[name];
  localStorage.setItem(PRESET_KEY, JSON.stringify(presets));
  refreshPresetList();
  document.getElementById('status').textContent = 'Deleted preset "' + name + '"';
}

// Load preset list on page load
refreshPresetList();
// Initialize Token Maker tab on load
enterGeometricMode();

// --- Background Removal ---
// --- Mask Editor ---
let paintActive = false;
let paintDown = false;
let paintHistory = [];
let lastPaintPos = null;

function togglePainting() {
  const canvas = document.getElementById('paintCanvas');
  const btn = document.getElementById('paintToggleBtn');
  const applyBtn = document.getElementById('paintApplyBtn');
  const clearBtn = document.getElementById('paintClearBtn');
  const undoBtn = document.getElementById('paintUndoBtn');

  paintActive = !paintActive;
  const vp = document.getElementById('maskViewport');
  if (paintActive) {
    const img = document.getElementById('depthImg');
    canvas.width = img.naturalWidth;
    canvas.height = img.naturalHeight;
    canvas.style.display = 'block';
    btn.textContent = 'Stop Editing';
    btn.style.background = '#f87171';
    applyBtn.style.display = '';
    clearBtn.style.display = '';
    undoBtn.style.display = '';
    vp.style.cursor = 'crosshair';
  } else {
    canvas.style.display = 'none';
    btn.textContent = 'Start Editing';
    btn.style.background = '#818cf8';
    applyBtn.style.display = 'none';
    clearBtn.style.display = 'none';
    undoBtn.style.display = 'none';
    vp.style.cursor = 'grab';
  }
}

function clearPaint() {
  const canvas = document.getElementById('paintCanvas');
  const ctx = canvas.getContext('2d');
  paintHistory.push(ctx.getImageData(0, 0, canvas.width, canvas.height));
  ctx.clearRect(0, 0, canvas.width, canvas.height);
}

function undoPaint() {
  if (paintHistory.length === 0) return;
  const canvas = document.getElementById('paintCanvas');
  const ctx = canvas.getContext('2d');
  ctx.putImageData(paintHistory.pop(), 0, 0);
}

// --- Mask viewport zoom & pan ---
let mzZoom = 1, mzPanX = 0, mzPanY = 0;
let mzDragging = false, mzDragStartX = 0, mzDragStartY = 0, mzPanStartX = 0, mzPanStartY = 0;

function mzApplyTransform() {
  document.getElementById('maskInner').style.transform =
    `translate(${mzPanX}px, ${mzPanY}px) scale(${mzZoom})`;
  document.getElementById('maskZoomLabel').textContent = Math.round(mzZoom * 100) + '%';
}

function maskZoom(dir) {
  const steps = [0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 8];
  let idx = steps.indexOf(mzZoom);
  if (idx === -1) idx = steps.findIndex(s => s >= mzZoom);
  idx = Math.max(0, Math.min(steps.length - 1, idx + dir));
  mzZoom = steps[idx];
  mzApplyTransform();
}

function maskZoomReset() {
  mzZoom = 1; mzPanX = 0; mzPanY = 0;
  mzApplyTransform();
}

(function() {
  const vp = document.getElementById('maskViewport');

  vp.addEventListener('wheel', e => {
    e.preventDefault();
    const rect = vp.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    const oldZoom = mzZoom;
    const factor = e.deltaY < 0 ? 1.15 : 1 / 1.15;
    mzZoom = Math.max(0.25, Math.min(10, mzZoom * factor));
    mzPanX = mx - (mx - mzPanX) * (mzZoom / oldZoom);
    mzPanY = my - (my - mzPanY) * (mzZoom / oldZoom);
    mzApplyTransform();
  }, { passive: false });

  // Pan: drag when not painting, or hold Shift while painting
  vp.addEventListener('mousedown', e => {
    if (e.button !== 0) return;
    if (paintActive && !e.shiftKey) return; // let paint handle it
    mzDragging = true;
    mzDragStartX = e.clientX;
    mzDragStartY = e.clientY;
    mzPanStartX = mzPanX;
    mzPanStartY = mzPanY;
    vp.style.cursor = 'grabbing';
    e.preventDefault();
  });

  vp.addEventListener('mousemove', e => {
    if (!mzDragging) return;
    mzPanX = mzPanStartX + (e.clientX - mzDragStartX);
    mzPanY = mzPanStartY + (e.clientY - mzDragStartY);
    mzApplyTransform();
  });

  vp.addEventListener('mouseup', () => {
    if (mzDragging) {
      mzDragging = false;
      vp.style.cursor = paintActive ? 'crosshair' : 'grab';
    }
  });
  vp.addEventListener('mouseleave', () => {
    if (mzDragging) {
      mzDragging = false;
      vp.style.cursor = paintActive ? 'crosshair' : 'grab';
    }
  });

  // Touch: pinch-to-zoom, single-finger pan (when not painting or two fingers)
  let mzTouchDist = 0, mzTouchZoomStart = 1;
  vp.addEventListener('touchstart', e => {
    if (e.touches.length === 2) {
      e.preventDefault();
      const dx = e.touches[0].clientX - e.touches[1].clientX;
      const dy = e.touches[0].clientY - e.touches[1].clientY;
      mzTouchDist = Math.sqrt(dx*dx + dy*dy);
      mzTouchZoomStart = mzZoom;
      mzDragging = false;
    } else if (e.touches.length === 1 && (!paintActive || e.target === vp)) {
      mzDragging = true;
      mzDragStartX = e.touches[0].clientX;
      mzDragStartY = e.touches[0].clientY;
      mzPanStartX = mzPanX;
      mzPanStartY = mzPanY;
    }
  }, { passive: false });

  vp.addEventListener('touchmove', e => {
    if (e.touches.length === 2) {
      e.preventDefault();
      const dx = e.touches[0].clientX - e.touches[1].clientX;
      const dy = e.touches[0].clientY - e.touches[1].clientY;
      const dist = Math.sqrt(dx*dx + dy*dy);
      mzZoom = Math.max(0.25, Math.min(10, mzTouchZoomStart * (dist / mzTouchDist)));
      mzApplyTransform();
    } else if (mzDragging && e.touches.length === 1) {
      e.preventDefault();
      mzPanX = mzPanStartX + (e.touches[0].clientX - mzDragStartX);
      mzPanY = mzPanStartY + (e.touches[0].clientY - mzDragStartY);
      mzApplyTransform();
    }
  }, { passive: false });

  vp.addEventListener('touchend', () => { mzDragging = false; });
})();

// --- Paint on canvas (with zoom-aware coordinates) ---
(function() {
  const canvas = document.getElementById('paintCanvas');
  const ctx = canvas.getContext('2d');

  function getCanvasPos(e) {
    // Account for zoom transform on the inner container
    const rect = canvas.getBoundingClientRect();
    return {
      x: (e.clientX - rect.left) * canvas.width / rect.width,
      y: (e.clientY - rect.top) * canvas.height / rect.height
    };
  }

  function drawCircle(pos) {
    const mode = document.getElementById('paintMode').value;
    const size = parseInt(document.getElementById('paintBrushSize').value);
    ctx.globalCompositeOperation = 'source-over';
    ctx.beginPath();
    ctx.arc(pos.x, pos.y, size, 0, Math.PI * 2);
    ctx.fillStyle = mode === 'add' ? 'rgba(0,255,0,0.5)' : 'rgba(255,0,0,0.5)';
    ctx.fill();
  }

  function interpolateLine(from, to) {
    const dx = to.x - from.x, dy = to.y - from.y;
    const dist = Math.sqrt(dx*dx + dy*dy);
    const size = parseInt(document.getElementById('paintBrushSize').value);
    const step = Math.max(size * 0.3, 2);
    const steps = Math.max(Math.ceil(dist / step), 1);
    for (let i = 0; i <= steps; i++) {
      const t = i / steps;
      drawCircle({ x: from.x + dx*t, y: from.y + dy*t });
    }
  }

  canvas.addEventListener('mousedown', e => {
    if (!paintActive || e.shiftKey) return; // Shift = pan mode
    paintHistory.push(ctx.getImageData(0, 0, canvas.width, canvas.height));
    if (paintHistory.length > 50) paintHistory.shift();
    paintDown = true;
    const pos = getCanvasPos(e);
    drawCircle(pos);
    lastPaintPos = pos;
  });

  canvas.addEventListener('mousemove', e => {
    if (!paintActive || !paintDown || e.shiftKey) return;
    const pos = getCanvasPos(e);
    if (lastPaintPos) interpolateLine(lastPaintPos, pos);
    else drawCircle(pos);
    lastPaintPos = pos;
  });

  canvas.addEventListener('mouseup', () => { paintDown = false; lastPaintPos = null; });
  canvas.addEventListener('mouseleave', () => { paintDown = false; lastPaintPos = null; });
})();

async function applyPaint() {
  const canvas = document.getElementById('paintCanvas');
  const statusEl = document.getElementById('status');
  statusEl.className = 'status processing';
  statusEl.innerHTML = '<span class="spinner"></span> Applying mask edits...';

  const blob = await new Promise(r => canvas.toBlob(r, 'image/png'));
  const fd = new FormData();
  fd.append('paint', blob, 'paint.png');
  fd.append('session_id', sessionId);
  fd.append('colormap', document.getElementById('colormap').value);

  try {
    const r = await fetch(BASE + '/api/apply_paint', { method: 'POST', body: fd });
    const data = await r.json();
    if (data.error) {
      statusEl.textContent = 'Error: ' + data.error;
      return;
    }
    document.getElementById('depthImg').src = data.depth_colored;
    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    paintHistory = [];
    statusEl.className = 'status';
    statusEl.textContent = 'Mask updated!';
  } catch (e) {
    statusEl.textContent = 'Error: ' + e.message;
  }
}
</script>
</body>
</html>
"""

if __name__ == "__main__":
    print(f"Loading default model (vits) on {DEVICE}...")
    get_model('vits')
    print("Ready! Starting server on http://localhost:5060")
    app.run(host="0.0.0.0", port=5070)
