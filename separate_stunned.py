"""
Layer separation for the STUNNED token — v8.
Fixes: solid layer 1, edge-detection skull, better text.
Ring skipped (user will do manually).
"""
import cv2
import numpy as np
import os

INPUT = os.path.expanduser("~/DepthMap/uploads/Gemini_Generated_Image_ch2n8ich2n8ich2n.png")
OUT_DIR = os.path.expanduser("~/DepthMap/uploads/stunned_layers")
os.makedirs(OUT_DIR, exist_ok=True)
for f in os.listdir(OUT_DIR):
    os.remove(os.path.join(OUT_DIR, f))

raw = cv2.imread(INPUT, cv2.IMREAD_UNCHANGED)
bgr = raw[:, :, :3] if raw.shape[2] == 4 else raw
h, w = bgr.shape[:2]
hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)

# --- Remove green chroma key ---
# Only detect clearly green pixels for finding the token boundary
green_mask = (hsv[:, :, 0] > 30) & (hsv[:, :, 0] < 90) & (hsv[:, :, 1] > 50)

# Find the token as the largest non-green region
token_mask = (~green_mask).astype(np.uint8) * 255
kern2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
token_mask = cv2.morphologyEx(token_mask, cv2.MORPH_CLOSE, kern2)
contours, _ = cv2.findContours(token_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

# Fill the largest contour completely solid — nothing inside can be transparent
main_contour = max(contours, key=cv2.contourArea)
token_solid = np.zeros((h, w), dtype=np.uint8)
cv2.drawContours(token_solid, [main_contour], -1, 255, cv2.FILLED)

# Smooth the edge and apply gentle erosion to remove green fringe
token_solid = cv2.GaussianBlur(token_solid, (5, 5), 1.5)
token_solid = np.where(token_solid >= 128, 255, 0).astype(np.uint8)
erode_gentle = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
token_alpha = cv2.erode(token_solid, erode_gentle, iterations=1)
token_opaque = token_alpha > 128

# Geometry
contours2, _ = cv2.findContours(token_alpha, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
(cx, cy), radius = cv2.minEnclosingCircle(max(contours2, key=cv2.contourArea))
cx, cy, radius = int(cx), int(cy), int(radius)
print(f"Token center: ({cx}, {cy}), radius: {radius}")

Y, X = np.mgrid[0:h, 0:w]
dist = np.sqrt((X - cx)**2 + (Y - cy)**2)

rows_op, cols_op = np.where(token_opaque)
crop_y0, crop_y1 = rows_op.min(), rows_op.max() + 1
crop_x0, crop_x1 = cols_op.min(), cols_op.max() + 1
def crop(img):
    return img[crop_y0:crop_y1, crop_x0:crop_x1]
def save_layer(pixels, mask, filename):
    layer = np.zeros((h, w, 4), dtype=np.uint8)
    m = mask > 0
    layer[m, :3] = pixels[m]
    layer[m, 3] = 255
    cv2.imwrite(os.path.join(OUT_DIR, filename), crop(layer))

inner_opaque = (dist < radius * 0.90) & token_opaque


# ===== Layer 1: Full token — completely solid, only green bg removed =====
layer1 = np.zeros((h, w, 4), dtype=np.uint8)
layer1[:, :, :3] = bgr
layer1[:, :, 3] = token_alpha
cv2.imwrite(os.path.join(OUT_DIR, "layer_01_full_token.png"), crop(layer1))
print("Layer 1: Full token  [done]")


# Text layer skipped — user will add text manually


# ===== Layer 3: Skull using edge-bounded flood fill =====
# Strategy: detect edges in the image, use them as barriers,
# then flood fill from the skull center. The skull has clear edges
# where it meets the Celtic pattern and dark background.

# Bilateral filter: smooth flat areas but preserve edges
bgr_smooth = cv2.bilateralFilter(bgr, 9, 75, 75)
gray_smooth = cv2.cvtColor(bgr_smooth, cv2.COLOR_BGR2GRAY)

# Multi-scale edge detection for robust boundaries
edges1 = cv2.Canny(gray_smooth, 40, 120)
# Also detect color edges (a/b channels in LAB)
lab_smooth = cv2.cvtColor(bgr_smooth, cv2.COLOR_BGR2LAB)
a_grad = np.sqrt(cv2.Sobel(lab_smooth[:, :, 1], cv2.CV_64F, 1, 0, ksize=3)**2 +
                 cv2.Sobel(lab_smooth[:, :, 1], cv2.CV_64F, 0, 1, ksize=3)**2)
b_grad = np.sqrt(cv2.Sobel(lab_smooth[:, :, 2], cv2.CV_64F, 1, 0, ksize=3)**2 +
                 cv2.Sobel(lab_smooth[:, :, 2], cv2.CV_64F, 0, 1, ksize=3)**2)
color_edge = np.sqrt(a_grad**2 + b_grad**2)
# Saturation gradient — catches bone-to-copper transitions
sat_grad = np.sqrt(cv2.Sobel(hsv[:, :, 1], cv2.CV_64F, 1, 0, ksize=3)**2 +
                   cv2.Sobel(hsv[:, :, 1], cv2.CV_64F, 0, 1, ksize=3)**2)

# Combine: luminance edges + color edges + saturation edges
color_edge_norm = (color_edge / max(color_edge.max(), 1) * 255).astype(np.uint8)
sat_edge_norm = (sat_grad / max(sat_grad.max(), 1) * 255).astype(np.uint8)

# Threshold color/sat edges
color_edge_bin = (color_edge_norm > 40).astype(np.uint8) * 255
sat_edge_bin = (sat_edge_norm > 30).astype(np.uint8) * 255

# Combine all edge sources
combined_edges = cv2.bitwise_or(edges1, cv2.bitwise_or(color_edge_bin, sat_edge_bin))

# Dilate edges to form solid barriers
edge_kern = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
edge_barriers = cv2.dilate(combined_edges, edge_kern, iterations=1)

# Create a fillable mask: foreground where there are NO edge barriers
# and the pixel is inside the inner token area
fillable = np.zeros((h, w), dtype=np.uint8)
fillable[inner_opaque & (edge_barriers == 0)] = 255

# Also mark bone-colored non-edge pixels as fillable even if near edges
bone_pixels = (
    (hsv[:, :, 0] >= 8) & (hsv[:, :, 0] <= 38) &
    (hsv[:, :, 1] >= 15) & (hsv[:, :, 1] <= 120) &
    (hsv[:, :, 2] >= 80)
) & inner_opaque
copper = (hsv[:, :, 1] >= 100) & (hsv[:, :, 0] >= 5) & (hsv[:, :, 0] <= 30)
fillable[bone_pixels & ~copper] = 255

# Close small gaps in fillable regions
fill_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
fillable = cv2.morphologyEx(fillable, cv2.MORPH_CLOSE, fill_close)

# Connected components — find the one at the skull center
n_lab, lab_map = cv2.connectedComponents(fillable)
seed_y = cy - int(radius * 0.10)
seed_x = cx
seed_label = lab_map[seed_y, seed_x]
print(f"  Skull seed at ({seed_x}, {seed_y}), label={seed_label}")

# If seed misses, find nearest fillable pixel
if seed_label == 0:
    fill_pts = np.column_stack(np.where(fillable > 0))
    if fill_pts.size > 0:
        d = np.sqrt((fill_pts[:, 1] - seed_x)**2 + (fill_pts[:, 0] - seed_y)**2)
        nearest = fill_pts[np.argmin(d)]
        seed_label = lab_map[nearest[0], nearest[1]]
        print(f"  Adjusted seed, label={seed_label}")

skull_region = (lab_map == seed_label).astype(np.uint8) * 255

# Also grab nearby connected bone components (jaw/teeth may be separated by edges)
for i in range(1, n_lab):
    if i == seed_label:
        continue
    comp_mask = lab_map == i
    comp_area = comp_mask.sum()
    if comp_area < 300:
        continue
    # Check if mostly bone-colored
    bone_ratio = (bone_pixels & comp_mask).sum() / max(comp_area, 1)
    if bone_ratio < 0.4:
        continue
    # Check proximity to skull
    comp_dilated = cv2.dilate(comp_mask.astype(np.uint8),
                               cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
    if ((comp_dilated > 0) & (skull_region > 0)).any():
        comp_pts = np.column_stack(np.where(comp_mask))
        comp_dist = np.sqrt((comp_pts[:, 1].mean() - cx)**2 +
                            (comp_pts[:, 0].mean() - cy)**2)
        if comp_dist < radius * 0.50:
            skull_region[comp_mask] = 255

# Add purple eyes
purple_pixels = (
    (hsv[:, :, 0] >= 115) & (hsv[:, :, 0] <= 165) &
    (hsv[:, :, 1] >= 30) & (hsv[:, :, 2] >= 40)
) & inner_opaque
skull_region[purple_pixels] = 255

# Fill internal holes (nose, eye sockets, cracks)
fill_kern2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
skull_closed = cv2.morphologyEx(skull_region, cv2.MORPH_CLOSE, fill_kern2, iterations=2)

skull_inv = cv2.bitwise_not(skull_closed)
n_holes, hole_map = cv2.connectedComponents(skull_inv)
for i in range(2, n_holes):
    hole_mask = hole_map == i
    if hole_mask.sum() < skull_closed.sum() * 0.20:
        skull_closed[hole_mask] = 255

# Post-process: remove copper/bronze Celtic pixels that leaked in
# Only remove CLEARLY copper pixels — high saturation (>130) separates
# copper from bone which tops out around 100-110 saturation
copper_leak = (
    (hsv[:, :, 0] >= 5) & (hsv[:, :, 0] <= 28) &
    (hsv[:, :, 1] >= 130)
)
# At the edges of the skull (>35% from center), use a lower sat threshold
# to catch the copper swirls that border the bone
copper_edge = (
    (hsv[:, :, 0] >= 5) & (hsv[:, :, 0] <= 28) &
    (hsv[:, :, 1] >= 110) &
    (dist > radius * 0.35)
)
# Dark non-bone, non-purple fragments (dark Celtic swirls)
purple_range = (hsv[:, :, 0] >= 115) & (hsv[:, :, 0] <= 165) & (hsv[:, :, 1] >= 30)
dark_nonbone = (gray < 55) & ~purple_range & (dist > radius * 0.25)
copper_leak = copper_leak | copper_edge | dark_nonbone
skull_closed[copper_leak] = 0

# After removing copper pixels, clean up: remove small disconnected fragments
# that were left behind, keep only the main skull mass
sk_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
skull_cleaned = cv2.morphologyEx(skull_closed, cv2.MORPH_OPEN, sk_open)
# Re-find the largest component
n_clean, clean_map, clean_stats, _ = cv2.connectedComponentsWithStats(skull_cleaned)
if n_clean > 2:
    largest = 1 + np.argmax(clean_stats[1:, cv2.CC_STAT_AREA])
    skull_main = (clean_map == largest).astype(np.uint8) * 255
    # Also keep components that are close and large enough (jaw pieces)
    for i in range(1, n_clean):
        if i == largest:
            continue
        if clean_stats[i, cv2.CC_STAT_AREA] > 1000:
            comp = (clean_map == i).astype(np.uint8)
            comp_dilated = cv2.dilate(comp,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41)))
            if (comp_dilated & skull_main).any():
                skull_main = skull_main | (comp * 255)
    skull_cleaned = skull_main

# Smooth edges
skull_final = cv2.GaussianBlur(skull_cleaned, (5, 5), 1.5)
skull_final = np.where(skull_final >= 128, 255, 0).astype(np.uint8)
skull_final[~inner_opaque] = 0

save_layer(bgr, skull_final, "layer_03_skull.png")
print("Layer 3: Skull  [done]")


# ===== Layer 4: Star crown (unchanged) =====
star_y_start = cy - int(radius * 0.72)
star_y_end = cy - int(radius * 0.10)
star_x_start = cx - int(radius * 0.65)
star_x_end = cx + int(radius * 0.65)

star_zone = np.zeros((h, w), dtype=bool)
star_zone[max(0, star_y_start):star_y_end, star_x_start:star_x_end] = True
star_zone = star_zone & inner_opaque

silver = (hsv[:, :, 1] < 50) & (hsv[:, :, 2] > 140) & star_zone
specular = (gray > 175) & (hsv[:, :, 1] < 80) & star_zone
cool = (lab[:, :, 2] < 122) & (gray > 110) & (hsv[:, :, 1] < 70) & star_zone
steel_blue = (hsv[:, :, 0] >= 90) & (hsv[:, :, 0] <= 130) & \
             (hsv[:, :, 1] >= 15) & (hsv[:, :, 1] <= 100) & \
             (hsv[:, :, 2] >= 100) & star_zone

star_pixels = (silver | specular | cool | steel_blue)
bone_exclude = (hsv[:, :, 0] >= 10) & (hsv[:, :, 0] <= 35) & (hsv[:, :, 1] >= 35)
copper_exclude = (hsv[:, :, 0] >= 5) & (hsv[:, :, 0] <= 25) & (hsv[:, :, 1] >= 80)
purple_exclude = (hsv[:, :, 0] >= 115) & (hsv[:, :, 0] <= 165) & (hsv[:, :, 1] >= 30)
dark_exclude = gray < 80
star_pixels = star_pixels & ~bone_exclude & ~copper_exclude & ~purple_exclude & ~dark_exclude

star_mask = star_pixels.astype(np.uint8) * 255
s_kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
star_mask = cv2.morphologyEx(star_mask, cv2.MORPH_CLOSE, s_kern, iterations=2)
star_mask = cv2.morphologyEx(star_mask, cv2.MORPH_OPEN,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))

n_lab_s, lab_map_s, stats_s, centroids_s = cv2.connectedComponentsWithStats(star_mask)
star_mask_clean = np.zeros_like(star_mask)
for i in range(1, n_lab_s):
    area = stats_s[i, cv2.CC_STAT_AREA]
    comp_cy = centroids_s[i][1]
    if area > 800 and comp_cy < cy - radius * 0.08:
        star_mask_clean[lab_map_s == i] = 255

contours_st, _ = cv2.findContours(star_mask_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
star_filled = np.zeros_like(star_mask_clean)
cv2.drawContours(star_filled, contours_st, -1, 255, cv2.FILLED)

star_mask_final = star_filled
save_layer(bgr, star_mask_final, "layer_04_stars.png")
print("Layer 4: Star crown  [done]")


# ===== Layer 3b: Skull + stars =====
skull_with_stars = np.maximum(skull_final, star_mask_final)
save_layer(bgr, skull_with_stars, "layer_03b_skull_with_stars.png")
print("Layer 3b: Skull + stars  [done]")


print(f"\nAll layers saved to {OUT_DIR}/")
for f in sorted(os.listdir(OUT_DIR)):
    fpath = os.path.join(OUT_DIR, f)
    sz = os.path.getsize(fpath)
    print(f"  {f}  ({sz//1024}KB)")
