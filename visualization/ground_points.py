#!/usr/bin/env python3
"""
Ground points (top-down court diagram) visualization.

For each accepted Pass 1 frame, renders a top-down court diagram showing:
  - All possible keypoint positions (gray dots)
  - Detected keypoints for this frame (green circles + names)
  - Convex hull of detected world points = camera coverage area (orange fill)
  - Projected image frame corners onto the court (blue outline)
  - Frame index + reprojection error overlay

The court background is the rendered court image at COURT_IMAGE_PATH
(visualization/output_red.png). World coordinates (inches) are mapped directly
onto that image. If the image is missing, a synthetic court is drawn instead.

Output: ground_pts/<frame_name>.jpg
"""

import os
import cv2
import numpy as np
from typing import Dict, Optional, Tuple

# Court world dimensions in inches
COURT_W = 1128.0
COURT_H = 600.0

# Pre-rendered court background image. World (0,0)-(COURT_W,COURT_H) is mapped
# onto the court markings within this image (see _COURT_INSET below).
COURT_IMAGE_PATH = os.path.join(os.path.dirname(__file__), "output_red.png")

# The court image is slightly taller than the world height (1128x610 vs the
# 1128x600 world). The playing surface is centred, leaving a small vertical
# margin. These insets (left, top, right, bottom in pixels) bound the rectangle
# inside the image that world (0,0)-(COURT_W,COURT_H) maps onto.
_COURT_INSET = (0, 5, 0, 5)

# Diagram canvas (pixels) — used only by the synthetic-court fallback.
_DIAG_W = 1128
_DIAG_H = 600
_PAD = 50   # padding around court lines

# BGR colors
_COL_BG        = (245, 245, 245)
_COL_LINE      = (70,  70,  70)
_COL_ALL_KPT   = (180, 180, 180)
_COL_DETECTED  = (0,   200,  0)
_COL_HULL      = (0,   140, 255)
_COL_CORNERS   = (200,  80,  0)


# Active world→pixel mapping, set by _make_background() before drawing. Holds
# (origin_x, origin_y, scale_x, scale_y): world (wx,wy) → pixel
#   (origin_x + wx*scale_x, origin_y + wy*scale_y).
_ACTIVE_MAP: Tuple[float, float, float, float] = (
    _PAD, _PAD, (_DIAG_W - 2 * _PAD) / COURT_W, (_DIAG_H - 2 * _PAD) / COURT_H,
)


def _wp(wx: float, wy: float) -> Tuple[int, int]:
    """Map world coords (inches) → diagram pixel coords using _ACTIVE_MAP."""
    ox, oy, sx, sy = _ACTIVE_MAP
    return (int(round(ox + wx * sx)), int(round(oy + wy * sy)))


def _make_background() -> np.ndarray:
    """
    Build the court-diagram background and set the active world→pixel mapping.

    Loads the pre-rendered court image (COURT_IMAGE_PATH) and maps world
    (0,0)-(COURT_W,COURT_H) onto the inset rectangle inside it. Falls back to a
    synthetic court drawing if the image cannot be read.
    """
    global _ACTIVE_MAP

    court = cv2.imread(COURT_IMAGE_PATH)
    if court is not None:
        h, w = court.shape[:2]
        left, top, right, bottom = _COURT_INSET
        scale_x = (w - left - right) / COURT_W
        scale_y = (h - top - bottom) / COURT_H
        _ACTIVE_MAP = (float(left), float(top), scale_x, scale_y)
        return court.copy()

    # Fallback: synthetic court on a blank canvas.
    _ACTIVE_MAP = (
        _PAD, _PAD, (_DIAG_W - 2 * _PAD) / COURT_W, (_DIAG_H - 2 * _PAD) / COURT_H,
    )
    return _draw_court()


def _draw_court() -> np.ndarray:
    """Render a clean top-down court outline on a blank canvas (fallback)."""
    h = _DIAG_H + 2 * _PAD
    w = _DIAG_W + 2 * _PAD
    img = np.full((h, w, 3), _COL_BG, dtype=np.uint8)
    lw = 2

    scale_x = (_DIAG_W - 2 * _PAD) / COURT_W

    # Court boundary
    cv2.rectangle(img, _wp(0, 0), _wp(COURT_W, COURT_H), _COL_LINE, lw)

    # Center line + center circle (r ≈ 72in)
    cv2.line(img, _wp(COURT_W / 2, 0), _wp(COURT_W / 2, COURT_H), _COL_LINE, lw)
    r = int(72 * scale_x)
    cv2.circle(img, _wp(COURT_W / 2, COURT_H / 2), r, _COL_LINE, lw)

    # Left paint + free-throw circle + hoop + 3pt arc
    cv2.rectangle(img, _wp(0, 228), _wp(228, 372), _COL_LINE, lw)
    cv2.circle(img, _wp(228, 300), r, _COL_LINE, lw)
    cv2.circle(img, _wp(48, 300), int(9 * scale_x), _COL_LINE, lw)
    cv2.ellipse(img, _wp(48, 300),
                (int(239 * scale_x), int(239 * scale_x)),
                0, -68, 68, _COL_LINE, lw)

    # Right paint + free-throw circle + hoop + 3pt arc
    cv2.rectangle(img, _wp(COURT_W - 228, 228), _wp(COURT_W, 372), _COL_LINE, lw)
    cv2.circle(img, _wp(COURT_W - 228, 300), r, _COL_LINE, lw)
    cv2.circle(img, _wp(COURT_W - 48, 300), int(9 * scale_x), _COL_LINE, lw)
    cv2.ellipse(img, _wp(COURT_W - 48, 300),
                (int(239 * scale_x), int(239 * scale_x)),
                0, 180 - 68, 180 + 68, _COL_LINE, lw)

    return img


def save_ground_pts_viz(
    keypoints_dict: dict,
    keypoints_to_channels: dict,
    keypoint_world_coords_2D: dict,
    H: np.ndarray,
    avg_error: float,
    max_error: float,
    frame_idx: int,
    orig_size: Tuple[int, int],
    output_dir: str,
    hull_frac: float = float('nan'),
) -> None:
    """
    Render top-down court diagram for an accepted frame and save to output_dir.

    Args:
        keypoints_dict: {channel_idx: {'coordinates': (x,y), 'score': float}}
        keypoints_to_channels: {channel_idx: keypoint_name}
        keypoint_world_coords_2D: {keypoint_name: (wx, wy)} in inches
        H: Accepted homography matrix (image → world).
        avg_error: Average reprojection error (inches).
        max_error: Max reprojection error (inches).
        frame_idx: Frame index in the video.
        orig_size: (width, height) of the original frame in pixels.
        output_dir: Directory to save the output image.
    """
    diagram = _make_background()

    # All possible keypoints — gray dots with a dark ring for contrast on the
    # photographic court background.
    for name, (wx, wy) in keypoint_world_coords_2D.items():
        px = _wp(wx, wy)
        cv2.circle(diagram, px, 4, _COL_ALL_KPT, -1)
        cv2.circle(diagram, px, 4, (40, 40, 40), 1)

    # Detected keypoints — green circles + name labels
    world_pts = []
    for ch_idx, kpt in keypoints_dict.items():
        name = keypoints_to_channels.get(ch_idx)
        if name is None or name not in keypoint_world_coords_2D:
            continue
        wx, wy = keypoint_world_coords_2D[name]
        world_pts.append((wx, wy))
        px = _wp(wx, wy)
        cv2.circle(diagram, px, 8, _COL_DETECTED, -1)
        cv2.circle(diagram, px, 8, (255, 255, 255), 1)
        # White halo under dark text keeps labels readable over the court image.
        cv2.putText(diagram, name, (px[0] + 9, px[1] + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.28, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(diagram, name, (px[0] + 9, px[1] + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.28, (20, 20, 20), 1, cv2.LINE_AA)

    # Convex hull of detected world points — camera coverage area
    if len(world_pts) >= 3:
        hull_px = np.array([_wp(wx, wy) for wx, wy in world_pts], dtype=np.int32)
        hull = cv2.convexHull(hull_px)
        overlay = diagram.copy()
        cv2.fillPoly(overlay, [hull], _COL_HULL)
        cv2.addWeighted(overlay, 0.12, diagram, 0.88, 0, diagram)
        cv2.polylines(diagram, [hull], True, _COL_HULL, 2)

    # Project image frame corners → world via H (shows what camera sees on court)
    if H is not None:
        w_img, h_img = orig_size
        corners = np.array([[0, 0], [w_img, 0], [w_img, h_img], [0, h_img]],
                           dtype=np.float32)
        corners_h = np.concatenate([corners, np.ones((4, 1))], axis=1).T
        world_c = H @ corners_h
        world_c = (world_c[:2] / world_c[2]).T
        corner_px = np.array([_wp(wx, wy) for wx, wy in world_c], dtype=np.int32)
        cv2.polylines(diagram, [corner_px], True, _COL_CORNERS, 2)

    # Header
    info = (f"Frame {frame_idx} | kpts: {len(keypoints_dict)} | "
            f"avg_err: {avg_error:.2f}in | max_err: {max_error:.2f}in | "
            f"hull: {hull_frac*100:.1f}%")
    cv2.rectangle(diagram, (0, 0), (len(info) * 7 + 10, 22), (0, 0, 0), -1)
    cv2.putText(diagram, info, (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                (255, 255, 255), 1, cv2.LINE_AA)

    # Legend — drawn over a translucent dark strip so it stays readable on the
    # photographic court background.
    ly = diagram.shape[0] - 8
    strip = diagram.copy()
    cv2.rectangle(strip, (0, ly - 44), (270, ly + 4), (0, 0, 0), -1)
    cv2.addWeighted(strip, 0.55, diagram, 0.45, 0, diagram)
    _leg_txt = (235, 235, 235)
    cv2.circle(diagram, (10, ly - 36), 5, _COL_ALL_KPT, -1)
    cv2.putText(diagram, "all keypoints", (20, ly - 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.32, _leg_txt, 1)
    cv2.circle(diagram, (10, ly - 20), 5, _COL_DETECTED, -1)
    cv2.putText(diagram, "detected", (20, ly - 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.32, _leg_txt, 1)
    cv2.rectangle(diagram, (5, ly - 8), (15, ly - 1), _COL_HULL, 2)
    cv2.putText(diagram, "coverage hull", (20, ly - 1),
                cv2.FONT_HERSHEY_SIMPLEX, 0.32, _leg_txt, 1)
    cv2.rectangle(diagram, (120, ly - 8), (130, ly - 1), _COL_CORNERS, 2)
    cv2.putText(diagram, "frame corners (world)", (135, ly - 1),
                cv2.FONT_HERSHEY_SIMPLEX, 0.32, _leg_txt, 1)

    os.makedirs(output_dir, exist_ok=True)
    fname = f"frame_{frame_idx:05d}.jpg"
    cv2.imwrite(os.path.join(output_dir, fname), diagram, [cv2.IMWRITE_JPEG_QUALITY, 92])
