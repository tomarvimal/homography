#!/usr/bin/env python3
"""
SIFT/ORB feature-match visualization for gap-fill passes.

Provides three debug visualizations:
  - save_match_visualization     : inlier correspondences between two frames,
        so it is auditable which frames were used and how strong the match was.
  - save_candidate_visualization : the SIFT/ORB keypoints CONSIDERED on a frame
        (i.e. those inside the detection mask), the mask region, and the HRNet ∪
        weak anchor points that seeded it.
  - save_heading_visualization   : the camera heading/look direction on the
        court, derived from the frame's homography.

Used by:
  - pipeline_pass/weak_guided.py  (Pass 1.1 forward/backward chaining)
  - pipeline_pass/hrnet.py        (Pass 1 rejection diagnostics)

Outputs:
  <match_viz_dir>/match_<src>_to_<dst>_<direction>.jpg
  <sift_candidates>/cand_<frame>_<direction>.jpg
  <heading_viz>/heading_<frame>.jpg
"""

import os
import cv2
import numpy as np
from typing import Dict, List, Optional, Tuple


def save_match_visualization(
    src_path: str,
    dst_path: str,
    kp1: List["cv2.KeyPoint"],
    kp2: List["cv2.KeyPoint"],
    inlier_matches: List["cv2.DMatch"],
    src_idx: int,
    dst_idx: int,
    direction: str,
    output_dir: str,
) -> None:
    """
    Render inlier feature matches between two frames and save to output_dir.

    Args:
        src_path: Path to the source (anchor) frame image.
        dst_path: Path to the destination (target) frame image.
        kp1: SIFT/ORB keypoints in the source frame (cv2.KeyPoint list).
        kp2: SIFT/ORB keypoints in the destination frame (cv2.KeyPoint list).
        inlier_matches: RANSAC inlier matches (cv2.DMatch list; queryIdx -> kp1,
            trainIdx -> kp2).
        src_idx: Source frame index in the video.
        dst_idx: Destination frame index in the video.
        direction: Tag describing the match context, e.g. 'pass1_1_forward',
            'pass1_1_backward', 'hrnet_rejected_fwd'.
        output_dir: Directory to save the output image.
    """
    img_src = cv2.imread(src_path)
    img_dst = cv2.imread(dst_path)
    if img_src is None or img_dst is None:
        return

    try:
        canvas = cv2.drawMatches(
            img_src, kp1, img_dst, kp2, inlier_matches, None,
            flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
        )
    except Exception:
        return

    n_inliers = len(inlier_matches) if inlier_matches is not None else 0
    header = f"{src_idx} -> {dst_idx} | {direction} | inliers: {n_inliers}"
    cv2.rectangle(canvas, (0, 0), (len(header) * 11 + 10, 30), (0, 0, 0), -1)
    cv2.putText(canvas, header, (5, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (0, 255, 0), 2, cv2.LINE_AA)

    os.makedirs(output_dir, exist_ok=True)
    fname = f"match_{src_idx:05d}_to_{dst_idx:05d}_{direction}.jpg"
    cv2.imwrite(os.path.join(output_dir, fname), canvas, [cv2.IMWRITE_JPEG_QUALITY, 85])


def save_candidate_visualization(
    frame_path: str,
    debug: Dict,
    anchor_kpts: List[Tuple[float, float, float, int]],
    which: str,
    frame_idx: int,
    patch_radius: int,
    direction: str,
    output_dir: str,
) -> None:
    """
    Render which SIFT/ORB keypoints were considered for a frame in Pass 1.1.

    Overlays, on the original frame:
      - the detection mask region (dimmed outside the mask),
      - the HRNet ∪ weak anchor points and their patch circles (cyan),
      - every detected SIFT/ORB keypoint inside the mask (yellow dots).

    Args:
        frame_path: Path to the frame image.
        debug: The debug dict returned by _match_weak_guided, holding
            'mask_<which>', 'kp_<which>', 'detector', and the band-fallback flags.
        anchor_kpts: HRNet ∪ weak anchor tuples (x, y, conf, ch_idx) for this frame.
        which: 'src' or 'dst' — selects which side's mask/keypoints to draw.
        frame_idx: Frame index in the video.
        patch_radius: Patch radius (px) used to build the anchor mask.
        direction: Context tag, e.g. 'pass1_1_forward'.
        output_dir: Directory to save the output image.
    """
    img = cv2.imread(frame_path)
    if img is None:
        return

    mask = debug.get(f"mask_{which}")
    kps = debug.get(f"kp_{which}", []) or []
    detector = debug.get("detector", "?")
    band_fallback = debug.get(f"band_fallback_{which}", False)

    # Dim the area outside the detection mask so the considered region stands out.
    if mask is not None and mask.shape[:2] == img.shape[:2]:
        dark = (img * 0.35).astype(np.uint8)
        keep = mask.astype(bool)
        img[~keep] = dark[~keep]

    # Anchor points + patch circles (skipped when the band fallback was used,
    # since then no anchors seeded the mask).
    if not band_fallback:
        for x, y, conf, _ in anchor_kpts:
            c = (int(round(x)), int(round(y)))
            cv2.circle(img, c, patch_radius, (200, 200, 0), 1)
            cv2.circle(img, c, 4, (255, 255, 0), -1)

    # Detected SIFT/ORB keypoints that were actually considered (inside the mask).
    for kp in kps:
        x, y = kp.pt
        cv2.circle(img, (int(round(x)), int(round(y))), 2, (0, 220, 255), -1)

    region = "BAND (no anchors)" if band_fallback else f"{len(anchor_kpts)} anchors"
    header = (f"Frame {frame_idx} [{which}] | {direction} | {detector} | "
              f"considered kpts: {len(kps)} | {region}")
    cv2.rectangle(img, (0, 0), (len(header) * 9 + 10, 26), (0, 0, 0), -1)
    cv2.putText(img, header, (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (255, 255, 255), 1, cv2.LINE_AA)

    os.makedirs(output_dir, exist_ok=True)
    fname = f"cand_{frame_idx:05d}_{direction}.jpg"
    cv2.imwrite(os.path.join(output_dir, fname), img, [cv2.IMWRITE_JPEG_QUALITY, 85])


def save_heading_visualization(
    frame_path: str,
    H: np.ndarray,
    frame_idx: int,
    avg_error: float,
    direction: str,
    output_dir: str,
) -> None:
    """
    Render the camera heading (court look direction) for a Pass 1.1 frame.

    The heading is the on-court direction that corresponds to looking "up" the
    image (toward the far side of the court). It is computed by mapping the image
    centre and a point above it through H (image → world inches); the world-space
    vector between them gives the bearing, drawn as an arrow from the image centre
    and annotated with its court-frame angle.

    Args:
        frame_path: Path to the frame image.
        H: Homography (image → world inches) selected for this frame.
        frame_idx: Frame index in the video.
        avg_error: Reprojection error in inches (may be inf for soft-validated H).
        direction: Chain direction the H came from ('forward'/'backward').
        output_dir: Directory to save the output image.
    """
    img = cv2.imread(frame_path)
    if img is None or H is None:
        return
    h_img, w_img = img.shape[:2]

    # Image centre and a point one quarter-height above it.
    base = np.array([w_img / 2.0, h_img * 0.6], dtype=np.float32)
    look = np.array([w_img / 2.0, h_img * 0.35], dtype=np.float32)

    def _to_world(pt: np.ndarray) -> Optional[np.ndarray]:
        v = H @ np.array([pt[0], pt[1], 1.0])
        if abs(v[2]) < 1e-9:
            return None
        return v[:2] / v[2]

    w_base = _to_world(base)
    w_look = _to_world(look)
    if w_base is None or w_look is None:
        return

    # World-frame bearing: 0deg = +x (toward right basket), CCW positive.
    dvec = w_look - w_base
    bearing = float(np.degrees(np.arctan2(-dvec[1], dvec[0])))

    p0 = (int(round(base[0])), int(round(base[1])))
    p1 = (int(round(look[0])), int(round(look[1])))
    cv2.arrowedLine(img, p0, p1, (0, 0, 0), 6, cv2.LINE_AA, tipLength=0.3)
    cv2.arrowedLine(img, p0, p1, (0, 200, 255), 3, cv2.LINE_AA, tipLength=0.3)
    cv2.circle(img, p0, 5, (0, 200, 255), -1)

    err_txt = f"{avg_error:.2f}in" if avg_error < float('inf') else "n/a"
    header = (f"Frame {frame_idx} | heading: {bearing:+.1f}deg (court) | "
              f"src: {direction} | avg_err: {err_txt}")
    cv2.rectangle(img, (0, 0), (len(header) * 9 + 10, 26), (0, 0, 0), -1)
    cv2.putText(img, header, (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (255, 255, 255), 1, cv2.LINE_AA)

    os.makedirs(output_dir, exist_ok=True)
    fname = f"heading_{frame_idx:05d}.jpg"
    cv2.imwrite(os.path.join(output_dir, fname), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
