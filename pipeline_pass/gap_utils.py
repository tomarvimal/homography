#!/usr/bin/env python3
"""
Shared helpers used by both Pass 1.1 (weak_guided) and Pass 2 (gap fill).

Single responsibility: gap structure analysis and H selection logic.
"""

import numpy as np
import cv2
from typing import Dict, List, Optional, Tuple

from smooth_h_mat.compute import validate_homography, apply_homography


def _anchor_score(frame_idx: int, error_dict: Dict[int, float], hull_dict: Dict[int, float]) -> tuple:
    err = error_dict.get(frame_idx, float('inf'))
    hull = hull_dict.get(frame_idx, 0.0)
    neg_err = -err if err != float('inf') else -float('inf')
    return (hull, neg_err)


def _find_contiguous_gaps(
    rejected_frames: set,
    valid_frames: list,
    error_dict: Optional[Dict[int, float]] = None,
    hull_dict: Optional[Dict[int, float]] = None,
    anchor_window: int = 10,
) -> list:
    if not rejected_frames:
        return []

    sorted_rejected = sorted(rejected_frames)
    gaps = []
    run = [sorted_rejected[0]]
    for f in sorted_rejected[1:]:
        if f == run[-1] + 1:
            run.append(f)
        else:
            gaps.append(run)
            run = [f]
    gaps.append(run)

    _hull = hull_dict or {}
    _err = error_dict or {}
    result = []
    for run in gaps:
        gap_start, gap_end = run[0], run[-1]
        left_b = None
        left_candidates = [v for v in valid_frames if gap_start - anchor_window <= v < gap_start]
        if left_candidates and (error_dict is not None or hull_dict is not None):
            left_b = max(left_candidates, key=lambda v: _anchor_score(v, _err, _hull))
        if left_b is None:
            left_b = max((v for v in valid_frames if v < gap_start), default=None)

        right_b = None
        right_candidates = [v for v in valid_frames if gap_end < v <= gap_end + anchor_window]
        if right_candidates and (error_dict is not None or hull_dict is not None):
            right_b = max(right_candidates, key=lambda v: _anchor_score(v, _err, _hull))
        if right_b is None:
            right_b = min((v for v in valid_frames if v > gap_end), default=None)

        result.append((run, left_b, right_b))
    return result


def _select_best_H(
    frame_idx: int,
    H_forward: Optional[np.ndarray],
    H_backward: Optional[np.ndarray],
    H_direct: Optional[np.ndarray],
    keypoints_dict_all: Dict[int, dict],
    keypoints_to_channels: Optional[dict],
    keypoint_world_coords_2D: Optional[dict],
    error_threshold: float,
) -> Tuple[Optional[np.ndarray], float, str, float, float, float]:
    ACCEPT_THRESHOLD = 6.0
    TIEBREAK_MARGIN = 0.75

    kpts = keypoints_dict_all.get(frame_idx)
    forward_err, backward_err, direct_err = float('inf'), float('inf'), float('inf')

    if not kpts:
        H = H_forward if H_forward is not None else (H_backward if H_backward is not None else H_direct)
        direction = 'forward' if H_forward is not None else ('backward' if H_backward is not None else 'direct')
        return H, float('inf'), direction, forward_err, backward_err, direct_err

    if H_forward is not None:
        try:
            forward_err, _, _, _, _, _ = validate_homography(
                H_forward, kpts, keypoints_to_channels, keypoint_world_coords_2D, frame_idx
            )
        except Exception:
            pass

    if H_backward is not None:
        try:
            backward_err, _, _, _, _, _ = validate_homography(
                H_backward, kpts, keypoints_to_channels, keypoint_world_coords_2D, frame_idx
            )
        except Exception:
            pass

    if H_direct is not None:
        try:
            direct_err, _, _, _, _, _ = validate_homography(
                H_direct, kpts, keypoints_to_channels, keypoint_world_coords_2D, frame_idx
            )
        except Exception:
            pass

    candidates = []
    if H_forward is not None and forward_err < float('inf'):
        candidates.append((forward_err, 1, H_forward, 'forward'))
    if H_backward is not None and backward_err < float('inf'):
        candidates.append((backward_err, 1, H_backward, 'backward'))
    if H_direct is not None and direct_err < float('inf'):
        candidates.append((direct_err, 0, H_direct, 'direct'))

    if not candidates:
        return None, float('inf'), 'none', forward_err, backward_err, direct_err

    valid = [(err, pri, H, lbl) for err, pri, H, lbl in candidates if err < ACCEPT_THRESHOLD]
    if not valid:
        best_err = min(e for e, _, _, _ in candidates)
        best_lbl = min(candidates, key=lambda x: (x[0], x[1]))[3]
        return None, best_err, best_lbl, forward_err, backward_err, direct_err

    min_err = min(e for e, _, _, _ in valid)
    within_margin = [(err, pri, H, lbl) for err, pri, H, lbl in valid if err <= min_err + TIEBREAK_MARGIN]
    best_err, _, best_H, selected_dir = min(within_margin, key=lambda x: (x[1], x[0]))
    return best_H, best_err, selected_dir, forward_err, backward_err, direct_err


def _compute_world_hull_fraction(
    keypoints_dict: dict,
    H: np.ndarray,
    keypoints_to_channels: dict,
    court_area: float = 676800.0,
) -> float:
    if H is None or len(keypoints_dict) < 3:
        return 0.0
    try:
        image_pts = np.array(
            [v['coordinates'] for k, v in keypoints_dict.items() if k in keypoints_to_channels],
            dtype=np.float32
        )
        if len(image_pts) < 3:
            return 0.0
        world_pts = apply_homography(H, image_pts)
        hull = cv2.convexHull(world_pts.astype(np.float32))
        hull_area = cv2.contourArea(hull)
        return hull_area / court_area if court_area > 0 else 0.0
    except Exception:
        return 0.0
