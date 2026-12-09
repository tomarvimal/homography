#!/usr/bin/env python3
"""
Pass 1: HRNet keypoint detection → homography computation → quality gate.

Rejected frames (H=None) are passed to Pass 1.1 (weak-guided) or Pass 2 (blind gap fill).
"""

import numpy as np
import torch
import cv2
import os
from typing import Dict, List, Optional, Tuple

from utils.batch_processing import process_frame_batch, process_single_frame
from smooth_h_mat.compute import compute_homography_from_keypoints, validate_homography, apply_homography

WEAK_CONF_MIN = 0.1  # below this, keypoint is ignored entirely




def _anchor_score(frame_idx: int, error_dict: Dict[int, float], hull_dict: Dict[int, float]) -> tuple:
    err = error_dict.get(frame_idx, float('inf'))
    hull = hull_dict.get(frame_idx, 0.0)
    neg_err = -err if err != float('inf') else -float('inf')
    return (hull, neg_err)


def _compute_keypoint_hull_area(keypoints_dict: dict, image_size: tuple) -> float:
    if len(keypoints_dict) < 3:
        return 0.0
    pts = np.array([v['coordinates'] for v in keypoints_dict.values()], dtype=np.float32)
    hull = cv2.convexHull(pts)
    hull_area = cv2.contourArea(hull)
    image_area = image_size[0] * image_size[1]
    return hull_area / image_area if image_area > 0 else 0.0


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


def _extract_weak_keypoints(
    keypoints_dict: dict,
    min_confidence: float,
) -> List[Tuple[float, float, float, int]]:
    """
    Return list of (x, y, conf, channel_idx) for keypoints with
    conf in (WEAK_CONF_MIN, min_confidence) — detected but below the acceptance threshold.
    """
    weak = []
    for ch_idx, v in keypoints_dict.items():
        score = v.get('score', 0.0)
        if WEAK_CONF_MIN < score < min_confidence:
            x, y = v['coordinates']
            weak.append((float(x), float(y), float(score), int(ch_idx)))
    return weak


def _reject_frame(
    frame_idx: int,
    keypoints_dict: dict,
    hrnet_results: dict,
    rejected_frames: set,
    keypoints_dict_all: dict,
    weak_keypoints_dict: dict,
    min_confidence: float,
    store_keypoints: bool = True,
):
    hrnet_results[frame_idx] = None
    rejected_frames.add(frame_idx)
    if store_keypoints and keypoints_dict:
        keypoints_dict_all[frame_idx] = keypoints_dict
    weak = _extract_weak_keypoints(keypoints_dict, min_confidence)
    if weak:
        weak_keypoints_dict[frame_idx] = weak


def _process_frame_result(
    frame_idx: int,
    keypoints_dict: dict,
    orig_size: tuple,
    hrnet_results: dict,
    source_dict: dict,
    error_dict: dict,
    hull_dict: dict,
    rejected_frames: set,
    keypoints_dict_all: dict,
    weak_keypoints_dict: dict,
    rejection_reason_dict: dict,
    keypoints_to_channels: dict,
    keypoint_world_coords_2D: dict,
    min_confidence: float,
    error_threshold: float,
    avg_error_threshold: float,
    max_error_threshold: float,
    area_threshold: float,
) -> Tuple[bool, Optional[np.ndarray]]:
    """
    Process a single frame's keypoint result.
    Returns (accepted, H) where H is the accepted homography or None.
    """
    def _reject(reason: str, store_kpts: bool = True):
        _reject_frame(frame_idx, keypoints_dict, hrnet_results, rejected_frames,
                      keypoints_dict_all, weak_keypoints_dict, min_confidence, store_kpts)
        rejection_reason_dict[frame_idx] = reason
        return False, None

    if len(keypoints_dict) < 4:
        return _reject(f"too_few_keypoints (detected={len(keypoints_dict)}, need>=4)", store_kpts=False)

    H, status, image_pts, ground_pts = compute_homography_from_keypoints(
        keypoints_dict, keypoints_to_channels, keypoint_world_coords_2D
    )
    if H is None:
        return _reject("homography_failed (findHomography returned None)", store_kpts=False)

    avg_error, max_error, _, _, _, _ = validate_homography(
        H, keypoints_dict, keypoints_to_channels, keypoint_world_coords_2D, frame_idx
    )
    error_dict[frame_idx] = avg_error

    # Gate 1: dual-error rejection
    if max_error > max_error_threshold and avg_error > avg_error_threshold:
        return _reject(
            f"gate1_dual_error (avg={avg_error:.2f}>{avg_error_threshold}, "
            f"max={max_error:.2f}>{max_error_threshold})"
        )

    # Gate 2: standard quality gate
    # A frame passes if error is excellent (< 4in) regardless of coverage,
    # OR if error < error_threshold AND spatial coverage is sufficient.
    n_kpts = len(keypoints_dict)
    hull_frac = _compute_keypoint_hull_area(keypoints_dict, orig_size)
    hrnet_ok = (n_kpts > 7) or (hull_frac >= area_threshold)
    excellent_error = avg_error < 4.0
    if not (excellent_error or (avg_error < error_threshold and hrnet_ok)):
        return _reject(
            f"gate2_quality (avg_err={avg_error:.2f}, threshold={error_threshold}, "
            f"n_kpts={n_kpts}, hull={hull_frac:.3f}, hrnet_ok={hrnet_ok})"
        )

    hrnet_results[frame_idx] = H
    source_dict[frame_idx] = 'Pass 1: HRNet'
    hull_dict[frame_idx] = _compute_world_hull_fraction(keypoints_dict, H, keypoints_to_channels)
    keypoints_dict_all[frame_idx] = keypoints_dict      # enable keypoint_viz for accepted frames
    return True, H


def run_hrnet_pass(
    image_files: List[str],
    device,
    model,
    keypoints_to_channels: dict,
    keypoint_world_coords_2D: dict,
    batch_size: int = 1,
    min_confidence: float = 0.3,
    error_threshold: float = 7.0,
    avg_error_threshold: float = 7.0,
    max_error_threshold: float = 15.0,
    area_threshold: float = 0.10,
    match_viz_dir: Optional[str] = None,
) -> Tuple[Dict[int, Optional[np.ndarray]], int, int, Dict[int, str], Dict[int, float], set, Dict[int, dict], Dict[int, float], Dict[int, list]]:
    """
    Pass 1: HRNet keypoint detection → homography → quality gate.

    Returns:
        hrnet_results, n_valid, n_total, source_dict, error_dict,
        rejected_frames, keypoints_dict_all, hull_dict, weak_keypoints_dict,
        rejection_reason_dict
    """
    hrnet_results: Dict[int, Optional[np.ndarray]] = {}
    source_dict: Dict[int, str] = {}
    error_dict: Dict[int, float] = {}
    hull_dict: Dict[int, float] = {}
    rejected_frames: set = set()
    keypoints_dict_all: Dict[int, dict] = {}
    weak_keypoints_dict: Dict[int, list] = {}
    rejection_reason_dict: Dict[int, str] = {}
    n_valid = 0
    n_total = len(image_files)

    print(f"\n{'='*70}")
    print(f"PASS 1: HRNet Keypoint Detection & Homography Computation")
    print(f"{'='*70}")
    print(f"Processing {n_total} frames")
    print(f"  Batch size: {batch_size}")
    print(f"  Dual-error rejection: max_error > {max_error_threshold} AND avg_error > {avg_error_threshold} inches")
    print(f"  Standard gate: avg_error < 4.0in (excellent) OR (avg_error < {error_threshold}in AND (n_kpts>7 OR hull>={area_threshold*100:.0f}%))")
    print(f"  Weak keypoint range: ({WEAK_CONF_MIN}, {min_confidence}) — used by Pass 1.1\n")

    if batch_size > 1:
        num_batches = (n_total + batch_size - 1) // batch_size
        for batch_idx in range(num_batches):
            batch_start_idx = batch_idx * batch_size
            batch_end_idx = min(batch_start_idx + batch_size, n_total)
            batch_paths = image_files[batch_start_idx:batch_end_idx]
            print(f"Batch {batch_idx + 1}/{num_batches} (frames {batch_start_idx}-{batch_end_idx - 1})", end=" ")
            try:
                with torch.no_grad():
                    batch_results = process_frame_batch(batch_paths, device, model, min_confidence)
                for frame_offset, (keypoints_dict, orig_size, original_img) in enumerate(batch_results):
                    frame_idx = batch_start_idx + frame_offset
                    try:
                        accepted, H_new = _process_frame_result(
                            frame_idx, keypoints_dict, orig_size,
                            hrnet_results, source_dict, error_dict, hull_dict,
                            rejected_frames, keypoints_dict_all, weak_keypoints_dict,
                            rejection_reason_dict,
                            keypoints_to_channels, keypoint_world_coords_2D,
                            min_confidence, error_threshold, avg_error_threshold,
                            max_error_threshold, area_threshold,
                        )
                        if accepted:
                            n_valid += 1
                    except Exception:
                        hrnet_results[frame_idx] = None
                print("✓")
            except Exception as e:
                print(f"✗ Error: {e}")
                for offset in range(len(batch_paths)):
                    hrnet_results[batch_start_idx + offset] = None
    else:
        for frame_idx, image_path in enumerate(image_files):
            if (frame_idx + 1) % 100 == 0 or frame_idx == 0:
                print(f"Frame {frame_idx + 1}/{n_total}", end=" ")
            try:
                with torch.no_grad():
                    keypoints_dict, orig_size, original_img = process_single_frame(
                        image_path, device, model, min_confidence
                    )
                accepted, H_new = _process_frame_result(
                    frame_idx, keypoints_dict, orig_size,
                    hrnet_results, source_dict, error_dict, hull_dict,
                    rejected_frames, keypoints_dict_all, weak_keypoints_dict,
                    rejection_reason_dict,
                    keypoints_to_channels, keypoint_world_coords_2D,
                    min_confidence, error_threshold, avg_error_threshold,
                    max_error_threshold, area_threshold,
                )
                if accepted:
                    n_valid += 1
                if (frame_idx + 1) % 100 == 0:
                    print("✓" if accepted else "(rejected)")
            except Exception:
                hrnet_results[frame_idx] = None

    print(f"\nPass 1 complete: {n_valid}/{n_total} frames accepted ({100*n_valid/n_total:.1f}%)")
    print(f"  Rejected: {len(rejected_frames)}  |  Weak-keypoint frames: {len(weak_keypoints_dict)}")

    if match_viz_dir and rejected_frames:
        _save_rejection_diagnostics(
            match_viz_dir, rejected_frames, hrnet_results, image_files, keypoints_dict_all
        )

    return (hrnet_results, n_valid, n_total, source_dict, error_dict,
            rejected_frames, keypoints_dict_all, hull_dict, weak_keypoints_dict,
            rejection_reason_dict)


def _save_rejection_diagnostics(match_viz_dir, rejected_frames, hrnet_results, image_files, keypoints_dict_all):
    from pipeline_pass.pass2_gap_fill import _compute_feature_delta_H
    os.makedirs(match_viz_dir, exist_ok=True)
    try:
        from visualization.gap_fill_viz import save_match_visualization
    except ImportError:
        return

    valid_sorted = sorted([k for k, v in hrnet_results.items() if v is not None])
    print(f"\n  Saving Pass 1 rejection diagnostics to: {match_viz_dir}")
    n_saved = 0
    for rej in sorted(rejected_frames):
        left = max((v for v in valid_sorted if v < rej), default=None)
        right = min((v for v in valid_sorted if v > rej), default=None)
        if left is not None and right is not None:
            anchor = left if (rej - left) <= (right - rej) else right
        elif left is not None:
            anchor = left
        elif right is not None:
            anchor = right
        else:
            continue

        direction = 'fwd' if anchor < rej else 'bwd'
        H_delta, kp_src, kp_dst, inlier_matches = _compute_feature_delta_H(anchor, rej, image_files)
        if H_delta is not None and kp_src is not None:
            save_match_visualization(
                image_files[anchor], image_files[rej],
                kp_src, kp_dst, inlier_matches,
                src_idx=anchor, dst_idx=rej,
                direction=f'hrnet_rejected_{direction}',
                output_dir=match_viz_dir,
            )
            n_saved += 1
        else:
            try:
                img_a = cv2.imread(image_files[anchor])
                img_r = cv2.imread(image_files[rej])
                if img_a is not None and img_r is not None:
                    h = 540
                    def _rh(im):
                        r = h / im.shape[0]
                        return cv2.resize(im, (int(im.shape[1] * r), h))
                    canvas = np.concatenate([_rh(img_a), _rh(img_r)], axis=1)
                    cv2.putText(canvas,
                        f"Frame {anchor} (anchor) vs {rej} (rejected) — NO MATCH",
                        (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    fname = f"match_{anchor:05d}_to_{rej:05d}_hrnet_rejected_{direction}_nomatch.jpg"
                    cv2.imwrite(os.path.join(match_viz_dir, fname), canvas,
                                [cv2.IMWRITE_JPEG_QUALITY, 85])
                    n_saved += 1
            except Exception:
                pass
    print(f"  Saved {n_saved} rejection diagnostic images")
