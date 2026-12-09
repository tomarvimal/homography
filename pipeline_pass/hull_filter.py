#!/usr/bin/env python3
"""
Hull percentile filter — post-Pass 1 quality gate.

Single responsibility: given Pass 1 results, compute the 25th percentile
of world-space hull fractions across all accepted frames, then demote any
frame whose hull falls below that threshold back to rejected_frames so
Pass 1.1 can re-fill it using left+right anchors.

Frames demoted here have a valid but under-constrained homography — keypoints
cover too small a region of the court for the H to be reliable outside that
region. Pass 1.1 will produce a better H by chaining from high-coverage
anchor frames on both sides.
"""

import numpy as np
from typing import Dict, Optional, Set, Tuple


def apply_hull_percentile_filter(
    hrnet_results: Dict[int, Optional[np.ndarray]],
    hull_dict: Dict[int, float],
    source_dict: Dict[int, str],
    error_dict: Dict[int, float],
    rejected_frames: Set[int],
    rejection_reason_dict: Dict[int, str],
    percentile: float = 25.0,
) -> Tuple[Dict[int, Optional[np.ndarray]], Set[int], int]:
    """
    Demote Pass 1 frames whose world-space hull fraction is below the
    given percentile of all accepted hull values.

    Args:
        hrnet_results: Pass 1 output {frame_idx: H or None}. Modified in-place.
        hull_dict: {frame_idx: world_hull_fraction} for accepted frames.
        source_dict: {frame_idx: source_tag}. Modified in-place.
        error_dict: {frame_idx: avg_error}. Unchanged — kept for logging.
        rejected_frames: Set of already-rejected frame indices. Modified in-place.
        rejection_reason_dict: {frame_idx: reason}. Modified in-place.
        percentile: Hull percentile threshold (default 25.0).

    Returns:
        hrnet_results: Updated dict (demoted frames set to None).
        rejected_frames: Updated set (demoted frames added).
        n_demoted: Number of frames demoted.
    """
    accepted = [idx for idx, H in hrnet_results.items() if H is not None]
    if not accepted:
        print("  [hull_filter] No accepted frames — skipping.")
        return hrnet_results, rejected_frames, 0

    hull_values = [hull_dict.get(idx, 0.0) for idx in accepted]
    threshold = float(np.percentile(hull_values, percentile))

    print(f"\n{'='*70}")
    print(f"HULL PERCENTILE FILTER")
    print(f"{'='*70}")
    print(f"  Accepted frames      : {len(accepted)}")
    print(f"  Hull percentile      : {percentile}th = {threshold:.4f} "
          f"({threshold*100:.2f}% of court area)")
    print(f"  Hull range           : [{min(hull_values):.4f}, {max(hull_values):.4f}]")

    n_demoted = 0
    for idx in accepted:
        hull = hull_dict.get(idx, 0.0)
        if hull < threshold:
            hrnet_results[idx] = None
            rejected_frames.add(idx)
            source_dict.pop(idx, None)
            rejection_reason_dict[idx] = (
                f"hull_filter (hull={hull:.4f} < p{percentile:.0f}={threshold:.4f})"
            )
            n_demoted += 1

    print(f"  Demoted to Pass 1.1  : {n_demoted} frames")
    print(f"  Remaining in Pass 1  : {len(accepted) - n_demoted} frames")
    print(f"{'='*70}\n")

    return hrnet_results, rejected_frames, n_demoted
