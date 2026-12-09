#!/usr/bin/env python3
"""
Geometrically Correct Homography Averaging and Temporal Consistency

This module provides:
1. Corner-refit averaging: Warp corners through H matrices, average positions, refit H
   This is mathematically correct (homographies live on a manifold, not vector space)
2. Outlier detection: Flag frames where H diverges from median of neighbors

Author: CV System
Date: 2025
"""

import numpy as np
import cv2
from typing import Dict, List, Optional


def average_homographies(
    H_list: List[np.ndarray],
    weights: Optional[List[float]] = None,
    image_size: tuple = (1920, 1080)
) -> Optional[np.ndarray]:
    """
    Weighted average of homography matrices via corner-position averaging.

    Method:
    1. Define court corners in image space
    2. Warp corners through each H to world space
    3. Compute weighted mean of warped corner positions
    4. Refit H from original corners → averaged positions using cv2.findHomography

    Args:
        H_list: List of 3x3 homography matrices to average
        weights: Optional list of weights for each H (default: uniform)
        image_size: Tuple (width, height) of image for corner positions

    Returns:
        Averaged 3x3 homography matrix, or None if averaging fails
    """
    if not H_list or all(H is None for H in H_list):
        return None

    # Filter out None values
    valid_H = [H for H in H_list if H is not None]
    if not valid_H:
        return None

    # Use uniform weights if not provided
    if weights is None:
        weights = [1.0 / len(valid_H)] * len(valid_H)
    else:
        # Filter weights to match valid H count
        valid_weights = [w for H, w in zip(H_list, weights) if H is not None]
        # Normalize
        weight_sum = sum(valid_weights)
        if weight_sum > 0:
            valid_weights = [w / weight_sum for w in valid_weights]
        else:
            valid_weights = [1.0 / len(valid_H)] * len(valid_H)
        weights = valid_weights

    # Define court corners in image space (normalized to [0, 1])
    # These are the corners of a bounding box around the image
    w, h = image_size
    corners_image = np.array([
        [0, 0],
        [w - 1, 0],
        [w - 1, h - 1],
        [0, h - 1]
    ], dtype=np.float32)

    try:
        # Warp corners through each H and compute weighted mean
        warped_corners_list = []
        for H in valid_H:
            # Convert corners to homogeneous coordinates
            corners_h = np.column_stack([corners_image, np.ones(4)])
            # Project through H
            warped_h = (H @ corners_h.T).T
            warped = warped_h[:, :2] / warped_h[:, 2:3]
            warped_corners_list.append(warped)

        # Weighted mean of warped corners
        warped_corners_avg = np.zeros((4, 2), dtype=np.float32)
        for i, (corners, w) in enumerate(zip(warped_corners_list, weights)):
            warped_corners_avg += w * corners

        # Refit H from original corners → averaged positions
        H_avg, status = cv2.findHomography(
            corners_image,
            warped_corners_avg,
            cv2.RANSAC,
            ransacReprojThreshold=1.0
        )

        if H_avg is None:
            # If RANSAC fails, use least squares instead
            H_avg, _ = cv2.findHomography(
                corners_image,
                warped_corners_avg,
                cv2.LSMEDIAN
            )

        return H_avg

    except Exception as e:
        print(f"Error averaging homographies: {e}")
        return None


def detect_outliers(
    H_dict: Dict[int, Optional[np.ndarray]],
    window: int = 5,
    threshold: float = 0.15
) -> List[int]:
    """
    Detect outlier frames where H diverges from median of neighbors.

    Uses Frobenius norm relative difference:
    outlier_score = ||H_i - H_median||_F / ||H_median||_F

    Args:
        H_dict: Dictionary mapping frame index → H or None
        window: Window size (neighbors on each side)
        threshold: Frobenius ratio threshold for outlier detection (default: 0.15 = 15%)

    Returns:
        List of frame indices flagged as outliers
    """
    outliers = []

    # Get sorted frame indices with valid H
    valid_frames = sorted([k for k, v in H_dict.items() if v is not None])

    if len(valid_frames) < 3:
        return outliers

    for frame_idx in valid_frames:
        # Find neighbors within window
        neighbors = [
            f for f in valid_frames
            if f != frame_idx and abs(f - frame_idx) <= window
        ]

        if len(neighbors) < 2:
            # Not enough neighbors to compute median
            continue

        neighbor_H = [H_dict[f] for f in neighbors]

        # Compute median of neighbor H matrices using Frobenius center
        # Approximate: take element-wise median (simple, fast, good enough)
        neighbor_stack = np.array(neighbor_H)  # (N, 3, 3)
        H_median = np.median(neighbor_stack, axis=0)

        # Compute outlier score
        H_diff = np.linalg.norm(H_dict[frame_idx] - H_median, 'fro')
        H_norm = np.linalg.norm(H_median, 'fro')

        if H_norm > 1e-9:
            outlier_score = H_diff / H_norm
        else:
            outlier_score = float('inf')

        if outlier_score > threshold:
            outliers.append(frame_idx)

    return outliers


def smooth_outliers(
    H_dict: Dict[int, Optional[np.ndarray]],
    outlier_frames: List[int],
    window: int = 5,
    image_size: tuple = (1920, 1080)
) -> Dict[int, Optional[np.ndarray]]:
    """
    Smooth outlier frames using weighted average of neighbors.

    Args:
        H_dict: Dictionary mapping frame index → H or None
        outlier_frames: List of frame indices to smooth
        window: Window size (neighbors on each side)
        image_size: Tuple (width, height) for corner positions

    Returns:
        Updated H_dict with smoothed values for outlier frames
    """
    H_dict_smoothed = H_dict.copy()
    # H_dict itself is never mutated in this loop (only the H_dict_smoothed
    # copy is), so valid_frames is the same set for every outlier -- hoisted
    # out of the loop instead of re-sorting it per outlier frame.
    valid_frames = sorted([k for k, v in H_dict.items() if v is not None])

    for frame_idx in outlier_frames:
        # Find neighbors within window
        neighbors = [
            f for f in valid_frames
            if f != frame_idx and abs(f - frame_idx) <= window
        ]

        if not neighbors:
            continue

        # Compute inverse-distance weights
        distances = [abs(frame_idx - f) for f in neighbors]
        inv_distances = [1.0 / (d + 1) for d in distances]  # +1 to avoid division by zero
        weight_sum = sum(inv_distances)
        weights = [w / weight_sum for w in inv_distances]

        # Average using corner-refit
        neighbor_H = [H_dict[f] for f in neighbors]
        H_smoothed = average_homographies(neighbor_H, weights, image_size)

        if H_smoothed is not None:
            # Validity guard: average_homographies refits from just 4
            # averaged corner points, which is a minimal (degenerate-prone)
            # configuration -- a small upstream perturbation to the
            # neighbor H's can occasionally push the refit into a wrong
            # (e.g. orientation-flipped) solution. Since the neighbors
            # feeding this average were themselves accepted as non-outliers,
            # their determinant sign is a reliable reference: if the smoothed
            # result disagrees with the neighbor majority, the refit failed
            # -- keep the original (unsmoothed) H for this frame instead of
            # replacing a merely-flagged-as-noisy value with a worse one.
            neighbor_signs = [np.linalg.det(H) >= 0 for H in neighbor_H]
            majority_sign = sum(neighbor_signs) >= len(neighbor_signs) / 2
            if (np.linalg.det(H_smoothed) >= 0) == majority_sign:
                H_dict_smoothed[frame_idx] = H_smoothed
            # else: leave H_dict_smoothed[frame_idx] as the original H_dict value

    return H_dict_smoothed
