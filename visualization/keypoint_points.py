#!/usr/bin/env python3
"""
Keypoint visualization on original frames.

Draws detected HRNet keypoints (colored circles + name labels) on the
original frame image for each accepted Pass 1 frame.

Output: keypoint_viz/<frame_name>.jpg
"""

import os
import cv2
import numpy as np
from typing import Dict, Tuple


def save_keypoint_viz(
    frame_path: str,
    keypoints_dict: dict,
    keypoints_to_channels: dict,
    avg_error: float,
    frame_idx: int,
    output_dir: str,
) -> None:
    """
    Draw detected HRNet keypoints on the frame and save to output_dir.

    Keypoint circle color by confidence:
      green  >= 0.7
      yellow >= 0.4
      red     < 0.4

    Args:
        frame_path: Path to the original extracted frame JPG.
        keypoints_dict: {channel_idx: {'coordinates': (x,y), 'score': float}}
        keypoints_to_channels: {channel_idx: keypoint_name}
        avg_error: Average reprojection error for this frame (inches).
        frame_idx: Frame index in the video.
        output_dir: Directory to save the output image.
    """
    img = cv2.imread(frame_path)
    if img is None:
        return

    for ch_idx, kpt in keypoints_dict.items():
        x, y = kpt['coordinates']
        score = kpt.get('score', 0.0)
        x, y = int(round(x)), int(round(y))
        name = keypoints_to_channels.get(ch_idx, str(ch_idx))

        if score >= 0.7:
            color = (0, 220, 0)      # green
        elif score >= 0.4:
            color = (0, 200, 220)    # yellow
        else:
            color = (0, 80, 220)     # red

        cv2.circle(img, (x, y), 7, color, -1)
        cv2.circle(img, (x, y), 7, (255, 255, 255), 1)

        label = f"{name} ({score:.2f})"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
        cv2.rectangle(img, (x + 9, y - th - 3), (x + 9 + tw + 2, y + 3), (0, 0, 0), -1)
        cv2.putText(img, label, (x + 10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                    (255, 255, 255), 1, cv2.LINE_AA)

    header = f"Frame {frame_idx} | kpts: {len(keypoints_dict)} | avg_err: {avg_error:.2f}in"
    cv2.rectangle(img, (0, 0), (len(header) * 9 + 10, 28), (0, 0, 0), -1)
    cv2.putText(img, header, (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (255, 255, 255), 1, cv2.LINE_AA)

    os.makedirs(output_dir, exist_ok=True)
    fname = f"frame_{frame_idx:05d}.jpg"
    cv2.imwrite(os.path.join(output_dir, fname), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
