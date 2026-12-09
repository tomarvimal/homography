import cv2
import numpy as np
from collections import OrderedDict
from typing import List, Tuple, Dict

def apply_homography(H: np.ndarray, points: np.ndarray) -> np.ndarray:
    """
    Apply homography H to a set of points.

    Args:
        H (np.ndarray): Homography matrix.
        points (np.ndarray): Points to transform.

    Returns:
        np.ndarray: Transformed points.
    """
    try:
        num_points = points.shape[0]
        homo_points = np.hstack([points, np.ones((num_points, 1))])
        transformed_homo = (H @ homo_points.T).T
        transformed_points = transformed_homo[:, :2] / transformed_homo[:, 2][:, np.newaxis]
        return transformed_points
    
    except Exception as e:
        raise

def compute_homography_from_keypoints(
    keypts_dicts: OrderedDict,
    keypoints_to_channels: Dict[int, str],
    keypoint_world_coords_2D: Dict[str, Tuple[int, int]]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute homography from keypoints.

    Args:
        keypts_dicts (OrderedDict): Dictionary of keypoints.
        keypoints_to_channels (Dict[int, str]): Mapping of keypoint indices to channel names.
        keypoint_world_coords_2D (Dict[str, Tuple[int, int]]): World coordinates of keypoints.

    Returns:
        Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]: Homography matrix, status, image points, ground points.
    """
    try:
        image_points = []
        ground_points = []

        for idx, data in keypts_dicts.items():
            if idx in keypoints_to_channels:
                key_name = keypoints_to_channels[idx]
                if key_name in keypoint_world_coords_2D:
                    image_coord = data['coordinates']
                    ground_coord = keypoint_world_coords_2D[key_name]

                    image_points.append(image_coord)
                    ground_points.append(ground_coord)

        if len(image_points) < 4:
            raise ValueError("Need at least 4 valid correspondences to compute homography.")

        image_points = np.array(image_points, dtype=np.float32)
        ground_points = np.array(ground_points, dtype=np.float32)

        H, status = cv2.findHomography(image_points, ground_points, cv2.RANSAC, 7.0)
        return H, status, image_points, ground_points
    
    except Exception as e:
        raise

def validate_homography(
    H: np.ndarray,
    keypts_dicts: OrderedDict,
    keypoints_to_channels: Dict[int, str],
    keypoint_world_coords_2D: Dict[str, Tuple[int, int]],
    frame: int
) -> Tuple[float, float, np.ndarray, np.ndarray, np.ndarray, list]:
    """
    Validate homography by comparing predicted and ground truth points.

    Args:
        H (np.ndarray): Homography matrix.
        keypts_dicts (OrderedDict): Dictionary of keypoints.
        keypoints_to_channels (Dict[int, str]): Mapping of keypoint indices to channel names.
        keypoint_world_coords_2D (Dict[str, Tuple[int, int]]): World coordinates of keypoints.
        frame (int): Frame number.

    Returns:
        Tuple containing:
            - avg_error (float): Average reprojection error
            - max_error (float): Maximum reprojection error
            - ground_points (np.ndarray): Ground truth points
            - predicted_ground_points (np.ndarray): Predicted points by homography
            - errors (np.ndarray): Individual reprojection errors
            - labels (list): Point labels
    """
    try:
        image_points = []
        ground_points = []
        labels = []

        # Extract matching points
        for idx, data in keypts_dicts.items():
            if idx in keypoints_to_channels:
                key_name = keypoints_to_channels[idx]
                if key_name in keypoint_world_coords_2D:
                    image_coord = data['coordinates']
                    ground_coord = keypoint_world_coords_2D[key_name]

                    image_points.append(image_coord)
                    ground_points.append(ground_coord)
                    labels.append(key_name)

        # Convert to numpy arrays
        image_points = np.array(image_points, dtype=np.float32)
        ground_points = np.array(ground_points, dtype=np.float32)

        # Apply homography to get predicted ground points
        predicted_ground_points = apply_homography(H, image_points)
        
        # Calculate reprojection errors
        errors = np.linalg.norm(predicted_ground_points - ground_points, axis=1)
        avg_error = np.mean(errors)
        max_error = np.max(errors)

        # # Print validation results
        # print(f"Average reprojection error for frame {frame}: {avg_error:.3f}")
        # print(f"Max reprojection error for frame {frame}: {max_error:.3f}\n")

        return avg_error, max_error, ground_points, predicted_ground_points, errors, labels

    except Exception as e:
        print(f"Error in validate_homography: {e}")
        raise