import cv2
import numpy as np
import pytest

H_TRUE = np.array([[1.2, 0.1, 30.0],
                   [0.05, 0.9, -10.0],
                   [0.0005, 0.0002, 1.0]])


# ---------- helpers (later these become imports from your own code) ----------
def warp(points, H):
    pts = points.reshape(-1, 1, 2).astype(np.float64)
    return cv2.perspectiveTransform(pts, H).reshape(-1, 2)


def normalize(H):
    return H / H[2, 2]


def reproj_error(src, dst, H):
    """Per-point distance in pixels between warped src and dst."""
    return np.linalg.norm(warp(src, H) - dst, axis=1)


@pytest.fixture
def src_points():
    xs, ys = np.meshgrid(np.linspace(0, 400, 5), np.linspace(0, 300, 4))
    return np.stack([xs.ravel(), ys.ravel()], axis=1)      # 20 points


# ---------- tests ----------
def test_identity_when_points_unchanged(src_points):
    H, _ = cv2.findHomography(src_points, src_points)
    np.testing.assert_allclose(normalize(H), np.eye(3), atol=1e-6)


def test_roundtrip_recovers_known_matrix(src_points):
    dst = warp(src_points, H_TRUE)
    H_est, _ = cv2.findHomography(src_points, dst)
    np.testing.assert_allclose(normalize(H_est), normalize(H_TRUE), rtol=1e-3, atol=1e-3)


def test_inverse_composes_to_identity(src_points):
    dst = warp(src_points, H_TRUE)
    H, _ = cv2.findHomography(src_points, dst)
    np.testing.assert_allclose(normalize(H @ np.linalg.inv(H)), np.eye(3), atol=1e-8)


def test_noise_keeps_error_small(src_points):
    rng = np.random.default_rng(0)
    dst = warp(src_points, H_TRUE) + rng.normal(0, 0.5, (len(src_points), 2))
    H, _ = cv2.findHomography(src_points, dst)
    assert reproj_error(src_points, dst, H).mean() < 1.0


def test_ransac_survives_outliers(src_points):
    rng = np.random.default_rng(0)
    dst = warp(src_points, H_TRUE)
    bad = rng.choice(len(dst), size=4, replace=False)       # corrupt 20% of matches
    dst_corrupt = dst.copy()
    dst_corrupt[bad] += rng.uniform(80, 150, (4, 2))

    H, mask = cv2.findHomography(src_points, dst_corrupt, cv2.RANSAC, 3.0)

    assert mask.sum() >= 15                                  # most good points kept as inliers
    assert reproj_error(src_points, dst, H).max() < 1.0      # judged on the CLEAN points


def test_too_few_points_raises():
    pts = np.array([[0, 0], [10, 0], [10, 10]], dtype=np.float64)
    with pytest.raises(cv2.error):
        cv2.findHomography(pts, pts)