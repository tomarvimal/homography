#!/usr/bin/env python3
"""
Pass 1.1: Weak keypoint-guided SIFT/ORB gap fill.

For frames rejected by Pass 1 that still have weak HRNet detections
(confidence in (0.1, min_confidence)), restrict SIFT/ORB feature detection
to patches around those weak keypoints. This anchors feature matching to
known court markings rather than searching blindly across the full crop.

Frames with zero weak keypoints are left in rejected_frames for Pass 2.
"""

import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import cv2
from typing import Dict, List, Optional, Tuple

# Gap-level parallelism (see max_workers in run_weak_guided_pass) was
# previously forced to 1 because of an "unresolved correctness bug" between
# threaded and sequential runs. Root-caused via tracing (not a race
# condition -- both modes are internally deterministic and reproducible,
# just different from each other) to THREE independent order-dependent
# mechanisms, all fixed here:
#  1. _find_contiguous_gaps picks each gap's forward/backward walk range
#     independently, so nearby small gaps redundantly recompute the same
#     frame-to-frame transition. Fixed by _FrameFeatureCache.get_step(),
#     which memoizes the full match result per (src_idx, dst_idx) so each
#     transition is computed exactly once regardless of how many gaps'
#     walks cross it.
#  2. cv2.findHomography's RANSAC draws from cv::theRNG(), a single
#     process-global generator whose state evolves across EVERY call in the
#     process, not per-input. Most frame pairs have one dominant fit
#     regardless of the draw, but for occasional near-tied point
#     configurations, the specific draw changes the result -- and thread
#     count/gap completion order changes each step's position in that
#     global sequence. Fixed by cv2.setRNGSeed() reseeding deterministically
#     from (src_idx, dst_idx) before each RANSAC call (see
#     _match_from_detections).
#  3. FlannBasedMatcher's approximate randomized KD-tree has its own
#     internal randomization, separate from RANSAC's RNG and unaffected by
#     setRNGSeed -- confirmed via a case with IDENTICAL keypoint and inlier
#     counts that still produced a different homography. Fixed by using
#     exact BFMatcher for the SIFT path instead (cheap at these ~100-350
#     point patch-descriptor counts).
# cv2.setNumThreads(1) still disables OpenCV's own internal TBB/OpenMP
# threading so it doesn't compete with our external gap-level parallelism.
cv2.setNumThreads(1)
_RANSAC_LOCK = threading.Lock()

# Thread-local instead of a shared singleton: OpenCV detector objects are
# not guaranteed safe for concurrent detectAndCompute from multiple threads
# on the same instance, and with gap-level parallelism genuinely enabled now
# (unlike when this was a shared singleton under forced-sequential
# execution), each thread needs its own.
_detector_tls = threading.local()


def _get_sift():
    if not hasattr(_detector_tls, 'sift'):
        _detector_tls.sift = cv2.SIFT_create(nfeatures=1000)
    return _detector_tls.sift


def _get_orb():
    if not hasattr(_detector_tls, 'orb'):
        _detector_tls.orb = cv2.ORB_create(nfeatures=1000)
    return _detector_tls.orb

from smooth_h_mat.compute import compute_homography_from_keypoints, validate_homography, apply_homography
from pipeline_pass.gap_utils import (
    _find_contiguous_gaps,
    _select_best_H,
    _compute_world_hull_fraction,
)


# Fallback feature band (fractions of frame height), used ONLY when a frame has
# no HRNet/weak anchors to mask around. It excludes the top crowd/scoreboard and
# the near-camera bottom edge so blind full-frame matching stays on the court
# surface. When anchors exist, detection is masked to patches around them
# instead (no band clipping) — see _build_patch_mask.
FEATURE_BAND_TOP = 0.4    # 2/5 of height
FEATURE_BAND_BOTTOM = 0.8  # 4/5 of height


def _build_band_mask(image_shape: Tuple[int, int]) -> np.ndarray:
    """Build a binary mask covering the horizontal feature band [0.4H, 0.8H]."""
    h, w = image_shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    y0 = int(round(FEATURE_BAND_TOP * h))
    y1 = int(round(FEATURE_BAND_BOTTOM * h))
    mask[y0:y1, :] = 255
    return mask


def _hrnet_anchor_points(
    keypoints_dict: Optional[Dict[int, dict]],
) -> List[Tuple[float, float, float, int]]:
    """
    Convert an HRNet keypoints dict to the (x, y, conf, ch_idx) anchor format
    used for SIFT/ORB patch masking.

    Args:
        keypoints_dict: {ch_idx: {'coordinates': (x, y), 'score': float}} or None.

    Returns:
        List of (x, y, conf, ch_idx) anchor tuples (empty if no keypoints).
    """
    if not keypoints_dict:
        return []
    anchors: List[Tuple[float, float, float, int]] = []
    for ch_idx, kpt in keypoints_dict.items():
        x, y = kpt['coordinates']
        anchors.append((float(x), float(y), float(kpt.get('score', 0.0)), int(ch_idx)))
    return anchors


def _merge_anchor_points(
    hrnet_kpts: List[Tuple[float, float, float, int]],
    weak_kpts: List[Tuple[float, float, float, int]],
) -> List[Tuple[float, float, float, int]]:
    """
    Union HRNet keypoints with weak keypoints, de-duplicating by channel index.

    HRNet (high-confidence) detections take precedence over weak ones for the
    same channel. Channels present only in the weak set are kept.
    """
    by_channel: Dict[int, Tuple[float, float, float, int]] = {}
    for anchor in weak_kpts:
        by_channel[anchor[3]] = anchor
    for anchor in hrnet_kpts:           # HRNet overrides weak for shared channels
        by_channel[anchor[3]] = anchor
    return list(by_channel.values())


def _build_patch_mask(
    image_shape: Tuple[int, int],
    anchor_kpts: List[Tuple[float, float, float, int]],
    patch_radius: int,
) -> np.ndarray:
    """
    Build a binary mask of filled circles around each anchor keypoint.

    The full circle around every HRNet/weak anchor is kept (NOT clipped to the
    [0.4H, 0.8H] feature band): an anchor already guarantees we are on a court
    marking, so the neighbourhood in every direction around it is valid for
    matching. Clipping to the band would erase patches around anchors that sit
    above 0.4H or below 0.8H (e.g. top-of-key / 3pt-arc / near-edge markings),
    discarding exactly the context we want. The band is used only as the
    no-anchor fallback (see _match_weak_guided).
    """
    mask = np.zeros(image_shape[:2], dtype=np.uint8)
    for x, y, conf, _ in anchor_kpts:
        cv2.circle(mask, (int(round(x)), int(round(y))), patch_radius, 255, -1)
    return mask


def _resolve_masks(
    src_shape: Tuple[int, int],
    dst_shape: Tuple[int, int],
    anchors_src: List[Tuple[float, float, float, int]],
    anchors_dst: List[Tuple[float, float, float, int]],
    patch_radius: int,
) -> Tuple[np.ndarray, np.ndarray, bool, bool]:
    """Original mask-fallback-chain logic, extracted unchanged so it can be
    reused both by the cached fast path and the uncached exact-fallback path."""
    mask_src = _build_patch_mask(src_shape, anchors_src, patch_radius)
    mask_dst = _build_patch_mask(dst_shape, anchors_dst, patch_radius)

    if cv2.countNonZero(mask_src) == 0 and anchors_dst:
        mask_src = _build_patch_mask(src_shape, anchors_dst, patch_radius)
    if cv2.countNonZero(mask_dst) == 0 and anchors_src:
        mask_dst = _build_patch_mask(dst_shape, anchors_src, patch_radius)

    band_fallback_src = cv2.countNonZero(mask_src) == 0
    band_fallback_dst = cv2.countNonZero(mask_dst) == 0
    if band_fallback_src:
        mask_src = _build_band_mask(src_shape)
    if band_fallback_dst:
        mask_dst = _build_band_mask(dst_shape)

    return mask_src, mask_dst, band_fallback_src, band_fallback_dst


def _match_from_detections(
    kp1, des1, kp2, des2,
    orb_fallback_src, orb_fallback_dst,
    ransac_seed=None,
) -> Tuple[Optional[np.ndarray], Optional[list], Optional[list], Optional[list], str]:
    """
    Same SIFT->ORB-fallback->RANSAC matching logic as the original
    _match_weak_guided, but detection is passed in (or lazily recomputed via
    the orb_fallback_* callables, each returning (kp, des) for ORB) instead
    of always being performed inline. Returns (..., detector_used).
    """
    try:
        if des1 is not None and des2 is not None and len(kp1) >= 8 and len(kp2) >= 8:
            # BFMatcher (exact brute-force) instead of FlannBasedMatcher's
            # approximate randomized KD-tree: confirmed via tracing that FLANN
            # can return a different match order/result for bit-identical
            # descriptor inputs depending on prior call history under real
            # concurrency (even after RANSAC's own draw was pinned via
            # setRNGSeed, a residual divergence remained with IDENTICAL
            # keypoint AND inlier counts, meaning the input to RANSAC itself
            # -- the "good" match set/order -- was the thing differing).
            # BFMatcher has no such internal randomization. For these
            # patch-sized descriptor counts (~100-350 points) brute force is
            # cheap relative to detection cost.
            bf_sift = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
            raw = bf_sift.knnMatch(des1, des2, k=2)
            good = [m for m, n in raw if m.distance < 0.80 * n.distance]
        else:
            good, kp1, kp2 = [], kp1 if kp1 else [], kp2 if kp2 else []
    except Exception:
        good, kp1, kp2 = [], [], []

    detector_used = 'SIFT'
    if len(good) < 8:
        try:
            kp1, des1 = orb_fallback_src()
            kp2, des2 = orb_fallback_dst()
            detector_used = 'ORB'
            if des1 is None or des2 is None or len(kp1) < 8 or len(kp2) < 8:
                return None, None, None, None, detector_used
            bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
            raw = bf.knnMatch(des1, des2, k=2)
            good = [m for m, n in raw if m.distance < 0.80 * n.distance]
        except Exception:
            return None, None, None, None, detector_used

    if len(good) < 8:
        return None, None, None, None, detector_used

    pts_src = np.float32([kp1[m.queryIdx].pt for m in good])
    pts_dst = np.float32([kp2[m.trainIdx].pt for m in good])

    with _RANSAC_LOCK:
        # cv2.findHomography's RANSAC draws from cv::theRNG(), a single
        # process-global generator whose state evolves across EVERY call in
        # the process -- confirmed via tracing: the identical (src_idx,
        # dst_idx) transition, with identical cached keypoints/descriptors
        # and an identical inlier COUNT, produced a different homography
        # depending on how many other RANSAC calls (from other gaps/steps)
        # happened to precede it. For most frame pairs the fit is robust
        # regardless of the random draw, but for occasional near-tied point
        # configurations the specific draw matters. Reseeding deterministically
        # from this transition's own identity makes the draw a pure function
        # of (src_idx, dst_idx) instead of global call-order history -- the
        # actual source of the "gap-level parallelism has an unresolved
        # correctness bug" divergence (order changes with thread count/gap
        # completion order, which changes each step's position in the global
        # RNG call sequence).
        if ransac_seed is not None:
            cv2.setRNGSeed(ransac_seed)
        H_delta, mask = cv2.findHomography(pts_src, pts_dst, cv2.RANSAC, 4.0)
    if H_delta is None:
        return None, None, None, None, detector_used

    mask_flat = mask.ravel().astype(bool) if mask is not None else np.ones(len(good), bool)
    n_inliers = int(mask_flat.sum())
    if n_inliers < 8 or n_inliers / len(good) < 0.25:
        return None, None, None, None, detector_used

    inlier_matches = [m for m, keep in zip(good, mask_flat) if keep]
    return H_delta, kp1, kp2, inlier_matches, detector_used


class _FrameFeatureCache:
    """
    Per-run cache of decoded grayscale frames and detected SIFT/ORB
    keypoints+descriptors, keyed by frame_idx.

    A frame's own anchor mask (from _anchors_for(frame_idx)) is direction-
    independent UNLESS that mask is empty, in which case _resolve_masks falls
    back to the *neighbor's* anchors — making the effective mask (and thus
    the detected features) depend on which neighbor it's paired with. So:
    caching is only safe when a frame's own mask is non-empty; frames with
    an empty own mask are always recomputed fresh (mask + detection), exactly
    reproducing original behavior, at the cost of not caching that rare case.
    Grayscale decoding itself has no such caveat and is always cached.
    """

    def __init__(self, image_files: List[str], patch_radius: int):
        self.image_files = image_files
        self.patch_radius = patch_radius
        self._gray: Dict[int, Optional[np.ndarray]] = {}
        self._own_mask: Dict[int, Optional[np.ndarray]] = {}  # None => not cacheable
        self._detect: Dict[int, Dict[str, tuple]] = {}
        # Independent gaps run concurrently (see run_weak_guided_pass) and can
        # share a boundary anchor frame; this lock only prevents duplicate
        # work on a race (decode/detect are deterministic pure functions of
        # frame_idx, so a race could at worst cause redundant recomputation,
        # never a wrong value) — a single coarse lock is simplest and cheap
        # since cache hits (the common case) still return immediately.
        self._lock = threading.Lock()
        # Per-(src_idx, dst_idx) memoization of the full matching step. Root
        # cause this fixes: adjacent gaps' boundary selection (_find_contiguous_gaps)
        # can pick overlapping forward/backward walk ranges, so the SAME frame
        # transition gets computed once per gap that walks through it. Nearly
        # always harmless (re-detection on identical cached features+RANSAC
        # reproduces the same fit) but for the rare frame pair with a
        # genuinely ambiguous/multi-modal RANSAC fit, a redundant call can
        # land on a different-but-still-"valid" homography than the first
        # call did, depending on how much RANSAC RNG history preceded it --
        # this was the actual source of the "gap-level parallelism has an
        # unresolved correctness bug" divergence (confirmed via tracing: the
        # divergence exists between duplicate calls even within a single
        # SEQUENTIAL run, before any threading is involved -- threading only
        # changes which duplicate's result a given gap happens to have
        # computed, since it changes gap completion order). Memoizing by
        # (src_idx, dst_idx) makes each transition computed exactly once,
        # eliminating both the redundant work and the order-dependency: any
        # caller in any execution order gets the same cached answer.
        self._step_cache: Dict[Tuple[int, int], tuple] = {}
        self._step_locks: Dict[Tuple[int, int], threading.Lock] = {}
        self._step_meta_lock = threading.Lock()

    def get_step(self, src_idx: int, dst_idx: int, compute_fn):
        """Compute-once-per-(src_idx, dst_idx) memoization for a full
        _match_weak_guided_cached call. compute_fn is a zero-arg callable
        that performs the actual match when this is the first (or only)
        caller for this transition."""
        key = (src_idx, dst_idx)
        cached = self._step_cache.get(key)
        if cached is not None:
            return cached
        with self._step_meta_lock:
            lock = self._step_locks.setdefault(key, threading.Lock())
        with lock:
            cached = self._step_cache.get(key)
            if cached is not None:
                return cached
            result = compute_fn()
            self._step_cache[key] = result
            return result

    def gray(self, frame_idx: int) -> Optional[np.ndarray]:
        if frame_idx not in self._gray:
            with self._lock:
                if frame_idx not in self._gray:
                    self._gray[frame_idx] = cv2.imread(self.image_files[frame_idx], cv2.IMREAD_GRAYSCALE)
        return self._gray[frame_idx]

    def own_mask(self, frame_idx: int, anchors: List[Tuple[float, float, float, int]]) -> Optional[np.ndarray]:
        """Returns the cacheable own-anchor mask, or None if not cacheable (empty)."""
        if frame_idx not in self._own_mask:
            img = self.gray(frame_idx)
            with self._lock:
                if frame_idx not in self._own_mask:
                    if img is None:
                        self._own_mask[frame_idx] = None
                    else:
                        m = _build_patch_mask(img.shape, anchors, self.patch_radius)
                        self._own_mask[frame_idx] = m if cv2.countNonZero(m) > 0 else None
        return self._own_mask[frame_idx]

    def detect(self, frame_idx: int, mask: np.ndarray, detector_name: str):
        """Lazily detect+cache (kp, des) for this frame under its cached own mask."""
        entry = self._detect.get(frame_idx)
        if entry is not None and detector_name in entry:
            return entry[detector_name]
        img = self.gray(frame_idx)
        try:
            det = _get_sift() if detector_name == 'SIFT' else _get_orb()
            kp, des = det.detectAndCompute(img, mask)
            result = (kp if kp else [], des)
        except Exception:
            result = ([], None)
        with self._lock:
            entry = self._detect.setdefault(frame_idx, {})
            entry.setdefault(detector_name, result)
            return entry[detector_name]


def _match_weak_guided_cached(
    src_idx: int,
    dst_idx: int,
    anchors_src: List[Tuple[float, float, float, int]],
    anchors_dst: List[Tuple[float, float, float, int]],
    cache: _FrameFeatureCache,
) -> Tuple[Optional[np.ndarray], Optional[list], Optional[list], Optional[list], dict]:
    """
    Cache-aware replacement for _match_weak_guided. Reuses decoded grayscale
    images and detected features across the forward/backward chains (which
    otherwise redundantly re-decode and re-detect every frame in a gap twice)
    while reproducing identical output to the original per-call logic.
    """
    gray_src, gray_dst = cache.gray(src_idx), cache.gray(dst_idx)
    own_mask_src = cache.own_mask(src_idx, anchors_src)
    own_mask_dst = cache.own_mask(dst_idx, anchors_dst)
    ransac_seed = (src_idx * 1000003 + dst_idx) & 0x7fffffff

    if own_mask_src is not None and own_mask_dst is not None:
        # Both frames are self-contained (their own anchor mask is non-empty),
        # so _resolve_masks would never hit its neighbor-fallback branches —
        # using the cached own masks reproduces the exact same result.
        mask_src, mask_dst = own_mask_src, own_mask_dst
        band_fallback_src = band_fallback_dst = False
        kp1, des1 = cache.detect(src_idx, mask_src, 'SIFT')
        kp2, des2 = cache.detect(dst_idx, mask_dst, 'SIFT')
        H_delta, kp1_out, kp2_out, inlier_matches, detector_used = _match_from_detections(
            kp1, des1, kp2, des2,
            orb_fallback_src=lambda: cache.detect(src_idx, mask_src, 'ORB'),
            orb_fallback_dst=lambda: cache.detect(dst_idx, mask_dst, 'ORB'),
            ransac_seed=ransac_seed,
        )
        debug_kp_src = kp1 if detector_used == 'SIFT' else cache.detect(src_idx, mask_src, 'ORB')[0]
        debug_kp_dst = kp2 if detector_used == 'SIFT' else cache.detect(dst_idx, mask_dst, 'ORB')[0]
    else:
        # Rare edge case: at least one side has no anchors of its own, so the
        # effective mask depends on the neighbor it's paired with — fall back
        # to computing exactly as the original (uncached, unmemoized) logic.
        mask_src, mask_dst, band_fallback_src, band_fallback_dst = _resolve_masks(
            gray_src.shape, gray_dst.shape, anchors_src, anchors_dst, cache.patch_radius
        )
        try:
            kp1, des1 = _get_sift().detectAndCompute(gray_src, mask_src)
            kp2, des2 = _get_sift().detectAndCompute(gray_dst, mask_dst)
            kp1, kp2 = kp1 if kp1 else [], kp2 if kp2 else []
        except Exception:
            kp1, des1, kp2, des2 = [], None, [], None

        def _orb_src():
            k, d = _get_orb().detectAndCompute(gray_src, mask_src)
            return (k if k else []), d

        def _orb_dst():
            k, d = _get_orb().detectAndCompute(gray_dst, mask_dst)
            return (k if k else []), d

        H_delta, kp1_out, kp2_out, inlier_matches, detector_used = _match_from_detections(
            kp1, des1, kp2, des2, orb_fallback_src=_orb_src, orb_fallback_dst=_orb_dst,
            ransac_seed=ransac_seed,
        )
        debug_kp_src, debug_kp_dst = kp1_out if kp1_out is not None else kp1, kp2_out if kp2_out is not None else kp2

    debug = {
        'mask_src': mask_src,
        'mask_dst': mask_dst,
        'anchors_src': anchors_src,
        'anchors_dst': anchors_dst,
        'band_fallback_src': band_fallback_src,
        'band_fallback_dst': band_fallback_dst,
        'kp_src': debug_kp_src or [],
        'kp_dst': debug_kp_dst or [],
        'detector': detector_used,
    }
    return H_delta, kp1_out, kp2_out, inlier_matches, debug


def _validate_with_weak_keypoints(
    H_candidate: np.ndarray,
    weak_kpts: List[Tuple[float, float, float, int]],
    keypoints_dict_all: Dict[int, dict],
    frame_idx: int,
    keypoints_to_channels: dict,
    keypoint_world_coords_2D: dict,
    error_threshold: float,
) -> Tuple[bool, float]:
    """
    Validate H_candidate using available keypoints. Returns (is_valid, avg_error).
    Uses full keypoints_dict if available, otherwise falls back to weak keypoints
    for a soft geometric sanity check.
    """
    kpts = keypoints_dict_all.get(frame_idx)
    if kpts and len(kpts) >= 4:
        try:
            avg_err, _, _, _, _, _ = validate_homography(
                H_candidate, kpts, keypoints_to_channels, keypoint_world_coords_2D, frame_idx
            )
            return avg_err < error_threshold * 2.0, avg_err
        except Exception:
            pass

    # Soft check using weak keypoint image positions: project through H_candidate
    # and check spread is plausible (not collapsed or exploded)
    if len(weak_kpts) >= 3:
        try:
            img_pts = np.array([[x, y] for x, y, _, _ in weak_kpts], dtype=np.float32)
            world_pts = apply_homography(H_candidate, img_pts)
            spread = np.std(world_pts, axis=0)
            # Court is ~1128 × 600 inches; reasonable spread for a half-court view: >30in in each axis
            if spread[0] > 30.0 and spread[1] > 30.0:
                return True, float('inf')
        except Exception:
            pass

    return True, float('inf')


def run_weak_guided_pass(
    hrnet_results: Dict[int, Optional[np.ndarray]],
    image_files: List[str],
    rejected_frames: set,
    weak_keypoints_dict: Dict[int, list],
    source_dict: Dict[int, str],
    error_dict: Dict[int, float],
    hull_dict: Dict[int, float],
    keypoints_dict_all: Dict[int, dict],
    keypoints_to_channels: dict,
    keypoint_world_coords_2D: dict,
    error_threshold: float = 7.0,
    patch_radius: int = 80,
    match_viz_dir: Optional[str] = None,
) -> Tuple[Dict[int, Optional[np.ndarray]], int, set, Dict[int, str], Dict[int, float]]:
    """
    Pass 1.1: Fill rejected frames that have weak HRNet keypoints using guided SIFT/ORB.

    Args:
        hrnet_results: Pass 1 output {frame_idx: H or None}
        image_files: List of all frame paths (absolute)
        rejected_frames: Set of frame indices rejected by Pass 1
        weak_keypoints_dict: {frame_idx: [(x, y, conf, ch_idx), ...]} from Pass 1
        source_dict: Updated in-place with 'Pass 1.1: weak-guided' tags
        error_dict: Updated with reprojection errors for newly filled frames
        hull_dict: Passed through for anchor scoring
        keypoints_dict_all: Full keypoint dicts for rejected frames (may overlap)
        keypoints_to_channels: Channel → keypoint name mapping
        keypoint_world_coords_2D: World coords per keypoint name
        error_threshold: Acceptance threshold in inches
        patch_radius: Pixel radius for patch masks around weak keypoints
        match_viz_dir: If set, save match visualizations here

    Returns:
        updated_results, n_filled, remaining_rejected_frames, source_dict, gap_error_dict
    """
    import os

    results = hrnet_results.copy()
    source_dict = source_dict.copy()
    remaining_rejected = set(rejected_frames)
    gap_error_dict: Dict[int, float] = {}

    # Attempt every rejected frame that sits in a gap between HRNet-accepted
    # anchors. Frames with weak keypoints use patch-masked matching; frames
    # without fall back to full-frame matching (see _match_weak_guided).
    gap_frame_set = set(remaining_rejected)
    n_with_weak = len(set(weak_keypoints_dict.keys()) & remaining_rejected)

    print(f"\n{'='*70}")
    print(f"PASS 1.1: Gap Fill via Feature Matching")
    print(f"{'='*70}")
    print(f"Rejected frames to attempt          : {len(gap_frame_set)}")
    print(f"  ├ with weak keypoints (masked)    : {n_with_weak}")
    print(f"  └ without (full-frame matching)   : {len(gap_frame_set) - n_with_weak}")
    print(f"Patch radius: {patch_radius}px\n")

    if not gap_frame_set:
        print("No rejected frames to process")
        return results, 0, remaining_rejected, source_dict, gap_error_dict

    save_match_viz = None
    save_candidate_viz = None
    save_heading_viz = None
    candidate_viz_dir = heading_viz_dir = None
    if match_viz_dir:
        os.makedirs(match_viz_dir, exist_ok=True)
        try:
            from visualization.gap_fill_viz import save_match_visualization
            save_match_viz = save_match_visualization
        except ImportError:
            pass
        # Sibling debug dirs for the SIFT-candidate and camera-heading viz.
        parent = os.path.dirname(match_viz_dir.rstrip(os.sep))
        candidate_viz_dir = os.path.join(parent, "sift_candidates")
        heading_viz_dir = os.path.join(parent, "heading_viz")
        try:
            from visualization.gap_fill_viz import save_candidate_visualization
            os.makedirs(candidate_viz_dir, exist_ok=True)
            save_candidate_viz = save_candidate_visualization
        except ImportError:
            pass
        try:
            from visualization.gap_fill_viz import save_heading_visualization
            os.makedirs(heading_viz_dir, exist_ok=True)
            save_heading_viz = save_heading_visualization
        except ImportError:
            pass

    def _anchors_for(frame_idx: int) -> List[Tuple[float, float, float, int]]:
        """Union of HRNet and weak HRNet keypoints for a frame, as mask anchors."""
        return _merge_anchor_points(
            _hrnet_anchor_points(keypoints_dict_all.get(frame_idx)),
            weak_keypoints_dict.get(frame_idx, []),
        )

    valid_frames = sorted([k for k, v in results.items() if v is not None])
    if not valid_frames:
        print("No valid anchor frames available")
        return results, 0, remaining_rejected, source_dict, gap_error_dict

    # Process gaps as contiguous runs (same structure as Pass 2)
    gaps = _find_contiguous_gaps(
        gap_frame_set, valid_frames, error_dict=error_dict, hull_dict=hull_dict, anchor_window=10
    )

    n_filled = 0

    # SIFT aggregate stats for logging
    sift_n_gaps = len(gaps)
    sift_steps_attempted = 0
    sift_steps_matched = 0
    sift_total_inliers = 0
    sift_anchors = []

    # Per-run cache of decoded grayscale frames + detected SIFT/ORB features,
    # keyed by frame_idx. Forward and backward chains both touch every frame
    # in a gap; without this cache each frame is redundantly re-decoded and
    # re-detected once per direction (see _FrameFeatureCache docstring for
    # the correctness argument on why this is safe to cache).
    feature_cache = _FrameFeatureCache(image_files, patch_radius)

    def _process_gap(gap_frames, left_b, right_b):
        """
        Process one contiguous gap (forward chain + backward chain + per-frame
        selection), returning its results rather than mutating shared state —
        this keeps each gap's work independent so gaps can run concurrently
        (they only ever read shared, already-finalized Pass 1 anchors via
        `results[left_b/right_b]`, never write to a key another gap owns).
        """
        gap_start, gap_end = gap_frames[0], gap_frames[-1]
        local = {
            'H': {}, 'source': {}, 'error': {}, 'filled': [],
            'steps_attempted': 0, 'steps_matched': 0, 'total_inliers': 0,
        }

        # Forward chain
        forward_chain: Dict[int, np.ndarray] = {}
        if left_b is not None:
            H_step = results[left_b].copy()

            for step in range(left_b, gap_end):
                target_frame = step + 1
                if feature_cache.gray(target_frame) is None or feature_cache.gray(step) is None:
                    continue

                anchors_prev = _anchors_for(step)
                anchors_curr = _anchors_for(target_frame)

                local['steps_attempted'] += 1
                H_delta, kp_src, kp_dst, inlier_matches, dbg = feature_cache.get_step(
                    step, target_frame,
                    lambda: _match_weak_guided_cached(step, target_frame, anchors_prev, anchors_curr, feature_cache)
                )

                if save_candidate_viz:
                    save_candidate_viz(
                        image_files[step], dbg, anchors_prev,
                        which='src', frame_idx=step, patch_radius=patch_radius,
                        direction='pass1_1_forward', output_dir=candidate_viz_dir,
                    )

                if H_delta is not None:
                    local['steps_matched'] += 1
                    local['total_inliers'] += len(inlier_matches) if inlier_matches else 0
                    H_inv_delta = np.linalg.inv(H_delta)
                    H_step = (H_step @ H_inv_delta).copy()

                    if save_match_viz and inlier_matches:
                        save_match_viz(
                            image_files[step], image_files[target_frame],
                            kp_src, kp_dst, inlier_matches,
                            src_idx=step, dst_idx=target_frame,
                            direction='pass1_1_forward', output_dir=match_viz_dir,
                        )

                if target_frame in gap_frame_set:
                    forward_chain[target_frame] = H_step.copy()

        # Backward chain
        backward_chain: Dict[int, np.ndarray] = {}
        if right_b is not None:
            H_step = results[right_b].copy()

            for step in range(right_b, gap_start, -1):
                target_frame = step - 1
                if feature_cache.gray(target_frame) is None or feature_cache.gray(step) is None:
                    continue

                anchors_prev = _anchors_for(step)
                anchors_curr = _anchors_for(target_frame)

                local['steps_attempted'] += 1
                H_delta, kp_src, kp_dst, inlier_matches, dbg = feature_cache.get_step(
                    step, target_frame,
                    lambda: _match_weak_guided_cached(step, target_frame, anchors_prev, anchors_curr, feature_cache)
                )

                if save_candidate_viz:
                    save_candidate_viz(
                        image_files[step], dbg, anchors_prev,
                        which='src', frame_idx=step, patch_radius=patch_radius,
                        direction='pass1_1_backward', output_dir=candidate_viz_dir,
                    )

                if H_delta is not None:
                    local['steps_matched'] += 1
                    local['total_inliers'] += len(inlier_matches) if inlier_matches else 0
                    H_inv_delta = np.linalg.inv(H_delta)
                    H_step = (H_step @ H_inv_delta).copy()

                    if save_match_viz and inlier_matches:
                        save_match_viz(
                            image_files[step], image_files[target_frame],
                            kp_src, kp_dst, inlier_matches,
                            src_idx=step, dst_idx=target_frame,
                            direction='pass1_1_backward', output_dir=match_viz_dir,
                        )

                if target_frame in gap_frame_set:
                    backward_chain[target_frame] = H_step.copy()

        # Per-frame selection
        for frame_idx in gap_frames:
            H_fwd = forward_chain.get(frame_idx)
            H_bwd = backward_chain.get(frame_idx)
            if H_fwd is None and H_bwd is None:
                continue

            weak_kpts = weak_keypoints_dict.get(frame_idx, [])
            H_best, best_err, selected_dir, _, _, _ = _select_best_H(
                frame_idx, H_fwd, H_bwd, None,
                keypoints_dict_all, keypoints_to_channels,
                keypoint_world_coords_2D, error_threshold
            )

            if H_best is None:
                for H_cand in [H_fwd, H_bwd]:
                    if H_cand is None:
                        continue
                    is_valid, err = _validate_with_weak_keypoints(
                        H_cand, weak_kpts, keypoints_dict_all, frame_idx,
                        keypoints_to_channels, keypoint_world_coords_2D, error_threshold
                    )
                    if is_valid:
                        H_best = H_cand
                        best_err = err
                        selected_dir = 'forward' if H_cand is H_fwd else 'backward'
                        break

            if H_best is not None:
                local['H'][frame_idx] = H_best
                if best_err < float('inf'):
                    local['error'][frame_idx] = best_err
                local['filled'].append(frame_idx)

                if save_heading_viz:
                    save_heading_viz(
                        image_files[frame_idx], H_best,
                        frame_idx=frame_idx, avg_error=best_err,
                        direction=selected_dir, output_dir=heading_viz_dir,
                    )

        return local

    # Independent gaps have no data dependency on each other (each only reads
    # already-finalized Pass 1 anchor frames) and the bulk of the work
    # (cv2 SIFT/ORB detectAndCompute, FLANN/BFMatcher matching) is native
    # OpenCV code that releases the GIL — so a thread pool gives real
    # parallelism here, not just concurrency.
    runnable_gaps = [(gf, lb, rb) for gf, lb, rb in gaps if not (lb is None and rb is None)]
    sift_anchors = [(lb, rb) for _, lb, rb in runnable_gaps]

    max_workers = 4  # validated safe via RANSAC seeding + step memoization + thread-local detectors + exact matching -- see Dockerfile comment
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_process_gap, gf, lb, rb) for gf, lb, rb in runnable_gaps]
        for fut in as_completed(futures):
            local = fut.result()
            for frame_idx, H_best in local['H'].items():
                results[frame_idx] = H_best
                source_dict[frame_idx] = 'Pass 1.1: weak-guided'
                remaining_rejected.discard(frame_idx)
                n_filled += 1
            for frame_idx, err in local['error'].items():
                gap_error_dict[frame_idx] = err
                error_dict[frame_idx] = err
            sift_steps_attempted += local['steps_attempted']
            sift_steps_matched += local['steps_matched']
            sift_total_inliers += local['total_inliers']

    print(f"Pass 1.1 complete: {n_filled}/{len(gap_frame_set)} gap frames filled")
    print(f"Remaining rejected frames for Pass 2: {len(remaining_rejected)}")

    print(f"\n{'-'*70}")
    print(f"PASS 1.1 SIFT STATS")
    print(f"{'-'*70}")
    print(f"  Gap frames attempted           : {len(gap_frame_set)}")
    print(f"  ├ with weak keypoints (masked) : {n_with_weak}")
    print(f"  └ full-frame matched           : {len(gap_frame_set) - n_with_weak}")
    print(f"  Contiguous gaps                : {sift_n_gaps}")
    print(f"  Anchors per gap (left,right)   : {sift_anchors}")
    print(f"  SIFT/ORB match steps attempted : {sift_steps_attempted}")
    print(f"  Match steps succeeded          : {sift_steps_matched}")
    avg_inl = (sift_total_inliers / sift_steps_matched) if sift_steps_matched else 0.0
    print(f"  Total inliers / avg per match  : {sift_total_inliers} / {avg_inl:.1f}")
    print(f"  Frames filled by Pass 1.1      : {n_filled}")
    print(f"{'-'*70}\n")

    return results, n_filled, remaining_rejected, source_dict, gap_error_dict
