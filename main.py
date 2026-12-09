#!/usr/bin/env python3
"""
Run Pass 1 (HRNet) + Pass 1.1 (weak-guided gap fill) + temporal smoothing
on a single clip.

Saves:
  <output>/homography.npz                           — single final H matrices (Pass 1 + 1.1)

With --debug, additionally saves directly under <debug-folder>/:
  frames/         — extracted frames
  keypoint_viz/    — accepted frames with keypoints drawn on
  ground_pts/      — accepted frames over the rendered court image (output_red.png)
  sift_viz/        — Pass 1.1 inlier feature-match images
  sift_candidates/ — Pass 1.1 SIFT/ORB keypoints considered (mask + anchors)
  heading_viz/     — Pass 1.1 camera heading arrows (from each frame's H)
  pass1_data.pkl  — full intermediate data for future stitching
  pass1_log.txt   — full per-frame log

Without --debug, frames are extracted to a temp dir and deleted afterward, and
pass1_log.txt is written in the output folder.
"""

import os
import sys
import pickle
import argparse
import logging
import shutil
import tempfile

import cv2
import numpy as np
import yaml

from utils.preprocess import get_device, load_model
from model.cls_hrnet import get_cls_net
from utils.video import extract_frames_with_opencv
from utils.court_coords import get_ground_dimensions
from utils.gpu_memory import profile_gpu_memory
from utils.batch_processing import determine_optimal_batch_size
from pipeline_pass.hrnet import run_hrnet_pass
from pipeline_pass.hull_filter import apply_hull_percentile_filter
from pipeline_pass.weak_guided import run_weak_guided_pass
from smooth_h_mat.compute import validate_homography as _validate_homography
from smooth_h_mat.smooth import detect_outliers, smooth_outliers
from visualization.keypoint_points import save_keypoint_viz
from visualization.ground_points import save_ground_pts_viz


# Resolve bundled asset paths relative to this script so they work regardless
# of the caller's CWD (the Dockerfile sets WORKDIR /app, but callers may not).
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def _setup_logger(log_path: str) -> logging.Logger:
    """Configure logger that writes to both terminal and a txt file."""
    logger = logging.getLogger("pass1")
    logger.setLevel(logging.DEBUG)
    fmt = logging.Formatter("%(message)s")

    # Console handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.DEBUG)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    # File handler
    fh = logging.FileHandler(log_path, mode="w")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    return logger


def parse_args():
    p = argparse.ArgumentParser(description="Run Pass 1 (HRNet) only and save intermediate data")
    p.add_argument("--video", required=True, help="Path to input clip .mp4")
    p.add_argument("--output", required=True, help="Base output directory")
    p.add_argument("--config", default=os.path.join(_SCRIPT_DIR, "checkpoints/1.0.0-hrnetv2_w48.yaml"))
    p.add_argument("--checkpoint", default=os.path.join(_SCRIPT_DIR, "checkpoints/2.0.0-hrnetv2_w48.pt"))
    p.add_argument("--min-confidence", type=float, default=0.3)
    p.add_argument("--error-threshold", type=float, default=7.0)
    p.add_argument("--avg-error-threshold", type=float, default=7.0)
    p.add_argument("--max-error-threshold", type=float, default=15.0)
    p.add_argument("--area-threshold", type=float, default=0.10)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--max-gpu-memory", type=float, default=4.0)
    p.add_argument("--no-smooth", dest="smooth", action="store_false",
                   help="Disable temporal outlier smoothing of the final H sequence.")
    p.add_argument("--smooth-window", type=int, default=5,
                   help="Neighbor window (each side) for outlier detection/smoothing.")
    p.add_argument("--smooth-threshold", type=float, default=0.15,
                   help="Frobenius relative-difference threshold to flag an outlier H.")
    p.add_argument("--debug", action="store_true",
                   help="Save debug artifacts (frames, visualizations, .pkl, log) "
                        "directly under --debug-folder. Without this, only the final "
                        "combined npz is written.")
    p.add_argument("--debug-folder", dest="debug_folder", default=None,
                   help="Directory for debug artifacts. Required when --debug is set; "
                        "files are written directly inside it.")
    args = p.parse_args()
    if args.debug and not args.debug_folder:
        p.error("--debug-folder is required when --debug is set")
    return args


def main():
    args = parse_args()

    for path, label in [(args.video, "video"), (args.config, "config"), (args.checkpoint, "checkpoint")]:
        if not os.path.exists(path):
            print(f"Error: {label} not found: {path}")
            sys.exit(1)

    clip_name = os.path.splitext(os.path.basename(args.video))[0]
    out_dir    = args.output
    os.makedirs(out_dir, exist_ok=True)

    # Debug artifacts (frames, visualizations, .pkl, log) are written directly
    # under <debug-folder>/ (no per-clip subfolder) and only when --debug is set.
    # The final combined npz always lands in out_dir as <clip_name>.npz.
    debug_dir = args.debug_folder
    if args.debug:
        kpt_viz_dir  = os.path.join(debug_dir, "keypoint_viz")
        gnd_viz_dir  = os.path.join(debug_dir, "ground_pts")
        sift_viz_dir = os.path.join(debug_dir, "sift_viz")
        frame_dir    = os.path.join(debug_dir, "frames")
        log_path     = os.path.join(debug_dir, "pass1_log.txt")
        os.makedirs(debug_dir, exist_ok=True)
        _tmp_frame_dir = None
    else:
        kpt_viz_dir = gnd_viz_dir = sift_viz_dir = None
        _tmp_frame_dir = tempfile.mkdtemp(prefix=f"{clip_name}_frames_")
        frame_dir   = _tmp_frame_dir
        log_path    = os.path.join(out_dir, "pass1_log.txt")
    os.makedirs(frame_dir, exist_ok=True)

    log = _setup_logger(log_path)

    log.info("=" * 70)
    log.info(f"PASS 1 — clip: {clip_name}")
    log.info("=" * 70)
    log.info(f"  video            : {args.video}")
    log.info(f"  output           : {out_dir}")
    log.info(f"  config           : {args.config}")
    log.info(f"  checkpoint       : {args.checkpoint}")
    log.info(f"  min_confidence   : {args.min_confidence}")
    log.info(f"  error_threshold  : {args.error_threshold}")
    log.info(f"  avg_err_threshold: {args.avg_error_threshold}")
    log.info(f"  max_err_threshold: {args.max_error_threshold}")
    log.info(f"  area_threshold   : {args.area_threshold}")
    log.info("")

    # Load model
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    device = get_device()
    model = get_cls_net(cfg)
    model = load_model(args.checkpoint, model)
    model.to(device)
    model = model.half()
    log.info(f"Model loaded on {device}")

    # Extract frames
    extract_frames_with_opencv(args.video, frame_dir)
    all_files = sorted(
        os.path.join(frame_dir, f) for f in os.listdir(frame_dir)
        if f.lower().endswith(".jpg")
    )
    if not all_files:
        log.error(f"Error: no frames extracted from {args.video}")
        sys.exit(1)
    log.info(f"Extracted {len(all_files)} frames")

    # Setup court coordinates
    keypoint_world_coords_2D = get_ground_dimensions()
    keypoints_to_channels = {i: k for i, k in enumerate(keypoint_world_coords_2D.keys())}

    # Determine batch size
    gpu_profile = profile_gpu_memory(device, model, test_image_path=all_files[0])
    batch_size = determine_optimal_batch_size(
        requested_batch_size=args.batch_size,
        max_gpu_memory_gb=args.max_gpu_memory - 1,
        round_to_power_of_2=False,
        gpu_profile=gpu_profile,
        test_image_path=all_files[0],
        device=device,
        model=model,
    )
    log.info(f"Batch size: {batch_size}\n")

    # Run Pass 1
    (hrnet_results, n_valid, _, source_dict, error_dict,
     rejected_frames, keypoints_dict_all, hull_dict, weak_keypoints_dict,
     rejection_reason_dict) = run_hrnet_pass(
        image_files=all_files,
        device=device,
        model=model,
        keypoints_to_channels=keypoints_to_channels,
        keypoint_world_coords_2D=keypoint_world_coords_2D,
        batch_size=batch_size,
        min_confidence=args.min_confidence,
        error_threshold=args.error_threshold,
        avg_error_threshold=args.avg_error_threshold,
        max_error_threshold=args.max_error_threshold,
        area_threshold=args.area_threshold,
    )

    # Snapshot Pass 1 homographies before the hull filter demotes any frames,
    # so we can restore demoted frames that Pass 1.1 fails to refill.
    pass1_original_H = {k: v for k, v in hrnet_results.items() if v is not None}

    # -----------------------------------------------------------------------
    # Hull percentile filter — demote low-coverage frames to Pass 1.1
    # -----------------------------------------------------------------------
    hrnet_results, rejected_frames, n_demoted = apply_hull_percentile_filter(
        hrnet_results=hrnet_results,
        hull_dict=hull_dict,
        source_dict=source_dict,
        error_dict=error_dict,
        rejected_frames=rejected_frames,
        rejection_reason_dict=rejection_reason_dict,
        percentile=25.0,
    )
    log.info(f"Hull filter: {n_demoted} frames demoted to Pass 1.1")

    # Frames that were valid before the filter but are now None were demoted.
    demoted_frames = {
        idx for idx in pass1_original_H if hrnet_results.get(idx) is None
    }

    # -----------------------------------------------------------------------
    # Pass 1.1: weak-guided gap fill
    # -----------------------------------------------------------------------
    (pass1_1_results, n_filled_1_1, rejected_frames,
     source_dict, pass1_1_error_dict) = run_weak_guided_pass(
        hrnet_results=hrnet_results,
        image_files=all_files,
        rejected_frames=rejected_frames,
        weak_keypoints_dict=weak_keypoints_dict,
        source_dict=source_dict,
        error_dict=error_dict,
        hull_dict=hull_dict,
        keypoints_dict_all=keypoints_dict_all,
        keypoints_to_channels=keypoints_to_channels,
        keypoint_world_coords_2D=keypoint_world_coords_2D,
        error_threshold=args.error_threshold,
        match_viz_dir=sift_viz_dir,
    )
    error_dict.update(pass1_1_error_dict)

    # Restore-on-miss: demoted frames that Pass 1.1 could not refill fall back to
    # their original (valid but under-constrained) Pass 1 homography rather than
    # being discarded. These frames still have valid HRNet keypoints, so they are
    # tagged 'Pass 1: HRNet' to receive full keypoint visualization downstream.
    n_restored = 0
    for idx in demoted_frames:
        if pass1_1_results.get(idx) is None:
            pass1_1_results[idx] = pass1_original_H[idx]
            rejected_frames.discard(idx)
            source_dict[idx] = "Pass 1: HRNet"
            rejection_reason_dict.pop(idx, None)
            n_restored += 1
    log.info(f"Hull filter: restored {n_restored} demoted frames Pass 1.1 left empty")

    # -----------------------------------------------------------------------
    # Temporal smoothing — detect frames whose H diverges from their neighbors
    # and replace them with a geometrically-correct (corner-refit) neighbor
    # average. Homographies live on a manifold, so smooth_outliers warps image
    # corners through each H and averages positions rather than matrix entries.
    # -----------------------------------------------------------------------
    n_outliers = 0
    if args.smooth:
        # Use the true frame resolution so corner positions match the source.
        _probe = cv2.imread(all_files[0])
        image_size = (_probe.shape[1], _probe.shape[0]) if _probe is not None else (1920, 1080)
        outlier_frames = detect_outliers(
            pass1_1_results,
            window=args.smooth_window,
            threshold=args.smooth_threshold,
        )
        n_outliers = len(outlier_frames)
        if outlier_frames:
            pass1_1_results = smooth_outliers(
                pass1_1_results,
                outlier_frames,
                window=args.smooth_window,
                image_size=image_size,
            )
            for idx in outlier_frames:
                source_dict[idx] = "Pass 2: smoothed"
        log.info(f"Temporal smoothing: {n_outliers} outlier frames smoothed")
    else:
        log.info("Temporal smoothing: disabled (--no-smooth)")

    # Save the single final combined npz (Pass 1 + Pass 1.1 gap fills + smoothing).
    final_npz_path = os.path.join(out_dir, "homography.npz")
    np.savez(final_npz_path, **{str(k): v for k, v in pass1_1_results.items() if v is not None})
    log.info(f"Saved final npz: {final_npz_path}")

    # -----------------------------------------------------------------------
    # Per-frame detailed log
    # -----------------------------------------------------------------------
    log.info("")
    log.info("=" * 70)
    log.info("PER-FRAME DETAIL")
    log.info("=" * 70)
    log.info(f"{'Frame':>6}  {'Kpts':>5}  {'H?':>4}  {'AvgErr':>7}  {'MaxErr':>7}  "
             f"{'Hull':>6}  Status / Rejection reason")
    log.info("-" * 70)

    for frame_idx in range(len(all_files)):
        if pass1_1_results.get(frame_idx) is not None:
            avg_err = error_dict.get(frame_idx, float('nan'))
            hull = hull_dict.get(frame_idx, float('nan'))
            src = source_dict.get(frame_idx, "ACCEPTED")
            log.info(
                f"{frame_idx:>6}  {'≥4':>5}  {'YES':>4}  "
                f"{avg_err:>7.2f}  {'':>7}  {hull:>6.3f}  {src}"
            )
        else:
            kpts_detected = keypoints_dict_all.get(frame_idx, {})
            avg_err = error_dict.get(frame_idx, float('nan'))
            reason = rejection_reason_dict.get(frame_idx, "unknown")
            log.info(
                f"{frame_idx:>6}  {len(kpts_detected):>5}  {'NO':>4}  "
                f"{avg_err:>7.2f}  {'':>7}  {'':>6}  {reason}"
            )

    # -----------------------------------------------------------------------
    # Visualizations for accepted frames (debug only)
    # -----------------------------------------------------------------------
    if args.debug:
        log.info("")
        log.info("=" * 70)
        log.info("GENERATING VISUALIZATIONS (accepted frames only)")
        log.info("=" * 70)

        accepted_indices = sorted(k for k, v in pass1_1_results.items() if v is not None)
        log.info(f"  {len(accepted_indices)} accepted frames to visualize")

        viz_errors = 0
        for frame_idx in accepted_indices:
            frame_path = all_files[frame_idx]
            H = pass1_1_results[frame_idx]
            avg_err = error_dict.get(frame_idx, 0.0)
            src = source_dict.get(frame_idx, '')

            try:
                img = cv2.imread(frame_path)
                if img is None:
                    raise ValueError(f"Cannot read frame: {frame_path}")
                orig_size = (img.shape[1], img.shape[0])  # (width, height)

                if src == 'Pass 1: HRNet':
                    # HRNet keypoints available — use them for both visualizations
                    kpts = keypoints_dict_all.get(frame_idx, {})
                    avg_e, max_e, _, _, _, _ = _validate_homography(
                        H, kpts, keypoints_to_channels, keypoint_world_coords_2D, frame_idx
                    ) if kpts else (avg_err, float('nan'), None, None, None, None)

                    save_keypoint_viz(
                        frame_path=frame_path,
                        keypoints_dict=kpts,
                        keypoints_to_channels=keypoints_to_channels,
                        avg_error=avg_e,
                        frame_idx=frame_idx,
                        output_dir=kpt_viz_dir,
                    )
                    save_ground_pts_viz(
                        keypoints_dict=kpts,
                        keypoints_to_channels=keypoints_to_channels,
                        keypoint_world_coords_2D=keypoint_world_coords_2D,
                        H=H,
                        avg_error=avg_e,
                        max_error=max_e if isinstance(max_e, float) else float('nan'),
                        frame_idx=frame_idx,
                        orig_size=orig_size,
                        output_dir=gnd_viz_dir,
                        hull_frac=hull_dict.get(frame_idx, float('nan')),
                    )
                else:
                    # Pass 1.1 frame — no named keypoints, only H is available.
                    # ground_pts diagram projects frame corners through H to show
                    # camera coverage on the court. keypoint_viz is skipped.
                    save_ground_pts_viz(
                        keypoints_dict={},
                        keypoints_to_channels=keypoints_to_channels,
                        keypoint_world_coords_2D=keypoint_world_coords_2D,
                        H=H,
                        avg_error=avg_err,
                        max_error=float('nan'),
                        frame_idx=frame_idx,
                        orig_size=orig_size,
                        output_dir=gnd_viz_dir,
                        hull_frac=hull_dict.get(frame_idx, float('nan')),
                    )

            except Exception as e:
                log.warning(f"  [WARN] viz failed for frame {frame_idx}: {e}")
                viz_errors += 1

        log.info(f"  keypoint_viz → {kpt_viz_dir}")
        log.info(f"  ground_pts   → {gnd_viz_dir}")
        log.info(f"  sift_viz     → {sift_viz_dir}")
        if viz_errors:
            log.warning(f"  {viz_errors} frames failed visualization (see warnings above)")

    # -----------------------------------------------------------------------
    # Save intermediate data pickle (debug only)
    # -----------------------------------------------------------------------
    pkl_path = None
    if args.debug:
        pkl_path = os.path.join(debug_dir, "pass1_data.pkl")
        data = {
            "clip_name": clip_name,
            "image_files": all_files,
            "hrnet_results": hrnet_results,
            "pass1_1_results": pass1_1_results,
            "n_valid": n_valid,
            "n_filled_1_1": n_filled_1_1,
            "source_dict": source_dict,
            "error_dict": error_dict,
            "rejected_frames": rejected_frames,
            "keypoints_dict_all": keypoints_dict_all,
            "hull_dict": hull_dict,
            "weak_keypoints_dict": weak_keypoints_dict,
            "rejection_reason_dict": rejection_reason_dict,
            "keypoints_to_channels": keypoints_to_channels,
            "keypoint_world_coords_2D": keypoint_world_coords_2D,
        }
        with open(pkl_path, "wb") as f:
            pickle.dump(data, f)

    # -----------------------------------------------------------------------
    # Summary
    # -----------------------------------------------------------------------
    n_total = len(all_files)
    n_rejected = len(rejected_frames)
    n_final = sum(1 for v in pass1_1_results.values() if v is not None)
    n_weak = len(weak_keypoints_dict)

    # Gate breakdown
    gate1      = sum(1 for r in rejection_reason_dict.values() if r.startswith("gate1"))
    gate2      = sum(1 for r in rejection_reason_dict.values() if r.startswith("gate2"))
    too_few    = sum(1 for r in rejection_reason_dict.values() if r.startswith("too_few"))
    hom_fail   = sum(1 for r in rejection_reason_dict.values() if r.startswith("homography"))
    hull_filt  = sum(1 for r in rejection_reason_dict.values() if r.startswith("hull_filter"))

    log.info("")
    log.info("=" * 70)
    log.info("SUMMARY")
    log.info("=" * 70)
    log.info(f"  Total frames          : {n_total}")
    log.info(f"  Pass 1  (HRNet)       : {n_valid}  ({100*n_valid/n_total:.1f}%)")
    log.info(f"  Hull filter demoted   : {n_demoted} frames → Pass 1.1")
    log.info(f"  Pass 1.1 (weak-guided): +{n_filled_1_1} frames filled")
    log.info(f"  Hull-restored         : +{n_restored} frames (Pass 1.1 miss → kept Pass 1 H)")
    log.info(f"  Temporal smoothing    : {n_outliers} outlier frames smoothed"
             + ("" if args.smooth else " (disabled)"))
    log.info(f"  Final accepted        : {n_final}  ({100*n_final/n_total:.1f}%)")
    log.info(f"  Remaining rejected    : {n_rejected}")
    log.info(f"    ├ too few keypoints  : {too_few}")
    log.info(f"    ├ homography failed  : {hom_fail}")
    log.info(f"    ├ gate 1 dual-error  : {gate1}")
    log.info(f"    ├ gate 2 quality     : {gate2}")
    log.info(f"    └ hull filter        : {hull_filt}")
    log.info(f"  Weak-kpt frames       : {n_weak}")
    log.info("")
    log.info(f"  homography.npz     → {final_npz_path}")
    if args.debug:
        log.info(f"  debug artifacts    → {debug_dir}/")
        log.info(f"    ├ pass1_data.pkl")
        log.info(f"    ├ pass1_log.txt")
        log.info(f"    ├ frames/ keypoint_viz/ ground_pts/ sift_viz/")
        log.info(f"    ├ sift_candidates/ heading_viz/")
    else:
        log.info(f"  pass1_log.txt      → {log_path}")
        log.info(f"  (run with --debug for frames/visualizations/.pkl)")
    log.info("=" * 70)

    # Clean up temporary frame directory when not in debug mode.
    if _tmp_frame_dir is not None:
        shutil.rmtree(_tmp_frame_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
