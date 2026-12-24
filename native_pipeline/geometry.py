from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .inspection import load_image


def camera_matrix(width: int, height: int, focal_px: float | None = None) -> np.ndarray:
    """Approximate intrinsics for an uncalibrated image (replace with calibration when available)."""
    if width <= 0 or height <= 0:
        raise ValueError("Image dimensions must be positive.")
    focal = float(focal_px) if focal_px is not None else 1.2 * max(width, height)
    if focal <= 0:
        raise ValueError("Focal length must be positive.")
    return np.array([[focal, 0.0, width / 2.0],
                     [0.0, focal, height / 2.0],
                     [0.0, 0.0, 1.0]], dtype=np.float64)


def solve_two_view(points_a: np.ndarray, points_b: np.ndarray,
                   image_size: tuple[int, int], focal_px: float | None = None,
                   ransac_threshold_px: float = 1.0) -> dict[str, Any]:
    """Estimate relative pose and triangulate points from corresponding pixels.

    Translation is returned at unit scale: monocular two-view geometry cannot
    recover metric distance without a known baseline, scale reference or GPS.
    """
    width, height = image_size
    a = np.asarray(points_a, dtype=np.float64).reshape(-1, 2)
    b = np.asarray(points_b, dtype=np.float64).reshape(-1, 2)
    if len(a) != len(b) or len(a) < 8:
        raise ValueError("At least eight paired image points are required.")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Image points must be finite.")

    k = camera_matrix(width, height, focal_px)
    essential, mask = cv2.findEssentialMat(
        a, b, k, method=cv2.RANSAC, prob=0.999,
        threshold=float(ransac_threshold_px)
    )
    if essential is None or mask is None:
        raise RuntimeError("Could not estimate an essential matrix; check image overlap and calibration.")
    if essential.shape[0] > 3:
        essential = essential[:3, :]
    inlier_count, rotation, translation, pose_mask = cv2.recoverPose(
        essential, a, b, k, mask=mask
    )
    keep = pose_mask.ravel().astype(bool)
    if int(inlier_count) < 8 or int(keep.sum()) < 8:
        raise RuntimeError("Too few geometrically consistent points to initialize camera pose.")

    normalized_a = cv2.undistortPoints(a[keep].reshape(-1, 1, 2), k, None).reshape(-1, 2)
    normalized_b = cv2.undistortPoints(b[keep].reshape(-1, 1, 2), k, None).reshape(-1, 2)
    p1 = np.hstack((np.eye(3), np.zeros((3, 1))))
    p2 = np.hstack((rotation, translation))
    homogeneous = cv2.triangulatePoints(p1, p2, normalized_a.T, normalized_b.T)
    xyz = (homogeneous[:3] / homogeneous[3]).T
    depth_a = xyz[:, 2]
    depth_b = (rotation @ xyz.T + translation).T[:, 2]
    positive = np.isfinite(xyz).all(axis=1) & (depth_a > 0) & (depth_b > 0)
    xyz = xyz[positive]
    if len(xyz) < 8:
        raise RuntimeError("Triangulation produced too few points in front of both cameras.")

    def project(points: np.ndarray, r: np.ndarray, t: np.ndarray) -> np.ndarray:
        camera_points = (r @ points.T + t).T
        pixels = (k @ camera_points.T).T
        return pixels[:, :2] / pixels[:, 2:3]

    source = normalized_a[positive]
    target = normalized_b[positive]
    # Reprojection in normalized coordinates is a stable diagnostic.
    xyz_h = np.hstack((xyz, np.ones((len(xyz), 1))))
    q1 = (p1 @ xyz_h.T).T
    q2 = (p2 @ xyz_h.T).T
    reproj_a = q1[:, :2] / q1[:, 2:3]
    reproj_b = q2[:, :2] / q2[:, 2:3]
    error = np.concatenate((np.linalg.norm(reproj_a - source, axis=1),
                            np.linalg.norm(reproj_b - target, axis=1)))
    return {
        "pipeline": "WAR-Native",
        "stage": "two-view-pose-and-triangulation",
        "image_size": {"width": width, "height": height},
        "intrinsics": k.tolist(),
        "intrinsics_source": "user focal length" if focal_px is not None else "approximate focal length; calibration recommended",
        "rotation_camera_b_from_a": rotation.tolist(),
        "translation_direction_camera_b_from_a": translation.reshape(3).tolist(),
        "translation_scale": "unit baseline; metric scale is unknown",
        "essential_matrix": essential.tolist(),
        "input_correspondences": int(len(a)),
        "ransac_inliers": int(mask.ravel().sum()),
        "cheirality_inliers": int(inlier_count),
        "triangulated_points": int(len(xyz)),
        "mean_reprojection_error_normalized": float(np.mean(error)),
        "points_3d_camera_a": xyz.tolist(),
        "ready_for_incremental_registration": len(xyz) >= 8,
        "limitations": [
            "Two views initialize relative pose only; additional cameras must be registered incrementally.",
            "Translation has arbitrary scale without a known measurement.",
            "Approximate focal length can distort pose; calibrated intrinsics are preferred.",
            "Lens distortion is not estimated in this stage."
        ],
    }


def initialize_from_images(path_a: Path, path_b: Path,
                           focal_px: float | None = None) -> dict[str, Any]:
    detector = cv2.SIFT_create(nfeatures=10000, contrastThreshold=0.02)
    image_a, image_b = load_image(path_a), load_image(path_b)
    gray_a = cv2.cvtColor(image_a, cv2.COLOR_BGR2GRAY)
    gray_b = cv2.cvtColor(image_b, cv2.COLOR_BGR2GRAY)
    if gray_a.shape != gray_b.shape:
        raise ValueError("This initial solver requires equal image dimensions; resize consistently or calibrate each camera.")
    key_a, desc_a = detector.detectAndCompute(gray_a, None)
    key_b, desc_b = detector.detectAndCompute(gray_b, None)
    if desc_a is None or desc_b is None:
        raise RuntimeError("Not enough visual features in one or both images.")
    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(desc_a, desc_b, k=2)
    good = [m for pair in pairs if len(pair) == 2 for m, n in [pair] if m.distance < 0.75 * n.distance]
    if len(good) < 8:
        raise RuntimeError(f"Only {len(good)} reliable feature matches; at least 8 are required.")
    points_a = np.float64([key_a[m.queryIdx].pt for m in good])
    points_b = np.float64([key_b[m.trainIdx].pt for m in good])
    height, width = gray_a.shape
    result = solve_two_view(points_a, points_b, (width, height), focal_px=focal_px)
    result["image_a"] = path_a.name
    result["image_b"] = path_b.name
    result["sift_ratio_test_matches"] = len(good)
    return result
