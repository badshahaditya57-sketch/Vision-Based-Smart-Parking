"""Fast, data-free tests for shared preprocessing and grouping utilities."""
import numpy as np
import pandas as pd
import pytest

from common import (
    TARGET_H,
    TARGET_W,
    extract_from_image,
    frame_id_from_name,
    hog_features,
    parse_image_name,
    resolve_groups,
    standardize,
    to_gray,
)


def test_to_gray_accepts_grayscale_and_bgr():
    gray = np.zeros((20, 30), dtype=np.uint8)
    color = np.zeros((20, 30, 3), dtype=np.uint8)
    assert to_gray(gray).shape == (20, 30)
    assert to_gray(color).shape == (20, 30)


def test_to_gray_rejects_missing_image():
    with pytest.raises(ValueError, match="could not be decoded"):
        to_gray(None)


def test_standardize_returns_expected_grayscale_shape():
    image = np.zeros((240, 320, 3), dtype=np.uint8)
    result = standardize(image)
    assert result.shape == (TARGET_H, TARGET_W)
    assert result.dtype == np.uint8


def test_hog_feature_dimension_is_stable():
    image = np.zeros((TARGET_H, TARGET_W), dtype=np.uint8)
    features = hog_features(image)
    assert features.shape == (3780,)
    assert features.dtype == np.float32


def test_extract_from_image_returns_image_and_features():
    image = np.zeros((90, 120, 3), dtype=np.uint8)
    standardized, features = extract_from_image(image)
    assert standardized.shape == (TARGET_H, TARGET_W)
    assert features.shape == (3780,)


def test_filename_helpers_handle_augmentation_suffix_and_metadata():
    assert frame_id_from_name("2012-10-30_PUCPR_jpg.rf.a1b2.jpg") == "2012-10-30_PUCPR"
    metadata = parse_image_name("2012-10-30_PUCPR_sunny.jpg")
    assert metadata == {"date": "2012-10-30", "lot": "PUCPR", "weather": "sunny"}


def test_resolve_groups_keeps_dates_separate():
    frame = pd.DataFrame({
        "date": ["2020-01-01", "2020-01-01", "2020-01-02", "2020-01-02"],
        "frame_id": ["a", "b", "c", "d"],
    })
    groups, description = resolve_groups(frame, mode="date")
    assert groups.tolist() == ["2020-01-01", "2020-01-01", "2020-01-02", "2020-01-02"]
    assert "2 groups" in description


def test_unknown_dates_fall_back_to_frame_groups():
    frame = pd.DataFrame({
        "date": ["unknown", "unknown", "unknown"],
        "frame_id": ["frame-a", "frame-b", "frame-c"],
    })
    groups, _ = resolve_groups(frame, mode="date")
    assert len(set(groups)) == 3


def test_resolve_groups_rejects_single_group():
    frame = pd.DataFrame({"date": ["2020-01-01"] * 3, "frame_id": ["a"] * 3})
    with pytest.raises(ValueError, match="fewer than two groups"):
        resolve_groups(frame, mode="date")
