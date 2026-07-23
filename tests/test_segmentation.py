import numpy as np

from app.garment_segmentation import SegmentationResult, segment_garment
from app.vision import analyse_frame


def test_specialist_mask_drives_silhouette_bbox():
    image = np.full((500, 400, 3), 230, np.uint8)
    mask = np.zeros((500, 400), np.uint8)
    mask[80:420, 100:300] = 255
    result = analyse_frame(image, mask)
    assert result.bbox == (100, 80, 200, 340)


def test_segmentation_result_records_provenance():
    result = SegmentationResult(None, "opencv_grabcut", 0.0, 0.0)
    assert result.provider == "opencv_grabcut"


def test_flat_photos_skip_out_of_domain_human_parser():
    image = np.zeros((400, 400, 3), np.uint8)
    result = segment_garment(image, "flat")
    assert result.mask is None
    assert result.provider == "opencv_grabcut:flat_domain"
