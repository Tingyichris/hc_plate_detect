"""Select the visible plate rim from its segmentation polygon."""

import cv2
import numpy as np

from .settings import RING_EROSION_RATIO


def create_plate_ring_mask(image_shape, polygon):
    """
    原始 polygon 用來顯示模型結果。

    HLS 盤緣則使用 polygon 的 convex hull 建立較平滑的外框，
    最後與原始 segmentation mask 交集，只保留模型認為是盤子的像素。
    """
    image_height, image_width = image_shape[:2]

    # 原始 segmentation mask
    segmentation_mask = np.zeros(
        (image_height, image_width),
        dtype=np.uint8,
    )

    cv2.fillPoly(
        segmentation_mask,
        [polygon],
        255,
    )

    # 盤子近似凸形，填補被盤上物體造成的內凹輪廓
    hull = cv2.convexHull(polygon)

    hull_mask = np.zeros(
        (image_height, image_width),
        dtype=np.uint8,
    )

    cv2.fillPoly(
        hull_mask,
        [hull],
        255,
    )

    _, _, width, height = cv2.boundingRect(hull)

    plate_size = max(1, min(width, height))

    erosion_pixels = max(
        2,
        int(round(plate_size * RING_EROSION_RATIO)),
    )

    kernel_size = max(
        3,
        erosion_pixels * 2 + 1,
    )

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (kernel_size, kernel_size),
    )

    eroded_hull = cv2.erode(
        hull_mask,
        kernel,
        iterations=1,
    )

    # 凸包的外側環形區域
    geometric_ring = cv2.subtract(
        hull_mask,
        eroded_hull,
    )

    # 只取模型認為屬於盤子的可見像素，
    # 避免凸包補出的遮擋區域影響 HLS。
    ring_mask = cv2.bitwise_and(
        geometric_ring,
        segmentation_mask,
    )

    return segmentation_mask, ring_mask
