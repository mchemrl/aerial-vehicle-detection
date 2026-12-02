'''rotated boxes as [cx, cy, length, width, angle_deg], image coords, clockwise angle.'''
import cv2
import numpy as np


def corners(box: list[float]) -> np.ndarray:
    cx, cy, length, width, angle = box
    return cv2.boxPoints(((cx, cy), (length, width), angle))


def from_corners(points: np.ndarray) -> list[float]:
    '''min area rectangle around points, with the long side as length.'''
    (cx, cy), (w, h), angle = cv2.minAreaRect(points.astype(np.float32))
    if h > w:
        w, h, angle = h, w, angle + 90
    return [float(cx), float(cy), float(w), float(h), float((angle + 90) % 180 - 90)]


def from_mask(mask: np.ndarray) -> list[float] | None:
    '''min area rectangle around the largest blob of a binary mask.'''
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    cx, cy, length, width, angle = from_corners(max(contours, key=cv2.contourArea))
    # contours go through pixel centers, so each side is one pixel short
    return [cx + 0.5, cy + 0.5, length + 1, width + 1, angle]


def intersection(a: list[float], b: list[float]) -> float:
    '''shared area of two rotated boxes.'''
    reach = (max(a[2], a[3]) + max(b[2], b[3]))
    if abs(a[0] - b[0]) > reach or abs(a[1] - b[1]) > reach:
        return 0.0
    return cv2.intersectConvexConvex(corners(a), corners(b))[0]


def overlap(a: list[float], b: list[float]) -> float:
    '''iou of two rotated boxes.'''
    inter = intersection(a, b)
    return inter / (a[2] * a[3] + b[2] * b[3] - inter + 1e-9)


def covered(a: list[float], b: list[float]) -> float:
    '''share of box a that lies inside box b.'''
    return intersection(a, b) / (a[2] * a[3] + 1e-9)


def align(box: list[float], reference: list[float]) -> list[float]:
    '''same rectangle, rewritten so its angle is within 45 degrees of the reference.

    needed before interpolating: 89 and -89 degrees are almost the same orientation.
    '''
    cx, cy, length, width, angle = box
    turns = round((reference[4] - angle) / 90)
    if turns % 2:
        length, width = width, length
    return [cx, cy, length, width, angle + 90 * turns]


def lerp(a: list[float], b: list[float], t: float) -> list[float]:
    return [x + (y - x) * t for x, y in zip(a, align(b, a))]
