'''overlapping tiles and merging of the detections coming from them.'''
from collections.abc import Iterator

import numpy as np

from avd.geometry import covered, overlap

EDGE_PX = 3


def tile_starts(length: int, tile: int, overlap_frac: float) -> list[int]:
    if length <= tile:
        return [0]
    step = int(tile * (1 - overlap_frac))
    return list(range(0, length - tile, step)) + [length - tile]


def iter_tiles(image: np.ndarray, tile: int,
               overlap_frac: float) -> Iterator[tuple[np.ndarray, int, int]]:
    '''yields (square crop, x offset, y offset). small images are padded.'''
    height, width = image.shape[:2]
    for y in tile_starts(height, tile, overlap_frac):
        for x in tile_starts(width, tile, overlap_frac):
            crop = image[y:y + tile, x:x + tile]
            pad = np.full((tile, tile, 3), 114, dtype=np.uint8)
            pad[:crop.shape[0], :crop.shape[1]] = crop
            yield pad, x, y


def is_cut(xyxy, x: int, y: int, tile: int, width: int, height: int) -> bool:
    '''box (in tile coords) touches a tile edge that is not an image edge.'''
    x1, y1, x2, y2 = xyxy
    return bool((x > 0 and x1 < EDGE_PX) or (y > 0 and y1 < EDGE_PX)
                or (x + tile < width and x2 > tile - EDGE_PX)
                or (y + tile < height and y2 > tile - EDGE_PX))


def inside_fraction(a: list[float], b: list[float]) -> float:
    '''share of the upright box a that lies in the upright box b.'''
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return w * h / ((a[2] - a[0]) * (a[3] - a[1]) + 1e-9)


def merge(dets: list[dict], iou_thr: float, inside_thr: float) -> list[dict]:
    '''greedy nms with rotated iou. whole boxes win over boxes cut by a tile edge.

    a cut piece has its own, differently angled rotated box, so containment is
    checked on the upright boxes, where a piece always lies within the whole object.
    '''
    kept: list[dict] = []
    for det in sorted(dets, key=lambda d: (d['cut'], -d['score'])):
        for other in kept:
            if overlap(det['box'], other['box']) > iou_thr or (
                    det['cut'] and inside_fraction(det['xyxy'], other['xyxy']) > inside_thr):
                break
        else:
            kept.append(det)
    return kept


def drop_parts(dets: list[dict], contain_thr: float, score_margin: float) -> list[dict]:
    '''removes boxes lying mostly inside a larger one, like a cab inside its truck.

    the larger box must not score much lower, so a weak blob cannot swallow good boxes.
    '''
    kept: list[dict] = []
    for det in sorted(dets, key=lambda d: -d['box'][2] * d['box'][3]):
        if not any(big['score'] >= det['score'] - score_margin
                   and covered(det['box'], big['box']) > contain_thr for big in kept):
            kept.append(det)
    return kept
