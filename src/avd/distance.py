'''pinhole estimate of distance from box size:

- hfov is taken across the long side
- longer box side = car length, diagonal cars and trucks add error
- bands are [low, high), the last one includes its upper edge'''
import math


def focal_length_px(width: int, height: int, hfov_deg: float) -> float:
    return max(width, height) / 2 / math.tan(math.radians(hfov_deg) / 2)


def distance_m(box_w: float, box_h: float, focal_px: float, car_length_m: float) -> float:
    length_px = max(box_w, box_h)
    if length_px <= 0:
        raise ValueError('box must have a positive size')
    return focal_px * car_length_m / length_px


def band_of(d: float, bands: list) -> str | None:
    for k, (low, high) in enumerate(bands):
        if low <= d < high or (k == len(bands) - 1 and d == high):
            return f'{low}-{high}'
    return None
