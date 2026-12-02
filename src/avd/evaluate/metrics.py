'''matching of predictions to ground truth, and the metrics per distance band.

same rules as the cross-validation in notebooks/experiments.ipynb: greedy matching by
confidence at a rotated iou threshold, vehicles beyond the last band are ignored (neither a miss
nor a false alarm), and every prediction belongs to the band of its own length.

detection rate, precision, false alarms and time to first detection use a looser iou (0.3 in the
config) than map (0.5): for 10-60 px rotated boxes a few pixels or degrees off already drop the iou
below 0.5 although the vehicle was found. so a frame is scored twice, once per iou.
'''
import numpy as np

from avd.evaluate.distance import band_of, distance_m
from avd.geometry import overlap


def score(frames: list[dict], preds: list[np.ndarray], focal: float, car_m: float,
          bands: list, iou_thr: float) -> dict:
    '''frames: {'boxes': (n, 5), 'tracks': [id]}. preds: (m, 6) arrays, last column is conf.'''
    def dist(b):
        return distance_m(b[2], b[3], focal, car_m)

    p_rows, g_rows = [], []
    for k, (frame, pred) in enumerate(zip(frames, preds)):
        boxes = frame['boxes']
        d_gt = [dist(b) for b in boxes]
        b_gt = [band_of(d, bands) for d in d_gt]
        conf_gt = [-1.0] * len(boxes)
        for i in np.argsort(-pred[:, 5]):
            box, conf = pred[i, :5], float(pred[i, 5])
            best, match, ignored = iou_thr, -1, False
            for j, gt in enumerate(boxes):
                iou = overlap(box, gt)
                if iou < iou_thr:
                    continue
                if b_gt[j] is None:
                    ignored = True
                elif conf_gt[j] < 0 and iou >= best:
                    best, match = iou, j
            band = band_of(dist(box), bands)
            if match >= 0:
                conf_gt[match] = conf
                p_rows.append((k, box, conf, True, band or b_gt[match]))
            elif not ignored and band is not None:
                p_rows.append((k, box, conf, False, band))
        for j, gt in enumerate(boxes):
            if b_gt[j] is not None:
                g_rows.append((k, gt, frame['tracks'][j], b_gt[j], d_gt[j], conf_gt[j]))
    return {'n_frames': len(frames),
            'pred': {'frame': np.array([r[0] for r in p_rows], int),
                     'box': np.array([r[1] for r in p_rows]).reshape(-1, 5),
                     'conf': np.array([r[2] for r in p_rows]),
                     'tp': np.array([r[3] for r in p_rows], bool),
                     'band': np.array([r[4] for r in p_rows], object)},
            'gt': {'frame': np.array([r[0] for r in g_rows], int),
                   'box': np.array([r[1] for r in g_rows]).reshape(-1, 5),
                   'track': np.array([r[2] for r in g_rows], int),
                   'band': np.array([r[3] for r in g_rows], object),
                   'dist': np.array([r[4] for r in g_rows]),
                   'conf': np.array([r[5] for r in g_rows])}}


def select(sc: dict, band: str | None) -> tuple[dict, dict]:
    '''predictions and ground truth of one band, or of all bands for None.'''
    p, g = sc['pred'], sc['gt']
    pm = np.ones(len(p['conf']), bool) if band is None else p['band'] == band
    gm = np.ones(len(g['conf']), bool) if band is None else g['band'] == band
    return {k: v[pm] for k, v in p.items()}, {k: v[gm] for k, v in g.items()}


def pr_curve(sc: dict, band: str | None) -> tuple[np.ndarray, np.ndarray]:
    p, g = select(sc, band)
    order = np.argsort(-p['conf'])
    tp = np.cumsum(p['tp'][order])
    fp = np.cumsum(~p['tp'][order])
    return tp / max(len(g['conf']), 1), tp / np.maximum(tp + fp, 1)


def ap50(sc: dict, band: str | None) -> float:
    '''all-point interpolated average precision, as in voc and ultralytics.'''
    _, g = select(sc, band)
    if len(g['conf']) == 0:
        return float('nan')
    recall, precision = pr_curve(sc, band)
    r = np.r_[0, recall, 1]
    p = np.r_[0, precision, 0]
    p = np.maximum.accumulate(p[::-1])[::-1]
    steps = np.nonzero(r[1:] != r[:-1])[0]
    return float(((r[steps + 1] - r[steps]) * p[steps + 1]).sum())


def at_threshold(sc: dict, band: str | None, thr: float, fps: float) -> dict:
    p, g = select(sc, band)
    kept = p['conf'] >= thr
    tp, fa = int(p['tp'][kept].sum()), int((~p['tp'][kept]).sum())
    n_gt, found = len(g['conf']), int((g['conf'] >= thr).sum())
    minutes = sc['n_frames'] / fps / 60
    return {'gt_boxes': n_gt, 'detected': found,
            'detection_rate': found / n_gt if n_gt else float('nan'),
            'predictions': tp + fa,
            'precision': tp / (tp + fa) if tp + fa else float('nan'),
            'false_alarms': fa, 'false_alarms_per_min': fa / minutes}


def band_metrics(sc: dict, sc_ap: dict, band: str | None, thr: float, fps: float) -> dict:
    '''detection metrics from the scoring at the match iou, ap from the scoring at the ap iou.'''
    return at_threshold(sc, band, thr, fps) | {'ap50': ap50(sc_ap, band)}


def best_threshold(sc: dict, lowest: float) -> float:
    '''confidence threshold with the best f1 over all bands, on a 0.01 grid from lowest up.'''
    grid = np.round(np.arange(lowest, 0.96, 0.01), 2)
    f1 = []
    for t in grid:
        m = at_threshold(sc, None, t, 1.0)
        p, r = m['precision'], m['detection_rate']
        f1.append(2 * p * r / (p + r) if p > 0 and r > 0 else 0.0)
    return float(grid[int(np.argmax(f1))])


def first_detection(sc: dict, band: str, thr: float, fps: float) -> dict:
    '''per track: seconds from entering the band to the first detection inside it.'''
    _, g = select(sc, band)
    delays, missed = [], 0
    for track in np.unique(g['track']):
        frames = g['frame'][g['track'] == track]
        hits = frames[g['conf'][g['track'] == track] >= thr]
        if len(hits):
            delays.append((hits.min() - frames.min()) / fps)
        else:
            missed += 1
    n = len(delays) + missed
    return {'tracks': n, 'never_detected': missed,
            'median_s': float(np.median(delays)) if delays else float('nan'),
            'mean_s': float(np.mean(delays)) if delays else float('nan'),
            'max_s': float(np.max(delays)) if delays else float('nan')}


def by_distance(sc: dict, thr: float, bin_m: float, max_m: float) -> list[dict]:
    '''detection rate of ground-truth boxes in distance bins.'''
    g = sc['gt']
    rows = []
    for low in np.arange(0, max_m, bin_m):
        m = (g['dist'] >= low) & (g['dist'] < low + bin_m)
        rows.append({'from_m': float(low), 'to_m': float(low + bin_m), 'gt_boxes': int(m.sum()),
                     'detection_rate': float((g['conf'][m] >= thr).mean()) if m.any() else float('nan')})
    return rows
