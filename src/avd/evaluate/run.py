'''score the final detector on the eval clip, as filmed and zoomed out, and save the results.'''
import copy
import csv
import json
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
from matplotlib.figure import Figure

from avd.evaluate import metrics
from avd.evaluate.distance import focal_length_px
from avd.geometry import corners, covered, from_corners, overlap

GREEN, RED, YELLOW = (0, 220, 0), (0, 0, 255), (0, 200, 255)


def from_cvat(node: ET.Element) -> list[float]:
    '''cvat box (unrotated corners + clockwise rotation) as [cx, cy, length, width, angle].'''
    x1, y1, x2, y2 = (float(node.get(k)) for k in ('xtl', 'ytl', 'xbr', 'ybr'))
    w, h, rot = x2 - x1, y2 - y1, float(node.get('rotation', 0))
    if w < h:
        w, h, rot = h, w, rot + 90
    return [(x1 + x2) / 2, (y1 + y2) / 2, w, h, (rot + 90) % 180 - 90]


def read_tracks(path: Path) -> dict[int, list[tuple[int, list[float]]]]:
    '''{frame: [(track id, box)]}. the cvat video export lists every visible frame.'''
    frames: dict[int, list] = {}
    for track in ET.parse(path).getroot().iter('track'):
        for node in track.findall('box'):
            if node.get('outside') == '0':
                frames.setdefault(int(node.get('frame')), []).append(
                    (int(track.get('id')), from_cvat(node)))
    return frames


def load_frames(config: dict) -> tuple[list[dict], float]:
    '''eval frames with boxes at the scale the model runs at, and the video fps.'''
    cfg = config['evaluate']
    frames_dir = Path(config['frames_dir'])
    with (frames_dir / 'manifest.csv').open(newline='') as f:
        rows = [r for r in csv.DictReader(f) if r['split'] == 'eval']
    if not rows:
        raise FileNotFoundError('no eval frames in the manifest, run `avd extract` first')
    tracks = read_tracks(Path(cfg['labels']))
    frames = []
    for row in rows:
        w, h = int(row['width']), int(row['height'])
        scale = min(1.0, cfg['long_side'] / max(w, h))
        found = tracks.get(int(row['frame']), [])
        boxes = np.array([[b[0] * scale, b[1] * scale, b[2] * scale, b[3] * scale, b[4]]
                          for _, b in found]).reshape(-1, 5)
        frames.append({'path': frames_dir / row['path'], 'frame': int(row['frame']),
                       'scale': scale, 'boxes': boxes, 'tracks': [t for t, _ in found]})
    return frames, float(rows[0]['video_fps'])


def zoom_out(frame: dict, zoom: float, size: tuple[int, int]) -> dict:
    '''same frame shrunk by zoom around the image center, boxes moved along.'''
    w, h = size
    boxes = frame['boxes'].copy()
    boxes[:, :2] = (boxes[:, :2] - [w / 2, h / 2]) * zoom + [w / 2, h / 2]
    boxes[:, 2:4] *= zoom
    return frame | {'boxes': boxes}


def read_image(frame: dict, zoom: float, pad: int) -> np.ndarray:
    image = cv2.imread(str(frame['path']))
    if image is None:
        raise OSError(f'cannot read {frame["path"]}')
    if frame['scale'] < 1:
        h, w = image.shape[:2]
        image = cv2.resize(image, (round(w * frame['scale']), round(h * frame['scale'])),
                           interpolation=cv2.INTER_AREA)
    if zoom == 1:
        return image
    h, w = image.shape[:2]
    small = cv2.resize(image, (round(w * zoom), round(h * zoom)), interpolation=cv2.INTER_AREA)
    canvas = np.full_like(image, pad)
    y, x = (h - small.shape[0]) // 2, (w - small.shape[1]) // 2
    canvas[y:y + small.shape[0], x:x + small.shape[1]] = small
    return canvas


def to_boxes(result) -> np.ndarray:
    if result.obb is None or len(result.obb) == 0:
        return np.zeros((0, 6))
    points = result.obb.xyxyxyxy.cpu().numpy()
    conf = result.obb.conf.cpu().numpy()
    return np.array([[*from_corners(p), c] for p, c in zip(points, conf)]).reshape(-1, 6)


def nms(boxes: np.ndarray, iou: float) -> np.ndarray:
    keep: list[int] = []
    for i in np.argsort(-boxes[:, 5]):
        if all(overlap(boxes[i], boxes[j]) <= iou for j in keep):
            keep.append(i)
    return boxes[keep]


def predict(model, image: np.ndarray, infer: dict, cfg: dict, device) -> np.ndarray:
    '''640 tiles, plus one full-frame pass for large vehicles when the choice says so.'''
    args = dict(imgsz=cfg['tile'], iou=infer['merge_iou'], conf=cfg['min_conf'],
                device=device, verbose=False)
    if infer['half'] and device != 'cpu':
        args['quantize'] = 16
    tiles = to_boxes(model.predict(image, tile=cfg['tile'], tile_overlap=infer['overlap'],
                                   **args)[0])
    if infer['passes'] == 'tiles':
        return tiles
    s = cfg['tile'] / max(image.shape[:2])
    small = cv2.resize(image, (round(image.shape[1] * s), round(image.shape[0] * s)),
                       interpolation=cv2.INTER_AREA)
    full = to_boxes(model.predict(small, tile=False, **args)[0])
    full[:, :4] /= s
    # large full-frame boxes replace the smaller tile pieces lying mostly inside them
    full = full[full[:, 2] >= cfg['full_min_px']]
    anchors = full[full[:, 5] >= cfg['full_priority_conf']]
    tiles = [t for t in tiles if not any(t[2] * t[3] < a[2] * a[3]
                                         and covered(t, a) >= cfg['full_cover'] for a in anchors)]
    return nms(np.array(tiles + list(full)).reshape(-1, 6), infer['merge_iou'])


def efficiency(model, weights: Path, infer: dict, cfg: dict, size: tuple[int, int],
               ms: list[float], device) -> dict:
    import torch
    from ultralytics.data.utils import tile_windows
    from ultralytics.utils.torch_utils import get_flops

    passes = len(tile_windows((size[1], size[0]), cfg['tile'], infer['overlap']))
    passes += 0 if infer['passes'] == 'tiles' else 1
    fused = copy.deepcopy(model.model).eval().fuse(verbose=False)
    return {'parameters': sum(p.numel() for p in model.model.parameters()),
            'parameters_fused': sum(p.numel() for p in fused.parameters()),
            'weights_mb': weights.stat().st_size / 1e6,
            'model_passes_per_frame': passes,
            'gflops_per_frame': get_flops(fused, cfg['tile']) * passes,
            'ms_per_frame': float(np.median(ms)), 'fps': 1000 / float(np.median(ms)),
            'frame_size': f'{size[0]}x{size[1]}', 'fp16': bool(infer['half']),
            'device': torch.cuda.get_device_name(0) if device != 'cpu' else 'cpu'}


def run_model(model, frames: list[dict], zoom: float, infer: dict, cfg: dict,
              device) -> tuple[list[np.ndarray], list[float]]:
    import torch

    preds, ms = [], []
    for n, frame in enumerate(frames, 1):
        image = read_image(frame, zoom, cfg['pad_value'])
        if device != 'cpu':
            torch.cuda.synchronize()
        start = time.perf_counter()
        preds.append(predict(model, image, infer, cfg, device))
        if device != 'cpu':
            torch.cuda.synchronize()
        ms.append((time.perf_counter() - start) * 1000)
        if n % 100 == 0 or n == len(frames):
            print(f'  {n}/{len(frames)} frames, {np.median(ms):.0f} ms/frame', flush=True)
    # the first frames include warm-up, so the median is reported
    return preds, ms


# plots use Figure directly, not pyplot, so importing this module leaves a notebook's backend alone
def plot_pr(sc: dict, labels: list[str], path: Path, title: str) -> None:
    fig = Figure(figsize=(5, 4), tight_layout=True)
    ax = fig.subplots()
    for band in [None, *labels]:
        recall, precision = metrics.pr_curve(sc, band)
        name = band + ' m' if band else 'all'
        ax.plot(recall, precision, label=f'{name} (ap50 {metrics.ap50(sc, band):.3f})')
    ax.set(xlabel='recall', ylabel='precision', xlim=(0, 1), ylim=(0, 1.02), title=title)
    ax.legend(); ax.grid(alpha=0.3)
    fig.savefig(path, dpi=120)


def plot_distance(rows: list[dict], path: Path, title: str) -> None:
    names = [f'{r["from_m"]:.0f}-{r["to_m"]:.0f}' for r in rows]
    fig = Figure(figsize=(7, 3.5), tight_layout=True)
    ax = fig.subplots()
    bars = ax.bar(names, [r['detection_rate'] for r in rows])
    for bar, r in zip(bars, rows):
        ax.annotate(f'n={r["gt_boxes"]}', (bar.get_x() + bar.get_width() / 2, 0.02),
                    ha='center', fontsize=7, rotation=90)
    ax.set(ylim=(0, 1), ylabel='detection rate', xlabel='distance, m', title=title)
    ax.tick_params(axis='x', rotation=45)
    fig.savefig(path, dpi=120)


def draw_examples(sc: dict, frames: list[dict], zoom: float, thr: float, cfg: dict,
                  folder: Path) -> None:
    '''green: hit, red: false alarm, yellow: missed vehicle within 400 m.'''
    folder.mkdir(parents=True, exist_ok=True)
    picks = np.linspace(0, len(frames) - 1, cfg['example_frames']).round().astype(int)
    p, g = sc['pred'], sc['gt']
    for k in sorted(set(picks.tolist())):
        image = read_image(frames[k], zoom, cfg['pad_value'])
        shown = (p['frame'] == k) & (p['conf'] >= thr)
        missed = (g['frame'] == k) & (g['conf'] < thr)
        layers = ((p['box'][shown & p['tp']], GREEN), (p['box'][shown & ~p['tp']], RED),
                  (g['box'][missed], YELLOW))
        for boxes, color in layers:
            for box in boxes:
                cv2.polylines(image, [corners(box).round().astype(np.int32)], True, color, 2)
        cv2.imwrite(str(folder / Path(frames[k]['path']).name), image)


def evaluate_version(name: str, zoom: float, model, frames: list[dict], fps: float,
                     choice: dict, config: dict, device) -> dict:
    cfg, dist = config['evaluate'], config['distance']
    size = cv2.imread(str(frames[0]['path'])).shape[1::-1]
    size = tuple(round(v * frames[0]['scale']) for v in size)
    if zoom != 1:
        frames = [zoom_out(f, zoom, size) for f in frames]
    print(f'{name}: {len(frames)} frames at {size[0]}x{size[1]}, zoom {zoom}', flush=True)
    preds, ms = run_model(model, frames, zoom, choice['infer'], cfg, device)

    focal = focal_length_px(size[0], size[1], dist['hfov_deg'])
    sc = metrics.score(frames, preds, focal, dist['car_length_m'], dist['bands_m'], cfg['iou'])
    thr = choice['threshold']
    labels = [f'{low}-{high}' for low, high in dist['bands_m']]
    result = {
        'version': name, 'zoom': zoom, 'frames': len(frames), 'fps': fps, 'threshold': thr,
        'bands': {b or 'all': metrics.at_threshold(sc, b, thr, fps) for b in [None, *labels]},
        'first_detection': {b: metrics.first_detection(sc, b, thr, fps) for b in labels},
        'by_distance': metrics.by_distance(sc, thr, cfg['distance_bin_m'], dist['bands_m'][-1][1]),
        'efficiency': efficiency(model, Path(choice['weights']), choice['infer'], cfg, size, ms,
                                 device)}

    folder = Path(cfg['results_dir']) / name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'metrics.json').write_text(json.dumps(result, indent=2))
    plot_pr(sc, labels, folder / 'pr_curve.png', f'{name}: precision-recall')
    plot_distance(result['by_distance'], folder / 'detection_by_distance.png',
                  f'{name}: detection rate at threshold {thr:.2f}')
    draw_examples(sc, frames, zoom, thr, cfg, folder / 'examples')
    return result


def summary(results: list[dict]) -> str:
    def f(v, d=3):
        return 'n/a' if v != v else f'{v:.{d}f}'

    lines = ['# eval results', '',
             f'threshold {results[0]["threshold"]:.2f}, rotated iou 0.5, vehicles beyond '
             '400 m ignored. distance from box length (car 4.5 m, hfov 70 deg).', '',
             '## performance', '',
             '| version | band | gt boxes | detection rate | precision | false alarms/min | '
             'ap50 | first detection median, s | tracks never detected |',
             '|---|---|---|---|---|---|---|---|---|']
    for r in results:
        for band, m in r['bands'].items():
            t = r['first_detection'].get(band)
            ttfd = f(t['median_s'], 2) if t else '-'
            never = f'{t["never_detected"]}/{t["tracks"]}' if t else '-'
            lines.append(f'| {r["version"]} | {band} | {m["gt_boxes"]} | '
                         f'{f(m["detection_rate"])} | {f(m["precision"])} | '
                         f'{f(m["false_alarms_per_min"], 1)} | {f(m["ap50"])} | {ttfd} | {never} |')
    e = results[0]['efficiency']
    lines += ['', '## efficiency', '',
              f'- parameters: {e["parameters"]:,} (fused for inference: {e["parameters_fused"]:,})',
              f'- weights file: {e["weights_mb"]:.2f} mb',
              f'- compute: {e["gflops_per_frame"]:.1f} gflops per {e["frame_size"]} frame '
              f'({e["model_passes_per_frame"]} model passes)', '',
              '| version | ms/frame (median) | fps |', '|---|---|---|']
    for r in results:
        lines.append(f'| {r["version"]} | {r["efficiency"]["ms_per_frame"]:.1f} | '
                     f'{r["efficiency"]["fps"]:.1f} |')
    lines += ['', f'device: {e["device"]}, fp16: {e["fp16"]}. timing covers inference '
              'and box merging, not reading the jpg.']
    return '\n'.join(lines) + '\n'


def evaluate_all(config: dict, weights: Path, device: str = '0') -> Path:
    from ultralytics import YOLO

    cfg = config['evaluate']
    choice = json.loads(Path(cfg['choice']).read_text()) | {'weights': str(weights)}
    if not weights.is_file():
        raise FileNotFoundError(f'weights not found: {weights}')
    device = 'cpu' if device == 'cpu' else int(device)
    frames, fps = load_frames(config)
    model = YOLO(str(weights))
    results = [evaluate_version('original', 1.0, model, frames, fps, choice, config, device),
               evaluate_version('zoomed', cfg['zoom'], model, frames, fps, choice, config, device)]
    out = Path(cfg['results_dir']) / 'summary.md'
    out.write_text(summary(results))
    return out
