'''score the final detector on the eval clip, as filmed and zoomed out, and save the results.

settings: DEFAULTS below, overridden by the `evaluate` block of configs/default.yaml.
'''
import copy
import csv
import json
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
from matplotlib.figure import Figure

from avd.detect.detector import load_image, predict, settings
from avd.evaluate import metrics
from avd.evaluate.distance import focal_length_px
from avd.geometry import corners, overlap
from avd.label.cvat import read_box

DEFAULTS = {
    'match_iou': 0.3,            # rotated iou for detection rate, precision, false alarms, first detection
    'ap_iou': 0.5,               # rotated iou for map
    'pad_value': 114,            # grey border of the zoomed-out copy
    'distance_bin_m': 25,
    'example_frames': 4,
}

# bgr. labels first, predictions on top
GREEN, RED, ORANGE, YELLOW = (0, 220, 0), (0, 0, 255), (0, 140, 255), (0, 255, 255)
LEGEND = (('hit', GREEN), ('false alarm', RED), ('found, box off', ORANGE), ('missed', YELLOW))


def eval_settings(config: dict) -> dict:
    '''DEFAULTS with the evaluate block of the config on top.'''
    return DEFAULTS | config['evaluate']


def read_tracks(path: Path) -> dict[int, list[tuple[int, list[float]]]]:
    '''{frame: [(track id, box)]}. the cvat video export lists every visible frame.'''
    frames: dict[int, list] = {}
    for track in ET.parse(path).getroot().iter('track'):
        for node in track.findall('box'):
            if node.get('outside') == '0':
                frames.setdefault(int(node.get('frame')), []).append(
                    (int(track.get('id')), read_box(node)))
    return frames


def load_frames(config: dict) -> tuple[list[dict], float]:
    '''eval frames with boxes at the scale the model runs at, and the video fps.'''
    cfg, long_side = eval_settings(config), config['detect']['long_side']
    frames_dir = Path(config['frames_dir'])
    with (frames_dir / 'manifest.csv').open(newline='') as f:
        rows = [r for r in csv.DictReader(f) if r['split'] == 'eval']
    if not rows:
        raise FileNotFoundError('no eval frames in the manifest, run `avd extract` first')
    tracks = read_tracks(Path(cfg['labels']))
    frames = []
    for row in rows:
        w, h = int(row['width']), int(row['height'])
        scale = min(1.0, long_side / max(w, h))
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
    '''frame at the detector's scale, shrunk by zoom onto a canvas of pad when zoom < 1.'''
    image = load_image(frame['path'], frame['scale'])
    if zoom == 1:
        return image
    h, w = image.shape[:2]
    small = cv2.resize(image, (round(w * zoom), round(h * zoom)), interpolation=cv2.INTER_AREA)
    canvas = np.full_like(image, pad)
    y, x = (h - small.shape[0]) // 2, (w - small.shape[1]) // 2
    canvas[y:y + small.shape[0], x:x + small.shape[1]] = small
    return canvas


def efficiency(model, weights: Path, cfg: dict, size: tuple[int, int], ms: list[float], device) -> dict:
    '''size and speed. cfg: the detect settings. ms: measured time per frame.'''
    import torch
    from ultralytics.data.utils import tile_windows
    from ultralytics.utils.torch_utils import get_flops

    passes = len(tile_windows((size[1], size[0]), cfg['tile'], cfg['overlap']))
    fused = copy.deepcopy(model.model).eval().fuse(verbose=False)
    return {'parameters': sum(p.numel() for p in model.model.parameters()),
            'parameters_fused': sum(p.numel() for p in fused.parameters()),
            'weights_mb': weights.stat().st_size / 1e6,
            'model_passes_per_frame': passes,
            'gflops_per_frame': get_flops(fused, cfg['tile']) * passes,
            'ms_per_frame': float(np.median(ms)), 'fps': 1000 / float(np.median(ms)),
            'frame_size': f'{size[0]}x{size[1]}', 'fp16': bool(cfg['half']),
            'device': torch.cuda.get_device_name(0) if device != 'cpu' else 'cpu'}


def run_model(model, frames: list[dict], zoom: float, config: dict,
              device) -> tuple[list[np.ndarray], list[float]]:
    '''predictions of every frame and the time each took (inference and merging, not reading).'''
    import torch

    cfg, pad = settings(config), eval_settings(config)['pad_value']
    preds, ms = [], []
    for n, frame in enumerate(frames, 1):
        image = read_image(frame, zoom, pad)
        if device != 'cpu':
            torch.cuda.synchronize()
        start = time.perf_counter()
        preds.append(predict(model, image, cfg, device))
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
    '''predictions above thr and missed vehicles within 400 m, see LEGEND.

    a missed vehicle is orange when a false alarm overlaps it: the model found it, but the box is
    too far off to count at the match iou. yellow: nothing found there.
    '''
    folder.mkdir(parents=True, exist_ok=True)
    picks = np.linspace(0, len(frames) - 1, cfg['example_frames']).round().astype(int)
    p, g = sc['pred'], sc['gt']

    def draw(image, box, color):
        cv2.polylines(image, [corners(box).round().astype(np.int32)], True, color, 2)

    for k in sorted(set(picks.tolist())):
        image = read_image(frames[k], zoom, cfg['pad_value'])
        shown = (p['frame'] == k) & (p['conf'] >= thr)
        alarms = p['box'][shown & ~p['tp']]
        for box in g['box'][(g['frame'] == k) & (g['conf'] < thr)]:
            draw(image, box, ORANGE if any(overlap(box, a) > 0 for a in alarms) else YELLOW)
        for box in p['box'][shown & p['tp']]:
            draw(image, box, GREEN)
        for box in alarms:
            draw(image, box, RED)
        for n, (text, color) in enumerate(LEGEND):
            y = 30 + 30 * n
            cv2.rectangle(image, (10, y - 20), (230, y + 8), (0, 0, 0), -1)
            cv2.putText(image, text, (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        cv2.imwrite(str(folder / Path(frames[k]['path']).name), image)


def evaluate_version(name: str, zoom: float, model, frames: list[dict], fps: float,
                     weights: Path, config: dict, device) -> dict:
    cfg, dist = eval_settings(config), config['distance']
    size = cv2.imread(str(frames[0]['path'])).shape[1::-1]
    size = tuple(round(v * frames[0]['scale']) for v in size)
    if zoom != 1:
        frames = [zoom_out(f, zoom, size) for f in frames]
    print(f'{name}: {len(frames)} frames at {size[0]}x{size[1]}, zoom {zoom}', flush=True)
    preds, ms = run_model(model, frames, zoom, config, device)

    focal = focal_length_px(size[0], size[1], dist['hfov_deg'])
    sc, sc_ap = (metrics.score(frames, preds, focal, dist['car_length_m'], dist['bands_m'], iou)
                 for iou in (cfg['match_iou'], cfg['ap_iou']))
    thr = settings(config)['threshold']
    labels = [f'{low}-{high}' for low, high in dist['bands_m']]
    result = {
        'version': name, 'zoom': zoom, 'frames': len(frames), 'fps': fps, 'threshold': thr,
        'match_iou': cfg['match_iou'], 'ap_iou': cfg['ap_iou'],
        'bands': {b or 'all': metrics.band_metrics(sc, sc_ap, b, thr, fps) for b in [None, *labels]},
        'first_detection': {b: metrics.first_detection(sc, b, thr, fps) for b in labels},
        'by_distance': metrics.by_distance(sc, thr, cfg['distance_bin_m'], dist['bands_m'][-1][1]),
        'efficiency': efficiency(model, weights, settings(config), size, ms, device)}

    folder = Path(cfg['results_dir']) / name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'metrics.json').write_text(json.dumps(result, indent=2))
    plot_pr(sc_ap, labels, folder / 'pr_curve.png', f'{name}: precision-recall, iou {cfg["ap_iou"]}')
    plot_distance(result['by_distance'], folder / 'detection_by_distance.png',
                  f'{name}: detection rate at threshold {thr:.2f}')
    draw_examples(sc, frames, zoom, thr, cfg, folder / 'examples')
    return result


def summary(results: list[dict]) -> str:
    def f(v, d=3):
        return 'n/a' if v != v else f'{v:.{d}f}'

    r0 = results[0]
    lines = ['# eval results', '',
             f'threshold {r0["threshold"]:.2f}. a vehicle counts as found at rotated iou '
             f'{r0["match_iou"]} (detection rate, precision, false alarms, first detection); '
             f'ap at iou {r0["ap_iou"]}. vehicles beyond 400 m ignored. distance from box length '
             '(car 4.5 m, hfov 70 deg).', '',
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

    cfg = eval_settings(config)
    if not weights.is_file():
        raise FileNotFoundError(f'weights not found: {weights}')
    device = 'cpu' if device == 'cpu' else int(device)
    frames, fps = load_frames(config)
    model = YOLO(str(weights))
    results = [evaluate_version('original', 1.0, model, frames, fps, weights, config, device),
               evaluate_version('zoomed', cfg['zoom'], model, frames, fps, weights, config, device)]
    out = Path(cfg['results_dir']) / 'summary.md'
    out.write_text(summary(results))
    return out
