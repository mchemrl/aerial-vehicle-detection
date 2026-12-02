'''step 3: the detector. model, training data, tiled inference, cross-validation and training.

settings: DEFAULTS below, overridden by the `detect` block of configs/default.yaml. sections:
  model       yolo26 with rotated boxes, cut down to fewer than 500,000 parameters
  data        corrected cvat labels as frames, and as a yolo obb dataset
  inference   640 tiles merged with rotated nms, annotated video
  training    4-fold cross-validation by clip (avd cv), and the final model on all clips (avd train)
'''
import copy
import csv
import hashlib
import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
import yaml

from avd.geometry import corners, from_corners, overlap
from avd.label.cvat import read_box

DEFAULTS = {
    'clips': ['train_a', 'train_b', 'train_c', 'train_d'],
    'min_train_px': 8,           # shorter labels are left out of training (they are still scored)
    # model: the p2p3 variant chosen in notebooks/experiments.ipynb. backbone to p4, heads on p2
    # and p3, nano width, so the coco weights load
    'backbone_top': 4,
    'head_levels': [2, 3],
    'width': 0.25,
    'max_params': 500_000,
    # training on 640 tiles of the frames. close_mosaic 0 keeps mosaic in every epoch
    'tile': 640,
    'overlap': 0.2,              # also used for the inference tiles
    'batch': 32,
    'warmup_epochs': 1,
    'close_mosaic': 0,
    'mosaic': 1.0,
    'scale': 0.5,
    'translate': 0.1,
    'flipud': 0.5,
    'fliplr': 0.5,
    'hsv_h': 0.015,              # colour jitter, the ultralytics defaults
    'hsv_s': 0.7,
    'hsv_v': 0.4,
    'seed': 0,
    'workers': 8,
    # inference
    'merge_iou': 0.5,            # rotated nms between overlapping tiles
    'half': True,                # fp16 on gpu
}

# settings passed to ultralytics training as they are
TRAIN_KEYS = ('epochs', 'batch', 'warmup_epochs', 'close_mosaic', 'mosaic', 'scale', 'degrees',
              'translate', 'flipud', 'fliplr', 'hsv_h', 'hsv_s', 'hsv_v', 'seed', 'workers')


def settings(config: dict) -> dict:
    '''DEFAULTS with the detect block of the config on top.'''
    return DEFAULTS | config['detect']


# ---------------------------------------------------------------------------------------- model

# channels per level before the width multiplier, as in yolo26
CHANNELS = {2: 128, 3: 256, 4: 512, 5: 1024}
# backbone layer whose output is each level (p2, p3, p4), for the skip connections of the head
LEVEL_LAYER = {2: 2, 3: 4, 4: 6}


def build_cfg(top: int, lo: int, hi: int, width: float) -> dict:
    '''ultralytics model dict. top: deepest backbone level (4 or 5); detection heads on levels lo..hi.

    two cuts against stock yolo26n: the backbone can stop at p4 (dropping the p5 stage, sppf at p5
    and attention), and heads sit only on the levels given. width scales every layer's channels.
    '''
    bb = [[-1, 1, 'Conv', [64, 3, 2]], [-1, 1, 'Conv', [128, 3, 2]], [-1, 2, 'C3k2', [256, False, 0.25]],
          [-1, 1, 'Conv', [256, 3, 2]], [-1, 2, 'C3k2', [512, False, 0.25]],
          [-1, 1, 'Conv', [512, 3, 2]], [-1, 2, 'C3k2', [512, True]]]
    if top == 5:
        bb += [[-1, 1, 'Conv', [1024, 3, 2]], [-1, 2, 'C3k2', [1024, True]],
               [-1, 1, 'SPPF', [1024, 5, 3, True]], [-1, 2, 'C2PSA', [1024]]]
    else:
        bb += [[-1, 1, 'SPPF', [512, 5, 3, True]]]
    head = []

    def add(layer):
        head.append(layer)
        return len(bb) + len(head) - 1

    # top-down path: upsample and merge with the backbone level below, down to lo
    down = {top: len(bb) - 1}
    for level in range(top - 1, lo - 1, -1):
        add([-1, 1, 'nn.Upsample', [None, 2, 'nearest']])
        add([[-1, LEVEL_LAYER[level]], 1, 'Concat', [1]])
        down[level] = add([-1, 2, 'C3k2', [CHANNELS[level], True]])
    # bottom-up path: back up to hi, one output per head level
    out = {lo: down[lo]}
    for level in range(lo + 1, hi + 1):
        add([-1, 1, 'Conv', [CHANNELS[level - 1], 3, 2]])
        add([[-1, down[level]], 1, 'Concat', [1]])
        args = [CHANNELS[level], True, 0.5, True] if level == 5 else [CHANNELS[level], True]
        out[level] = add([-1, 2, 'C3k2', args])
    add([[out[level] for level in range(lo, hi + 1)], 1, 'OBB26', ['nc', 1]])
    return {'nc': 1, 'end2end': True, 'reg_max': 1, 'scale': 'n', 'scales': {'n': [0.5, width, 1024]},
            'backbone': bb, 'head': head}


def count_params(cfg: dict) -> int:
    '''parameters of the training graph (before conv and batch norm are fused).'''
    from ultralytics.nn.tasks import OBBModel

    model = OBBModel(copy.deepcopy(cfg), verbose=False)
    return sum(p.numel() for p in model.parameters())


def model_cfg(cfg: dict) -> tuple[dict, int]:
    '''the configured detector and its parameter count; refuses one over the limit.'''
    levels = cfg['head_levels']
    model = build_cfg(cfg['backbone_top'], min(levels), max(levels), cfg['width'])
    params = count_params(model)
    if params >= cfg['max_params']:
        raise ValueError(f'{params:,} parameters, the limit is {cfg["max_params"]:,}')
    return model, params


# ----------------------------------------------------------------------------------------- data

def dataset_path(cfg: dict) -> Path:
    '''one dataset folder per scale, e.g. work/ds_1920.'''
    return Path(f'{cfg["dataset_dir"]}_{cfg["long_side"]}')


def read_frames(config: dict) -> dict[str, list[dict]]:
    '''labelled frames per train clip, boxes at the detector's scale (long side detect.long_side).

    each frame: name, path, scale, size (w, h after scaling), boxes (n, 5), tracks (one id per box).
    '''
    cfg = settings(config)
    frames_dir = Path(config['frames_dir'])
    clips: dict[str, list[dict]] = {c: [] for c in cfg['clips']}
    for image in ET.parse(cfg['labels']).getroot().iter('image'):
        name = image.get('name')
        clip = name.rsplit('_', 1)[0]
        if clip not in clips:
            continue
        w, h = int(image.get('width')), int(image.get('height'))
        s = min(1.0, cfg['long_side'] / max(w, h))
        boxes = np.array([[b[0] * s, b[1] * s, b[2] * s, b[3] * s, b[4]]
                          for b in map(read_box, image.findall('box'))]).reshape(-1, 5)
        clips[clip].append({'name': name, 'path': frames_dir / clip / name, 'scale': s,
                            'size': (round(w * s), round(h * s)), 'boxes': boxes,
                            'tracks': list(range(len(boxes)))})
    for clip, frames in clips.items():
        if not frames:
            raise ValueError(f'no labelled frames of {clip} in {cfg["labels"]}')
        frames.sort(key=lambda f: f['name'])
    return clips


def write_dataset(clips: dict[str, list[dict]], out_dir: Path, min_px: float) -> None:
    '''images/<clip>/<name>.jpg and labels/<clip>/<name>.txt. existing images are kept.'''
    for clip, frames in clips.items():
        for frame in frames:
            image_path = out_dir / 'images' / clip / frame['name']
            if image_path.exists():
                continue
            image_path.parent.mkdir(parents=True, exist_ok=True)
            image = load_image(frame['path'], frame['scale'])
            if not cv2.imwrite(str(image_path), image, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                raise OSError(f'failed to write {image_path}')
            w, h = frame['size']
            lines = ['0 ' + ' '.join(f'{v:.6f}' for v in (corners(b) / [w, h]).clip(0, 1).ravel())
                     for b in frame['boxes'] if b[2] >= min_px]
            label_path = out_dir / 'labels' / clip / f'{Path(frame["name"]).stem}.txt'
            label_path.parent.mkdir(parents=True, exist_ok=True)
            label_path.write_text('\n'.join(lines))


# ------------------------------------------------------------------------------------ inference

def load_image(path: Path, scale: float) -> np.ndarray:
    '''reads a frame and shrinks it by scale (never enlarges).'''
    image = cv2.imread(str(path))
    if image is None:
        raise OSError(f'cannot read {path}')
    return resize(image, scale)


def resize(image: np.ndarray, scale: float) -> np.ndarray:
    if scale >= 1:
        return image
    h, w = image.shape[:2]
    return cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)


def to_boxes(result) -> np.ndarray:
    '''ultralytics obb result as (n, 6): [cx, cy, length, width, angle, conf].'''
    if result.obb is None or len(result.obb) == 0:
        return np.zeros((0, 6))
    points = result.obb.xyxyxyxy.cpu().numpy()
    conf = result.obb.conf.cpu().numpy()
    return np.array([[*from_corners(p), c] for p, c in zip(points, conf)]).reshape(-1, 6)


def predict(model, image: np.ndarray, cfg: dict, device) -> np.ndarray:
    '''all boxes above min_conf, as (n, 6). image: bgr, already at the detector's scale.

    ultralytics cuts the frame into overlapping 640 tiles and merges their boxes with rotated nms.
    '''
    args = dict(imgsz=cfg['tile'], tile=cfg['tile'], tile_overlap=cfg['overlap'], iou=cfg['merge_iou'],
                conf=cfg['min_conf'], device=device, verbose=False)
    if cfg['half'] and device != 'cpu':
        args['quantize'] = 16
    return to_boxes(model.predict(image, **args)[0])


def predict_video(config: dict, weights: Path, video: Path, out: Path, device: str = '0') -> Path:
    '''draws the boxes above the threshold on every frame of a video, at the detector's scale.'''
    from ultralytics import YOLO

    cfg = settings(config)
    device = 'cpu' if device == 'cpu' else int(device)
    model = YOLO(str(weights))
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(f'cannot open video: {video}')
    fps, n = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    for k in range(n):
        ok, frame = cap.read()
        if not ok:
            break
        frame = resize(frame, cfg['long_side'] / max(frame.shape[:2]))
        boxes = predict(model, frame, cfg, device)
        boxes = boxes[boxes[:, 5] >= cfg['threshold']]
        for box in boxes:
            cv2.polylines(frame, [corners(box[:5]).round().astype(np.int32)], True, (0, 220, 0), 2)
        cv2.putText(frame, f'{len(boxes)} vehicles', (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                    (255, 255, 255), 2)
        if writer is None:
            h, w = frame.shape[:2]
            writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
        writer.write(frame)
        if (k + 1) % 100 == 0:
            print(f'  {k + 1}/{n} frames', flush=True)
    cap.release()
    if writer is None:
        raise RuntimeError(f'no frames read from {video}')
    writer.release()
    return out


# ------------------------------------------------------------------------------------- training

def fit(cfg: dict, model: dict, dataset: Path, train_clips: list[str], val_clip: str, out: Path,
        validate: bool, device) -> Path:
    '''trains one model with the detect settings; returns the last weights.

    validate: score val_clip after every epoch (held-out map curve of the cross-validation). without
    it, ultralytics still needs a val entry but only scores it once at the end; nothing is chosen
    from that score, the last weights are kept.
    '''
    from ultralytics import YOLO
    from ultralytics.utils.downloads import attempt_download_asset

    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    # named after the scale, so ultralytics does not warn that it cannot guess it
    model_yaml, data_yaml = out / 'model_n.yaml', out / 'data.yaml'
    model_yaml.write_text(yaml.safe_dump(model, sort_keys=False))
    data_yaml.write_text(yaml.safe_dump({
        'train': [str((dataset / 'images' / c).resolve()) for c in train_clips],
        'val': str((dataset / 'images' / val_clip).resolve()), 'names': {0: 'vehicle'}}))
    pretrained = attempt_download_asset(cfg['pretrained']) if cfg['pretrained'] else False
    YOLO(str(model_yaml), task='obb').train(
        data=str(data_yaml), imgsz=cfg['tile'], tile=cfg['tile'], tile_overlap=cfg['overlap'],
        pretrained=pretrained, single_cls=True, val=validate, plots=False, cache='ram', device=device,
        project=str(out.parent), name=out.name, exist_ok=True, verbose=False,
        **{k: cfg[k] for k in TRAIN_KEYS})
    return out / 'weights' / 'last.pt'


def train(config: dict, device: str = '0') -> tuple[Path, int]:
    '''the shipped detector, trained on all four clips. returns the weights file and parameter count.'''
    cfg = settings(config)
    model, params = model_cfg(cfg)
    clips = read_frames(config)
    dataset = dataset_path(cfg)
    write_dataset(clips, dataset, cfg['min_train_px'])
    last = fit(cfg, model, dataset, list(clips), cfg['clips'][0], Path(cfg['runs_dir']).resolve() / 'final',
               False, 'cpu' if device == 'cpu' else int(device))
    weights = Path(cfg['weights'])
    weights.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(last, weights)
    return weights, params


def cv_name(cfg: dict) -> str:
    '''folder name of a cross-validation: scale, epochs, rotation, and a hash of all training settings.'''
    keys = ('long_side', 'min_train_px', 'pretrained', 'backbone_top', 'head_levels', 'width', 'tile',
            'overlap', *TRAIN_KEYS)
    digest = hashlib.sha1(json.dumps({k: cfg[k] for k in keys}, sort_keys=True).encode()).hexdigest()[:6]
    return f'cv_ls{cfg["long_side"]}_e{cfg["epochs"]}_rot{cfg["degrees"]:g}_{digest}'


def cross_validate(config: dict, device: str = '0') -> Path:
    '''4-fold cross-validation by clip with the current detect settings; writes reports/<name>.json.

    each fold trains on three clips and scores the fourth after every epoch (for the epoch count),
    then the held-out predictions of all folds are scored together with the same code as
    avd evaluate, at the threshold with the best f1. finished folds are reused, so an interrupted
    run continues.
    '''
    from ultralytics import YOLO

    from avd.evaluate import metrics
    from avd.evaluate.distance import focal_length_px
    from avd.evaluate.run import eval_settings, efficiency, run_model

    cfg, dist, ev = settings(config), config['distance'], eval_settings(config)
    device = 'cpu' if device == 'cpu' else int(device)
    model, params = model_cfg(cfg)
    clips = read_frames(config)
    dataset = dataset_path(cfg)
    write_dataset(clips, dataset, cfg['min_train_px'])
    name = cv_name(cfg)
    root = Path(cfg['runs_dir']).resolve() / name

    preds, ms, curves = {}, [], []
    for fold in clips:
        out = root / fold
        log = out / 'results.csv'
        done = log.exists() and len(log.read_text().strip().splitlines()) > cfg['epochs']
        print(f'{name}: held out {fold}' + (' (trained before)' if done else ''), flush=True)
        last = out / 'weights' / 'last.pt' if done else fit(
            cfg, model, dataset, [c for c in clips if c != fold], fold, out, True, device)
        curves.append([float(r['metrics/mAP50(B)']) for r in csv_rows(log)])
        detector = YOLO(str(last))
        preds[fold], t = run_model(detector, clips[fold], 1.0, config, device)
        ms += t

    curve = np.mean(curves, axis=0)
    size = clips[cfg['clips'][0]][0]['size']
    focal = focal_length_px(*size, dist['hfov_deg'])
    bands = [f'{lo}-{hi}' for lo, hi in dist['bands_m']]

    def score(frames, preds, iou):
        return metrics.score(frames, preds, focal, dist['car_length_m'], dist['bands_m'], iou)

    frames = [f for c in clips for f in clips[c]]
    flat = [p for c in clips for p in preds[c]]
    sc, sc_ap = score(frames, flat, ev['match_iou']), score(frames, flat, ev['ap_iou'])
    thr = metrics.best_threshold(sc, cfg['min_conf'])
    by_band = {b or 'all': metrics.band_metrics(sc, sc_ap, b, thr, 1.0) for b in [None, *bands]}
    for m in by_band.values():
        m['false_alarms_per_frame'] = m.pop('false_alarms_per_min') / 60      # fps 1.0: per frame
    report = {'name': name, 'parameters': params, 'settings': {k: cfg[k] for k in sorted(cfg)},
              'heldout_map50_per_epoch': [round(float(v), 4) for v in curve],
              'best_epoch': int(np.argmax(curve)) + 1, 'threshold': thr, 'bands': by_band,
              'ap50_per_clip': {c: metrics.ap50(score(clips[c], preds[c], ev['ap_iou']), None) for c in clips},
              'box_length_ratio': box_length_ratio(sc, flat, thr, bands),
              'efficiency': efficiency(detector, last, cfg, size, ms, device)}
    out = Path('reports') / f'{name}.json'
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=float))
    print_cv(report, bands)
    return out


def csv_rows(path: Path) -> list[dict]:
    with path.open(newline='') as f:
        return [{k.strip(): v for k, v in row.items()} for row in csv.DictReader(f)]


def box_length_ratio(sc: dict, preds: list[np.ndarray], thr: float, bands: list[str]) -> dict:
    '''median predicted / labelled length of the found vehicles, per band (1.0 is a whole vehicle).'''
    g = sc['gt']
    ratios: dict[str, list[float]] = {b: [] for b in bands}
    for k, box, conf, band in zip(g['frame'], g['box'], g['conf'], g['band']):
        if conf >= thr:
            p = preds[k]
            ious = np.array([overlap(box, q[:5]) for q in p])
            ratios[band].append(p[np.argmax(np.where(p[:, 5] >= thr, ious, -1)), 2] / box[2])
    return {b: float(np.median(v)) if v else float('nan') for b, v in ratios.items()}


def print_cv(report: dict, bands: list[str]) -> None:
    curve, eff = report['heldout_map50_per_epoch'], report['efficiency']
    print(f'\n{report["name"]}: {report["parameters"]:,} parameters, {eff["gflops_per_frame"]:.1f} gflops '
          f'and {eff["ms_per_frame"]:.1f} ms per frame')
    step = max(1, len(curve) // 10)
    points = ', '.join(f'{e}: {curve[e - 1]:.3f}' for e in range(step, len(curve) + 1, step))
    print(f'held-out map50 by epoch (ultralytics val, mean of folds): {points}')
    print(f'best epoch {report["best_epoch"]} of {len(curve)}\n')
    rows = {'threshold': report['threshold'],
            'map50': float(np.nanmean(list(report['ap50_per_clip'].values()))),
            'precision': report['bands']['all']['precision'],
            'false alarms/frame': report['bands']['all']['false_alarms_per_frame']}
    for b in bands:
        m = report['bands'][b]
        rows |= {f'det. rate {b}': m['detection_rate'], f'precision {b}': m['precision'],
                 f'map50 {b}': m['ap50'], f'box length {b}': report['box_length_ratio'][b]}
    for k, v in rows.items():
        print(f'{k:20}{v:>10.3f}')
    print('\nmap50 = mean over held-out clips (iou 0.5); detection rate, precision and false alarms at '
          'the match iou; box length = predicted / labelled length of found vehicles.')
