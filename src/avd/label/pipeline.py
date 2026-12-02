'''auto-label all extracted frames with sam 3.1 and export them for correction in cvat.'''
import csv
import hashlib
import json
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np

from avd.extract import sample_indices
from avd.geometry import corners
from avd.label import cvat
from avd.label.sam import SamLabeler
from avd.label.tiles import drop_parts, merge
from avd.label.tracks import build_tracks, interpolate

# settings: these, overridden by the `label` block of configs/default.yaml
DEFAULTS = {
    'imgsz': 1008,                 # sam 3.1 input size
    'tile_sizes': [640, 3840],     # fine tiles for small vehicles, one full-frame pass for large ones
    'overlap': 0.2,                # of neighbouring tiles
    'max_box_frac': 0.5,           # longest box, as a share of the frame's long side
    'min_box_px': 10,              # shortest box from the fine tiles
    'coarse_min_px': 150,          # shortest box taken from the larger tiles
    'merge_iou': 0.5,              # rotated nms between passes and tiles
    'cut_inside': 0.7,             # a box cut by a tile edge is dropped when this much of it is inside a whole box
    'contain': 0.65,               # a box this much inside a larger one is dropped (a cab inside its truck)
    'contain_score_margin': 0.1,   # ...unless the larger box scores this much lower
    'tracking': {'max_gap': 3, 'min_hits': 2, 'gate': 1.5, 'max_size_ratio': 2.0},
    'keyframes': {'tolerance_px': 4.0, 'max_gap_frames': 30},
}

def read_manifest(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(f'{path} not found, run `avd extract` first')
    with path.open(newline='') as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row['frame'], row['width'], row['height'] = (
            int(row['frame']), int(row['width']), int(row['height']))
        row['video_fps'] = float(row['video_fps'])
    return rows


def eval_keyframes(rows: list[dict], label_fps: float) -> tuple[list[dict], int]:
    '''frames of one eval clip that go through the model, and the clip length.'''
    by_frame = {row['frame']: row for row in rows}
    n_frames = max(by_frame) + 1
    wanted = sample_indices(n_frames, rows[0]['video_fps'], label_fps)
    missing = [i for i in wanted if i not in by_frame]
    if missing:
        raise ValueError(f'{rows[0]["clip"]}: {len(missing)} frames to label were not '
                         'extracted. set frames.eval_fps to 30 and run `avd extract`')
    return [by_frame[i] for i in wanted], n_frames


class Cache:
    '''one json per frame and tile size, so a rerun only computes what is missing.'''

    def __init__(self, cfg: dict):
        self.tiles = list(cfg['tile_sizes'])
        self.folders = {}
        for tile in self.tiles:
            # only settings that change the raw model output belong here
            settings = {k: cfg[k] for k in ('weights_repo', 'weights_file', 'imgsz',
                                            'prompts', 'overlap', 'cache_conf')}
            # max_box_frac is fixed here to keep caches of the first version valid
            settings |= {'tile_sizes': [tile], 'max_box_frac': 0.25}
            key = hashlib.sha1(json.dumps(settings, sort_keys=True).encode()).hexdigest()
            self.folders[tile] = Path(cfg['cache_dir']) / key[:10]

    def path(self, row: dict, tile: int) -> Path:
        return self.folders[tile] / Path(row['path']).with_suffix('.json')

    def missing(self, row: dict) -> list[int]:
        return [t for t in self.tiles if not self.path(row, t).is_file()]

    def load(self, row: dict) -> dict[int, list[dict]]:
        return {t: json.loads(self.path(row, t).read_text()) for t in self.tiles}

    def store(self, row: dict, tile: int, dets: list[dict]) -> None:
        path = self.path(row, tile)
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix('.tmp')
        temp.write_text(json.dumps(dets))
        temp.replace(path)


def read_image(path: Path) -> np.ndarray:
    image = cv2.imread(str(path))
    if image is None:
        raise OSError(f'cannot read {path}')
    return image


def run_model(rows: list[dict], frames_dir: Path, cache: Cache, make_labeler) -> None:
    todo = [row for row in rows if cache.missing(row)]
    print(f'{len(rows)} frames to label, {len(rows) - len(todo)} already cached', flush=True)
    if not todo:
        return
    labeler = make_labeler()
    start = time.time()
    for n, row in enumerate(todo, 1):
        image = read_image(frames_dir / row['path'])
        for tile in cache.missing(row):
            cache.store(row, tile, labeler.detect(image, tile))
        per_frame = (time.time() - start) / n
        print(f'[{n}/{len(todo)}] {row["path"]}: '
              f'{per_frame:.1f} s/frame, {per_frame * (len(todo) - n) / 60:.0f} min left',
              flush=True)


def final_boxes(passes: dict[int, list[dict]], row: dict, cfg: dict) -> list[dict]:
    '''threshold, size filters and merging of the cached detections of one frame.'''
    max_side = cfg['max_box_frac'] * max(row['width'], row['height'])
    finest = min(passes)
    dets = []
    for tile, found in passes.items():
        # larger tiles are only there for large vehicles, small ones come from the finest
        min_side = cfg['min_box_px'] if tile == finest else cfg['coarse_min_px']
        dets += [d for d in found
                 if d['score'] >= cfg['conf'] and min_side <= d['box'][2] <= max_side]
    dets = merge(dets, cfg['merge_iou'], cfg['cut_inside'])
    return drop_parts(dets, cfg['contain'], cfg['contain_score_margin'])


def frame_record(row: dict, boxes: list[dict]) -> dict:
    keys = ['path', 'clip', 'split', 'frame', 'width', 'height']
    return {k: row[k] for k in keys} | {'boxes': boxes}


def write_json(path: Path, cfg: dict, frames: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({'box_format': '[cx, cy, length, width, angle_deg]',
                                'settings': cfg, 'frames': frames}))


def export_train(rows: list[dict], frames_dir: Path, cache: Cache, cfg: dict) -> None:
    out_dir, cvat_dir = Path(cfg['out_dir']), Path(cfg['cvat_dir'])
    records = []
    for row in rows:
        boxes = [{'box': d['box'], 'score': d['score']}
                 for d in final_boxes(cache.load(row), row, cfg)]
        records.append(frame_record(row, boxes))
    write_json(out_dir / 'train_val.json', cfg, records)
    cvat_dir.mkdir(parents=True, exist_ok=True)
    cvat.write_images(out_dir / 'cvat' / 'train.xml', records)
    archive = cvat_dir / 'train_images.zip'
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_STORED) as z:
        for r in records:
            z.write(frames_dir / r['path'], Path(r['path']).name)
    print(f'train: {len(records)} frames, {sum(len(r["boxes"]) for r in records)} boxes, '
          f'{archive} is {archive.stat().st_size / 1e6:.0f} mb')


def export_eval(clips: dict, cache: Cache, cfg: dict) -> None:
    out_dir = Path(cfg['out_dir'])
    records = []
    for clip, (rows, keyframes, n_frames) in clips.items():
        dets = [(row['frame'], final_boxes(cache.load(row), row, cfg)) for row in keyframes]
        tracks = build_tracks(dets, n_frames, cfg['tracking'], cfg['keyframes'])
        dense = interpolate(tracks, n_frames)
        records += [frame_record(row, dense[row['frame']]) for row in rows]
        cvat.write_video(out_dir / 'cvat' / f'{clip}.xml', tracks, n_frames)
        edits = sum(len(t['keyframes']) for t in tracks)
        print(f'{clip}: {n_frames} frames, {len(tracks)} tracks, {edits} cvat keyframes, '
              f'{sum(map(len, dense))} boxes after interpolation')
    write_json(out_dir / 'eval.json', cfg, records)


def draw(image: np.ndarray, dets: list[dict]) -> np.ndarray:
    thickness = max(1, max(image.shape[:2]) // 1500)
    for det in dets:
        points = corners(det['box']).round().astype(np.int32)
        cv2.polylines(image, [points], True, (0, 255, 0), thickness)
        cv2.putText(image, f'{det["score"]:.2f}', tuple(map(int, points[1])),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
    return image


def preview(rows: list[dict], limit: int, frames_dir: Path, cache: Cache, cfg: dict,
            make_labeler) -> None:
    '''smoke test on a few train frames spread over the clips.'''
    picks = np.linspace(0, len(rows) - 1, min(limit, len(rows))).round().astype(int)
    picked = [rows[i] for i in sorted(set(picks.tolist()))]
    run_model(picked, frames_dir, cache, make_labeler)
    folder = Path(cfg['preview_dir'])
    folder.mkdir(parents=True, exist_ok=True)
    for row in picked:
        boxes = final_boxes(cache.load(row), row, cfg)
        image = draw(read_image(frames_dir / row['path']), boxes)
        cv2.imwrite(str(folder / Path(row['path']).name), image)
        print(f'{row["path"]}: {len(boxes)} boxes at conf {cfg["conf"]}')
    print(f'previews in {folder}')


def label_all(config: dict, limit: int | None = None, overwrite: bool = False,
              weights: Path | None = None, device: str = '0') -> None:
    cfg = DEFAULTS | config['label']
    if cfg['conf'] < cfg['cache_conf']:
        raise ValueError('label.conf must not be lower than label.cache_conf')
    result = Path(cfg['out_dir']) / 'train_val.json'
    if limit is None and result.exists() and not overwrite:
        raise FileExistsError(f'{result} exists. raw labels are the baseline for the '
                              'correction stats; pass --overwrite to replace them')
    frames_dir = Path(config['frames_dir'])
    rows = read_manifest(frames_dir / 'manifest.csv')
    missing = [r['path'] for r in rows if not (frames_dir / r['path']).is_file()]
    if missing:
        raise FileNotFoundError(f'{len(missing)} frames missing, e.g. {missing[0]}')

    train = [r for r in rows if r['split'] == 'train']
    clips = {}
    for name in dict.fromkeys(r['clip'] for r in rows if r['split'] == 'eval'):
        clip_rows = [r for r in rows if r['clip'] == name]
        keyframes, n_frames = eval_keyframes(clip_rows, cfg['eval_fps'])
        clips[name] = (clip_rows, keyframes, n_frames)

    cache = Cache(cfg)
    make_labeler = lambda: SamLabeler(cfg, weights, device)
    if limit is not None:
        preview(train, limit, frames_dir, cache, cfg, make_labeler)
        return
    to_label = train + [r for _, keyframes, _ in clips.values() for r in keyframes]
    run_model(to_label, frames_dir, cache, make_labeler)
    export_train(train, frames_dir, cache, cfg)
    export_eval(clips, cache, cfg)
    print(f'raw labels and cvat xml files are in {cfg["out_dir"]}')
