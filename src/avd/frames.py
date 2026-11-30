'''sample frames from videos and assign train/val/eval splits:

- frame indices are spaced by time, so 23.98 and 30 fps clips behave the same
- train/val split is time-blocked, with a gap to limit leakage
- eval clips are sampled at a different fps, so they can be longer and more continuous
- output is a manifest.csv with one row per frame, including its split and time
'''
import csv
from pathlib import Path

import cv2


def sample_indices(n_frames: int, video_fps: float, target_fps: float) -> list[int]:
    '''frame indices spaced by time, so 23.98 and 30 fps clips behave the same.'''
    if video_fps <= 0 or target_fps <= 0:
        raise ValueError('fps must be positive')
    step = max(video_fps / target_fps, 1.0)
    indices = []
    k = 0
    while (i := round(k * step)) < n_frames:
        indices.append(i)
        k += 1
    return indices


def assign_split(t: float, duration: float, val_fraction: float, gap_s: float) -> str | None:
    '''time-block split. returns None for frames inside the gap.'''
    val_start = duration * (1 - val_fraction)
    if t >= val_start:
        return 'val'
    if t >= val_start - gap_s:
        return None
    return 'train'


def extract_video(name: str, path: Path, role: str, out_dir: Path, cfg: dict) -> list[dict]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f'cannot open video: {path}')
    fps = cap.get(cv2.CAP_PROP_FPS)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = n_frames / fps
    target_fps = cfg['eval_fps'] if role == 'eval' else cfg['train_fps']
    wanted = set(sample_indices(n_frames, fps, target_fps))
    clip_dir = out_dir / name
    clip_dir.mkdir(parents=True, exist_ok=True)
    for old in clip_dir.glob('*.jpg'):
        old.unlink()

    rows = []
    for i in range(n_frames):
        if not cap.grab():
            break
        if i not in wanted:
            continue
        t = i / fps
        split = 'eval' if role == 'eval' else assign_split(
            t, duration, cfg['val_fraction'], cfg['val_gap_s'])
        if split is None:
            continue
        ok, frame = cap.retrieve()
        if not ok:
            raise RuntimeError(f'failed to decode frame {i} of {path}')
        out = clip_dir / f'{name}_{i:06d}.jpg'
        if not cv2.imwrite(str(out), frame, [cv2.IMWRITE_JPEG_QUALITY, 95]):
            raise OSError(f'failed to write {out}')
        height, width = frame.shape[:2]
        rows.append({'path': out.relative_to(out_dir).as_posix(), 'clip': name,
                     'split': split, 'frame': i, 'time_s': round(t, 4),
                     'video_fps': round(fps, 4), 'width': width, 'height': height})
    cap.release()
    return rows


def extract_all(config: dict) -> Path:
    videos_dir = Path(config['videos_dir'])
    out_dir = Path(config['frames_dir'])
    missing = [v['file'] for v in config['videos'].values()
               if not (videos_dir / v['file']).is_file()]
    if missing:
        raise FileNotFoundError(f'missing in {videos_dir}: {", ".join(missing)}')

    rows = []
    for name, video in config['videos'].items():
        clip_rows = extract_video(name, videos_dir / video['file'], video['role'],
                                  out_dir, config['frames'])
        if not clip_rows:
            raise RuntimeError(f'no frames extracted from {name}')
        print(f'{name}: {len(clip_rows)} frames, '
              f'{clip_rows[0]["width"]}x{clip_rows[0]["height"]}, '
              f'{clip_rows[0]["video_fps"]} fps')
        rows += clip_rows

    manifest = out_dir / 'manifest.csv'
    with manifest.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return manifest
