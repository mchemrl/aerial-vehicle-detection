'''link keyframe detections into tracks and interpolate them to every video frame.'''
import math

import numpy as np

from avd.geometry import align, corners, lerp


def predict_center(track: dict, frame: int) -> tuple[float, float]:
    '''constant velocity from the last two observations.'''
    last = track['boxes'][-1]
    if len(track['frames']) < 2:
        return last[0], last[1]
    prev = track['boxes'][-2]
    step = (frame - track['frames'][-1]) / (track['frames'][-1] - track['frames'][-2])
    return last[0] + (last[0] - prev[0]) * step, last[1] + (last[1] - prev[1]) * step


def link(keyframes: list[tuple[int, list[dict]]], cfg: dict) -> list[dict]:
    '''greedy matching of detections to tracks. keyframes are (frame, dets) in order.'''
    tracks: list[dict] = []
    for k, (frame, dets) in enumerate(keyframes):
        pairs = []
        for t, track in enumerate(tracks):
            if k - track['last_k'] > cfg['max_gap'] + 1:
                continue
            px, py = predict_center(track, frame)
            size = max(track['boxes'][-1][2:4])
            for d, det in enumerate(dets):
                ratio = max(det['box'][2:4]) / size
                if not 1 / cfg['max_size_ratio'] <= ratio <= cfg['max_size_ratio']:
                    continue
                cost = math.hypot(det['box'][0] - px, det['box'][1] - py) / (cfg['gate'] * size)
                if cost <= 1:
                    pairs.append((cost, t, d))
        used_tracks, used_dets = set(), set()
        for _, t, d in sorted(pairs):
            if t in used_tracks or d in used_dets:
                continue
            used_tracks.add(t)
            used_dets.add(d)
            track = tracks[t]
            track['frames'].append(frame)
            track['boxes'].append(align(dets[d]['box'], track['boxes'][-1]))
            track['last_k'] = k
        for d, det in enumerate(dets):
            if d not in used_dets:
                tracks.append({'frames': [frame], 'boxes': [det['box']], 'last_k': k})
    return [t for t in tracks if len(t['frames']) >= cfg['min_hits']]


def simplify(frames: list[int], boxes: list[list[float]], tolerance_px: float,
             max_gap_frames: int) -> list[int]:
    '''indices of the observations to keep so that corrections need few edits.'''
    keep = {0, len(frames) - 1}
    stack = [(0, len(frames) - 1)]
    while stack:
        i, j = stack.pop()
        if j - i < 2:
            continue
        errors = []
        for m in range(i + 1, j):
            t = (frames[m] - frames[i]) / (frames[j] - frames[i])
            guess = corners(lerp(boxes[i], boxes[j], t))
            real = corners(align(boxes[m], lerp(boxes[i], boxes[j], t)))
            # nearest corner, since corner order depends on how the box is written
            gaps = np.linalg.norm(guess[:, None] - real[None], axis=2)
            errors.append(gaps.min(axis=1).max())
        if max(errors) > tolerance_px:
            m = i + 1 + int(np.argmax(errors))
        elif frames[j] - frames[i] > max_gap_frames:
            middle = (frames[i] + frames[j]) / 2
            m = min(range(i + 1, j), key=lambda n: abs(frames[n] - middle))
        else:
            continue
        keep.add(m)
        stack += [(i, m), (m, j)]
    return sorted(keep)


def build_tracks(keyframes: list[tuple[int, list[dict]]], n_frames: int,
                 track_cfg: dict, key_cfg: dict) -> list[dict]:
    '''each track: keyframes [(frame, box)], end (last visible frame), observed frames.'''
    last_keyframe = keyframes[-1][0]
    result = []
    for number, track in enumerate(link(keyframes, track_cfg)):
        keep = simplify(track['frames'], track['boxes'], **key_cfg)
        points: list[tuple[int, list[float]]] = []
        for i in keep:
            box = track['boxes'][i]
            if points:
                box = align(box, points[-1][1])
            points.append((track['frames'][i], box))
        last = track['frames'][-1]
        # alive at the last keyframe: hold the box until the clip ends
        end = n_frames - 1 if last == last_keyframe else last
        result.append({'id': number, 'keyframes': points, 'end': end,
                       'observed': set(track['frames'])})
    return result


def interpolate(tracks: list[dict], n_frames: int) -> list[list[dict]]:
    '''boxes of every frame. same linear interpolation cvat applies to the keyframes.'''
    per_frame: list[list[dict]] = [[] for _ in range(n_frames)]
    for track in tracks:
        points = track['keyframes']
        k = 0
        for frame in range(points[0][0], track['end'] + 1):
            while k + 1 < len(points) and points[k + 1][0] <= frame:
                k += 1
            start, box = points[k]
            if k + 1 < len(points):
                stop, other = points[k + 1]
                box = lerp(box, other, (frame - start) / (stop - start))
            per_frame[frame].append({
                'box': [round(v, 2) for v in box], 'track': track['id'],
                'source': 'detected' if frame in track['observed'] else 'interpolated'})
    return per_frame
