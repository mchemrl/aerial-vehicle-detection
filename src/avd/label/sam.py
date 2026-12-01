'''sam 3.1 with text prompts, run tile by tile.'''
from pathlib import Path

import numpy as np

from avd.geometry import from_mask
from avd.label.tiles import is_cut, iter_tiles


class SamLabeler:
    def __init__(self, cfg: dict, weights: Path | None = None, device: str = '0'):
        # imported here so the other commands do not load torch
        import torch
        from ultralytics.models.sam import SAM3SemanticPredictor

        if device != 'cpu' and not torch.cuda.is_available():
            raise RuntimeError(
                f'no cuda gpu visible to torch {torch.__version__} (built for cuda '
                f'{torch.version.cuda}). use a gpu runtime; if there is one, its driver '
                'may be older than this torch build')
        if weights is None:
            from huggingface_hub import hf_hub_download
            weights = Path(hf_hub_download(cfg['weights_repo'], cfg['weights_file']))
        overrides = dict(model=str(weights), task='segment', mode='predict',
                         imgsz=cfg['imgsz'], conf=cfg['cache_conf'], device=device,
                         save=False, verbose=False)
        if device != 'cpu':
            overrides['quantize'] = 16
        self.predictor = SAM3SemanticPredictor(overrides=overrides)
        self.cfg = cfg

    def predict_tile(self, crop: np.ndarray) -> list[tuple[np.ndarray, float, np.ndarray]]:
        '''returns (xyxy box, score, binary mask) in tile coords. crop is bgr.'''
        self.predictor.set_image(crop)
        result = self.predictor(text=list(self.cfg['prompts']))[0]
        if result.masks is None:
            return []
        boxes = result.boxes.xyxy.cpu().numpy()
        scores = result.boxes.conf.cpu().numpy()
        masks = result.masks.data.cpu().numpy() > 0.5
        return list(zip(boxes, scores, masks))

    def detect(self, image: np.ndarray) -> list[dict]:
        '''all detections of one frame above cache_conf, not merged yet.'''
        height, width = image.shape[:2]
        max_side = self.cfg['max_box_frac'] * max(width, height)
        dets = []
        for tile in self.cfg['tile_sizes']:
            for crop, x, y in iter_tiles(image, tile, self.cfg['overlap']):
                for xyxy, score, mask in self.predict_tile(crop):
                    box = from_mask(mask)
                    if box is None or box[2] > max_side:
                        continue
                    box[0] += x
                    box[1] += y
                    # drop detections that sit on the padding
                    if not (0 <= box[0] < width and 0 <= box[1] < height):
                        continue
                    xyxy_frame = [float(v) + o for v, o in zip(xyxy, (x, y, x, y))]
                    dets.append({'box': [round(v, 2) for v in box],
                                 'xyxy': [round(v, 2) for v in xyxy_frame],
                                 'score': round(float(score), 4),
                                 'cut': is_cut(xyxy, x, y, tile, width, height)})
        return dets
