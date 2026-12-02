# Aerial Vehicle Detection

one-class `vehicle` detector for UAV footage with rotated bboxes and under 500,000 parameters, using unlabelled footage, where frames are labelled by sam 3.1, corrected by hand in cvat, and used to train a yolo model.

on the eval clip: detection rate **0.93 at 0-200 m** and 0.31 at 200-400 m (0.97 / 0.26 on a zoomed-out copy),
map@0.5 0.46 over both bands, **495,384 parameters**, 12.8 fps on 1080x1920 frames (RTX 4000 Ada, fp16).

## repo layout

```
configs/default.yaml      
src/avd/
  cli.py                  entry point: uv run avd <command>
  geometry.py             rotated boxes [cx, cy, length, width, angle_deg]
  extract/                step 1: frames from the videos
  label/                  step 2: sam 3.1 auto-labelling, tracking, cvat export
  detect/                 step 3: model, cross-validation, training, tiled inference
  evaluate/               step 4: distance bands and metrics
notebooks/                detector and labeler comparison
labels/                   raw and corrected labels
weights/                  detector.pt (shipped detector) and the coco weights it starts from
docs/                     images of readme and the demo video
```

## install and reproduce

needs python 3.10+, [uv](https://docs.astral.sh/uv/) and an nvidia gpu (labelling and training).

```bash
uv sync
# put the five videos in data/videos/ as train_a.mp4, train_b.mp4, train_c.mp4, train_d.mp4, eval.mp4
uv run avd extract                 # frames + manifest.csv
uv run avd label                   # raw labels -> labels/raw/, cvat uploads -> data/cvat/
# correct the labels in cvat, export to labels/processed/ (see "labels" below)
uv run avd cv                      # 4-fold cross-validation by clip -> reports/, picks epochs and threshold
uv run avd train                   # final detector on all four clips -> weights/detector.pt
uv run avd evaluate --weights weights/detector.pt                  
uv run avd predict --weights weights/detector.pt --video data/videos/eval.mp4 --out docs/demo.mp4
```

to skip labelling and correction, download the corrected labels into `labels/processed/`.
the sam 3.1 weights are downloaded from hugging face (`facebook/sam3.1`), which needs an account that was granted
access (`hf auth login`); a local file can be passed with `--weights`.

## data

| role | scene | source | resolution, fps | frames used |
|---|---|---|---|---|
| train a | highway interchange | [pexels 8968356](https://www.pexels.com/video/8968356/) | 1920x1080, 29.97 | 39 (2 fps) |
| train b | rural highway, light traffic | [pexels 5382494](https://www.pexels.com/video/5382494/) | 3840x2160, 24 | 63 (2 fps) |
| train c | simple highway, top-down | [pexels 8457857](https://www.pexels.com/video/8457857/) | 3840x2160, 23.976 | 34 (2 fps) |
| train d | urban intersection | [pexels 3405804](https://www.pexels.com/video/3405804/) | 3840x2160, 29.97 | 49 (2 fps) |
| eval | city highway, daytime | [pexels 32179597](https://www.pexels.com/video/32179597/) | 2160x3840 (portrait), 30 | all 918 |

corrected labels (cvat xml): `labels/processed`

## pipeline

### 1. frames

here, we extract frames from videos to work with.

train clips are sampled at 2 fps, since neighbouring frames are almost identical, so more of them would add
labelling work and could cause overfitting. frames are picked by time, so clips at 24 and 30 fps are treated
the same. 

the eval clip is extracted at its full 30 fps, because time to first detection and false alarms per
minute are measured on the video as it plays, and it also seems more right to evaluate on a full video, especially if we have only one. 

overall, frames are decoded sequentially and saved as jpg, listed in `data/frames/manifest.csv`.

### 2. auto-labelling with SAM 3.1

**SAM 3.1** (`facebook/sam3.1`, via ultralytics) produces bboxes, it is prompted with the text
`car, truck, bus, van, motorcycle`. in this case, specific vehicle distinction helps detect ALL vehicles and not to miss trucks/motorcycles. so, SAM returns a mask per object, and the box is the minimum-area rotated rectangle
around the mask's largest blob, with the long side as length.

additionally, I tested grounding DINO and OWLv2 (`notebooks/labelers_ablation.ipynb`), however both of them produced more false bboxes and they didn't allow me to make a rotated bbox. 

as for the decision on having rotated bboxes instead of default ones, I believe it is a better practice when it comes to aerial detection, since it gives us orientation of the object, which leads to essentially better tracking, reduced overlap between vehicles (e.g., train_d's motorcycles), and possibly better handling of vehicle rotation. I understand, I might have overcomplicated the task here a little bit, but for a real project such decision would be made by real project's needs, and right now it's just my assumptions.

![raw sam 3.1 boxes on a train_d frame](docs/img/label_raw.jpg)

moving on, this stage has **two tiling passes**, since far cars are 5-30 px long in a 4k frame, which is small for the model at its 1008 px input, so
each frame is cut into 640 px tiles with 20% overlap. similar architectural choice as in SAHI, however from previous experience I know that SAHI takes too much compute and longer time, so I decided on a small custom tiling inference instead. This choice helps with small object detection. 

as for trucks and buses near the camera that do not fit in a tile, we do a
second pass on the whole frame. from that coarse pass only boxes of > 150 px are kept and longer
than half the frame are dropped in both.

after that, we have a problem of the same vehicle being found several times, so next step is **merge**:

- duplicates are removed by greedy nms on rotated iou (0.5), highest score first
- a box cut by a tile edge loses to a whole box of the same vehicle, and a cut piece lying mostly inside a whole box is dropped
- a box lying 65% inside a larger box is dropped when the larger box scores at least nearly as high, for
  example a truck cab inside its truck

as for evaluation, **eval clip uses tracking.** basically, 918 frames are too many to correct by hand, so the model runs on every third frame
(10 fps), and the detections are linked into tracks by greedy matching with a constant-velocity guess (a match must
lie within 1.5 box lengths, at most twice or half the size, gaps of up to 3 keyframes; tracks need at least 2
detections). Each track is then reduced to the fewest keyframes for which linear interpolation stays within 4 px of
the detections, with at least one every 30 frames. CVAT interpolates between keyframes, so a correction is an edit
of a few keyframes per vehicle.

all of this is in `src/avd/label/` and runs with `uv run avd label`, the train frames go to CVAT as
"cvat for images 1.1" and the eval clip as "cvat for video 1.1" (`labels/raw/cvat/`).

### 3. label correction

the raw labels were corrected in cvat and exported to `labels/processed/`.

| | raw (model) | corrected |
|---|---|---|
| train: 185 frames | 8,462 boxes | 7,986 boxes |
| eval: 918 frames | 34 tracks, 2,828 boxes (638 keyframes) | 25 tracks, 2,687 boxes |



| | unchanged | fixed | removed | added |
|---|---|---|---|---|
| train (185 frames) | 7,694 | 31 | 737 | 261 |
| eval (918 frames, per-frame boxes) | 2,633 | 31 | 164 | 23 |

![raw vs corrected on a train_d frame: kept, removed and added boxes](docs/img/label_fix.jpg)

mainly, I just deleted false detections and rarely adjusted bboxes. common problems include completely false detections of background (a few), overlapping detections, trucks being split into two cars, and very tiny cars (train_a) not detected. Overall, it took me around ~30 minutes.

### 4. detector

used **yolo26n with rotated boxes** (ultralytics `OBB26` head, one class), starting from the general coco
weights `yolo26n.pt`. Originally, it has about 2.6M parameters, so we cut it this way:

- the backbone stops at p4: the p5 stage, its sppf and the c2psa attention are dropped (sppf moves to p4);
- detection heads sit only on p2 and p3 (stride 4 and 8) instead of p3-p5, which keeps detail for small vehicles.

the width stays at nano (0.25), so 66% of the coco weights still load. Final count: **495,384 parameters**
(458,980 after fusing conv and batch norm), 1.41 MB, 36.2 gflops per 1080x1920 frame.

**experiment:** every decision uses 4-fold cross-validation by clip, basically, train on three train clips, score the
fourth, rotate. 

layouts with other heads (`p2p4`, `p3p5`) had to be made narrower
to fit, which stops the coco weights from loading, and after 5 epochs they found almost nothing; the same `p2p3`
trained without coco weights did no better, so pretraining was the deciding factor (`notebooks/detector_ablation.ipynb`).

![detector variants, 4-fold cross-validation](docs/img/variants.png)

additionally, changes tried on `p2p3`:

| change | cross-validation result | kept |
|---|---|---|
| random rotation up to 180 deg  | precision 0.37 -> 0.45, false alarms 27.7 -> 22.3 per frame, map@0.5 0.183 -> 0.186 | yes |
| 640 px full-frame copies + a full-frame pass  | map@0.5 +0.02 but not consistent across clips, false alarms 28 -> 39 per frame | no |
| frames at 960 px instead of 1920  | map@0.5 0.186 -> 0.149, 200-400 m detection 0.57 -> 0.37, 3.6x faster | no |
| dropping boxes nested in a larger box  | map@0.5 0.335 vs 0.333, no gain | no |

**training:** 640 px tiles of 1920 px frames (overlap 0.2), 50 epochs, batch 32, mosaic in every epoch, scale 0.5,
flips, rotation up to 180 deg, colour jitter, one warm-up epoch, seed 0. 

the last weights are shipped and the epoch count and the confidence threshold come from `uv run avd cv` with these settings:
held-out map@0.5 rises to about 0.41 around epochs 36-40 and stays near 0.39 after, a difference within the
epoch-to-epoch noise, so 50 epochs were kept; the threshold is the one with the best f1 on the pooled held-out
predictions, **0.17**. Cross-validation at these settings: map@0.5 0.335 (per clip 0.42 / 0.19 / 0.55 / 0.19),
detection rate 0.58 at 0-200 m and 0.46 at 200-400 m, precision 0.42.

![held-out map per epoch](docs/img/cv_epochs.png)

weights: `weights/detector.pt`.

### 5. eval setup

- **distance** is calculated from box length, using pinhole camera model: `d = f * 4.5 m / box length in px`, with `f = (W / 2) / tan(hfov / 2)`
  and W the long side of the frame. I assume a generic car length, which is 4.5m, and a horizontal FoV of 70 deg, judging by eye. 
  
  at the 1920 px scale the detector works at, f = 1371 px, so **0-200 m is a box of 30.8 px or longer and
  200-400 m is 15.4-30.8 px**. 
  
  however, trucks and buses are longer than
  4.5 m and look nearer, and motorcycles look farther, and a tilted camera shortens boxes towards the horizon, so such cases break the distance calculation.
- **eval clips:** since the original eval clip is filmed low, there are barely any bboxes of 200-400m band. therefore, same clip is scored a second time but zoomed out by 0.7. basically, we are adding a gray frame over it so that vehicles look smaller.

---

as for all of the config parameters, I tried not to be too conservative so that the pipeline still generalizes well but cuts off near-impossible cases.

## results

eval clip, 918 frames at 30 fps (30.6 s), threshold 0.17. full output: `docs/summary.md`.

| metric | 0-200 m | 200-400 m | 0-200 m, zoomed out | 200-400 m, zoomed out |
|---|---|---|---|---|
| vehicles (boxes / tracks) | 2,654 / 19 | 26 / 8 | 2,636 / 17 | 31 / 7 |
| detection rate | 0.93 | 0.31 | 0.97 | 0.26 |
| precision | 0.45 | 0.002 | 0.64 | 0.003 |
| false alarms / min of video | 5,875 | 6,706 | 2,818 | 4,024 |
| false alarms, FP x 60 / N_frames (as in the task) | 196 | 224 | 94 | 134 |
| time to first detection, median s | 0.0 | 0.02 | 0.0 | 0.05 |
| tracks never detected | 4 / 19 | 4 / 8 | 1 / 17 | 5 / 7 |
| map@0.5 | 0.51 | 0.001 | 0.95 | 0.03 |

map@0.5 over both bands: **0.455** (zoomed out: 0.920).

| efficiency | |
|---|---|
| parameters | 495,384 (458,980 fused) |
| weights | 1.41 MB |
| gflops per frame | 36.2 (1080x1920, 8 tiles of 640 px) |
| ms per frame, fps | 78.4 ms, 12.8 fps (NVIDIA RTX 4000 Ada, fp16) |

![eval frame 306: as filmed (left) and zoomed out (right)](docs/img/eval_examples.jpg)

![detection rate by distance](docs/img/eval_by_distance.png)

**precision-recall curves:** [as filmed](docs/img/eval_pr_original.png), [zoomed out](docs/img/eval_pr_zoomed.png).

**demo video:** [docs/demo.mp4](docs/demo.mp4).

**failure analysis:**

almost all vehicles within 200 m are detected (93%, 97% on the zoomed-out version), usually from the first frame.


precision is the main problem, since we have around 7 false detections per frame. most of these are background objects like lamp posts, signs, litter, and street furniture and most are small and fall into the 200–400 m distance range. so, since there are only 26 real vehicles in this range, precision is very low.

the zoomed-out version performs much better on vehicles within 0–200 m (map@0.5: 0.51 → 0.95). The evaluation footage is filmed from a lower altitude, so most cars are closer and larger (120–250 px) than the vehicles in the training data. zooming out makes them smaller and closer to the sizes the model was trained on, which only proves that more various data is the problem


to be fair, the 200–400 m results are not very reliable because there are only 26 real vehicles (31 in the zoomed-out version).



## decided not to do

- I considered adding a separate validation clip, however it was hard to find one clip that would contain all bands, different cars, roads, lightning etc., plus it would mean I had to spend more time for labeling
- starting the narrower layouts from coco weights (copying a slice of the channels), didn't have enough time
- the full-frame pass, a lower input scale and the nested-box filter: tried in cross-validation and dropped

## future work

there are several improvements for this project.

1. first of all, more data would make a significant change, since 1) our models would not overfit and start generalizing better, 2) we could get a real val split and extend the amount of our evaluation videos. Though labeling would become much harder, we could also estimate and tune our labeler better, and therefore achieve better results in this stage as well.
2. use camera parameters for distance instead of box size, for a nadir camera this would simply be distance = altitude / cos (angle off the optical axis). We also could calculate how large a vehicle could potentially be in pixels on a frame to reject false positives, e.g. signs / dots on the road / etc.
3. add hard negatives to the training frame. We could run detector on the train frames, collect confident boxes that don't overlap, and train again with those frames weighted. also, add frames of road footage with no vehicles.
4. estimate a threshold per band, since far and close vehicles have different confidence levels
5. a better labeler, e.g. use corrections as training data to fine-tune the labelling models, or a small classifier on its boxes, and label train clips with the same detect - track - keyframes pipeline

also, knowing for what task such model would be used is beneficial, since we'd know what we can sacrifice and we should prioritize, e.g. in our case I focused on making the model work on a drone board (500k param constraint), however it could be helpful to know whether to prioritize recall vs. precision, tiny vehicles, etc. to better assemble the whole pipeline.

## AI acknowledgement

I used AI for coding and quick experimental check of different methodology, and for research, as well as to structure my README markdown, while I made the decisions about the pipeline with my own ideas and some advice from AI.