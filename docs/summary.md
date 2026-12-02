# eval results

threshold 0.17. a vehicle counts as found at rotated iou 0.3 (detection rate, precision, false alarms, first detection); ap at iou 0.5. vehicles beyond 400 m ignored. distance from box length (car 4.5 m, hfov 70 deg).

## performance

| version | band | gt boxes | detection rate | precision | false alarms/min | ap50 | first detection median, s | tracks never detected |
|---|---|---|---|---|---|---|---|---|
| original | all | 2680 | 0.928 | 0.279 | 12580.4 | 0.455 | - | - |
| original | 0-200 | 2654 | 0.934 | 0.453 | 5874.5 | 0.505 | 0.00 | 4/19 |
| original | 200-400 | 26 | 0.308 | 0.002 | 6705.9 | 0.001 | 0.02 | 4/8 |
| zoomed | all | 2667 | 0.966 | 0.425 | 6841.2 | 0.920 | - | - |
| zoomed | 0-200 | 2636 | 0.974 | 0.641 | 2817.6 | 0.946 | 0.00 | 1/17 |
| zoomed | 200-400 | 31 | 0.258 | 0.003 | 4023.5 | 0.026 | 0.05 | 5/7 |

## efficiency

- parameters: 495,384 (fused for inference: 458,980)
- weights file: 1.41 mb
- compute: 36.2 gflops per 1080x1920 frame (8 model passes)

| version | ms/frame (median) | fps |
|---|---|---|
| original | 78.4 | 12.8 |
| zoomed | 77.9 | 12.8 |

device: NVIDIA RTX 4000 Ada Generation, fp16: True. timing covers inference and box merging, not reading the jpg.
