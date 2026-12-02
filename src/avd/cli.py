'''command line entry point: uv run avd <command>.'''
import argparse
from pathlib import Path

import yaml

from avd.evaluate import focal_length_px
from avd.extract import extract_all
from avd.label import label_all


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog='avd', description='aerial vehicle detection')
    parser.add_argument('--config', type=Path, default=Path('configs/default.yaml'))
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('extract', help='sample frames from the videos')
    bands = commands.add_parser('bands', help='show box size limits of each distance band')
    bands.add_argument('--width', type=int, default=3840)
    bands.add_argument('--height', type=int, default=2160)
    label = commands.add_parser('label', help='auto-label frames with sam 3.1 (needs a gpu)')
    label.add_argument('--limit', type=int,
                       help='only label this many train frames and save previews')
    label.add_argument('--overwrite', action='store_true', help='replace existing raw labels')
    label.add_argument('--weights', type=Path, help='local sam 3.1 weights file')
    label.add_argument('--device', default='0', help='gpu index or cpu')
    cv = commands.add_parser('cv', help='4-fold cross-validation of the detect settings (needs a gpu)')
    cv.add_argument('--device', default='0', help='gpu index or cpu')
    train = commands.add_parser('train', help='train the detector on all train clips (needs a gpu)')
    train.add_argument('--device', default='0', help='gpu index or cpu')
    predict = commands.add_parser('predict', help='draw the detector\'s boxes on a video')
    predict.add_argument('--weights', type=Path, required=True, help='detector weights')
    predict.add_argument('--video', type=Path, required=True, help='input video')
    predict.add_argument('--out', type=Path, required=True, help='output mp4')
    predict.add_argument('--device', default='0', help='gpu index or cpu')
    evaluate = commands.add_parser('evaluate', help='score the final detector on the eval clip')
    evaluate.add_argument('--weights', type=Path, required=True, help='final model weights')
    evaluate.add_argument('--device', default='0', help='gpu index or cpu')
    args = parser.parse_args(argv)

    config = yaml.safe_load(args.config.read_text())
    if args.command == 'extract':
        try:
            print(f'manifest: {extract_all(config)}')
        except FileNotFoundError as error:
            parser.exit(1, f'error: {error}\n')
    elif args.command == 'label':
        if args.limit is not None and args.limit < 1:
            parser.error('--limit must be at least 1')
        try:
            label_all(config, args.limit, args.overwrite, args.weights, args.device)
        except (OSError, ValueError, RuntimeError) as error:
            parser.exit(1, f'error: {error}\n')
    elif args.command == 'cv':
        from avd.detect.detector import cross_validate  # loads torch, so only here
        try:
            print(f'report: {cross_validate(config, args.device)}')
        except (OSError, ValueError, RuntimeError) as error:
            parser.exit(1, f'error: {error}\n')
    elif args.command == 'train':
        from avd.detect.detector import train as train_detector
        try:
            weights, params = train_detector(config, args.device)
        except (OSError, ValueError, RuntimeError) as error:
            parser.exit(1, f'error: {error}\n')
        print(f'{params:,} parameters, weights: {weights}')
    elif args.command == 'predict':
        from avd.detect.detector import predict_video
        try:
            print(f'video: {predict_video(config, args.weights, args.video, args.out, args.device)}')
        except (OSError, ValueError, RuntimeError) as error:
            parser.exit(1, f'error: {error}\n')
    elif args.command == 'evaluate':
        from avd.evaluate.run import evaluate_all  # loads torch, so only here
        try:
            print(f'summary: {evaluate_all(config, args.weights, args.device)}')
        except (OSError, ValueError, RuntimeError) as error:
            parser.exit(1, f'error: {error}\n')
    elif args.command == 'bands':
        dist = config['distance']
        focal = focal_length_px(args.width, args.height, dist['hfov_deg'])
        for low, high in dist['bands_m']:
            far_px = focal * dist['car_length_m'] / high
            near = f'{focal * dist["car_length_m"] / low:.1f}' if low else 'inf'
            print(f'{low}-{high} m: car length {far_px:.1f} to {near} px')
