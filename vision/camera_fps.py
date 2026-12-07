"""Measure OpenCV capture throughput without ball detection or rendering."""
import argparse
import sys
import time

import cv2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--camera', type=int, default=0)
    parser.add_argument('--width', type=int, default=1920)
    parser.add_argument('--height', type=int, default=1080)
    parser.add_argument('--fps', type=float, default=30, help='Requested camera rate')
    args = parser.parse_args()
    if min(args.width, args.height, args.fps) <= 0:
        parser.error('Width, height and FPS must be positive')

    backend = cv2.CAP_AVFOUNDATION if sys.platform == 'darwin' else cv2.CAP_ANY
    capture = cv2.VideoCapture(args.camera, backend)
    try:
        if not capture.isOpened():
            parser.exit(1, 'Camera unavailable\n')
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        accepted = capture.set(cv2.CAP_PROP_FPS, args.fps)
        reported = capture.get(cv2.CAP_PROP_FPS)

        started = time.monotonic()
        frames = 0
        while time.monotonic() - started < 6:
            ok, frame = capture.read()
            now = time.monotonic()
            if ok and now - started >= 1:
                height, width = frame.shape[:2]
                frames += 1
            elif not ok:
                time.sleep(.01)
        if not frames:
            parser.exit(1, 'Camera returned no frames during measurement\n')
        elapsed = time.monotonic() - started - 1
        print(f'{capture.getBackendName()}: {width}x{height}')
        print(f'Requested: {args.fps:g} FPS (set returned {accepted})')
        print(f'Driver reports: {reported:g} FPS')
        print(f'Measured capture: {frames / elapsed:.2f} FPS')
    finally:
        capture.release()


if __name__ == '__main__':
    main()
