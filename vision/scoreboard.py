"""Local RoboBilliard referee console and LAN projector display."""
import argparse
import ipaddress
import json
import math
import socket
import subprocess
import sys
import threading
import time
from collections import deque
from contextlib import nullcontext
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2

from pocket_scoring import PocketCounter, find_pockets, scoring_detections
import robobilliards_vision_test_v02 as vision


def projector_hosts(bind_address):
    if bind_address != '0.0.0.0':
        return [bind_address]

    if sys.platform == 'darwin':
        try:
            interfaces = subprocess.check_output(
                ['/sbin/ifconfig', '-u'], text=True, timeout=2
            )
        except (OSError, subprocess.SubprocessError):
            interfaces = ''

        addresses = []
        is_ethernet = False
        for line in interfaces.splitlines():
            if line and not line[0].isspace():
                interface = line.split(':', 1)[0]
                is_ethernet = interface.startswith('en') and interface[2:].isdigit()
            fields = line.split()
            if is_ethernet and len(fields) >= 2 and fields[0] == 'inet':
                address = ipaddress.IPv4Address(fields[1])
                if not address.is_link_local:
                    addresses.append(str(address))
        if addresses:
            return list(dict.fromkeys(addresses))

    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect(('192.0.2.1', 9))
            address = ipaddress.IPv4Address(probe.getsockname()[0])
            if not (address.is_link_local or address.is_loopback):
                return [str(address)]
    except OSError:
        pass
    return [socket.gethostname()]


class Match:
    def __init__(self, balls_per_color=10, *, white_team='', orange_team=''):
        self.balls_per_color = balls_per_color
        self.team_names = dict(white_team=white_team, orange_team=orange_team)
        self.white = self.orange = 0
        self.remaining = 60
        self.end = None
        self.started = False
        self.last_goal = None
        self.events = deque(maxlen=5)
        self.field_observations = {}

    def observe_field(self, counts, now):
        for team, count in counts.items():
            score = getattr(self, team)
            previous = self.field_observations.get(team)
            since = previous[2] if previous and previous[:2] == (count, score) else now
            self.field_observations[team] = (count, score, since)

    def field_balance(self, now):
        balance = {}
        for team, (count, observed_score, since) in self.field_observations.items():
            score = getattr(self, team)
            expected = self.balls_per_color - score
            balance[team] = dict(detected=count, expected=expected,
                                 mismatch=count != expected and score == observed_score and now - since >= 1)
        return balance

    def snapshot(self):
        if self.end is not None:
            self.remaining = max(0, self.end - time.monotonic())
            if not self.remaining:
                self.end = None
        return dict(white=self.white, orange=self.orange, seconds=math.ceil(self.remaining),
                    running=self.end is not None, started=self.started, last_goal=self.last_goal,
                    **self.team_names)

    def change(self, action):
        self.snapshot()
        if action == 'start' and self.end is None and self.remaining:
            self.end = time.monotonic() + self.remaining
            self.started = True
        elif action == 'pause':
            self.end = None
        elif action == 'reset':
            self.__init__(self.balls_per_color, **self.team_names)
        elif action == 'extra':
            self.remaining, self.end = 30, None
            self.started = False
        elif action in ('white+', 'white-', 'orange+', 'orange-'):
            team = action[:-1]
            delta = 1 if action.endswith('+') else -1
            self.adjust_score(team, delta)
        if action in ('pause', 'extra'):
            self.field_observations.clear()

    def adjust_score(self, team, delta, pocket=None):
        old_score = getattr(self, team)
        new_score = max(0, old_score + delta)
        if old_score == new_score:
            return
        setattr(self, team, new_score)
        self.events.appendleft(dict(team=team, delta=delta, pocket=pocket,
                                    seconds=self.snapshot()['seconds']))
        if pocket is not None:
            self.last_goal = dict(team=team, pocket=pocket)


def write_scoring_frame(trace, now, epoch, reset, counter, detections, card, goals, applied, scores):
    row = dict(time=now, round_epoch=epoch, tracking_reset=reset,
               pockets=counter.pockets, detections=detections,
               card=None if card is None else card.tolist(),
               tracks={team: [asdict(track) for track in tracks] for team, tracks in counter.tracks.items()},
               goals=[dict(team=team, pocket=pocket + 1) for team, pocket in goals],
               applied=applied, scores=scores)
    trace.write(json.dumps(row, separators=(',', ':')) + '\n')


def capture(source, trace=None):
    global latest, frame_time, pockets_ready
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))
    backend = cv2.CAP_AVFOUNDATION if sys.platform == 'darwin' else cv2.CAP_ANY
    while True:
        cap = cv2.VideoCapture(source) if source else cv2.VideoCapture(args.camera, backend)
        counter = PocketCounter([])
        next_search = 0
        tracked_epoch = None
        previous_time = None
        with lock:
            pockets_ready = False
            match.field_observations.clear()
        try:
            if not source:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, vision.REQUESTED_WIDTH)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, vision.REQUESTED_HEIGHT)
            while cap.isOpened():
                ok, frame = cap.read()
                if not ok:
                    break
                now = time.monotonic()
                with lock:
                    active = match.snapshot()['running']
                    epoch = round_epoch
                if not counter.pockets and now >= next_search:
                    counter = PocketCounter(find_pockets(frame, vision.field_points, vision.pocket_calibration))
                    next_search = now + 1
                field = vision.make_field_mask(frame.shape)
                if args.field_crop:
                    white, orange = vision.detect_balls_on_field(frame, field, vision.detection_settings)
                else:
                    white, _, orange, _ = vision.detect_balls(frame, field, vision.detection_settings)
                card = vision.find_robot_card(frame, detector)
                white = vision.outside_card(white, card)
                orange = vision.outside_card(
                    orange, card, orange_robot_detail=vision.pocket_calibration.get("orange_robot_detail"))
                tracking_reset = tracked_epoch != epoch or not active or (
                    previous_time is not None and now - previous_time > .5
                )
                if tracking_reset:
                    counter = PocketCounter(counter.pockets)
                previous_time, tracked_epoch = now, epoch
                detections = scoring_detections(white, orange)
                goals = counter.update(detections, now, card) if active else []
                field_counts = counter.field_counts(detections) if active and counter.pockets else {}
                with lock:
                    pockets_ready = bool(counter.pockets)
                    applied = epoch == round_epoch and match.snapshot()['running']
                    if applied:
                        if tracking_reset:
                            match.field_observations.clear()
                        for team, pocket in goals:
                            match.adjust_score(team, 1, pocket + 1)
                        match.observe_field(field_counts, now)
                    if trace is not None and active:
                        scores = dict(white=match.white, orange=match.orange)
                if trace is not None and active:
                    try:
                        write_scoring_frame(trace, now, epoch, tracking_reset, counter, detections, card,
                                            goals, applied, scores)
                    except OSError as error:
                        print(f'Запись диагностики остановлена: {error}', file=sys.stderr)
                        trace = None
                for number, (center, radius) in enumerate(counter.pockets, 1):
                    xy = tuple(round(value) for value in center)
                    cv2.circle(frame, xy, round(radius), (200, 195, 60), 1)
                    cv2.putText(frame, str(number), xy, cv2.FONT_HERSHEY_SIMPLEX, .5, (200, 195, 60), 1)
                for balls, color in ((white, (60, 220, 90)), (orange, (0, 145, 255))):
                    for ball in balls:
                        cv2.circle(frame, (ball['x'], ball['y']), ball['radius'], color, 2)
                if card is not None:
                    outline = card.round().astype('int32')
                    cv2.polylines(frame, [outline], True, (255, 255, 0), 2)
                    cv2.putText(frame, 'ID 0', tuple(outline[0]), cv2.FONT_HERSHEY_SIMPLEX,
                                0.6, (255, 255, 0), 2)
                width = min(1280, frame.shape[1])
                frame = cv2.resize(frame, (width, round(frame.shape[0]*width/frame.shape[1])), interpolation=cv2.INTER_AREA)
                ok, data = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if ok:
                    with lock:
                        latest, frame_time = data.tobytes(), time.monotonic()
                if source:
                    time.sleep(1 / max(1, cap.get(cv2.CAP_PROP_FPS)))
        finally:
            cap.release()
        time.sleep(.1 if source else 2)


class Handler(BaseHTTPRequestHandler):
    def reply(self, code, mime, body):
        self.send_response(code)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self):
        path = self.path.split('?')[0]
        if path in ('/', '/judge'):
            if path == '/judge' and self.client_address[0] != '127.0.0.1':
                return self.send_error(403)
            return self.reply(200, 'text/html; charset=utf-8', page)
        if path == '/state':
            with lock:
                state = match.snapshot()
                state['pockets_ready'] = pockets_ready
                state['capture_started'] = worker is not None and worker.is_alive()
                state['camera'] = time.monotonic() - frame_time < 3
                state['stage'] = args.stage
                if self.path == '/state?view=judge' and self.client_address[0] == '127.0.0.1':
                    state['events'] = list(match.events)
                    if state['running'] and state['camera'] and pockets_ready:
                        state['field_balance'] = match.field_balance(time.monotonic())
            return self.reply(200, 'application/json', json.dumps(state).encode())
        if path == '/frame.jpg':
            with lock:
                frame = latest if time.monotonic() - frame_time < 3 else None
            return self.reply(200 if frame else 503, 'image/jpeg', frame or b'')
        self.send_error(404)

    def do_POST(self):
        global worker, round_epoch
        if (self.path not in ('/action', '/teams') or self.client_address[0] != '127.0.0.1'
                or self.headers.get('X-Referee') != '1' or self.headers.get('Host') not in local_hosts):
            return self.send_error(403)
        length = self.headers.get('Content-Length', '')
        limit = 1024 if self.path == '/teams' else 32
        if not length.isascii() or not length.isdigit() or len(length) > 4 or int(length) > limit:
            return self.send_error(400)
        body = self.rfile.read(int(length))
        if self.path == '/teams':
            return self.update_teams(body)
        action = body.decode('ascii', errors='replace')
        if action not in {'start','pause','extra','reset','white+','white-','orange+','orange-'}:
            return self.send_error(400)
        with lock:
            if action == 'start' and (worker is None or not worker.is_alive()):
                worker = threading.Thread(target=capture, args=(args.video, scoring_trace), daemon=True)
                worker.start()
            if action in ('reset', 'extra', 'pause') or (action == 'start' and not match.snapshot()['running']):
                round_epoch += 1
            match.change(action)
        self.reply(200, 'text/plain', b'ok')

    def update_teams(self, body):
        try:
            names = json.loads(body)
        except (ValueError, RecursionError):
            return self.send_error(400)
        if not isinstance(names, dict) or names.keys() != {'white_team', 'orange_team'}:
            return self.send_error(400)
        if any(not isinstance(name, str) or len(name) > 48 or (name and not name.isprintable())
               for name in names.values()):
            return self.send_error(400)
        with lock:
            match.team_names = {team: name.strip() for team, name in names.items()}
        self.reply(200, 'text/plain', b'ok')

    def log_message(self, *args):
        pass


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--bind', default='0.0.0.0', help='Address to listen on')
    parser.add_argument('--video', help='Play a test recording in a loop')
    parser.add_argument('--camera', type=int, default=vision.CAMERA_INDEX)
    parser.add_argument('--field-crop', action='store_true', help='Detect balls in the calibrated field crop')
    parser.add_argument('--scoring-log', type=Path, help='Append per-frame scoring diagnostics to a JSONL file')
    parser.add_argument('--balls-per-color', type=int, default=10, help='Starting balls per color for the field check')
    parser.add_argument('--stage', default='', help='Tournament stage displayed on the scoreboard')
    parser.add_argument('--white-team', default='', help='Name of the white team')
    parser.add_argument('--orange-team', default='', help='Name of the orange team')
    root = Path(__file__).resolve().parent
    parser.add_argument('--config', type=Path, default=root / 'tests/auditorium_2026-11-28/vision_config.json')
    args = parser.parse_args()
    if args.balls_per_color < 1:
        parser.error('Начальное число мячей каждого цвета должно быть положительным')
    vision.CONFIG_FILE = str(args.config)
    vision.load_config()
    round_epoch = 0
    pockets_ready = False
    worker = None
    if args.video and not Path(args.video).is_file():
        parser.error('Видео не найдено')
    page = Path(__file__).with_name('scoreboard.html').read_bytes()
    match, lock = Match(args.balls_per_color, white_team=args.white_team, orange_team=args.orange_team), threading.Lock()
    latest, frame_time = None, float('-inf')
    local_hosts = {f'127.0.0.1:{args.port}', f'localhost:{args.port}'}
    server = ThreadingHTTPServer((args.bind, args.port), Handler)
    print(f'Судья: http://127.0.0.1:{args.port}/judge', flush=True)
    for host in projector_hosts(args.bind):
        print(f'Проектор: http://{host}:{args.port}/', flush=True)
    try:
        trace_context = (args.scoring_log.open('a', buffering=1, encoding='utf-8')
                         if args.scoring_log else nullcontext())
    except OSError as error:
        parser.error(f'Не удалось открыть журнал диагностики: {error}')
    with trace_context as scoring_trace:
        server.serve_forever()
