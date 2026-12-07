"""Detect the four pocket rims and confirm ball entries across consecutive frames."""
from dataclasses import dataclass
from math import dist, hypot

import cv2
import numpy as np


MAX_ENTRY_GAP = .20


def calibrated_pockets(calibration, frame_shape):
    height, width = frame_shape[:2]
    if (calibration.get('frame_width'), calibration.get('frame_height')) != (width, height):
        return []
    saved = calibration.get('pockets')
    if not isinstance(saved, list) or len(saved) != 4:
        return []
    try:
        pockets = [((float(x), float(y)), float(radius)) for (x, y), radius in saved]
    except (TypeError, ValueError, OverflowError):
        return []
    if any(not (0 < radius < min(width, height) / 2 and
                radius <= x <= width - radius and radius <= y <= height - radius)
           for (x, y), radius in pockets):
        return []
    return pockets


def find_pockets(frame, field, calibration=None):
    pockets = detect_pocket_rims(frame, field)
    if pockets or calibration is None:
        return pockets
    return calibrated_pockets(calibration, frame.shape)


def detect_pocket_rims(frame, field):
    if len(field) != 4:
        return []
    points = np.asarray(field, dtype=float)
    side = np.mean(np.linalg.norm(points - np.roll(points, 1, axis=0), axis=1))
    center = points.mean(axis=0)
    pockets = []
    for corner in points:
        target = corner + .20 * (center - corner)
        x, y = np.maximum(0, (target - side * .105).astype(int))
        right, bottom = (target + side * .105).astype(int)
        area = frame[y:bottom, x:right]
        if not area.size:
            return []
        gray = cv2.medianBlur(cv2.cvtColor(area, cv2.COLOR_BGR2GRAY), 5)
        circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, 1, side * .05,
                                   param1=70, param2=23, minRadius=round(side*.033),
                                   maxRadius=round(side*.055))
        if circles is None:
            return []
        options = []
        for cx, cy, radius in circles[0]:
            yy, xx = np.ogrid[:gray.shape[0], :gray.shape[1]]
            interior = gray[(xx-cx)**2 + (yy-cy)**2 < (.65*radius)**2]
            if interior.size and np.median(interior) < 105:
                pos = (float(x+cx), float(y+cy))
                options.append((dist(pos, target), pos, float(radius)))
        if not options:
            return []
        _, pos, radius = min(options)
        pockets.append((pos, radius))
    return pockets


def scoring_detections(white, orange):
    return {team: [(float(ball['x']), float(ball['y']), float(ball['radius'])) for ball in balls]
            for team, balls in (('white', white), ('orange', orange))}


@dataclass
class Track:
    pos: tuple
    last_seen: float
    outside: bool
    pocket: int = -1
    misses: int = 0
    scored: bool = False
    inside_pocket: int = -1
    inside_since: float = 0.0
    inside_frames: int = 0
    previous_pos: tuple | None = None
    previous_seen: float = 0.0


class PocketCounter:
    def __init__(self, pockets):
        self.pockets = pockets
        self.tracks = {'white': [], 'orange': []}

    def fully_inside(self, point, pocket):
        center, radius = self.pockets[pocket]
        ball_radius = point[2] if len(point) > 2 else .40 * radius
        return dist(point[:2], center) + ball_radius <= radius

    def field_counts(self, detections):
        return {team: sum(not any(self.fully_inside(point, idx) for idx in range(len(self.pockets)))
                          for point in points)
                for team, points in detections.items()}

    def predicted_entry_distance(self, track, point, now):
        """Associate a fast approach across a short gap at the rim."""
        if not track.outside or track.scored or track.previous_pos is None:
            return None
        step_time = track.last_seen - track.previous_seen
        elapsed = now - track.last_seen
        if not (0 < step_time <= MAX_ENTRY_GAP and 0 < elapsed <= MAX_ENTRY_GAP):
            return None
        x, y = track.pos[:2]
        dx, dy = x - track.previous_pos[0], y - track.previous_pos[1]
        step = hypot(dx, dy)
        if not step:
            return None
        for (cx, cy), radius in self.pockets:
            if not (radius <= hypot(cx-x, cy-y) <= 3*radius and dist(point[:2], (cx, cy)) < .88*radius):
                continue
            closest = ((cx-x)*dx + (cy-y)*dy) / step**2
            if closest <= 0 or hypot(x + closest*dx - cx, y + closest*dy - cy) > .75*radius:
                continue
            advance = min(closest, elapsed / step_time)
            distance = hypot(point[0] - x - advance*dx, point[1] - y - advance*dy)
            if distance <= .70*radius and step * advance >= .55*radius:
                return distance
        return None

    def update(self, detections, now, card=None):
        goals = []
        if not self.pockets:
            return goals
        radius = max(r for _, r in self.pockets)
        associations = {}
        unverified_points = []
        for team, points in detections.items():
            tracks = self.tracks[team]
            # Keep a visible ball attached to its own track as it approaches a missing ball.
            pairs = []
            for i, track in enumerate(tracks):
                for j, point in enumerate(points):
                    distance = dist(track.pos[:2], point[:2])
                    if distance <= radius * 1.6:
                        pairs.append((track.misses > 0, distance, i, j))
                    if distance <= 4*radius and (distance > radius or track.misses):
                        entry_distance = self.predicted_entry_distance(track, point, now)
                        if entry_distance is not None:
                            pairs.append((False, entry_distance, i, j))
            matched, used, verified = set(), set(), set()
            for _, _, i, j in sorted(pairs):
                track = tracks[i]
                if i in matched or j in used:
                    continue
                if track.inside_pocket >= 0 and (track.scored or not track.outside):
                    center, r = self.pockets[track.inside_pocket]
                    # Preserve a new approach if a pocketed ball stops being visible.
                    if dist(points[j][:2], center) >= r:
                        continue
                matched.add(i)
                used.add(j)
                if track.outside or track.inside_pocket >= 0:
                    verified.add(j)
                if now - track.last_seen > MAX_ENTRY_GAP:
                    track.inside_frames = 0
                track.previous_pos, track.previous_seen = track.pos, track.last_seen
                track.pos, track.last_seen, track.misses = points[j], now, 0
            associations[team] = matched, used
            unverified_points.extend(point for j, point in enumerate(points) if j not in verified)

        for team, points in detections.items():
            tracks = self.tracks[team]
            matched, used = associations[team]
            survivors = []
            for i, track in enumerate(tracks):
                if i not in matched:
                    track.misses += 1
                    if now - track.last_seen > MAX_ENTRY_GAP:
                        track.inside_frames = 0
                    if track.pocket >= 0:
                        _, r = self.pockets[track.pocket]
                        # A nearby ball with its own approach does not obscure this track.
                        ambiguous_neighbor = any(dist(p[:2], track.pos[:2]) < .65*r for p in unverified_points)
                        covered = card is not None and cv2.pointPolygonTest(card, track.pos[:2], True) >= -r
                        if ambiguous_neighbor or covered:
                            track.pocket = -1
                            track.inside_frames = 0
                    if now-track.last_seen >= .35 and track.misses >= 3:
                        if track.pocket >= 0:
                            goals.append((team, track.pocket))
                        continue
                survivors.append(track)
            for j, point in enumerate(points):
                if j not in used:
                    survivors.append(Track(point, now, False))
            for track in survivors:
                if track.misses:
                    continue
                idx = min(range(len(self.pockets)), key=lambda k: dist(track.pos[:2], self.pockets[k][0]))
                center, r = self.pockets[idx]
                distance = dist(track.pos[:2], center)
                inside = self.fully_inside(track.pos, idx)
                if distance >= r:
                    track.outside = True
                if distance > 1.10*r:
                    track.scored = False
                track.pocket = idx if track.outside and not track.scored and (inside or distance < .88*r) else -1

                previous_pocket = track.inside_pocket
                track.inside_pocket = idx if inside else -1
                if track.pocket < 0 or not inside or (
                    card is not None and cv2.pointPolygonTest(card, track.pos[:2], True) >= -r
                ):
                    track.inside_frames = 0
                    continue
                if not track.inside_frames or previous_pocket != idx:
                    track.inside_since, track.inside_frames = now, 0
                track.inside_frames += 1
                if now - track.inside_since >= .50 and track.inside_frames >= 3:
                    goals.append((team, idx))
                    track.scored = True
                    track.pocket = -1
                    track.inside_frames = 0
            self.tracks[team] = survivors
        return goals
