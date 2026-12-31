"""Regression coverage for the one-command edition using generated inputs only."""

import contextlib
import hashlib
import importlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1] / "skills" / "branch-revival-cycles" / "scripts"


def take(right=False, delay=0, second=True, wave=False, surface="paper", tone=(102, 129, 211)):
    """A hand-shaped contour over a paper, a blue mat or a bare desk."""
    plate = np.full((360, 640, 3), [80, 108, 145], "uint8")
    if surface != "desk":
        fill = (224, 222, 219) if surface == "paper" else (144, 113, 85)
        cv2.fillConvexPoly(plate, np.int32([[138, 70], [500, 70], [552, 290], [88, 290]]), fill)
    frames = [plate] * (300 if wave else 283)

    def stamp(i, img):
        frames[i] = cv2.flip(img, 1) if right else img

    if wave:
        for i in range(6, 12):
            im = plate.copy()
            cv2.rectangle(im, (0, 0), (35, 50), tone, -1)
            stamp(i, im)
    for i in range(21, 52):
        progress = np.clip(min((i - 20) / 16, (52 - i) / 11), 0, 1)
        x = round(270 * progress)
        y = round(85 + 129 * progress)
        im = plate.copy()
        if x >= 56:
            cv2.rectangle(im, (0, y - 32), (x - 55, y + 32), tone, -1)
        for h in [-15, 15]:
            cv2.line(im, (x - 65, y + h), (x, y + h), tone, 20)
        stamp(i, im)
    if second:
        for dt in range(42):
            reach = round(np.interp(dt, [0, 18, 26, 41], [18, 302, 302, 20]))
            im = plate.copy()
            cv2.rectangle(im, (0, 192), (reach, 267), tone, -1)
            stamp(84 + delay + dt, im)
    return frames


class ShotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Both ZIPs are standalone CLIs with modules named prepare, revive etc.
        # Keep the other edition's imports intact when running discovery.
        names = [path.stem for path in SCRIPTS.glob("*.py")]
        previous = {name: sys.modules.pop(name) for name in names if name in sys.modules}
        sys.path.insert(0, str(SCRIPTS))

        def restore():
            sys.path.remove(str(SCRIPTS))
            for name in names:
                sys.modules.pop(name, None)
            sys.modules.update(previous)

        cls.addClassCleanup(restore)
        for name in (
            "measure",
            "prepare",
            "calibrate",
            "gesture",
            "surface_lock",
            "compose",
            "revive",
        ):
            setattr(cls, name, importlib.import_module(name))

    def solve(self, measurement, on_release=False):
        mode = self.revive.growth_mode(measurement, on_release)
        marks = self.calibrate.make_marks(mode)
        with contextlib.redirect_stdout(io.StringIO()):
            cap = self.prepare.trajectory(marks)
        return marks, cap

    def test_empty_opening_and_separate_false_start(self):
        ordinary = take()
        self.assertEqual(self.gesture.opening_offset(ordinary + ordinary[-10:], 283), 0)
        extra = take(wave=True)
        start = self.gesture.opening_offset(extra, 283)
        self.assertGreaterEqual(start, 12)
        self.assertLessEqual(start, 15)
        self.assertEqual(self.gesture.opening_offset(extra[:283], 283), 0)
        d = self.measure.analyze(extra[start : start + 283])
        marks, cap = self.solve(d)
        self.assertGreater(cap["show_frame"], 0)
        self.assertEqual(cap["show_frame"], min(map(int, marks["pinch"])))
        self.assertLessEqual(abs(start + cap["land"] - 36), 2)

    def test_opening_survives_warm_color_conversion(self):
        warm = (97, 135, 216)
        extra = take(wave=True, tone=warm)
        ordinary = take(tone=warm)
        self.assertEqual(self.gesture.opening_offset(extra, 283), 15)
        self.assertEqual(self.gesture.opening_offset(ordinary + ordinary[-17:], 283), 0)

    def test_mirrored_grip_and_delayed_gesture(self):
        left = self.measure.analyze(take())
        right = self.measure.analyze(take(right=True, delay=26))
        self.assertFalse(left["right"])
        self.assertTrue(right["right"])
        self.assertAlmostEqual(left["point"][0] + right["point"][0], 639, delta=2)
        self.assertEqual(right["trigger"] - left["trigger"], 26)
        self.assertEqual(right["land"], left["land"])
        for d in (left, right):
            self.assertGreaterEqual(len(d["grip"]), 8)
            self.assertAlmostEqual(d["point"][1], 214, delta=2)
            marks, cap = self.solve(d)
            self.assertFalse(d["moving"])
            self.assertEqual(cap["occlusion"], "right" if d["right"] else "left")
            self.assertGreater(d["trigger"], d["near"] + 26)
            self.assertEqual(marks["beats"]["trigger"], d["trigger"])
            # Project the actual branch pivot back onto every measured pinch.
            pose = self.surface_lock._camera
            pivot = self.prepare.floor(pose(cap["base"]), [375, 335], 0.048, cap["model_f"])
            for key, sample in marks["pinch"].items():
                i = int(key)
                translation, rotation = pose(cap["twig"][i])
                world = translation + rotation @ (pivot * cap["scale"])
                pixel = self.prepare.project(pose(cap["camera"][i]), world, cap["f"])
                np.testing.assert_allclose(pixel, sample[:2], atol=0.01)
            # No bounce or slide in world coordinates, even during the crawl.
            self.assertTrue(np.all(np.diff(cap["twig"][d["land"] :], axis=0) == 0))
            times = np.asarray(cap["motion"])
            self.assertTrue(np.all(np.diff(times) > 0))
            self.assertTrue(np.all(times[: d["trigger"] + 1] <= 52))
            self.assertTrue(np.all(times[d["trigger"] + 1 :] > 52))

    def test_dark_mat_late_gesture(self):
        d = self.measure.analyze(take(surface="mat", delay=65))
        marks, cap = self.solve(d)
        self.assertGreater(d["trigger"], 170)
        self.assertGreater(marks["beats"]["settle"], marks["beats"]["far"])
        self.assertEqual(cap["motion"][d["trigger"]], 52)
        with self.assertRaisesRegex(ValueError, "收指后"):
            self.calibrate.make_marks(dict(d, trigger=275))

    def test_missing_gesture_requires_explicit_mode(self):
        d = self.measure.analyze(take(surface="desk", second=False))
        self.assertFalse(d["gesture"])
        self.assertEqual(d["surface"], "desk")
        with self.assertRaisesRegex(ValueError, "第二次"):
            self.solve(d)
        marks, cap = self.solve(d, on_release=True)
        self.assertNotIn("trigger", marks["beats"])
        self.assertGreater(cap["motion"][d["land"] + 20], 52)
        self.assertTrue(d["segments"])

    def test_static_mode_is_opt_in(self):
        plate = take()[0]
        frames = [plate] * 283
        with self.assertRaisesRegex(ValueError, "放枝"):
            self.measure.analyze(frames)
        _, cap = self.solve(self.measure.analyze(frames, rest=True))
        self.assertEqual(cap["show_frame"], 0)
        self.assertEqual(cap["occlusion"], "none")

    def test_thumb_occludes_and_index_stays_behind_branch(self):
        for right in (False, True):
            x = 452 if right else 187
            sample = dict(
                x=x, y=170, span=26, half_gap=4, reach=208, edge=[[x - 22, 174], [x + 22, 174]]
            )
            xx = np.full((3, 1), x * 1.5, "f")
            yy = np.float32([[162], [170], [182]]) * 1.5
            hand = np.float32([[1], [0], [1]])
            front, rear = self.compose.finger_layers(hand, sample, xx, yy, right)
            np.testing.assert_allclose(front.ravel(), [0, 0, 1], atol=0.04)
            self.assertGreater(rear[0, 0], 0.97)

    def test_plane_lock_tracks_both_contacts_and_returns_without_drift(self):
        lock = self.surface_lock
        plate = np.random.default_rng(125).integers(85, 175, (360, 640, 3), "uint8")
        quad = np.float32([[18, 12], [616, 12], [608, 348], [16, 348]])
        points = np.array([[130, 210], [450, 127]], float)
        current = points.copy()
        before = lock._detail(plate, quad, False, "left")
        for dx, dy in ((4, -1), (9, 2), (9, 2), (3, -2), (0, 0)):
            frame = cv2.warpAffine(plate, np.float32([[1, 0, dx], [0, 1, dy]]), (640, 360))
            after = lock._detail(frame, quad, False, "left")
            step = lock._step(before, after, np.eye(3), current)
            self.assertIsNotNone(step)
            current = lock._map(current, step)
            fitted = lock._map(points, lock._similarity(points, current))
            np.testing.assert_allclose(fitted, points + [dx, dy], atol=0.18)
            before = after
        blank = np.full_like(plate, 128)
        self.assertIsNone(
            lock._step(
                lock._detail(blank, quad, False, "left"),
                lock._detail(blank + 1, quad, False, "left"),
                np.eye(3),
                points,
            )
        )

    def test_wrong_plant_frame_rejected_before_compositing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "passes"
            folder.mkdir()
            raw = json.dumps(dict(beats=dict(trigger=1), motion=[10, 52, 54])).encode()
            (root / "capture.json").write_bytes(raw)
            sig = hashlib.sha256(raw + self.revive.TREE.read_bytes()).hexdigest()
            row = dict(
                engine="CYCLES",
                signature=sig,
                frame=1,
                motion=52,
                pct=50,
                samples=24,
                geometry=dict(vertices=10, plant_groups=1),
            )
            (folder / "001.json").write_text(json.dumps(row), encoding="utf8")
            with self.assertRaisesRegex(RuntimeError, "枝叶"):
                self.revive.verify(root, "passes", [1], SimpleNamespace(samples=24), 50)


if __name__ == "__main__":
    unittest.main()
