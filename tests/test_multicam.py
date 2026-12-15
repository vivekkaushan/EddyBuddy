import unittest

from kdownloader import multicam, syncer

try:
    import numpy as np
except ImportError:  # the Linux test job may run without it
    np = None

RATE = syncer.RATE


def talk(seconds, seed):
    rng = np.random.default_rng(seed)
    n = int(seconds * RATE)
    on = np.repeat(rng.random(int(seconds * 4) + 1) < 0.8, RATE // 4)[:n]    # speech comes and goes
    return (rng.normal(0, 1, n) * on).astype(np.float32)


@unittest.skipIf(np is None, "numpy not installed")
class MulticamTests(unittest.TestCase):
    def two_speakers(self):
        """Speaker 1 talks 0-10 and 20-30, speaker 2 talks 10-20; the near camera hears them louder."""
        one, two = talk(30, 1), talk(30, 2)
        window = np.zeros(30 * RATE, dtype=np.float32)
        window[10 * RATE:20 * RATE] = 1
        a = (one * (1 - window) * 0.5 + two * window * 0.1 + 0.0005).astype(np.float32)
        b = (one * (1 - window) * 0.1 + two * window * 0.5 + 0.0005).astype(np.float32)
        # the two cameras have very different gain: only the level against its own usual level counts
        return [multicam.Camera("Cam 01", [multicam.Piece(0, 0, 30, a * 3)]),
                multicam.Camera("Cam 02", [multicam.Piece(0, 0, 30, b * 0.3)])]

    def test_follows_the_speaker(self):
        shots = multicam.edit(self.two_speakers(), RATE, 25.0, "speaker", 0.5)
        who = lambda t: next(s.camera for s in shots if s.start <= t < s.end)  # noqa: E731
        self.assertEqual([who(5), who(15), who(25)], [0, 1, 0])
        self.assertAlmostEqual(shots[0].start, 0.0)
        self.assertAlmostEqual(shots[-1].end, 30.0, places=1)
        for a, b in zip(shots, shots[1:]):
            self.assertAlmostEqual(a.end, b.start)             # no gaps and no overlaps

    def test_shots_are_not_too_short(self):
        low, _ = multicam.pace_to_lengths(0.5)
        shots = multicam.edit(self.two_speakers(), RATE, 25.0, "speaker", 0.5)
        self.assertTrue(all(s.end - s.start >= low - 0.2 for s in shots[:-1]), [(s.start, s.end) for s in shots])

    def test_long_shots_are_broken_up(self):
        calm = self.two_speakers()
        a = calm[0].pieces[0].sound
        cams = [multicam.Camera("A", [multicam.Piece(0, 0, 30, a)]), multicam.Camera("B", [multicam.Piece(0, 0, 30, a * 0.5)])]
        _, high = multicam.pace_to_lengths(1.0)
        shots = multicam.edit(cams, RATE, 25.0, "speaker", 1.0)
        self.assertTrue(all(s.end - s.start <= high + 0.5 for s in shots))
        self.assertGreater(len(shots), 2)

    def test_only_uses_cameras_that_exist(self):
        cams = self.two_speakers()
        cams[1] = multicam.Camera("Cam 02", [multicam.Piece(12, 0, 18, cams[1].pieces[0].sound[12 * RATE:])])
        shots = multicam.edit(cams, RATE, 25.0, "speaker", 0.5)
        self.assertTrue(all(s.camera == 0 for s in shots if s.start < 12))
        self.assertTrue(all(s.start >= 12 - 1e-6 for s in shots if s.camera == 1))

    def test_wide_shot_when_nobody_talks(self):
        silent = np.full(30 * RATE, 0.0005, dtype=np.float32)
        talking = talk(30, 3)
        talking[10 * RATE:20 * RATE] = 0.0005
        cams = [multicam.Camera("Cam 01", [multicam.Piece(0, 0, 30, talking)]),
                multicam.Camera("Cam 02", [multicam.Piece(0, 0, 30, talking * 0.6 + silent)]),
                multicam.Camera("Cam 03", [multicam.Piece(0, 0, 30, silent + talking * 0.3)])]
        shots = multicam.edit(cams, RATE, 25.0, "speaker", 1.0, wide=2)
        self.assertEqual(next(s.camera for s in shots if s.start <= 17 < s.end), 2)

    def test_rhythm_gives_every_camera_a_turn(self):
        shots = multicam.edit(self.two_speakers(), RATE, 25.0, "rhythm", 0.8)
        self.assertEqual({s.camera for s in shots}, {0, 1})
        for a, b in zip(shots, shots[1:]):
            self.assertAlmostEqual(a.end, b.start)

    def test_needs_two_cameras(self):
        self.assertEqual(multicam.edit(self.two_speakers()[:1], RATE, 25.0), [])


if __name__ == "__main__":
    unittest.main()
