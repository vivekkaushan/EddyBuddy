import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

from kdownloader import syncer, system

try:
    import numpy as np
except ImportError:  # the Linux test job may run without it
    np = None

FFMPEG = system.find_ffmpeg()
RATE = syncer.RATE


def fake_speech(seconds, seed):
    """Bursts of noise at uneven times and pitches: a stand-in for talking."""
    rng = np.random.default_rng(seed)
    out = rng.normal(0, 0.002, int(seconds * RATE))
    at = 0
    while at < len(out):
        size = int(rng.uniform(0.05, 0.3) * RATE)
        burst = np.convolve(rng.normal(0, 0.3, size), np.ones(rng.integers(1, 9)), "same") / 4
        out[at:at + size] += burst[:len(out) - at]
        at += size + int(rng.uniform(0.03, 0.4) * RATE)
    return out.astype(np.float32)


@unittest.skipIf(np is None, "numpy not installed")
class MatchTests(unittest.TestCase):
    def test_finds_exact_offset_despite_level_and_noise(self):
        sound = fake_speech(60, 1)
        rng = np.random.default_rng(2)
        start = int(17.4321 * RATE)
        clip = 0.3 * sound[start:start + 12 * RATE] + rng.normal(0, 0.01, 12 * RATE).astype(np.float32)
        found = syncer.match_pair(sound, clip, syncer.features(sound), syncer.features(clip))
        self.assertIsNotNone(found)
        self.assertAlmostEqual(found[0], 17.4321, delta=0.002)

    def test_unrelated_sound_is_not_matched(self):
        a, b = fake_speech(60, 1), fake_speech(20, 9)
        self.assertIsNone(syncer.match_pair(a, b, syncer.features(a), syncer.features(b)))


class PlaceAndXmlTests(unittest.TestCase):
    def plan(self):
        media = [syncer.Media("/x/rec.wav", 100, channels=2),
                 syncer.Media("/x/A 1.mp4", 20, True, 25, 1920, 1080),
                 syncer.Media("/x/A2 & co.mp4", 20, True, 25, 1920, 1080),
                 syncer.Media("/x/lost.mp4", 10, True, 25, 1920, 1080)]
        matches = [syncer.Match(0, 1, 10.0, 20), syncer.Match(0, 2, 50.0, 18)]
        return syncer.Plan(media, syncer.place(media, matches), matches)

    def test_placement_chains_groups(self):
        by = {p.index: p for p in self.plan().placements}
        self.assertEqual((by[0].start, by[1].start, by[2].start), (0, 10, 50))
        self.assertFalse(by[3].matched)
        self.assertEqual(by[3].start, 100 + syncer.GAP)

    def test_clip_before_recording_shifts_group_to_zero(self):
        media = [syncer.Media("/x/rec.wav", 100), syncer.Media("/x/a.mp4", 20, True, 25)]
        starts = {p.index: p.start for p in syncer.place(media, [syncer.Match(0, 1, -4.0, 9)])}
        self.assertEqual(starts, {1: 0, 0: 4})

    def test_xml_has_frames_links_and_muted_camera_sound(self):
        root = ET.fromstring(syncer.to_xml(self.plan()).split("\n", 2)[2])
        video = root.findall("./sequence/media/video/track/clipitem")
        self.assertEqual(sorted(int(c.findtext("start")) for c in video), [250, 1050, 1250])      # the unmatched clip stays after its neighbour on the camera
        self.assertIn("A2%20%26%20co.mp4", ET.tostring(root, "unicode"))
        audio = root.findall("./sequence/media/audio/track/clipitem")
        enabled = {c.get("id"): c.findtext("enabled") for c in audio}
        self.assertEqual(enabled["a-0-1"], "TRUE")
        self.assertEqual(enabled["a-1-1"], "FALSE")
        self.assertEqual(enabled["a-3-1"], "TRUE")       # no recording for it: keep its own sound
        ids = {c.get("id") for c in video + audio}
        self.assertTrue(all(l.findtext("linkclipref") in ids for c in video + audio for l in c.findall("link")))
        for track in root.findall("./sequence/media/*/track"):
            spans = sorted((int(c.findtext("start")), int(c.findtext("end"))) for c in track.findall("clipitem"))
            self.assertTrue(all(a[1] <= b[0] for a, b in zip(spans, spans[1:])))


    def test_xml_keeps_stereo_clips_and_lists_each_file_once(self):
        root = ET.fromstring(syncer.to_xml(self.plan()).split("\n", 2)[2])
        tracks = root.findall(".//sequence/media/audio/track")
        self.assertEqual(len(tracks) % 2, 0)            # Premiere pairs two XML tracks per stereo track
        self.assertEqual({t.get("premiereTrackType") for t in tracks}, {"Stereo"})
        self.assertEqual([t.get("currentExplodedTrackIndex") for t in tracks[:2]], ["0", "1"])
        self.assertTrue(all(c.findtext("masterclipid") for c in root.iter("clipitem")))

@unittest.skipIf(np is None or not FFMPEG, "needs numpy and FFmpeg")
class SessionTests(unittest.TestCase):
    def test_card_folders_become_cameras(self):
        with tempfile.TemporaryDirectory() as root:
            for name in ("Chip 10/PRIVATE/M4ROOT/CLIP/a.mp4", "Chip 2/DCIM/100MSDCF/b.mp4",
                         "Chip 2/PRIVATE/M4ROOT/SUB/b_proxy.mp4", "Chip 2/Proxy/b.mp4", "Audio/._x.wav",
                         "Audio/x.wav"):
                path = Path(root, name)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"x")
            found = syncer.gather([root])
            self.assertEqual([Path(p).relative_to(root).as_posix() for p in found],
                             ["Audio/x.wav", "Chip 2/DCIM/100MSDCF/b.mp4", "Chip 10/PRIVATE/M4ROOT/CLIP/a.mp4"])
            self.assertEqual([Path(syncer.camera_folder(p)).name for p in found], ["Audio", "Chip 2", "Chip 10"])
            media = [syncer.Media(p, 10.0, p.endswith(".mp4")) for p in found]
            cuts = [syncer.default_cut(i, m) for i, m in enumerate(media)]
            rows = syncer._timeline(found, media, cuts, None)["rows"]
            self.assertEqual([(r["name"], r["note"]) for r in rows],
                             [("Cam 01", "Chip 2"), ("Cam 02", "Chip 10"), ("Audio 01", "Audio")])
            xml = syncer.to_xml(syncer.Plan(media, syncer.place(media, [])))
            for title in ("Cam 01", "Cam 02", "Audio 01", "Cam 02 sound"):
                self.assertIn(f'MZ.TrackName="{title}"', xml)

    def test_multicam_edit_follows_the_speaker_and_exports(self):
        import subprocess
        import wave

        def save(path, data):
            with wave.open(str(path), "wb") as out:
                out.setnchannels(1)
                out.setsampwidth(2)
                out.setframerate(RATE)
                out.writeframes((np.clip(data, -1, 1) * 32000).astype("<i2").tobytes())

        one, two = fake_speech(40, 5), fake_speech(40, 6)
        mine = np.zeros(40 * RATE, dtype=np.float32)
        for a, b in ((0, 10), (20, 30)):
            mine[a * RATE:b * RATE] = 1
        theirs = 1 - mine
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "Audio").mkdir()
            save(root / "Audio" / "rec.wav", one * mine + two * theirs)
            for folder, start, near in (("Cam A", 2, mine), ("Cam B", 4, theirs)):
                (root / folder).mkdir()
                heard = (one * mine * (0.6 if near is mine else 0.1) + two * theirs * (0.6 if near is theirs else 0.1))
                save(root / "tmp.wav", heard[start * RATE:(start + 34) * RATE])
                subprocess.run([FFMPEG, "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=blue:s=64x64:r=25:d=34",
                                "-i", str(root / "tmp.wav"), "-shortest", "-pix_fmt", "yuv420p",
                                str(root / folder / "clip.mp4")], check=True)
            session = syncer.Session(FFMPEG)
            session.add([str(root)])
            session.start()
            session.wait()
            self.assertEqual(session.state()["cameras"], 2, session.message)
            edit = session.multicam_edit("speaker", 0.5, "")
            self.assertEqual(edit["cams"], ["Cam 01", "Cam 02"])
            who = lambda t: next(s["cam"] for s in edit["shots"] if s["start"] <= t < s["end"])  # noqa: E731
            self.assertEqual([who(7), who(15), who(25), who(35)], [0, 1, 0, 1], edit["shots"])
            index = next(n for n, s in enumerate(edit["shots"]) if s["start"] <= 25 < s["end"])
            swapped = session.multicam_swap(index)
            self.assertEqual(next(s["cam"] for s in swapped["shots"] if s["start"] <= 25 < s["end"]), 1)
            first = session.multicam_swap(0)             # Cam 02 isn't recording yet: nothing to switch to
            self.assertEqual(first["shots"][0]["cam"], 0)
            session.multicam_edit("speaker", 0.5, "")
            self.assertEqual(len(session.multicam_frames(15.0)), 2)
            self.assertTrue(session.preview_audio(15.0, 4.0, True))
            target = str(root / "multicam.xml")
            session.save_xml(target, True)
            tree = ET.parse(target).getroot()
            tracks = {t.get("MZ.TrackName"): t for t in tree.iter("track") if t.get("MZ.TrackName")}
            self.assertEqual(len(tracks["Multicam"].findall("clipitem")), len(session.multicam_state()["shots"]))
            self.assertIn("Cam 01", tracks)
            videos = [t.get("MZ.TrackName") for t in tree.find(".//media/video").findall("track")]
            self.assertEqual(videos, ["Cam 01", "Cam 02", "Multicam"])

    def test_files_to_xml(self):
        import wave
        with tempfile.TemporaryDirectory() as tmp:
            sound = fake_speech(40, 4)
            for name, data in (("rec.wav", sound), ("clip.wav", sound[8 * RATE:20 * RATE])):
                with wave.open(str(Path(tmp, name)), "wb") as out:
                    out.setnchannels(1)
                    out.setsampwidth(2)
                    out.setframerate(RATE)
                    out.writeframes((np.clip(data, -1, 1) * 32000).astype("<i2").tobytes())
            session = syncer.Session(FFMPEG)
            session.add([str(Path(tmp, "rec.wav")), str(Path(tmp, "clip.wav")), str(Path(tmp, "notes.txt"))])
            self.assertEqual(len(session.paths), 2)
            session.start()
            session.wait()
            state = session.state()
            self.assertEqual(state["phase"], "done", state["message"])
            by = {c["name"]: c for c in state["clips"]}
            self.assertAlmostEqual(by["clip.wav"]["start"], 8.0, places=2)
            self.assertEqual([r["name"] for r in state["rows"]], ["Audio 01", "Audio 02"])      # they overlap
            self.assertTrue(by["clip.wav"]["peaks"])
            self.assertNotIn("clips", session.state(state["revision"]))     # nothing new to redraw
            saved = session.save_xml(str(Path(tmp, "out")))
            self.assertTrue(saved.endswith("out.xml"))
            ET.fromstring(Path(saved).read_text().split("\n", 2)[2])
            session.remove(1)
            self.assertEqual(session.state()["phase"], "")

    def test_premiere_sequence_is_synced_and_keeps_its_trims(self):
        import wave
        with tempfile.TemporaryDirectory() as tmp:
            sound = fake_speech(40, 4)
            for name, data in (("rec.wav", sound), ("my clip.wav", sound[8 * RATE:30 * RATE])):
                with wave.open(str(Path(tmp, name)), "wb") as out:
                    out.setnchannels(1)
                    out.setsampwidth(2)
                    out.setframerate(RATE)
                    out.writeframes((np.clip(data, -1, 1) * 32000).astype("<i2").tobytes())
            rate = "<rate><timebase>25</timebase><ntsc>FALSE</ntsc></rate>"
            item = lambda name, ident, tin, tout, start: (  # noqa: E731
                f"<clipitem><name>{name}</name>{rate}<start>{start}</start><end>{start + tout - tin}</end>"
                f"<in>{tin}</in><out>{tout}</out>" + (f'<file id="{ident}"><pathurl>'
                f"{syncer._url(str(Path(tmp, name)))}</pathurl></file>" if ident else "") + "</clipitem>")
            xml = Path(tmp, "seq.xml")
            xml.write_text(f'<?xml version="1.0"?><xmeml version="4"><sequence><name>Day 1</name>{rate}<media>'
                           f'<video/><audio><track>{item("rec.wav", "f1", 0, 1000, 0)}</track>'
                           f'<track>{item("my clip.wav", "f2", 50, 250, 900)}'
                           '<clipitem><name>Title</name></clipitem></track></audio></media></sequence></xmeml>')
            session = syncer.Session(FFMPEG)
            session.load_xml(str(xml))
            session.wait()
            before = {c["name"]: c["start"] for c in session.state()["clips"]}
            self.assertEqual(before, {"rec.wav": 0.0, "my clip.wav": 36.0})     # as it was in Premiere
            session.start()
            session.wait()
            state = session.state()
            self.assertEqual((state["phase"], state["sequence"]), ("done", "Day 1"), state["message"])
            clips = {c["name"]: c for c in state["clips"]}
            self.assertAlmostEqual(clips["my clip.wav"]["start"], 8 + 2.0, places=2)   # file at 8 s, trimmed 2 s in
            self.assertAlmostEqual(clips["my clip.wav"]["length"], 8.0, places=2)
            root = ET.fromstring(Path(session.save_xml(str(Path(tmp, "out.xml")))).read_text().split("\n", 2)[2])
            self.assertEqual(root.findtext("./sequence/name"), "Day 1 (synced)")
            spans = sorted((int(c.findtext("start")), int(c.findtext("in")), int(c.findtext("out")))
                           for c in root.findall("./sequence/media/audio/track/clipitem"))
            self.assertEqual(spans, [(0, 0, 1000), (250, 50, 250)])

    def test_other_xml_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "a.xml").write_text("<hello/>")
            with self.assertRaises(syncer.SyncError):
                syncer.read_sequence(str(Path(tmp, "a.xml")))


if __name__ == "__main__":
    unittest.main()
