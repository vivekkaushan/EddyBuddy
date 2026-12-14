"""Auto sync: line up camera clips and audio recordings by what they sound like.

Every file's sound is reduced to "where do new sounds start" in a few frequency
bands, which survives different microphones and levels. Pairs of files are
cross-correlated on that, the best match is refined on the raw waveform, and the
matches are chained into one timeline. Nothing leaves the computer.
"""

from __future__ import annotations

import logging
import os
import re
import subprocess
import threading
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple
from xml.etree import ElementTree
from xml.sax.saxutils import escape

from . import premiere

RATE = 8000                 # analysis sample rate
HOP = 80                    # 10 ms
WIN = 256
FPS = RATE / HOP            # analysis frames per second
BANDS = 16
MIN_OVERLAP = 3.0           # seconds two files must share to count
MIN_SCORE = 5.0             # peak strength, in "standard deviations" of chance
MIN_RATIO = 1.25            # how far the best position must stand above the next best
MAX_SECONDS = 4 * 3600
GAP = 5.0                   # seconds between unrelated groups on the timeline

_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0)


EXTENSIONS = ("mp4", "mov", "m4v", "mkv", "avi", "mts", "m2ts", "mxf", "webm",
              "wav", "mp3", "m4a", "aac", "flac", "ogg", "opus", "aif", "aiff")
AUDIO_EXTENSIONS = EXTENSIONS[9:]


class SyncError(Exception):
    pass


class SyncCancelled(Exception):
    pass


@dataclass
class Media:
    path: str
    duration: float = 0.0
    has_video: bool = False
    fps: float = 0.0
    width: int = 0
    height: int = 0
    sample_rate: int = 48000
    channels: int = 2

    @property
    def name(self) -> str:
        return os.path.basename(self.path)


@dataclass
class Match:
    a: int
    b: int
    offset: float           # seconds: b starts this long after a starts
    score: float
    drift: float = 0.0      # seconds the two clocks slipped apart over the overlap


@dataclass
class Placement:
    index: int
    start: float            # seconds on the timeline
    group: int
    matched: bool
    drift: float = 0.0


@dataclass
class Cut:
    """One piece on the timeline: the part ``tin``..``tout`` of a file."""
    file: int
    tin: float
    tout: float
    vkey: Optional[str] = None      # picture track, None for sound only
    akey: Optional[str] = None      # sound track, None when the sound was removed
    at: Optional[float] = None      # where it sat in the imported sequence


@dataclass
class Plan:
    media: List[Media]
    placements: List[Placement]
    matches: List[Match] = field(default_factory=list)


# -- reading files --------------------------------------------------------------

def read_info(ffmpeg: str, path: str) -> Media:
    try:
        out = subprocess.run([ffmpeg, "-hide_banner", "-i", path], capture_output=True, text=True,
                             errors="replace", timeout=60, creationflags=_FLAGS).stderr
    except (OSError, subprocess.SubprocessError) as exc:
        raise SyncError(f"Couldn't read {os.path.basename(path)}.") from exc
    info = premiere.parse_probe(out)
    if info is None or not info.duration:
        raise SyncError(f"{os.path.basename(path)} isn't a video or audio file.")
    if not info.acodec:
        raise SyncError(f"{os.path.basename(path)} has no sound, so it can't be matched.")
    if info.duration > MAX_SECONDS:
        raise SyncError(f"{os.path.basename(path)} is longer than 4 hours.")
    media = Media(path=path, duration=info.duration, has_video=bool(info.vcodec), fps=info.fps,
                  width=info.width, height=info.height)
    audio = re.search(r"Stream #.*?Audio:.*?(\d+) Hz, ([^,\n]+)", out)
    if audio:
        media.sample_rate = int(audio[1])
        layout = audio[2].strip()
        count = re.match(r"(\d+) channels", layout)
        media.channels = int(count[1]) if count else 1 if layout.startswith("mono") else 2
    return media


def load_sound(ffmpeg: str, path: str):
    import numpy as np
    cmd = [ffmpeg, "-v", "error", "-i", path, "-map", "0:a:0", "-ac", "1", "-ar", str(RATE),
           # keep the sound on the same clock as the picture if it starts late
           "-af", "aresample=async=1:first_pts=0", "-f", "f32le", "-"]
    try:
        run = subprocess.run(cmd, capture_output=True, timeout=1800, creationflags=_FLAGS)
    except (OSError, subprocess.SubprocessError) as exc:
        raise SyncError(f"Couldn't read the sound of {os.path.basename(path)}.") from exc
    if run.returncode or len(run.stdout) < 4 * WIN:
        raise SyncError(f"Couldn't read the sound of {os.path.basename(path)}.")
    return np.frombuffer(run.stdout, dtype=np.float32)


# -- matching -------------------------------------------------------------------

def features(sound):
    """(frames, BANDS) array: how sharply each band got louder at each 10 ms."""
    import numpy as np
    n = 1 + max(0, len(sound) - WIN) // HOP
    window = np.hanning(WIN).astype(np.float32)
    edges = np.unique(np.geomspace(3, WIN // 2 + 1, BANDS + 1).astype(int))
    energy = np.zeros((n, len(edges) - 1), dtype=np.float32)
    for start in range(0, n, 4096):             # in blocks, to keep memory small
        count = min(4096, n - start)
        idx = start * HOP + np.arange(WIN)[None, :] + HOP * np.arange(count)[:, None]
        power = np.abs(np.fft.rfft(sound[idx] * window, axis=1)) ** 2
        for band, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
            energy[start:start + count, band] = power[:, lo:hi].sum(axis=1)
    level = np.log(energy + 1e-6)
    onset = np.maximum(0.0, np.diff(level, axis=0, prepend=level[:1]))
    onset -= onset.mean(axis=0)
    return onset.astype(np.float32)


def find_offset(a, b) -> Optional[Tuple[float, float]]:
    """(seconds b starts after a, score), or None when they don't clearly match."""
    import numpy as np
    need = int(min(MIN_OVERLAP * FPS, 0.8 * min(len(a), len(b))))
    if need < 50:
        return None
    size = 1
    while size < len(a) + len(b):
        size *= 2
    spec = np.fft.rfft(a, size, axis=0) * np.conj(np.fft.rfft(b, size, axis=0))
    corr = np.fft.irfft(spec.sum(axis=1), size)
    lags = np.arange(-(len(b) - 1), len(a))
    corr = corr[lags % size]
    # energy of each side inside the overlap, for every lag
    ea = np.concatenate([[0.0], np.cumsum((a.astype(np.float64) ** 2).sum(axis=1))])
    eb = np.concatenate([[0.0], np.cumsum((b.astype(np.float64) ** 2).sum(axis=1))])
    lo_a, hi_a = np.maximum(lags, 0), np.minimum(len(a), lags + len(b))
    overlap = hi_a - lo_a
    norm = np.sqrt((ea[hi_a] - ea[lo_a]) * (eb[hi_a - lags] - eb[lo_a - lags]))
    score = np.where((overlap >= need) & (norm > 1e-9), corr / np.maximum(norm, 1e-9) * np.sqrt(overlap), 0.0)
    best = int(np.argmax(score))
    peak = float(score[best])
    rest = score.copy()
    rest[max(0, best - 50):best + 51] = 0.0
    second = float(rest.max()) if len(rest) else 0.0
    if peak < MIN_SCORE or peak < MIN_RATIO * max(second, 1e-9):
        return None
    return float(lags[best]) / FPS, peak


def refine(a, b, offset: float, window: float = 20.0, at: Optional[float] = None) -> Optional[float]:
    """Sharpen ``offset`` (10 ms steps) to the sample using the waveforms themselves."""
    import numpy as np
    reach = int(0.04 * RATE)
    shift = int(round(offset * RATE))
    lo, hi = max(0, shift + reach), min(len(a), shift + len(b) - reach)
    if hi - lo < RATE:
        return None
    size = min(int(window * RATE), hi - lo)
    if at is None:                              # the loudest stretch carries the most detail
        step = max(1, size // 2)
        starts = range(lo, hi - size + 1, step)
        start = max(starts, key=lambda s: float(np.square(a[s:s + size]).sum()))
    else:
        start = lo + int(at * max(0, hi - lo - size))
    x = a[start:start + size]
    y = b[start - shift - reach:start - shift + size + reach]
    n = 1
    while n < len(y) + len(x):
        n *= 2
    cross = np.fft.rfft(y, n) * np.conj(np.fft.rfft(x, n))
    cross /= np.abs(cross) ** 0.7 + 1e-9        # part-way to "phase only": sharp but noise tolerant
    corr = np.fft.irfft(cross, n)[:2 * reach + 1]
    k = int(np.argmax(corr))
    frac = 0.0
    if 0 < k < len(corr) - 1:
        l, c, r = corr[k - 1], corr[k], corr[k + 1]
        if l - 2 * c + r:
            frac = float(0.5 * (l - r) / (l - 2 * c + r))
    return (shift - (k + frac - reach)) / RATE


def match_pair(sa, sb, fa, fb) -> Optional[Tuple[float, float, float]]:
    """(offset, score, drift) of sound b against sound a."""
    found = find_offset(fa, fb)
    if not found:
        return None
    offset, score = found
    fine = refine(sa, sb, offset)
    if fine is not None:
        offset = fine
    drift = 0.0
    overlap = min(len(sa) / RATE, offset + len(sb) / RATE) - max(0.0, offset)
    if overlap > 300:
        head, tail = refine(sa, sb, offset, at=0.0), refine(sa, sb, offset, at=1.0)
        if head is not None and tail is not None and abs(tail - head) < 0.035:
            drift = tail - head
    return offset, score, drift


def place(media: List[Media], matches: List[Match]) -> List[Placement]:
    """Chain the strongest matches into groups and lay the groups end to end."""
    parent = list(range(len(media)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    links: Dict[int, list] = {i: [] for i in range(len(media))}
    for m in sorted(matches, key=lambda m: -m.score):
        ra, rb = root(m.a), root(m.b)
        if ra != rb:
            parent[ra] = rb
            links[m.a].append((m.b, m.offset, m.drift))
            links[m.b].append((m.a, -m.offset, -m.drift))
    seen, groups = set(), []
    for first in range(len(media)):
        if first in seen:
            continue
        positions, drifts, todo = {first: 0.0}, {first: 0.0}, [first]
        while todo:
            i = todo.pop()
            for j, offset, drift in links[i]:
                if j not in positions:
                    positions[j] = positions[i] + offset
                    drifts[j] = drift
                    todo.append(j)
        seen.update(positions)
        base = min(positions.values())
        groups.append([(i, p - base, drifts[i]) for i, p in positions.items()])
    # matched groups first, in file-name order; loose files last
    groups.sort(key=lambda g: (len(g) == 1, min(media[i].name.lower() for i, _, _ in g)))
    out, cursor = [], 0.0
    for number, group in enumerate(groups):
        for i, pos, drift in group:
            out.append(Placement(i, cursor + pos, number, len(group) > 1, drift))
        cursor += max(pos + media[i].duration for i, pos, _ in group) + GAP
    return sorted(out, key=lambda p: (p.start, media[p.index].name.lower()))


def analyse(ffmpeg: str, paths: List[str], progress: Callable[[float, str], None] = lambda f, n: None,
            cancelled: Callable[[], bool] = lambda: False, cache: Optional[dict] = None) -> Plan:
    def check():
        if cancelled():
            raise SyncCancelled()

    if len(paths) < 2:
        raise SyncError("Add at least two files: clips, audio recordings, or both.")
    cache = cache if cache is not None else {}
    media, sounds, feats = [], [], []
    for n, path in enumerate(paths):
        check()
        progress(0.6 * n / len(paths), f"Listening to {os.path.basename(path)}")
        if path not in cache:
            cache[path] = (read_info(ffmpeg, path), load_sound(ffmpeg, path))
        info, sound = cache[path]
        media.append(info)
        sounds.append(sound)
        feats.append(features(sound))
    pairs = [(i, j) for i in range(len(paths)) for j in range(i + 1, len(paths))]
    matches = []
    for n, (i, j) in enumerate(pairs):
        check()
        progress(0.6 + 0.4 * n / len(pairs), "Matching")
        found = match_pair(sounds[i], sounds[j], feats[i], feats[j])
        if found:
            matches.append(Match(i, j, *found))
    return Plan(media, place(media, matches), matches)


# -- Premiere timeline (Final Cut Pro 7 XML) ------------------------------------

def _url(path: str) -> str:
    p = Path(path).resolve().as_posix()
    if not p.startswith("/"):
        p = "/" + p
    return "file://localhost" + urllib.parse.quote(p, safe="/")


def _from_url(url: str) -> str:
    path = urllib.parse.unquote(urllib.parse.urlparse(url).path)
    return path[1:] if re.match(r"^/[A-Za-z]:", path) else path


def _seconds(node, fallback: float) -> float:
    """Frames per second of a <rate> element."""
    if node is None or not node.findtext("timebase"):
        return fallback
    base = float(node.findtext("timebase"))
    return base * 1000 / 1001 if (node.findtext("ntsc") or "").upper() == "TRUE" else base


def read_sequence(path: str) -> dict:
    """The clips of a sequence exported from Premiere as Final Cut Pro XML."""
    try:
        root = ElementTree.parse(path).getroot()
    except (OSError, ElementTree.ParseError) as exc:
        raise SyncError("That file can't be read as XML.") from exc
    seq = root.find(".//sequence")
    if root.tag != "xmeml" or seq is None:
        raise SyncError("That isn't a Premiere sequence. In Premiere use File, Export, Final Cut Pro XML.")
    files = {}
    for f in root.iter("file"):
        if f.findtext("pathurl"):
            files[f.get("id")] = _from_url(f.findtext("pathurl"))
    fps = _seconds(seq.find("rate"), 25.0)
    cuts, skipped = {}, 0
    for kind in ("video", "audio"):
        for number, track in enumerate(seq.findall(f"media/{kind}/track"), 1):
            for item in track.findall("clipitem"):
                ref = item.find("file")
                source = files.get(ref.get("id")) if ref is not None else None
                if not source:                  # nested sequences, titles, colour mattes
                    skipped += 1
                    continue
                rate = _seconds(item.find("rate"), fps)
                tin, tout = int(item.findtext("in") or 0), int(item.findtext("out") or 0)
                start, end = int(item.findtext("start") or -1), int(item.findtext("end") or -1)
                if start < 0:                   # hidden under a transition
                    start = max(0, end - (tout - tin))
                if tout <= tin:
                    continue
                key = (source, tin, tout, start)
                cut = cuts.setdefault(key, {"path": source, "tin": tin / rate, "tout": tout / rate,
                                            "at": start / fps, "vkey": None, "akey": None})
                slot = "vkey" if kind == "video" else "akey"
                cut[slot] = cut[slot] or f"{kind[0].upper()}{number:02d}"
    if not cuts:
        raise SyncError("That sequence has no video or audio clips in it.")
    size = seq.find("media/video/format/samplecharacteristics")
    return {"name": seq.findtext("name") or Path(path).stem, "fps": fps,
            "width": int(size.findtext("width") or 0) if size is not None else 0,
            "height": int(size.findtext("height") or 0) if size is not None else 0,
            "cuts": sorted(cuts.values(), key=lambda c: c["at"]), "skipped": skipped}


def default_cut(index: int, media: Media) -> Cut:
    """A whole file, on a track shared by files that look like the same device."""
    folder = os.path.dirname(media.path)
    if media.has_video:
        key = f"{folder}|{media.width}x{media.height}"
        return Cut(index, 0.0, media.duration, key, "1|" + key)
    return Cut(index, 0.0, media.duration, None, f"0|{folder}|{media.channels}")


def arrange(plan: Plan, cuts: List[Cut]) -> List[Tuple[Cut, float]]:
    """Where each cut goes once its file has been synced."""
    start = {p.index: p.start for p in plan.placements}
    spots = [(c, start[c.file] + c.tin) for c in cuts]
    first = min((s for _, s in spots), default=0.0)
    return [(c, s - first) for c, s in spots]


def _rate(fps: float) -> Tuple[int, bool]:
    base = int(round(fps)) or 25
    return base, abs(fps - base) > 0.005


def sequence_fps(media: List[Media]) -> float:
    seen = [m.fps for m in media if m.has_video and m.fps]
    return max(set(seen), key=seen.count) if seen else 25.0


def _lanes(items: list) -> List[list]:
    """items: (key, start, end, payload). Same key stays together; overlaps get a new track."""
    lanes: List[Tuple[object, list]] = []
    for key, start, end, payload in sorted(items, key=lambda t: (str(t[0]), t[1])):
        for lane_key, lane in lanes:
            if lane_key == key and lane[-1][1] <= start:
                lane.append((start, end, payload))
                break
        else:
            lanes.append((key, [(start, end, payload)]))
    return [lane for _, lane in lanes]


def to_xml(plan: Plan, name: str = "EdyBuddy sync", cuts: Optional[List[Cut]] = None,
           fps: float = 0.0, size: Tuple[int, int] = (0, 0)) -> str:
    if cuts is None:
        cuts = [default_cut(i, m) for i, m in enumerate(plan.media)]
    fps = fps or sequence_fps(plan.media)
    base, ntsc = _rate(fps)
    real = base * 1000 / 1001 if ntsc else float(base)
    rate = f"<rate><timebase>{base}</timebase><ntsc>{'TRUE' if ntsc else 'FALSE'}</ntsc></rate>"
    frames = lambda s: int(round(s * real))  # noqa: E731
    videos = [m for m in plan.media if m.has_video]
    width, height = size if all(size) else ((videos[0].width, videos[0].height) if videos else (1920, 1080))
    defined: set = set()

    def file_tag(i: int) -> str:
        m = plan.media[i]
        if i in defined:
            return f'<file id="file-{i}"/>'
        defined.add(i)
        video = (f"<video><samplecharacteristics>{rate}<width>{m.width}</width><height>{m.height}</height>"
                 "</samplecharacteristics></video>") if m.has_video else ""
        return (f'<file id="file-{i}"><name>{escape(m.name)}</name><pathurl>{escape(_url(m.path))}</pathurl>{rate}'
                f"<duration>{frames(m.duration)}</duration><media>{video}<audio><samplecharacteristics>"
                f"<depth>16</depth><samplerate>{m.sample_rate}</samplerate></samplecharacteristics>"
                f"<channelcount>{min(2, m.channels)}</channelcount></audio></media></file>")

    by_file = {p.index: p for p in plan.placements}
    recorded = {p.group for p in plan.placements if not plan.media[p.index].has_video and p.matched}
    video_items, audio_items = [], []
    for n, (cut, at) in enumerate(arrange(plan, cuts)):
        start = frames(at)
        end = start + max(1, frames(cut.tout - cut.tin))
        if cut.vkey:
            video_items.append((cut.vkey, start, end, n))
        if cut.akey:
            audio_items.append(((1 if plan.media[cut.file].has_video else 0, cut.akey), start, end, n))
    video_lanes = _lanes(video_items)
    channels_of = [max(1, min(2, plan.media[c.file].channels)) for c in cuts]
    audio_lanes = []                            # (lane, channel number)
    for lane in _lanes(audio_items):
        channels = max(channels_of[n] for _, _, n in lane)
        audio_lanes.extend((lane, c + 1) for c in range(channels))

    ids: Dict[Tuple[str, int, int], Tuple[str, int, int]] = {}   # (kind, cut, channel) -> (id, track, clip)
    for t, lane in enumerate(video_lanes, 1):
        for c, (_, _, n) in enumerate(lane, 1):
            ids[("video", n, 0)] = (f"v-{n}", t, c)
    for t, (lane, channel) in enumerate(audio_lanes, 1):
        clips = [n for _, _, n in lane if channel <= channels_of[n]]
        for c, n in enumerate(clips, 1):
            ids[("audio", n, channel)] = (f"a-{n}-{channel}", t, c)

    def links(cut_number: int) -> str:
        return "".join(
            f"<link><linkclipref>{cid}</linkclipref><mediatype>{kind}</mediatype><trackindex>{track}</trackindex>"
            f"<clipindex>{clip}</clipindex></link>"
            for (kind, n, _), (cid, track, clip) in ids.items() if n == cut_number)

    def clip(cid: str, n: int, start: int, end: int, extra: str, enabled: bool = True) -> str:
        cut = cuts[n]
        m = plan.media[cut.file]
        tin = frames(cut.tin)
        return (f'<clipitem id="{cid}"><name>{escape(m.name)}</name><enabled>{"TRUE" if enabled else "FALSE"}</enabled>'
                f"<duration>{frames(m.duration)}</duration>{rate}<start>{start}</start><end>{end}</end>"
                f"<in>{tin}</in><out>{tin + end - start}</out>{file_tag(cut.file)}{extra}{links(n)}</clipitem>")

    video_tracks = "".join(
        "<track>" + "".join(clip(f"v-{n}", n, s, e, "") for s, e, n in lane) + "</track>"
        for lane in video_lanes)
    audio_tracks = ""
    for lane, channel in audio_lanes:
        body = ""
        for s, e, n in lane:
            if ("audio", n, channel) not in ids:
                continue
            place_ = by_file[cuts[n].file]
            # camera sound is switched off where a proper recording covers it
            enabled = not (plan.media[cuts[n].file].has_video and place_.matched and place_.group in recorded)
            source = f"<sourcetrack><mediatype>audio</mediatype><trackindex>{channel}</trackindex></sourcetrack>"
            body += clip(f"a-{n}-{channel}", n, s, e, source, enabled)
        audio_tracks += f"<track>{body}</track>"
    total = max((e for _, _, e, _ in video_items + audio_items), default=0)
    return ('<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE xmeml>\n<xmeml version="4">'
            f'<sequence id="sequence-1"><name>{escape(name)}</name><duration>{total}</duration>{rate}<media>'
            f"<video><format><samplecharacteristics>{rate}<width>{width}</width><height>{height}</height>"
            f"<pixelaspectratio>square</pixelaspectratio></samplecharacteristics></format>{video_tracks}</video>"
            "<audio><format><samplecharacteristics><depth>16</depth><samplerate>48000</samplerate>"
            f"</samplecharacteristics></format>{audio_tracks}</audio></media></sequence></xmeml>\n")


# -- one sync job, as the app's Sync tab sees it --------------------------------

PEAKS = 600


def peaks(sound) -> List[int]:
    """Loudness outline (0-100) used to draw the waveform."""
    import numpy as np
    count = min(PEAKS, len(sound))
    edges = np.linspace(0, len(sound), count + 1).astype(int)[:-1]
    high = np.maximum.reduceat(np.abs(sound), edges)
    top = float(high.max()) or 1.0
    return [int(v) for v in np.round(100 * high / top)]


class Session:
    """The media on the Sync tab: reading it, syncing it and writing the XML."""

    def __init__(self, ffmpeg: Optional[str]):
        self.ffmpeg = ffmpeg
        self._lock = threading.RLock()
        self._thread: Optional[threading.Thread] = None
        self._reader: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._cache: dict = {}
        self._set_empty()

    def _set_empty(self) -> None:
        self.paths: List[str] = []
        self.bad: Dict[str, str] = {}           # path -> why it can't be used
        self.imported: Optional[dict] = None    # the sequence read from XML
        self._cache.clear()
        self.revision = getattr(self, "revision", 0) + 1
        self._reset()

    def _reset(self) -> None:
        self.plan, self.phase, self.progress, self.message = None, "", 0.0, ""

    @property
    def running(self) -> bool:
        return self.phase == "running"

    # -- choosing media

    def add(self, paths) -> None:
        with self._lock:
            if self.running:
                return
            new = [p for p in paths if p not in self.paths and p.rsplit(".", 1)[-1].lower() in EXTENSIONS]
            if not new:
                return
            self.paths += new
            self.revision += 1
            self._reset()
        self._read_in_background()

    def load_xml(self, path: str) -> None:
        sequence = read_sequence(path)
        with self._lock:
            if self.running:
                return
            self._set_empty()
            self.imported = sequence
            self.paths = list(dict.fromkeys(c["path"] for c in sequence["cuts"]))
            for p in self.paths:
                if not os.path.isfile(p):
                    self.bad[p] = "File not found"
        self._read_in_background()

    def remove(self, index: int) -> None:
        with self._lock:
            if not self.running and 0 <= index < len(self.paths):
                gone = self.paths.pop(index)
                self.bad.pop(gone, None)
                self._cache.pop(gone, None)
                self.revision += 1
                self._reset()

    def clear(self) -> None:
        with self._lock:
            if not self.running:
                self._set_empty()

    def _pending(self) -> Optional[str]:
        return next((p for p in self.paths if p not in self._cache and p not in self.bad), None)

    def _read_in_background(self) -> None:
        with self._lock:
            if self._reader and self._reader.is_alive():
                return
            self._reader = threading.Thread(target=self._read, daemon=True)
            self._reader.start()

    def _read(self) -> None:
        while True:
            with self._lock:
                path = self._pending()
                if path is None:
                    self._reader = None
                    return
            try:
                if not self.ffmpeg:
                    raise SyncError("FFmpeg wasn't found.")
                found = (read_info(self.ffmpeg, path), load_sound(self.ffmpeg, path))
                outline = peaks(found[1])
            except SyncError as exc:
                problem = str(exc).replace(os.path.basename(path), "").strip(" .")
                with self._lock:
                    self.bad[path] = problem[:1].upper() + problem[1:]
                    self.revision += 1
                continue
            except Exception:
                logging.getLogger(__name__).exception("Couldn't read %s", path)
                with self._lock:
                    self.bad[path] = "Couldn't read this file"
                    self.revision += 1
                continue
            with self._lock:
                if path in self.paths:
                    self._cache[path] = found
                    self._cache[path + "\0peaks"] = outline
                    self.revision += 1

    # -- syncing

    def start(self) -> None:
        with self._lock:
            if self.running:
                return
            self._reset()
            self.phase = "running"
            self._stop = threading.Event()
            self._thread = threading.Thread(target=self._run, args=(self._stop,), daemon=True)
            self._thread.start()

    def cancel(self) -> None:
        self._stop.set()

    def wait(self, timeout: float = 60.0) -> None:
        for thread in (self._reader, self._thread):
            if thread:
                thread.join(timeout)

    def _run(self, stop: threading.Event) -> None:
        def progress(fraction: float, note: str) -> None:
            self.progress, self.message = fraction, note

        try:
            while self._reader and self._reader.is_alive():
                progress(0.0, "Reading your files")
                if stop.wait(0.1):
                    raise SyncCancelled()
            usable = [p for p in self.paths if p not in self.bad]
            plan = analyse(self.ffmpeg, usable, progress, stop.is_set, self._cache)
        except SyncCancelled:
            self._reset()
        except SyncError as exc:
            self.phase, self.message = "error", str(exc)
        except Exception:  # keep the tab usable whatever goes wrong
            logging.getLogger(__name__).exception("Sync failed")
            self.phase, self.message = "error", "Something went wrong while syncing these files."
        else:
            self.plan, self.progress = plan, 1.0
            self.revision += 1
            synced = sum(p.matched for p in plan.placements)
            left, skipped = len(usable) - synced, len(self.paths) - len(usable)
            if not synced:
                self.phase = "error"
                self.message = "None of these files share the same sound, so there is nothing to sync."
                return
            self.message = f"Synced {synced} of {len(usable)} files."
            if left:
                self.message += f" {left} had no matching sound (red), placed where nothing else matches."
            if skipped:
                self.message += f" {skipped} couldn't be read and won't be in the XML."
            self.phase = "done"

    # -- what the screen and the XML need

    def _layout(self) -> Tuple[List[Media], List[Cut]]:
        """Readable files and their pieces; ``Cut.file`` indexes the returned list."""
        media = [self._cache[p][0] for p in self.paths if p in self._cache]
        index = {m.path: i for i, m in enumerate(media)}
        cuts, used = [], set()
        for c in (self.imported or {}).get("cuts", []):
            i = index.get(c["path"])
            if i is not None:
                used.add(i)
                cuts.append(Cut(i, c["tin"], min(c["tout"], media[i].duration), c["vkey"], c["akey"], c["at"]))
        cuts += [default_cut(i, m) for i, m in enumerate(media) if i not in used]
        return media, cuts

    def state(self, revision: int = -1) -> dict:
        with self._lock:
            out = {"phase": self.phase, "progress": self.progress, "message": self.message,
                   "revision": self.revision, "reading": self._pending() is not None,
                   "files": len(self.paths), "sequence": (self.imported or {}).get("name", "")}
            if revision == self.revision:
                return out                      # nothing on the timeline changed
            media, cuts = self._layout()
            out.update(_timeline(self.paths, media, cuts, self.plan))
            out["problems"] = [{"file": i, "name": os.path.basename(p), "detail": self.bad[p]}
                               for i, p in enumerate(self.paths) if p in self.bad]
            for clip in out["clips"]:
                path = media[clip.pop("media")].path
                clip["file"] = self.paths.index(path)
                clip["peaks"] = self._cache.get(path + "\0peaks", [])
            return out

    def save_xml(self, target: str) -> str:
        if not self.plan:
            raise SyncError("Sync the files first.")
        if not target.lower().endswith(".xml"):
            target += ".xml"
        media, cuts = self._layout()
        if [m.path for m in media] != [m.path for m in self.plan.media]:
            raise SyncError("The files changed. Sync them again first.")
        seq = self.imported or {}
        name = f"{seq['name']} (synced)" if seq else Path(target).stem
        try:
            Path(target).write_text(to_xml(self.plan, name, cuts, seq.get("fps", 0.0),
                                           (seq.get("width", 0), seq.get("height", 0))), encoding="utf-8")
        except OSError as exc:
            raise SyncError("Couldn't save the XML file there. Choose a different folder.") from exc
        return target


def _timeline(paths: List[str], media: List[Media], cuts: List[Cut], plan: Optional[Plan]) -> dict:
    """Rows (one per camera or recorder) and clip boxes for the screen, in seconds."""
    if plan and [m.path for m in plan.media] != [m.path for m in media]:
        plan = None
    if plan:
        spots = arrange(plan, cuts)
        matched = {p.index: p for p in plan.placements}
    else:                                       # before syncing: as imported, or one after another
        ends: Dict[str, float] = {}
        spots = []
        for c in cuts:
            key = c.vkey or c.akey
            at = c.at if c.at is not None else ends.get(key, 0.0)
            ends[key] = at + (c.tout - c.tin) + 1.0
            spots.append((c, at))
        matched = {}
    # one row per camera or recorder, and another wherever its clips would overlap
    lanes = _lanes([((0 if c.vkey else 1, str(c.vkey or c.akey)), at, at + c.tout - c.tin - 0.001, n)
                    for n, (c, at) in enumerate(spots)])
    rows, row_of, cameras, recorders = [], {}, 0, 0
    for number, lane in enumerate(lanes):
        first = cuts[lane[0][2]]
        if first.vkey:
            cameras += 1
        else:
            recorders += 1
        rows.append({"name": f"Camera {cameras}" if first.vkey else f"Audio {recorders}",
                     "note": os.path.basename(os.path.dirname(media[first.file].path)), "video": bool(first.vkey)})
        row_of.update({n: number for _, _, n in lane})
    clips = []
    for n, (c, at) in enumerate(spots):
        p = matched.get(c.file)
        clips.append({"row": row_of[n], "media": c.file, "name": media[c.file].name,
                      "start": at, "length": c.tout - c.tin,
                      "from": c.tin / media[c.file].duration, "to": c.tout / media[c.file].duration,
                      "state": "" if p is None else "synced" if p.matched else "lost",
                      "drift": p.drift if p and p.matched else 0.0})
    return {"rows": rows, "clips": clips}
