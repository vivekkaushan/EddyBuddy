"""Auto sync: line up camera clips and audio recordings by what they sound like.

Every file's sound is reduced to "where do new sounds start" in a few frequency
bands, which survives different microphones and levels. Pairs of files are
cross-correlated on that, the best match is refined on the raw waveform, and the
matches are chained into one timeline. Nothing leaves the computer.
"""

from __future__ import annotations

import copy
import logging
import os
import re
import subprocess
import tempfile
import threading
import time
import urllib.parse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, as_completed, wait
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple
from xml.etree import ElementTree
from xml.sax.saxutils import escape

from . import multicam, premiere, splitscreen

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

WORKERS = max(1, min(4, os.cpu_count() or 1))   # files read, or pairs matched, at once

_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0)

PROGRAM = "\uffffMulticam"      # the track key of the finished multicam edit: sorts above every camera


EXTENSIONS = ("mp4", "mov", "m4v", "mkv", "avi", "mts", "m2ts", "mxf", "webm",
              "wav", "mp3", "m4a", "aac", "flac", "ogg", "opus", "aif", "aiff")
AUDIO_EXTENSIONS = EXTENSIONS[9:]


UNDO_STEPS = 30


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
    motion: Optional[tuple] = None  # split screen: (scale, move, crop)


@dataclass
class Plan:
    media: List[Media]
    placements: List[Placement]
    matches: List[Match] = field(default_factory=list)


# -- reading files --------------------------------------------------------------

# folders that camera cards create: they say nothing about which camera it was
_CARD_FOLDERS = {"clip", "m4root", "private", "dcim", "stream", "avchd", "bdmv", "contents", "xdroot",
                 "video", "videos"}
_PROXY_FOLDERS = {"proxy", "proxies", "thmbnl"}     # small copies of the same clips


def camera_folder(path: str) -> str:
    """The folder that names the camera or recorder: "Chip 01" for Chip 01/DCIM/100MSDCF/a.mp4."""
    folder = os.path.dirname(path)
    while os.path.dirname(folder) != folder:
        name = os.path.basename(folder)
        if name.lower() not in _CARD_FOLDERS and not re.match(r"(?i)^\d{3}[_a-z0-9]{2,5}$", name):
            break
        folder = os.path.dirname(folder)
    return folder


def _natural(text: str) -> list:
    """Sort "Chip 2" before "Chip 10"."""
    return [(1, int(part), "") if part.isdigit() else (0, 0, part.lower()) for part in re.split(r"(\d+)", text)]


def _lane_names(lanes: List[tuple]) -> List[str]:
    """"Cam 01", "Audio 01"... for (key, is_video) lanes.

    A camera keeps its number if it needs a second lane ("Cam 01 b"); sound lanes are simply counted.
    """
    names, numbers, seen, counts = [], {}, {}, {True: 0, False: 0}
    for key, video in lanes:
        if str(key).startswith(PROGRAM):
            names.append("Multicam" if key == PROGRAM else f"Split screen {key[len(PROGRAM):]}")
            continue
        if (key, video) not in numbers or not video:
            counts[video] += 1
            numbers[key, video] = counts[video]
        seen[key, video] = seen.get((key, video), 0) + 1 if video else 1
        extra = "" if seen[key, video] == 1 else " " + chr(ord("a") + seen[key, video] - 1)
        names.append(f"{'Cam' if video else 'Audio'} {numbers[key, video]:02d}{extra}")
    return names

def gather(paths) -> List[str]:
    """The media files in ``paths``: folders are searched, hidden files are left out."""
    def wanted(name: str) -> bool:
        # "._name" files are the macOS leftovers found on camera cards and external drives
        return not name.startswith(".") and name.rsplit(".", 1)[-1].lower() in EXTENSIONS

    found: List[str] = []
    for path in paths:
        path = os.path.normpath(path)
        if os.path.isdir(path):
            for folder, folders, names in os.walk(path):
                m4root = os.path.basename(folder).lower() == "m4root"      # Sony keeps proxies in SUB
                folders[:] = sorted((f for f in folders if not f.startswith(".") and f.lower() not in _PROXY_FOLDERS
                                     and not (m4root and f.lower() == "sub")), key=_natural)
                found += [os.path.join(folder, n) for n in sorted(names, key=_natural) if wanted(n)]
        elif wanted(os.path.basename(path)):
            found.append(path)
    return list(dict.fromkeys(found))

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
    # a song's cover picture shows up as video: go by the file type as well
    has_video = bool(info.vcodec) and path.rsplit(".", 1)[-1].lower() not in AUDIO_EXTENSIONS
    media = Media(path=path, duration=info.duration, has_video=has_video, fps=info.fps,
                  width=info.width, height=info.height)
    audio = re.search(r"Stream #.*?Audio:.*?(\d+) Hz, ([^,\n]+)", out)
    if audio:
        media.sample_rate = int(audio[1])
        layout = audio[2].strip()
        count = re.match(r"(\d+) channels", layout)
        media.channels = int(count[1]) if count else 1 if layout.startswith("mono") else 2
    return media


def load_sound(ffmpeg: str, path: str, on_progress: Optional[Callable[[float], None]] = None):
    import numpy as np
    # -vn before -i: don't even read the picture, which is nearly all of a 4K or 8K file
    cmd = [ffmpeg, "-v", "error", "-vn", "-sn", "-dn", "-i", path, "-map", "0:a:0", "-ac", "1", "-ar", str(RATE),
           # keep the sound on the same clock as the picture if it starts late
           "-af", "aresample=async=1:first_pts=0", "-f", "f32le", "-"]
    name = os.path.basename(path)
    chunks, got = [], 0
    with tempfile.TemporaryFile() as errors:
        try:
            process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=errors, creationflags=_FLAGS)
        except (OSError, subprocess.SubprocessError) as exc:
            raise SyncError(f"Couldn't read the sound of {name}.") from exc
        timer = threading.Timer(1800, process.kill)
        timer.start()
        try:
            while True:
                block = process.stdout.read1(65536)
                if not block:
                    break
                chunks.append(block)
                got += len(block)
                if on_progress:
                    on_progress(got / (4 * RATE))       # seconds of sound so far
            process.wait()
        finally:
            timer.cancel()
            if process.poll() is None:
                process.kill()
                process.wait()
            process.stdout.close()
    data = b"".join(chunks)
    if process.returncode or len(data) < 4 * WIN:
        raise SyncError(f"Couldn't read the sound of {name}.")
    return np.frombuffer(data, dtype=np.float32)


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


def _fft_size(n: int) -> int:
    """The smallest length of at least ``n`` with only 2, 3 and 5 as factors: quick to transform."""
    best = 1 << max(0, n - 1).bit_length()
    five = 1
    while five < best:
        three = five
        while three < best:
            size = three
            while size < n:
                size *= 2
            best = min(best, size)
            three *= 3
        five *= 5
    return best


def spectrum(feats, size: int):
    import numpy as np
    return np.fft.rfft(feats, size, axis=0)


def find_offset(a, b, transform: Callable = None) -> Optional[Tuple[float, float]]:
    """(seconds b starts after a, score), or None when they don't clearly match."""
    import numpy as np
    need = int(min(MIN_OVERLAP * FPS, 0.8 * min(len(a), len(b))))
    if need < 50:
        return None
    size = _fft_size(len(a) + len(b))
    transform = transform or spectrum
    spec = transform(a, size) * np.conj(transform(b, size))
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


def match_pair(sa, sb, fa, fb, transform: Callable = None) -> Optional[Tuple[float, float, float]]:
    """(offset, score, drift) of sound b against sound a."""
    found = find_offset(fa, fb, transform)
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

    def read(path):
        check()
        if path not in cache:
            cache[path] = (read_info(ffmpeg, path), load_sound(ffmpeg, path))
        key = path + "\0features"
        if key not in cache:
            cache[key] = features(cache[path][1])
        return cache[path] + (cache[key],)

    with ThreadPoolExecutor(WORKERS) as pool:
        jobs = [pool.submit(read, path) for path in paths]
        for n, job in enumerate(as_completed(jobs)):
            job.result()
            progress(0.6 * (n + 1) / len(paths), "Listening to your files")
        media, sounds, feats = (list(column) for column in zip(*(job.result() for job in jobs)))

        # A recording is used in many pairs, so its transform is kept; clips are done on the fly.
        kept = {id(f) for f, m in zip(feats, media) if not m.has_video}
        transforms: dict = {}

        def transform(f, size):
            if id(f) not in kept:
                return spectrum(f, size)
            if (id(f), size) not in transforms:
                transforms[id(f), size] = spectrum(f, size)
            return transforms[id(f), size]

        group = list(range(len(paths)))

        def root(i):
            while group[i] != i:
                group[i] = group[group[i]]
                i = group[i]
            return i

        def match(pair):
            i, j = pair
            check()
            return pair, match_pair(sounds[i], sounds[j], feats[i], feats[j], transform)

        pairs = [(i, j) for i in range(len(paths)) for j in range(i + 1, len(paths))]
        # everything against the recordings first: that usually connects every clip
        first = [(i, j) for i, j in pairs if not (media[i].has_video and media[j].has_video)]
        rest = [(i, j) for i, j in pairs if media[i].has_video and media[j].has_video]
        matches, done = [], 0
        for stage in (first, rest):
            waiting = list(stage)
            while waiting:
                check()
                if stage is rest:       # already on the same timeline: nothing to learn
                    before = len(waiting)
                    waiting = [(i, j) for i, j in waiting if root(i) != root(j)]
                    done += before - len(waiting)
                batch, waiting = waiting[:WORKERS], waiting[WORKERS:]
                for (i, j), found in pool.map(match, batch):
                    done += 1
                    if found:
                        matches.append(Match(i, j, *found))
                        group[root(i)] = root(j)
                progress(0.6 + 0.4 * done / len(pairs), "Matching")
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
    """A whole file, on a track shared by the files of its camera or recorder folder."""
    folder = camera_folder(media.path)
    if media.has_video:
        key = folder
        return Cut(index, 0.0, media.duration, key, "1|" + key)
    return Cut(index, 0.0, media.duration, None, f"0|{folder}|{media.channels}")


def arrange(plan: Plan, cuts: List[Cut]) -> List[Tuple[Cut, float]]:
    """Where each cut goes once its file has been synced."""
    start = {p.index: p.start for p in plan.placements if p.matched}
    before = _spots(cuts, None)                 # files that found no match stay where they were
    synced = [start[c.file] + c.tin for c, _ in before if c.file in start]
    first = min(synced, default=0.0)
    return [(c, start[c.file] + c.tin - first if c.file in start else at) for c, at in before]


def _rate(fps: float) -> Tuple[int, bool]:
    base = int(round(fps)) or 25
    return base, abs(fps - base) > 0.005


def sequence_fps(media: List[Media]) -> float:
    seen = [m.fps for m in media if m.has_video and m.fps]
    return max(set(seen), key=seen.count) if seen else 25.0


def _lanes(items: list) -> List[list]:
    """items: (key, start, end, payload). Same key stays together; overlaps get a new track."""
    lanes: List[Tuple[object, list]] = []
    for key, start, end, payload in sorted(items, key=lambda t: (_natural(str(t[0])), t[1])):
        for lane_key, lane in lanes:
            if lane_key == key and lane[-1][1] <= start:
                lane.append((start, end, payload))
                break
        else:
            lanes.append((key, [(start, end, payload)]))
    return [lane for _, lane in lanes]


def to_xml(plan: Plan, name: str = "EdyBuddy sync", cuts: Optional[List[Cut]] = None,
           fps: float = 0.0, size: Tuple[int, int] = (0, 0), overlays: Optional[list] = None) -> str:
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
    # Premiere writes each stereo track as a pair of XML tracks, one per channel. Without that
    # pairing it brings a stereo recording back as two separate mono clips.
    audio_lanes = [(lane, channel) for lane in _lanes(audio_items) for channel in (1, 2)]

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

    def clip(cid: str, n: int, start: int, end: int, extra: str, enabled: bool = True,
             channel_type: str = "") -> str:
        cut = cuts[n]
        m = plan.media[cut.file]
        tin = frames(cut.tin)
        kind = f' premiereChannelType="{channel_type}"' if channel_type else ""
        # one master clip per file, so the Project panel lists each file once
        return (f'<clipitem id="{cid}"{kind}><masterclipid>masterclip-{cut.file}</masterclipid>'
                f'<name>{escape(m.name)}</name><enabled>{"TRUE" if enabled else "FALSE"}</enabled>'
                f"<duration>{frames(m.duration)}</duration>{rate}<start>{start}</start><end>{end}</end>"
                f"<in>{tin}</in><out>{tin + end - start}</out>{file_tag(cut.file)}{extra}{links(n)}</clipitem>")

    video_names = _lane_names([(cuts[lane[0][2]].vkey, True) for lane in video_lanes])
    camera_of = {cuts[lane[0][2]].akey: title for title, lane in zip(video_names, video_lanes)}
    sound_names, recorders = [], 0
    for lane, channel in audio_lanes:
        if channel == 1:
            cut = cuts[lane[0][2]]
            if plan.media[cut.file].has_video:
                sound_names.append(camera_of.get(cut.akey, "Camera").split(" b")[0] + " sound")
            else:
                recorders += 1
                sound_names.append(f"Audio {recorders:02d}")
    video_tracks = "".join(
        f'<track MZ.TrackName="{title}">' + "".join(clip(f"v-{n}", n, s, e, splitscreen.filters(width, cuts[n].motion) if cuts[n].motion else "")
                                                  for s, e, n in lane) + "</track>"
        for title, lane in zip(video_names, video_lanes))
    # still pictures on top of everything: (path, start, end) in seconds
    stills = ""
    for k, (path, begin, finish) in enumerate(overlays or []):
        start, end = frames(begin), max(frames(begin) + 1, frames(finish))
        known = next((j for j, other in enumerate(overlays[:k]) if other[0] == path), None)
        tag = f'<file id="still-{known}"/>' if known is not None else (
            f'<file id="still-{k}"><name>{escape(os.path.basename(path))}</name><pathurl>{escape(_url(path))}</pathurl>{rate}'
            f"<media><video><samplecharacteristics><width>{width}</width><height>{height}</height>"
            "</samplecharacteristics></video></media></file>")
        stills += (f'<clipitem id="s-{k}"><name>{escape(os.path.basename(path))}</name><enabled>TRUE</enabled>'
                   f"<duration>{frames(3600)}</duration>{rate}<start>{start}</start><end>{end}</end>"
                   f"<in>0</in><out>{end - start}</out><alphatype>straight</alphatype>{tag}</clipitem>")
    if stills:
        video_tracks += f'<track MZ.TrackName="Split screen frame">{stills}</track>'
    audio_tracks = ""
    for position, (lane, channel) in enumerate(audio_lanes):
        title = sound_names[position // 2]
        body = ""
        for s, e, n in lane:
            if ("audio", n, channel) not in ids:
                continue
            place_ = by_file[cuts[n].file]
            # camera sound is switched off where a proper recording covers it
            enabled = not (plan.media[cuts[n].file].has_video and place_.matched and place_.group in recorded)
            source = f"<sourcetrack><mediatype>audio</mediatype><trackindex>{channel}</trackindex></sourcetrack>"
            body += clip(f"a-{n}-{channel}", n, s, e, source, enabled, "stereo" if channels_of[n] == 2 else "mono")
        audio_tracks += (f'<track currentExplodedTrackIndex="{channel - 1}" totalExplodedTrackCount="2" '
                         f'premiereTrackType="Stereo" MZ.TrackName="{title}">{body}<outputchannelindex>{channel}</outputchannelindex></track>')
    outputs = "".join(f"<group><index>{c}</index><numchannels>1</numchannels><downmix>0</downmix>"
                      f"<channel><index>{c}</index></channel></group>" for c in (1, 2))
    total = max((e for _, _, e, _ in video_items + audio_items), default=0)
    return ('<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE xmeml>\n<xmeml version="4">'
            f'<sequence id="sequence-1"><name>{escape(name)}</name><duration>{total}</duration>{rate}<media>'
            f"<video><format><samplecharacteristics>{rate}<width>{width}</width><height>{height}</height>"
            f"<pixelaspectratio>square</pixelaspectratio></samplecharacteristics></format>{video_tracks}</video>"
            "<audio><numOutputChannels>2</numOutputChannels>"
            "<format><samplecharacteristics><depth>16</depth><samplerate>48000</samplerate>"
            f"</samplecharacteristics></format><outputs>{outputs}</outputs>{audio_tracks}</audio>"
            "</media></sequence></xmeml>\n")


# -- one sync job, as the app's Sync tab sees it --------------------------------

PEAKS = 600


def peaks(sound) -> List[int]:
    """Loudness outline (0-100) used to draw the waveform."""
    import numpy as np
    # more points for long files, so the waveform still shows detail when zoomed in
    count = min(max(PEAKS, min(6000, int(len(sound) / RATE * 4))), len(sound))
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
        self._undo: list = []
        self._redo: list = []
        self._set_empty()

    # -- undo

    def _snapshot(self) -> dict:
        return {"paths": list(self.paths), "bad": dict(self.bad), "imported": self.imported,
                "info": dict(self._info), "cache": dict(self._cache), "done": dict(self._done),
                "plan": self.plan, "phase": "" if self.phase == "running" else self.phase,
                "message": self.message, "progress": self.progress, "edit": copy.deepcopy(self.edit)}

    def _remember(self, before: Optional[dict] = None) -> None:
        """Keep how things were, so the last change can be undone."""
        self._undo.append(before or self._snapshot())
        del self._undo[:-UNDO_STEPS]
        self._redo.clear()

    def _restore(self, snap: dict) -> None:
        self.paths, self.bad = list(snap["paths"]), dict(snap["bad"])
        self.imported = snap["imported"]
        self._info = {**snap["info"], **self._info}
        self._cache.update({k: v for k, v in snap["cache"].items() if k not in self._cache})
        self._done = {**snap["done"], **self._done}
        self.plan, self.phase, self.eta = snap["plan"], snap["phase"], None
        self.message, self.progress = snap["message"], snap["progress"]
        self.edit = copy.deepcopy(snap["edit"])
        self.revision += 1

    def _step(self, source: list, target: list) -> bool:
        with self._lock:
            if self.running or not source:
                return False
            target.append(self._snapshot())
            self._restore(source.pop())
        self._read_in_background()
        return True

    def undo(self) -> bool:
        return self._step(self._undo, self._redo)

    def redo(self) -> bool:
        return self._step(self._redo, self._undo)

    def _set_empty(self) -> None:
        self.paths: List[str] = []
        self.bad: Dict[str, str] = {}           # path -> why it can't be used
        self.imported: Optional[dict] = None    # the sequence read from XML
        self._cache.clear()
        self._info: Dict[str, Media] = {}       # known at once, before the sound is read
        self._done: Dict[str, float] = {}       # path -> part of its sound read so far
        self._began, self._worked = 0.0, 0.0    # for the time estimate
        self.revision = getattr(self, "revision", 0) + 1
        self._reset()

    def _reset(self) -> None:
        self.plan, self.phase, self.progress, self.message = None, "", 0.0, ""
        self.eta: Optional[float] = None
        self.edit: Optional[dict] = None        # the multicam edit made from this sync

    @property
    def running(self) -> bool:
        return self.phase == "running"

    # -- choosing media

    def add(self, paths) -> None:
        with self._lock:
            if self.running:
                return
            new = [p for p in gather(paths) if p not in self.paths]
            if not new:
                return
            self._remember()
            self.paths += new
            self.revision += 1
            self._reset()
        self._read_in_background()

    def load_xml(self, path: str) -> None:
        sequence = read_sequence(path)
        with self._lock:
            if self.running:
                return
            self._remember()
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
                self._remember()
                gone = self.paths.pop(index)
                self.bad.pop(gone, None)
                self._info.pop(gone, None)
                self._done.pop(gone, None)
                for key in (gone, gone + "\0peaks", gone + "\0features", gone + "\0level"):
                    self._cache.pop(key, None)
                self.revision += 1
                self._reset()

    def clear(self) -> None:
        with self._lock:
            if not self.running and self.paths:
                self._remember()
                self._set_empty()

    def _pending(self) -> Optional[str]:
        return next((p for p in self.paths if p not in self._cache and p not in self.bad), None)

    def _read_in_background(self) -> None:
        with self._lock:
            if self._reader and self._reader.is_alive():
                return
            self._began, self._worked = time.monotonic(), 0.0
            self._reader = threading.Thread(target=self._read, daemon=True)
            self._reader.start()

    def _read(self) -> None:
        """First every file's details, so the clips show at once; then their sound, a few at a time."""
        running: dict = {}
        with ThreadPoolExecutor(WORKERS) as quick, ThreadPoolExecutor(WORKERS) as slow:
            while True:
                with self._lock:
                    unknown = [p for p in self.paths if p not in self._info and p not in self.bad]
                if unknown:
                    list(quick.map(self._probe, unknown))
                    with self._lock:
                        self.revision += 1
                    continue
                with self._lock:
                    waiting = [p for p in self.paths if p in self._info and p not in self._cache
                               and p not in self.bad and p not in running]
                    if not waiting and not running:
                        self._reader = None
                        return
                for path in waiting[:WORKERS - len(running)]:
                    running[path] = slow.submit(self._read_one, path)
                finished = wait(running.values(), timeout=0.2, return_when=FIRST_COMPLETED).done
                for path in [p for p, job in running.items() if job in finished]:
                    running.pop(path).result()

    def _refuse(self, path: str, problem: str) -> None:
        with self._lock:
            self.bad[path] = problem[:1].upper() + problem[1:]
            self.revision += 1

    def _probe(self, path: str) -> None:
        try:
            if not self.ffmpeg:
                raise SyncError("FFmpeg wasn't found.")
            media = read_info(self.ffmpeg, path)
        except SyncError as exc:
            self._refuse(path, str(exc).replace(os.path.basename(path), "").strip(" ."))
        except Exception:
            logging.getLogger(__name__).exception("Couldn't read %s", path)
            self._refuse(path, "Couldn't read this file")
        else:
            with self._lock:
                if path in self.paths:
                    self._info[path] = media

    def _read_one(self, path: str) -> None:
        with self._lock:
            media = self._info.get(path)
        if media is None:
            return

        def read_so_far(seconds: float) -> None:
            with self._lock:
                if path not in self._info:          # removed meanwhile: stop reading it
                    raise SyncCancelled()
                part = min(0.99, seconds / media.duration)
                self._worked += max(0.0, part - self._done.get(path, 0.0)) * media.duration
                self._done[path] = part

        try:
            sound = load_sound(self.ffmpeg, path, read_so_far)
            outline, feats = peaks(sound), features(sound)
        except SyncCancelled:
            return
        except SyncError as exc:
            self._refuse(path, str(exc).replace(os.path.basename(path), "").strip(" ."))
            return
        except Exception:
            logging.getLogger(__name__).exception("Couldn't read %s", path)
            self._refuse(path, "Couldn't read this file")
            return
        with self._lock:
            if path in self._info:
                self._cache[path] = (media, sound)
                self._cache[path + "\0peaks"] = outline
                self._cache[path + "\0features"] = feats
                self.revision += 1

    def _reading_status(self) -> dict:
        """How far reading has got: per file, overall, and the seconds it still needs."""
        loading, total, done = {}, 0.0, 0.0
        for i, p in enumerate(self.paths):
            if p in self.bad:
                continue
            part = 1.0 if p in self._cache else self._done.get(p, 0.0)
            if p not in self._cache:
                loading[i] = round(part, 3)
            seconds = self._info[p].duration if p in self._info else 0.0
            total += seconds
            done += part * seconds
        elapsed = time.monotonic() - self._began
        eta = None
        if loading and elapsed > 1.5 and self._worked > 0:
            eta = (total - done) * elapsed / self._worked
        return {"loading": loading, "percent": done / total if total else 0.0, "eta": eta}

    # -- syncing

    def start(self) -> None:
        with self._lock:
            if self.running:
                return
            self._before_sync = self._snapshot()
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
        matching: list = []

        def progress(fraction: float, note: str) -> None:
            self.progress, self.message = fraction, note
            if note != "Matching":
                return
            if not matching:
                matching[:] = [time.monotonic(), fraction]
            else:
                elapsed, gained = time.monotonic() - matching[0], fraction - matching[1]
                if elapsed > 1.5 and gained > 0:
                    self.eta = elapsed * (1 - fraction) / gained

        try:
            while self._reader and self._reader.is_alive():
                status = self._reading_status()
                self.progress, self.message, self.eta = status["percent"], "Reading your files", status["eta"]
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
            with self._lock:
                self._remember(self._before_sync)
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
        media = [self._info[p] for p in self.paths if p in self._info and p not in self.bad]
        index = {m.path: i for i, m in enumerate(media)}
        cuts, used = [], set()
        for c in (self.imported or {}).get("cuts", []):
            i = index.get(c["path"])
            if i is not None:
                used.add(i)
                cuts.append(Cut(i, c["tin"], min(c["tout"], media[i].duration), c["vkey"], c["akey"], c["at"]))
        loose = [default_cut(i, m) for i, m in enumerate(media) if i not in used]
        folders = {camera_folder(m.path) for m in media if m.has_video}
        if len(folders) == 1:       # everything in one folder: tell cameras apart by picture size
            for c in loose:
                if c.vkey:
                    c.vkey += f"|{media[c.file].width}x{media[c.file].height}"
                    c.akey = "1|" + c.vkey
        cuts += loose
        return media, cuts

    def state(self, revision: int = -1) -> dict:
        with self._lock:
            out = {"phase": self.phase, "progress": self.progress, "message": self.message,
                   "revision": self.revision, "reading": self._pending() is not None,
                   "undo": bool(self._undo) and not self.running, "redo": bool(self._redo) and not self.running,
                   "files": len(self.paths), "sequence": (self.imported or {}).get("name", ""),
                   "read": sum(p in self._cache or p in self.bad for p in self.paths), "eta": self.eta}
            if out["reading"] and not self.running:
                out.update(self._reading_status())
            else:
                out["loading"] = {}
            if revision == self.revision:
                return out                      # nothing on the timeline changed
            media, cuts = self._layout()
            out.update(_timeline(self.paths, media, cuts, self.plan))
            out["cameras"] = len(self._cameras()[1]) if self.phase == "done" else 0
            out["problems"] = [{"file": i, "name": os.path.basename(p), "detail": self.bad[p]}
                               for i, p in enumerate(self.paths) if p in self.bad]
            for clip in out["clips"]:
                path = media[clip.pop("media")].path
                clip["file"] = self.paths.index(path)
                clip["peaks"] = self._cache.get(path + "\0peaks", [])
            return out

    # -- playing it back

    def _placed(self) -> Tuple[List[Media], List[Tuple[Cut, float]]]:
        media, cuts = self._layout()
        plan = self.plan if self.plan and [m.path for m in self.plan.media] == [m.path for m in media] else None
        return media, _spots(cuts, plan)

    def preview_audio(self, at: float, seconds: float = 15.0, program: bool = False) -> bytes:
        """A stereo WAV of the timeline from ``at``.

        Normally recordings are on the left and camera sound on the right: files that are in sync sound
        like one, files that aren't are heard as an echo. With ``program`` it is the sound of the
        multicam edit: the recordings, or the camera on screen when there are none.
        """
        import io
        import wave
        import numpy as np
        with self._lock:
            media, spots = self._placed()
            sounds = {i: self._cache[m.path][1] for i, m in enumerate(media) if m.path in self._cache}
            _, cameras = self._cameras() if program else (media, [])
            shots = (self.edit or {}).get("shots", [])
        mix = np.zeros((max(1, int(seconds * RATE)), 2), dtype=np.float32)
        recorded = any(not m.has_video for m in media)
        both = program or len({m.has_video for m in media}) < 2       # only one kind: play it in both ears
        for cut, start in spots:
            end = start + cut.tout - cut.tin
            ranges = [(max(at, start), min(at + seconds, end))]
            if program:
                if recorded == media[cut.file].has_video:
                    continue                    # recordings carry the edit; with none, the cameras do
                if not recorded:
                    names = {id(c): name for name, clips in cameras for c, _, _ in clips}
                    live = [s for s in shots if cameras and names.get(id(cut)) == cameras[s["cam"]][0]]
                    ranges = [(max(lo, s["start"]), min(hi, s["end"])) for lo, hi in ranges for s in live]
            if not cut.akey or cut.file not in sounds:
                continue
            for lo, hi in ranges:
                if hi <= lo:
                    continue
                sound = sounds[cut.file]
                key = media[cut.file].path + "\0level"
                if key not in self._cache:          # bring every file to a similar loudness
                    self._cache[key] = min(20.0, 0.1 / (float(np.sqrt(np.mean(np.square(sound)))) + 1e-6))
                src = int((cut.tin + lo - start) * RATE)
                out = int((lo - at) * RATE)
                n = min(int((hi - lo) * RATE), len(sound) - src, len(mix) - out)
                if n <= 0:
                    continue
                side = slice(None) if both else (slice(1, 2) if media[cut.file].has_video else slice(0, 1))
                mix[out:out + n, side] += (sound[src:src + n] * self._cache[key])[:, None]
        data = io.BytesIO()
        with wave.open(data, "wb") as wav:
            wav.setnchannels(2)
            wav.setsampwidth(2)
            wav.setframerate(RATE)
            wav.writeframes((np.clip(mix, -1, 1) * 32767).astype("<i2").tobytes())
        return data.getvalue()

    def preview_frames(self, at: float) -> List[dict]:
        """A small picture from every camera that is running at ``at`` seconds (four at most)."""
        with self._lock:
            media, spots = self._placed()
            showing = [(media[c.file], c.tin + at - start) for c, start in spots
                       if c.vkey and media[c.file].has_video and start <= at < start + c.tout - c.tin][:4]
        if not showing:
            return []

        with ThreadPoolExecutor(WORKERS) as pool:
            return [{"name": m.name, "image": image}
                    for (m, _), image in zip(showing, pool.map(lambda item: self._still(*item), showing))]

    def preview_clips(self, multicam_view: bool = False) -> List[dict]:
        """Every video piece on the timeline (or of the multicam cameras), for the player."""
        with self._lock:
            if multicam_view:
                return [{"cam": n, "name": name, "path": m.path, "start": at, "length": cut.tout - cut.tin,
                         "tin": cut.tin}
                        for n, (name, clips) in enumerate(self._cameras()[1]) for cut, at, m in clips]
            media, spots = self._placed()
            return [{"cam": -1, "name": media[c.file].name, "path": media[c.file].path, "start": start,
                     "length": c.tout - c.tin, "tin": c.tin}
                    for c, start in spots if c.vkey and media[c.file].has_video]

    def _still(self, m: Media, t: float, width: int = 320) -> bytes:
        cmd = [self.ffmpeg, "-v", "error", "-nostdin", "-ss", f"{max(0.0, t):.3f}", "-an", "-sn", "-dn", "-i", m.path,
               "-frames:v", "1", "-vf", f"scale={width}:-2", "-q:v", "6", "-f", "image2pipe", "-c:v", "mjpeg", "-"]
        try:
            return subprocess.run(cmd, capture_output=True, timeout=60, creationflags=_FLAGS).stdout
        except (OSError, subprocess.SubprocessError):
            return b""

    # -- multicam

    def _cameras(self) -> Tuple[List[Media], List[Tuple[str, list]]]:
        """The synced cameras, "Cam 01"... each with its clips as (cut, position on the timeline, media)."""
        media, cuts = self._layout()
        plan = self.plan
        if not plan or [m.path for m in plan.media] != [m.path for m in media]:
            return media, []
        matched = {p.index for p in plan.placements if p.matched}
        groups: Dict[str, list] = {}
        for cut, at in arrange(plan, cuts):
            m = media[cut.file]
            if cut.vkey and m.has_video and cut.file in matched and m.path in self._cache:
                groups.setdefault(cut.vkey, []).append((cut, at, m))
        keys = sorted(groups, key=lambda k: _natural(str(k)))
        cameras = [(f"Cam {n:02d}", groups[k]) for n, k in enumerate(keys, 1)]
        return media, cameras if len(cameras) >= 2 else []

    def multicam_edit(self, style: str = "speaker", pace: float = 0.5, wide: str = "") -> dict:
        """Choose which camera to show when. ``wide`` is the name of a camera used when nobody talks."""
        with self._lock:
            media, cameras = self._cameras()
            if not cameras:
                raise SyncError("Multicam needs at least two cameras that were synced.")
            fps = (self.imported or {}).get("fps") or sequence_fps(media)
            built = [multicam.Camera(name, [multicam.Piece(at, cut.tin, cut.tout - cut.tin, self._cache[m.path][1])
                                            for cut, at, m in clips]) for name, clips in cameras]
            names = [name for name, _ in cameras]
        style = style if style in multicam.STYLES else "speaker"
        shots = multicam.edit(built, RATE, fps, style, float(pace), names.index(wide) if wide in names else None)
        with self._lock:
            made = {"style": style, "pace": float(pace), "wide": wide if wide in names else "",
                    "splits": (self.edit or {}).get("splits", []),
                    "shots": [{"start": s.start, "end": s.end, "cam": s.camera} for s in shots]}
            if self.edit and self.edit != made:
                self._remember()
            self.edit = made
        return self.multicam_state()

    def multicam_state(self) -> dict:
        with self._lock:
            _, cameras = self._cameras()
            names = [name for name, _ in cameras]
            out = {"ready": bool(cameras), "cams": names, "shots": [], "settings": {},
                   "undo": bool(self._undo), "redo": bool(self._redo)}
            if self.edit and cameras:
                shots = self.edit["shots"]
                out.update(shots=shots, splits=self.edit.get("splits", []), settings={k: self.edit[k] for k in ("style", "pace", "wide")},
                           cuts=max(0, len(shots) - 1),
                           average=(sum(s["end"] - s["start"] for s in shots) / len(shots)) if shots else 0.0)
            return out

    def multicam_split_add(self, cams: List[int], start: float, end: float, border: bool = True) -> dict:
        """Show these cameras side by side from ``start`` to ``end``, as far as all of them were recording."""
        with self._lock:
            _, cameras = self._cameras()
            if not self.edit or not cameras:
                raise SyncError("Make the multicam edit first.")
            cams = [c for c in dict.fromkeys(int(c) for c in cams) if 0 <= c < len(cameras)]
            if not 2 <= len(cams) <= splitscreen.MOST:
                raise SyncError(f"Pick two or {splitscreen.MOST} cameras for the split screen.")
            ranges = [(float(start), float(end))]
            for c in cams:          # keep only the stretches every chosen camera recorded
                ranges = [(max(a, at), min(b, at + cut.tout - cut.tin)) for a, b in ranges
                          for cut, at, _ in cameras[c][1] if min(b, at + cut.tout - cut.tin) - max(a, at) > 0.2]
            if not ranges:
                raise SyncError("Those cameras weren't all recording there.")
            self._remember()
            kept = [s for s in self.edit.get("splits", [])
                    if not any(s["start"] < b and a < s["end"] for a, b in ranges)]
            made = [{"start": a, "end": b, "cams": cams, "border": bool(border)} for a, b in ranges]
            self.edit["splits"] = sorted(kept + made, key=lambda s: s["start"])
        return self.multicam_state()

    def multicam_split_remove(self, index: int) -> dict:
        with self._lock:
            splits = (self.edit or {}).get("splits", [])
            if 0 <= index < len(splits):
                self._remember()
                del self.edit["splits"][index]
        return self.multicam_state()

    def multicam_swap(self, index: int) -> dict:
        """Show the next camera that was recording during this whole shot."""
        with self._lock:
            _, cameras = self._cameras()
            if not self.edit or not cameras or not 0 <= index < len(self.edit["shots"]):
                return self.multicam_state()
            self._remember()
            shots = self.edit["shots"]
            shot = shots[index]

            def covers(clips) -> bool:
                return any(at <= shot["start"] + 0.01 and at + cut.tout - cut.tin >= shot["end"] - 0.01
                           for cut, at, _ in clips)
            for step in range(1, len(cameras)):
                option = (shot["cam"] + step) % len(cameras)
                if covers(cameras[option][1]):
                    shot["cam"] = option
                    break
            merged: List[dict] = []
            for s in shots:
                if merged and merged[-1]["cam"] == s["cam"] and abs(merged[-1]["end"] - s["start"]) < 1e-6:
                    merged[-1]["end"] = s["end"]
                else:
                    merged.append(s)
            self.edit["shots"] = merged
        return self.multicam_state()

    def _program(self, media: List[Media], cameras: list) -> List[Cut]:
        """The finished edit as pieces of the camera files, on one extra picture track."""
        cuts = []
        for shot in (self.edit or {}).get("shots", []):
            clips = cameras[shot["cam"]][1]
            overlap = lambda c: min(c[1] + c[0].tout - c[0].tin, shot["end"]) - max(c[1], shot["start"])  # noqa: E731
            cut, at, m = max(clips, key=overlap)
            lo = max(shot["start"], at)
            hi = min(shot["end"], at + cut.tout - cut.tin)
            if hi > lo:
                cuts.append(Cut(cut.file, cut.tin + lo - at, cut.tin + hi - at, PROGRAM, None))
        return cuts

    def _split_cuts(self, cameras: list, size: Tuple[int, int]) -> Tuple[List[Cut], List[tuple]]:
        """The camera layers of every split screen, and which frame picture goes over each."""
        cuts, frames = [], []
        for split in (self.edit or {}).get("splits", []):
            panels = len(split["cams"])
            for panel, cam in enumerate(split["cams"]):
                for cut, at, m in cameras[cam][1]:
                    lo, hi = max(split["start"], at), min(split["end"], at + cut.tout - cut.tin)
                    if hi > lo:
                        motion = splitscreen.place(*size, (m.width, m.height), panel, panels)
                        cuts.append(Cut(cut.file, cut.tin + lo - at, cut.tin + hi - at, f"{PROGRAM}{panel + 1}",
                                        None, motion=motion))
            if split.get("border", True):
                frames.append((panels, split["start"], split["end"]))
        return cuts, frames

    def multicam_frames(self, at: float) -> List[dict]:
        """A small picture from every camera that is recording at ``at``; the one in the edit is marked."""
        with self._lock:
            _, cameras = self._cameras()
            shots = (self.edit or {}).get("shots", [])
            live = next((s["cam"] for s in shots if s["start"] <= at < s["end"]), -1)
            showing = []
            for number, (name, clips) in enumerate(cameras):
                for cut, start, m in clips:
                    if start <= at < start + cut.tout - cut.tin:
                        showing.append((number == live, name, m, cut.tin + at - start))
                        break
        with ThreadPoolExecutor(WORKERS) as pool:
            images = list(pool.map(lambda item: self._still(item[2], item[3], 360), showing))
        return [{"name": name, "image": image, "active": active} for (active, name, _, _), image in zip(showing, images)]

    def save_xml(self, target: str, multicam_edit: bool = False) -> str:
        if not self.plan:
            raise SyncError("Sync the files first.")
        if not target.lower().endswith(".xml"):
            target += ".xml"
        media, cuts = self._layout()
        if [m.path for m in media] != [m.path for m in self.plan.media]:
            raise SyncError("The files changed. Sync them again first.")
        seq = self.imported or {}
        name = f"{seq['name']} (synced)" if seq else Path(target).stem
        size = (seq.get("width", 0), seq.get("height", 0))
        if not all(size):
            size = next(((m.width, m.height) for m in media if m.has_video), (1920, 1080))
        frames: list = []
        if multicam_edit:
            if not self.edit:
                raise SyncError("Make the multicam edit first.")
            cameras = self._cameras()[1]
            layers, frames = self._split_cuts(cameras, size)
            cuts = cuts + self._program(media, cameras) + layers
        try:
            overlays, drawn = [], {}
            for panels, begin, finish in frames:
                if panels not in drawn:     # the XML points at these pictures, so they stay beside it
                    drawn[panels] = str(Path(target).with_name(f"{Path(target).stem} split frame {panels}.png"))
                    splitscreen.draw_frame(drawn[panels], size[0], size[1], panels)
                overlays.append((drawn[panels], begin, finish))
            Path(target).write_text(to_xml(self.plan, name, cuts, seq.get("fps", 0.0), size, overlays), encoding="utf-8")
        except OSError as exc:
            raise SyncError("Couldn't save the XML file there. Choose a different folder.") from exc
        return target


def _spots(cuts: List[Cut], plan: Optional[Plan]) -> List[Tuple[Cut, float]]:
    """Where each piece sits: as synced, or before syncing as imported or one after another."""
    if plan:
        return arrange(plan, cuts)
    ends: Dict[str, float] = {}
    spots = []
    for c in cuts:
        key = c.vkey or c.akey
        at = c.at if c.at is not None else ends.get(key, 0.0)
        ends[key] = at + (c.tout - c.tin) + 1.0
        spots.append((c, at))
    return spots


def _timeline(paths: List[str], media: List[Media], cuts: List[Cut], plan: Optional[Plan]) -> dict:
    """Rows (one per camera or recorder) and clip boxes for the screen, in seconds."""
    if plan and [m.path for m in plan.media] != [m.path for m in media]:
        plan = None
    spots = _spots(cuts, plan)
    matched = {p.index: p for p in plan.placements} if plan else {}
    # one row per camera or recorder, and another wherever its clips would overlap
    lanes = _lanes([((0 if c.vkey else 1, str(c.vkey or c.akey)), at, at + c.tout - c.tin - 0.001, n)
                    for n, (c, at) in enumerate(spots)])
    names = _lane_names([(cuts[lane[0][2]].vkey or cuts[lane[0][2]].akey, bool(cuts[lane[0][2]].vkey))
                         for lane in lanes])
    rows, row_of = [], {}
    for number, (name, lane) in enumerate(zip(names, lanes)):
        first = cuts[lane[0][2]]
        rows.append({"name": name, "video": bool(first.vkey),
                     "note": os.path.basename(camera_folder(media[first.file].path))})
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
