"""The window: a native web view showing ``web/index.html``, plus its Python API.

The page calls the public methods of :class:`Api` and polls :meth:`Api.state`
for progress, so no worker thread ever touches the window.
"""

from __future__ import annotations

import base64
import dataclasses
import json
import logging
import os
import sys
import threading
import uuid
import webbrowser
from pathlib import Path
from typing import Optional

from . import formats, installer, paths, separate, syncer, system, updates, urls
from .config import SettingsStore, sanitize
from .constants import APP_NAME, FACEBOOK_URL, FEEDBACK_URL, MIN_FREE_BYTES, RELEASES_URL, __version__
from .engine import (DownloadItem, DownloadManager, FetchError, Status, fetch_playlist,
                     fetch_post, fetch_thumbnail, fetch_video, new_item, summarize)
from .history import HistoryStore
from .preview import MediaServer
from .utils import format_bytes, format_duration, format_eta, format_speed, format_when

log = logging.getLogger("kdownloader")


def page_path() -> Path:
    bundle = getattr(sys, "_MEIPASS", None)
    if bundle:
        return Path(bundle) / "web" / "index.html"
    return Path(__file__).resolve().parent / "web" / "index.html"


class Api:
    """Everything the page can ask for. Names starting with ``_`` are not exposed."""

    def __init__(self, store: Optional[SettingsStore] = None, history: Optional[HistoryStore] = None,
                 manager: Optional[DownloadManager] = None):
        self._store = store or SettingsStore()
        self._settings = self._store.load()
        self._history = history or HistoryStore(max_items=self._settings.max_history)
        self._ffmpeg = system.find_ffmpeg()
        self._manager = manager or DownloadManager(self._on_event, ffmpeg_path=self._ffmpeg,
                                                   min_free_bytes=MIN_FREE_BYTES)
        self._window = None
        self._media = MediaServer()
        self._sync = syncer.Session(self._ffmpeg)
        self._found: dict = {}      # token -> list of EntryInfo from the last lookups
        self._history_version = 0
        self._update = None         # newest release found by check_updates
        self._update_state = {"phase": "", "progress": 0.0, "message": ""}

    # -- engine events (worker thread) ---------------------------------------

    def _on_event(self, kind: str, item) -> None:
        if kind != "finished" or not self._settings.keep_history or item.status == Status.CANCELLED:
            return
        self._history.add({"video_id": item.video_id, "title": item.title, "url": item.url, "status": item.status,
                           "preset": item.preset_id, "size": item.size, "filepath": item.filepath,
                           "dest_dir": item.dest_dir, "source": item.source, "error": item.error})
        self._history_version += 1

    # -- start-up and settings -------------------------------------------------

    def boot(self) -> dict:
        def presets(kind):
            return [{"id": p.id, "label": p.label} for p in formats.presets_for(kind, bool(self._ffmpeg))
                    if not p.split or separate.available()]
        return {"version": __version__, "ffmpeg": bool(self._ffmpeg),
                "split": bool(self._ffmpeg) and separate.available(), "settings": self._settings_dict(),
                "presets": {"video": presets(formats.VIDEO), "audio": presets(formats.AUDIO)}}

    def _settings_dict(self) -> dict:
        data = dataclasses.asdict(self._settings)
        data["download_dir"] = self._settings.effective_download_dir()
        data["is_default_dir"] = data["download_dir"] == str(paths.default_download_dir())
        return data

    def save_settings(self, changes: dict) -> dict:
        data = dataclasses.asdict(self._settings)
        data.update({k: v for k, v in (changes or {}).items() if k in data})
        self._settings = sanitize(data)
        self._store.save(self._settings)
        self._history.set_max(self._settings.max_history)
        self._history_version += 1
        return self._settings_dict()

    def choose_folder(self) -> Optional[dict]:
        picked = self._dialog("FOLDER", directory=str(system.nearest_existing_parent(
            self._settings.effective_download_dir())))
        return self.save_settings({"download_dir": picked[0]}) if picked else None

    def default_folder(self) -> dict:
        return self.save_settings({"download_dir": ""})

    def open_folder(self) -> bool:
        folder = Path(self._settings.effective_download_dir()).expanduser()
        return folder.is_dir() and system.open_path(folder)

    def _dialog(self, kind: str, **kw):
        import webview
        enum = getattr(webview, "FileDialog", None)
        value = getattr(enum, kind) if enum else getattr(webview, f"{kind}_DIALOG")
        return self._window.create_file_dialog(value, **kw)

    # -- looking up links ------------------------------------------------------

    def lookup(self, text: str, whole_playlist: bool = False) -> dict:
        video, playlist = urls.check_video_url(text), urls.check_playlist_url(text)
        has_list = playlist.ok and "list=" in playlist.url
        try:
            if video.ok and (urls.is_instagram(video.url) or urls.is_pinterest(video.url)):
                post = fetch_post(video.url)
                kind = "playlist" if len(post.entries) > 1 else "video"
                return self._remember(kind, post.title, post.uploader, post.thumbnail_url, post.entries,
                                      site="instagram" if urls.is_instagram(video.url) else "pinterest")
            if video.ok and not (whole_playlist and has_list):
                entry = fetch_video(video.url)
                return self._remember("video", entry.title, entry.uploader, entry.thumbnail_url, [entry],
                                      has_list=has_list)
            if playlist.ok:
                info = fetch_playlist(playlist.url)
                return self._remember("playlist", info.title, info.uploader, info.thumbnail_url, info.entries,
                                      unavailable=info.unavailable)
        except FetchError as exc:
            if exc.friendly.code == "login" and video.ok and has_list:
                # A Mix or playlist that needs a sign-in: fall back to the one video in the link.
                try:
                    entry = fetch_video(video.url)
                    return self._remember("video", entry.title, entry.uploader, entry.thumbnail_url, [entry],
                                          has_list=False)
                except FetchError:
                    pass
            return {"error": exc.friendly.message}
        except Exception:
            log.exception("Lookup failed")
            return {"error": "Something went wrong while reading that link."}
        return {"error": video.message}

    def _remember(self, kind, title, uploader, thumbnail, entries, **extra) -> dict:
        token = uuid.uuid4().hex
        self._found = {token: (kind, list(entries))}
        total = sum(e.duration or 0 for e in entries)
        if extra.get("site") == "instagram":    # Instagram blocks hot-linked previews
            data = fetch_thumbnail(thumbnail)
            preview = "data:image/jpeg;base64," + base64.b64encode(data).decode() if data else ""
        else:
            preview = thumbnail if str(thumbnail).startswith("https://") else ""
        return {"token": token, "kind": kind, "title": title, "uploader": uploader or "",
                "thumbnail": preview,
                "duration": format_duration(total) if total else "",
                "entries": [{"title": e.title, "media": e.media,
                             "duration": format_duration(e.duration) if e.duration else ""}
                            for e in entries], **extra}

    def download(self, token: str, indexes: list, preset_id: str) -> dict:
        if token not in self._found or not formats.is_valid_preset(preset_id):
            return {"error": "Look up the link again."}
        kind, entries = self._found[token]
        folder = self._settings.effective_download_dir()
        ok, message = system.prepare_folder(folder, MIN_FREE_BYTES)
        if not ok:
            return {"error": message}
        source = "playlist" if kind == "playlist" else "single"
        items = [new_item(entries[i], "photo" if entries[i].media == "photo" else preset_id, folder, source)
                 for i in indexes if 0 <= i < len(entries)]
        accepted, duplicates = self._manager.enqueue(items)
        return {"added": len(accepted), "duplicates": duplicates}

    # -- Premiere converter ----------------------------------------------------

    def convert_files(self) -> dict:
        if not self._ffmpeg:
            return {"error": "FFmpeg wasn't found, so files can't be converted."}
        picked = self._dialog("OPEN", allow_multiple=True,
                              file_types=("Video files (*.mp4;*.mkv;*.webm;*.mov;*.m4v)",))
        return self._convert_paths(picked or [])

    def _convert_paths(self, paths: list) -> dict:
        items = [DownloadItem(video_id="", title=os.path.basename(p), url=p, preset_id="best_video",
                              dest_dir=os.path.dirname(p), source="convert") for p in paths]
        accepted, _ = self._manager.enqueue(items)
        return {"added": len(accepted)}

    # -- vocals and music ------------------------------------------------------

    def split_files(self, preset_id: str = "split_wav") -> dict:
        if not (self._ffmpeg and separate.available()):
            return {"error": "Splitting audio isn't available in this copy of the app."}
        if not formats.get_preset(preset_id).split:
            preset_id = "split_wav"
        picked = self._dialog("OPEN", allow_multiple=True,
                              file_types=("Audio and video (*.mp3;*.wav;*.m4a;*.aac;*.flac;*.ogg;*.opus;*.mp4;*.mov;*.m4v;*.mkv;*.webm)",))
        items = [DownloadItem(video_id="", title=os.path.basename(p), url=p, preset_id=preset_id,
                              dest_dir=os.path.dirname(p), source="split") for p in (picked or [])]
        accepted, _ = self._manager.enqueue(items)
        return {"added": len(accepted)}

    # -- auto sync ---------------------------------------------------------------

    def sync_state(self, revision: int = -1) -> dict:
        return self._sync.state(revision)

    def sync_add(self) -> None:
        kinds = ";".join(f"*.{e}" for e in syncer.EXTENSIONS)
        self._sync.add(self._dialog("OPEN", allow_multiple=True, file_types=(f"Video and audio ({kinds})",)) or [])

    def sync_add_folder(self) -> None:
        picked = self._dialog("FOLDER")
        if picked:
            self._sync.add([picked] if isinstance(picked, str) else list(picked))

    def _sync_drop(self, event: dict) -> None:
        """Files or folders dropped onto the Sync tab."""
        files = (event.get("dataTransfer") or {}).get("files") or []
        paths = [f["pywebviewFullPath"] for f in files if f.get("pywebviewFullPath")]
        if not paths or not self._window.evaluate_js("syncOpen()"):
            return
        try:
            if len(paths) == 1 and paths[0].lower().endswith(".xml"):
                self._sync.load_xml(paths[0])
            else:
                self._sync.add(paths)
        except syncer.SyncError as exc:
            self._window.evaluate_js(f"syncSay({json.dumps(str(exc))}, true)")
            return
        self._window.evaluate_js("followSync()")

    def sync_import(self) -> dict:
        picked = self._dialog("OPEN", file_types=("Premiere sequence (*.xml)",))
        if not picked:
            return {}
        try:
            self._sync.load_xml(picked[0])
        except syncer.SyncError as exc:
            return {"error": str(exc)}
        return {}

    def sync_remove(self, index: int) -> None:
        self._sync.remove(int(index))

    def sync_clear(self) -> None:
        self._sync.clear()

    def sync_undo(self) -> bool:
        return self._sync.undo()

    def sync_redo(self) -> bool:
        return self._sync.redo()

    def sync_preview_clips(self, multicam: bool = False) -> list:
        """The timeline's video pieces, each with an address the player can stream it from."""
        clips = self._sync.preview_clips(bool(multicam))
        for clip in clips:
            clip["url"] = self._media.url(clip.pop("path"))
        return clips

    def sync_start(self) -> None:
        self._sync.start()

    def sync_cancel(self) -> None:
        self._sync.cancel()

    def sync_preview_audio(self, at: float, seconds: float, program: bool = False) -> str:
        return base64.b64encode(self._sync.preview_audio(float(at), min(30.0, float(seconds)),
                                                         bool(program))).decode("ascii")

    def mc_state(self) -> dict:
        return self._sync.multicam_state()

    def mc_edit(self, style: str, pace: float, wide: str) -> dict:
        try:
            return self._sync.multicam_edit(style, pace, wide)
        except syncer.SyncError as exc:
            return {"error": str(exc), "ready": False, "cams": [], "shots": []}

    def mc_swap(self, index: int) -> dict:
        return self._sync.multicam_swap(int(index))

    def mc_split_add(self, cams: list, start: float, end: float, border: bool = True) -> dict:
        try:
            return self._sync.multicam_split_add(cams, start, end, border)
        except syncer.SyncError as exc:
            return {"error": str(exc)}

    def mc_split_remove(self, index: int) -> dict:
        return self._sync.multicam_split_remove(int(index))

    def mc_frames(self, at: float) -> list:
        return [{"name": f["name"], "active": f["active"], "image": base64.b64encode(f["image"]).decode("ascii")}
                for f in self._sync.multicam_frames(float(at))]

    def mc_export(self) -> dict:
        return self._export(True)

    def sync_preview_frames(self, at: float) -> list:
        return [{"name": f["name"], "image": base64.b64encode(f["image"]).decode("ascii")}
                for f in self._sync.preview_frames(float(at))]

    def sync_export(self) -> dict:
        return self._export(False)

    def _export(self, multicam: bool) -> dict:
        if not self._sync.plan:
            return {"error": "Sync the files first."}
        picked = self._dialog("SAVE", directory=os.path.dirname(self._sync.paths[0]),
                              save_filename="EdyBuddy multicam.xml" if multicam else "EdyBuddy sync.xml")
        if not picked:
            return {}
        try:
            target = self._sync.save_xml(picked if isinstance(picked, str) else picked[0], multicam)
        except syncer.SyncError as exc:
            return {"error": str(exc)}
        system.open_path(Path(target).parent)
        return {"saved": os.path.basename(target)}

    # -- metadata cleaner ------------------------------------------------------

    def clean_files(self) -> dict:
        picked = self._dialog("OPEN", allow_multiple=True,
                              file_types=("Videos and photos (*.mp4;*.mov;*.m4v;*.mkv;*.webm;*.jpg;*.jpeg;*.png;*.webp)",))
        from . import cleaner
        paths = [p for p in (picked or []) if cleaner.kind_of(p)]
        items = [DownloadItem(video_id="", title=os.path.basename(p), url=p, preset_id="best_video",
                              dest_dir=os.path.dirname(p), source="clean") for p in paths]
        accepted, _ = self._manager.enqueue(items)
        return {"added": len(accepted)}

    # -- queue -------------------------------------------------------------------

    def state(self) -> dict:
        items = self._manager.snapshot()
        summary = summarize(items)
        busy = bool(summary["queued"] + summary["active"])
        if self._window is not None:
            self._window.confirm_close = busy
        order = {Status.DOWNLOADING: 0, Status.PROCESSING: 0, Status.QUEUED: 1}
        items.sort(key=lambda i: (order.get(i.status, 2), -i.finished_at, i.queued_at))
        return {"busy": busy, "history_version": self._history_version, "update": dict(self._update_state),
                "items": [self._item_dict(i) for i in items[:300]],
                "waiting": summary["queued"] + summary["active"], "total": len(items)}

    @staticmethod
    def _item_dict(item: DownloadItem) -> dict:
        detail = formats.get_preset(item.preset_id).label
        if item.source == "convert":
            detail = "Premiere conversion"
        elif item.source == "clean":
            detail = "Metadata removed"
        if item.status == Status.DOWNLOADING:
            bits = [f"{int(item.progress * 100)}%"]
            if item.speed:
                bits.append(format_speed(item.speed))
            if item.eta is not None:
                bits.append(f"{format_eta(item.eta)} left")
            detail = item.note or "  ·  ".join(bits)
        elif item.status == Status.PROCESSING:
            detail = f"{item.note}  ·  {int(item.progress * 100)}%" if item.note else "Finishing…"
        elif item.status == Status.QUEUED:
            detail = f"Waiting  ·  {detail}"
        elif item.status == Status.FAILED:
            detail = item.error
        elif item.status == Status.COMPLETED:
            detail = "  ·  ".join(x for x in (detail, format_bytes(item.size) if item.size else "") if x)
        else:
            detail = item.status
        return {"id": item.id, "title": item.title, "status": item.status, "detail": detail,
                "progress": item.progress}

    def cancel(self, item_id: str) -> None:
        self._manager.cancel(item_id)

    def stop_all(self) -> None:
        self._manager.stop_all()

    def retry(self, item_id: str) -> None:
        self._manager.retry([item_id])

    def clear_finished(self) -> None:
        self._manager.clear_finished()

    def reveal(self, item_id: str) -> bool:
        item = self._manager.get(item_id)
        record = self._history.get(item_id)
        path = item.filepath if item else (record or {}).get("filepath")
        folder = item.dest_dir if item else (record or {}).get("dest_dir")
        target = path if path and os.path.exists(path) else folder
        return bool(target) and os.path.exists(target) and system.open_path(target)

    # -- history -------------------------------------------------------------------

    def history(self) -> list:
        out = []
        for r in self._history.all():
            label = formats.get_preset(r["preset"]).label if r.get("preset") else ""
            if r.get("source") == "convert":
                label = "Premiere conversion"
            elif r.get("source") == "clean":
                label = "Metadata removed"
            if r.get("status") == "Failed":
                detail = r.get("error") or "Failed"
            else:
                detail = "  ·  ".join(x for x in (label, format_bytes(r["size"]) if r.get("size") else "",
                                                  format_when(r.get("finished_at"))) if x)
            out.append({"id": r["id"], "title": r.get("title", ""), "status": r.get("status", ""), "detail": detail})
        return out

    def remove_history(self, record_id: str) -> None:
        self._history.remove(record_id)
        self._history_version += 1

    def clear_history(self) -> None:
        self._history.clear()
        self._history_version += 1

    # -- links ---------------------------------------------------------------------

    def check_updates(self) -> dict:
        result = updates.check_for_updates()
        if result.status == "available":
            self._update = result
        return {"status": result.status, "message": result.message, "latest": result.latest,
                "can_install": bool(result.asset_url) and installer.can_install()}

    def install_update(self) -> dict:
        if not self._update or not self._update.asset_url:
            return {"error": "Check for updates first."}
        if self._manager.is_active():
            return {"error": "Wait for your downloads to finish, then update."}
        if self._update_state["phase"] == "working":
            return {}
        self._update_state = {"phase": "working", "progress": 0.0, "message": ""}
        threading.Thread(target=self._install, name="kd-update", daemon=True).start()
        return {}

    def _install(self) -> None:
        try:
            installer.install(self._update.asset_url, self._update.digest,
                              lambda f: self._update_state.update(progress=f))
        except installer.UpdateError as exc:
            self._update_state = {"phase": "failed", "progress": 0.0, "message": str(exc)}
            return
        except Exception:
            log.exception("Update failed")
            self._update_state = {"phase": "failed", "progress": 0.0, "message": "The update failed."}
            return
        self._update_state = {"phase": "restarting", "progress": 1.0, "message": ""}
        if self._window is not None:
            self._window.confirm_close = False
            self._window.destroy()

    def send_feedback(self, kind: str, message: str, name: str = "", email: str = "") -> dict:
        """Send a comment to the developer's form. Only what the person typed is sent, plus the app version."""
        import urllib.error
        import urllib.parse
        import urllib.request
        from .netutil import https_context
        message = (message or "").strip()
        if len(message) < 3:
            return {"error": "Write a few words first."}
        if kind not in ("Idea", "Bug", "Praise", "Other"):
            kind = "Other"
        data = urllib.parse.urlencode({
            "formID": FEEDBACK_URL.rsplit("/", 1)[1], "q2_q2_dropdown0": kind,
            "q3_q3_textarea1": message[:4000], "q4_q4_textbox2": (name or "").strip()[:100],
            "q5_q5_email3": (email or "").strip()[:200], "q6_q6_textbox4": __version__,
            "website": ""}).encode()
        request = urllib.request.Request(FEEDBACK_URL, data=data, headers={"User-Agent": "EdyBuddy"})
        try:
            with urllib.request.urlopen(request, timeout=20, context=https_context()) as reply:
                reply.read(2048)
        except urllib.error.HTTPError as exc:
            if exc.code not in (301, 302, 303):
                log.warning("Feedback rejected: %s", exc.code)
                return {"error": "Couldn't send that. Try again in a moment."}
        except Exception:
            log.warning("Feedback could not be sent", exc_info=True)
            return {"error": "Couldn't reach the internet. Check your connection and try again."}
        return {"ok": True}

    def open_link(self, name: str) -> None:
        url = {"facebook": FACEBOOK_URL, "releases": RELEASES_URL}.get(name)
        if url:
            webbrowser.open(url)


def run() -> None:
    import webview
    api = Api()
    dark = api._settings.theme == "dark"
    api._window = webview.create_window(
        APP_NAME, url=str(page_path()), js_api=api, width=1180, height=780, min_size=(720, 560),
        background_color="#000000" if dark else "#F5F5F7")
    def listen_for_drops() -> None:
        # only Python is told the full path of a dropped file
        from webview.dom import DOMEventHandler
        api._window.dom.document.events.drop += DOMEventHandler(api._sync_drop, True, True)

    try:
        webview.start(listen_for_drops)
    finally:
        api._manager.shutdown()
        api._media.close()


