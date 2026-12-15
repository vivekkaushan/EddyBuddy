"""One-click updates: fetch the new release and swap it in, then restart.

Only assets from this project's GitHub releases are accepted, and the file must
match the SHA-256 that GitHub publishes for it.
"""

from __future__ import annotations

import hashlib
import os
import plistlib
import shlex
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path
from typing import Callable, Optional

from .constants import OLD_REPO_URL, REPO_URL
from .netutil import https_context

BUNDLE_ID = "com.kaushan.kdownloader"


class UpdateError(Exception):
    pass


def current_app() -> Optional[Path]:
    """The installed program that can be replaced; None when run from source."""
    if not getattr(sys, "frozen", False):
        return None
    exe = Path(sys.executable)
    if sys.platform == "darwin":
        app = exe.parents[2]
        return app if app.suffix == ".app" else None
    return exe if sys.platform.startswith("win") else None


def can_install() -> bool:
    app = current_app()
    if app is None:
        return False
    if sys.platform == "darwin":
        # A copy opened straight from the disk image can't be replaced.
        return os.access(app.parent, os.W_OK) and "/AppTranslocation/" not in str(app)
    return True


def download(url: str, digest: str, folder: Path, progress: Callable[[float], None]) -> Path:
    if not url.startswith(tuple(base + "/releases/download/" for base in (REPO_URL, OLD_REPO_URL))):
        raise UpdateError("The update link isn't from the EdyBuddy project.")
    if not digest.startswith("sha256:"):
        raise UpdateError("The update can't be verified, so it wasn't installed.")
    target = folder / url.rsplit("/", 1)[-1]
    sha = hashlib.sha256()
    request = urllib.request.Request(url, headers={"User-Agent": "K-Downloader"})
    try:
        with urllib.request.urlopen(request, timeout=30, context=https_context()) as resp, open(target, "wb") as out:  # nosec - checked above
            total, done = int(resp.headers.get("Content-Length") or 0), 0
            while True:
                chunk = resp.read(256 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                sha.update(chunk)
                done += len(chunk)
                if total:
                    progress(min(0.99, done / total))
    except OSError as exc:
        raise UpdateError("Couldn't download the update. Check your internet connection.") from exc
    if sha.hexdigest() != digest.split(":", 1)[1].lower():
        raise UpdateError("The downloaded update is damaged. Please try again.")
    return target


def mac_swap_script(pid: int, new_app: Path, app: Path, old: Path, reopen: bool = True) -> str:
    """Waits for the app to quit, swaps the bundle, and puts the old one back on failure."""
    q = lambda p: shlex.quote(str(p))  # noqa: E731
    lines = [
        f"while kill -0 {int(pid)} 2>/dev/null; do sleep 0.3; done",
        f"mv {q(app)} {q(old)} || exit 1",
        f"if ditto {q(new_app)} {q(app)}; then rm -rf {q(old)}; else rm -rf {q(app)}; mv {q(old)} {q(app)}; fi",
    ]
    if reopen:
        lines.append(f"open {q(app)}")
    return "\n".join(lines)


def _prepare_mac(package: Path, folder: Path, app: Path) -> None:
    unpacked = folder / "unpacked"
    try:
        subprocess.run(["ditto", "-x", "-k", str(package), str(unpacked)], check=True)
        new_app = next(unpacked.glob("*.app"))
        with open(new_app / "Contents" / "Info.plist", "rb") as fh:
            if plistlib.load(fh).get("CFBundleIdentifier") != BUNDLE_ID:
                raise UpdateError("The update doesn't look like EdyBuddy.")
        subprocess.run(["codesign", "--verify", "--deep", str(new_app)], check=True)
    except (subprocess.CalledProcessError, StopIteration, OSError) as exc:
        raise UpdateError("The update package couldn't be opened.") from exc
    script = mac_swap_script(os.getpid(), new_app, app, folder / "previous.app")
    subprocess.Popen(["/bin/sh", "-c", script], start_new_session=True)


def install(url: str, digest: str, progress: Callable[[float], None] = lambda f: None) -> None:
    """Download and stage the update. The caller must quit the app right after."""
    if not can_install():
        raise UpdateError("Move EdyBuddy to the Applications folder, then try the update again.")
    folder = Path(tempfile.mkdtemp(prefix="kd-update-"))
    package = download(url, digest, folder, progress)
    if sys.platform == "darwin":
        _prepare_mac(package, folder, current_app())
    else:
        flags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        subprocess.Popen([str(package), "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART", "/UPDATE=1"],
                         creationflags=flags)
