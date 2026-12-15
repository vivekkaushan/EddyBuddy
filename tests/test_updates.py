"""In-app updates: file choice, safety checks and the macOS swap."""
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import _bootstrap  # noqa: F401
from kdownloader import installer, updates


class UpdateTests(unittest.TestCase):
    def test_asset_per_computer(self):
        self.assertEqual(updates.asset_name("win32", "AMD64"), "EdyBuddy-Windows-Setup.exe")
        self.assertEqual(updates.asset_name("darwin", "arm64"), "EdyBuddy-macOS-Apple-Silicon.zip")
        self.assertEqual(updates.asset_name("darwin", "x86_64"), "EdyBuddy-macOS-Intel.zip")

    def test_only_verified_project_files_are_downloaded(self):
        with tempfile.TemporaryDirectory() as tmp:
            for url, digest in (("https://example.com/x.exe", "sha256:00"),
                                (installer.REPO_URL + "/releases/download/v9/x.exe", "")):
                with self.assertRaises(installer.UpdateError):
                    installer.download(url, digest, Path(tmp), lambda f: None)

    def test_source_run_cannot_self_install(self):
        self.assertFalse(installer.can_install())

    @unittest.skipUnless(sys.platform == "darwin", "uses macOS ditto")
    def test_swap_replaces_app_and_restores_it_on_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            app, new, old = root / "My App.app", root / "new.app", root / "old.app"
            for folder, text in ((app, "v1"), (new, "v2")):
                folder.mkdir()
                (folder / "version").write_text(text)
            done = subprocess.Popen(["true"])
            done.wait()
            subprocess.run(["/bin/sh", "-c", installer.mac_swap_script(done.pid, new, app, old, reopen=False)])
            self.assertEqual((app / "version").read_text(), "v2")
            self.assertFalse(old.exists())
            subprocess.run(["/bin/sh", "-c", installer.mac_swap_script(done.pid, root / "missing", app, old, False)],
                           capture_output=True)
            self.assertEqual((app / "version").read_text(), "v2")


if __name__ == "__main__":
    unittest.main()
