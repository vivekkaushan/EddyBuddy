"""HTTPS settings shared by the update check and the update download."""

from __future__ import annotations

import ssl


def https_context() -> ssl.SSLContext:
    """A certificate-checking context. The packaged Mac app has no system certificate folder for
    Python, so the certificates that ship with the app (certifi) are used when they are there."""
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except Exception:  # noqa: BLE001 - fall back to the system's own certificates
        return ssl.create_default_context()
