"""Download model files on first use (VAD, speech recognition, voice).

Uses certifi's CA bundle because python.org builds on macOS ship without
trusted certificates. Downloads go to a `.part` file first, so an interrupted
download is never mistaken for a complete model.
"""

from __future__ import annotations

import logging
import ssl
import time
import urllib.request
from pathlib import Path

log = logging.getLogger(__name__)


def download(url: str, dest: Path, timeout: float = 120, attempts: int = 4) -> Path:
    if dest.is_file():
        return dest
    import certifi

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    ctx = ssl.create_default_context(cafile=certifi.where())
    for attempt in range(1, attempts + 1):
        log.info("Downloading %s%s", url, f" (attempt {attempt})" if attempt > 1 else "")
        try:
            with urllib.request.urlopen(url, context=ctx, timeout=timeout) as r, open(tmp, "wb") as f:
                while block := r.read(1 << 20):
                    f.write(block)
            break
        except (OSError, TimeoutError) as exc:  # network hiccup: wait a little and try again
            log.warning("Download failed: %s", exc)
            if attempt == attempts:
                raise
            time.sleep(2 * attempt)
    tmp.replace(dest)
    log.info("Saved %s (%.1f MB)", dest, dest.stat().st_size / 1e6)
    return dest
