"""Application logs go to stderr so CLI JSON on stdout stays parseable."""
import logging
import os
from datetime import datetime
from pathlib import Path


def _configure() -> logging.Logger:
    log = logging.getLogger("video_similarity")
    if log.handlers:
        return log
    log.setLevel(logging.INFO)
    log.propagate = False
    folder = Path(os.environ.get("VSS_DATA_DIR") or ".") / "logs"
    folder.mkdir(parents=True, exist_ok=True)
    detail = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    file = logging.FileHandler(folder / f"app_{datetime.now():%Y-%m-%d}.log",
                               encoding="utf-8", delay=True)
    file.setFormatter(detail)
    console = logging.StreamHandler()
    plain = os.getenv("PLAIN_CONSOLE_LOG", "").lower() in ("1", "true")
    console.setFormatter(logging.Formatter("%(message)s") if plain else detail)
    log.addHandler(file)
    log.addHandler(console)
    return log


logger = _configure()
