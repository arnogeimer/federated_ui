"""Single source of truth for loading federation.toml + resolving the DB path.

`load_cfg()` caches per-process; consumers just call it without worrying about
file location or re-parsing on every access.
"""

import tomllib
from pathlib import Path

_PATH = Path(__file__).parent.parent / "federation.toml"
_cfg: dict | None = None


def load_cfg() -> dict:
    global _cfg
    if _cfg is None:
        with open(_PATH, "rb") as f:
            _cfg = tomllib.load(f)
    return _cfg


def db_path() -> Path:
    raw = Path(load_cfg()["db_path"])
    return raw if raw.is_absolute() else _PATH.parent / raw
