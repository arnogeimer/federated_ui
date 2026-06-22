"""Run the FL simulation once per scheduler, archiving each result into
`runs/<scheduler>.db`. The dashboard's dropdown picks them up automatically.

    uv run python run_all.py
"""

from __future__ import annotations

import shutil
from pathlib import Path

from flower import config as _config
from flower import db, sim

SCHEDULERS = [
    "all",
    "random",
    "random_variable",
    "fastest",
    "slowest",
    "round_robin",
    "power_of_choice",
    "tifl",
    "oort",
]

RUNS_DIR = Path(__file__).parent / "runs"


def main() -> None:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    cfg = _config.load_cfg()  # cached singleton; mutate in place

    for sched in SCHEDULERS:
        print(f"\n{'=' * 60}\n  scheduler = {sched}\n{'=' * 60}")
        cfg["scheduler"] = sched

        # Reset the per-process SQLite connection so write_round opens
        # a fresh DB for this run, then delete any leftover fl.db so previous
        # rounds don't bleed in via INSERT OR REPLACE.
        if db._conn is not None:
            db._conn.close()
            db._conn = None
        src = Path(_config.db_path())
        if src.exists():
            src.unlink()
        for sidecar in src.parent.glob(src.name + "-*"):  # WAL/SHM files
            sidecar.unlink()

        sim.main()

        dst = RUNS_DIR / f"{sched}.db"
        # Close out the connection before moving so the file lock is released.
        if db._conn is not None:
            db._conn.close()
            db._conn = None
        shutil.move(src, dst)
        print(f"  -> {dst}")


if __name__ == "__main__":
    main()
