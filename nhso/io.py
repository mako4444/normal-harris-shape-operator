"""Output directories."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, Sequence


def out_dir(path: str, args: Any) -> Path:
    d = Path(path)
    d.mkdir(parents=True, exist_ok=True)
    (d / "args.json").write_text(json.dumps(vars(args), indent=2, default=str))
    return d


def write_csv(path: Path, rows: Sequence[Dict[str, Any]], cols: Sequence[str] | None = None) -> None:
    cols = list(cols or rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in cols})
