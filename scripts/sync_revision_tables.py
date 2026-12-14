"""Copy the generated camera-ready table bodies into the manuscript between markers.

Each table body in the manuscript (private paper repo; see ``TEX`` below) sits between ``% BEGIN <name>`` and
``% END <name>`` lines; this replaces that block with ``results/tables/<name>.tex`` so the
manuscript never drifts from the generated tables. Run after ``revision_tables.py``.

Usage:
    poetry run python scripts/sync_revision_tables.py
"""

from __future__ import annotations

import os
import re

# The manuscript lives in the private paper repo, next to this one.
TEX = os.environ.get(
    "PAPER_TEX",
    os.path.join("..", "compression-subgroup-paper", "revision", "camera-ready", "main.tex"),
)
TABLES = ["RV_T2_seed_tests", "RV_T3_subgroups", "RV_T4_sensitivity"]


def main() -> None:
    """Replace every marked table block with its generated body."""
    with open(TEX) as fh:
        tex = fh.read()
    for name in TABLES:
        with open(os.path.join("results", "tables", f"{name}.tex")) as fh:
            body = fh.read().strip()
        pattern = re.compile(rf"(% BEGIN {name}\n).*?(\n% END {name})", re.DOTALL)
        if not pattern.search(tex):
            raise SystemExit(f"markers for {name} not found in {TEX}")
        tex = pattern.sub(lambda m, body=body: m.group(1) + body + m.group(2), tex)
        print(f"synced {name}")
    with open(TEX, "w") as fh:
        fh.write(tex)


if __name__ == "__main__":
    main()
