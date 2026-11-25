"""Step 7: end-to-end mistake-injection test with a chosen model.

    .venv-train\\Scripts\\python -m care_v5.inject_test [--model v5] [--per-pair 8]

Runs the same test as care_icons/inject.py (88 planted mistakes on the
sample artworks: swap for a look-alike, delete, extra, reorder; plus the
clean artworks for false alarms) through the full app care check, with
CARE_MODEL set to the chosen model. Same random seed, so v4 and v5 get the
same planted mistakes. Writes care_v5/results/inject_<model>.json.
"""
import argparse
import os
from pathlib import Path

OUT = Path(__file__).parent / "results"

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="v5")
    ap.add_argument("--per-pair", type=int, default=8)
    a = ap.parse_args()
    os.environ["CARE_MODEL"] = a.model          # before engine.care is imported
    import care_icons.inject as inj
    OUT.mkdir(exist_ok=True)

    class _Out:  # inj.main writes DATA / "inject_results.json"; send it to our results folder
        def __truediv__(self, _name):
            return OUT / f"inject_{a.model}.json"

    inj.DATA = _Out()
    inj.main(a.per_pair)
