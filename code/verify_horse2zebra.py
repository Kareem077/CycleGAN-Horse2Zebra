"""Independently verify all gallery scores using the saved images."""
import csv
import json
from pathlib import Path
from statistics import mean, median
import sys

import numpy as np
from PIL import Image


def check(directory):
    stats = json.loads((directory / "run.json").read_text(encoding="utf-8"))
    with (directory / "metrics.csv").open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == len({row["source"] for row in rows}) == 260
    for split, expected in (("testA", 120), ("testB", 140)):
        changes, errors = [], []
        for row in rows:
            if row["split"] != split:
                continue
            data = []
            for key in ["source", "translation", "reconstruction"]:
                with Image.open(directory / "images" / row[key]) as im:
                    assert im.size == (256, 256)
                    data.append(np.asarray(im.convert("RGB"), dtype=np.float64))
            first, cycle = [np.abs(img - data[0]) for img in data[1:]]
            changes.append(float(first.mean()))
            errors.append(float(cycle.mean()))
            assert abs(changes[-1] - float(row["translation_mae"])) < 1e-8
            assert abs(errors[-1] - float(row["cycle_mae"])) < 1e-8
            if row["source"] == "n02381460_20.jpg":
                for region, name in [(slice(-32, None), "bottom 32 rows"), (slice(0, -32), "upper 224 rows")]:
                    print(f'Beach, {name}: {first[region].mean():.2f} to {cycle[region].mean():.2f}')
        summary = stats["splits"][split]
        assert len(errors) == summary["n"] == expected
        assert abs(mean(errors) - summary["cycle_mean"]) < 1e-8
        assert abs(median(errors) - summary["cycle_median"]) < 1e-8
        assert abs(mean(changes) - summary["translation_mean"]) < 1e-8
        closer = sum(e < c for e, c in zip(errors, changes))
        assert closer == summary["closer_after_cycle"]
        print(f'{split}: {expected} verified, cycle MAE {mean(errors):.2f}, closer {closer}')


if __name__ == "__main__":
    check(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "results" / "horse2zebra_pretrained" / "test_latest")
