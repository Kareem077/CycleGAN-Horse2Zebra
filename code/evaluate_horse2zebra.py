"""Evaluate Berkeley's two pretrained CycleGAN generators using this repo's ResNet."""

import argparse
import csv
import hashlib
import json
import platform
import shutil
import urllib.request
from pathlib import Path

import numpy as np
import PIL
import torch
from PIL import Image

from models.networks import ResnetGenerator, get_norm_layer


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "datasets" / "horse2zebra"
OUT = ROOT / "results" / "horse2zebra_pretrained" / "test_latest"
URL = "https://efrosgans.eecs.berkeley.edu/cyclegan/pretrained_models/"
SHA256 = {
    "horse2zebra": "5bfc34b154035be1cd592cd273fdf328810bee4756044c9cf7deb8d4b6d2fadb",
    "zebra2horse": "839095a46c20b2c38fbadae9d626b2a7646035159483d29f4735eedde1de3059",
}


def load_generator(name, device):
    path = ROOT / "checkpoints" / (name + "_pretrained") / "latest_net_G.pth"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        with urllib.request.urlopen(URL + name + ".pth", timeout=90) as src, tmp.open("wb") as dst:
            shutil.copyfileobj(src, dst)
        if hashlib.sha256(tmp.read_bytes()).hexdigest() != SHA256[name]:
            raise ValueError(f"Unexpected download for {name}")
        tmp.replace(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256[name]:
        raise ValueError(f"Unexpected checkpoint at {path}. Existing file left intact.")
    net = ResnetGenerator(3, 3, 64, norm_layer=get_norm_layer("instance"),
                          n_blocks=9, use_dropout=False)
    weights = torch.load(path, map_location="cpu", weights_only=True)
    # Older PyTorch saved buffers even for InstanceNorm without running statistics.
    for key, layer in net.named_modules():
        if isinstance(layer, torch.nn.InstanceNorm2d) and not layer.track_running_stats:
            for suffix in ("running_mean", "running_var", "num_batches_tracked"):
                weights.pop(f"{key}.{suffix}", None)
    net.load_state_dict(weights, strict=True)
    return net.to(device).eval()


def rgb(tensor):
    if not torch.isfinite(tensor).all():
        raise ValueError("Invalid generator output")
    return ((tensor[0].permute(1, 2, 0) + 1) * 127.5).clamp(0, 255).round().byte().cpu().numpy()


def mae(a, b):
    return float(np.abs(a.astype(np.int16) - b).mean())


@torch.inference_mode()
def evaluate(gallery=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if gallery:
        if gallery.resolve() == OUT.resolve():
            raise ValueError("The source gallery and output directory must be different.")
        tests = {"testA": [], "testB": []}
        with (gallery / "metrics.csv").open(encoding="utf-8") as file:
            for row in csv.DictReader(file):
                name = Path(row["source"]).name
                if not name.endswith(".jpg"):
                    raise ValueError(f"Expected a source photograph, got {name}")
                tests[row["split"]].append(gallery / "images" / name)
    else:
        tests = {s: sorted((DATA / s).glob("*.jpg")) for s in ("testA", "testB")}
    if [len(v) for v in tests.values()] != [120, 140]:
        raise ValueError(f"Expected 120 testA and 140 testB images in {DATA}")
    G, F = [load_generator(name, device) for name in SHA256]
    meta = {
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "python": platform.python_version(), "torch": str(torch.__version__),
        "numpy": np.__version__, "pillow": PIL.__version__, "cuda": torch.version.cuda,
        "parameters_each": sum(p.numel() for p in G.parameters()),
        "checkpoints_url": URL, "checkpoints_sha256": SHA256,
        "metric": "Mean absolute RGB error in 8-bit levels, averaged over 256 x 256 x 3 values",
        "splits": {},
    }
    images = OUT / "images"
    images.mkdir(exist_ok=True, parents=True)
    rows = []
    for split, first, second in (("testA", G, F), ("testB", F, G)):
        src, dst = ("A", "B") if split == "testA" else ("B", "A")
        for i, file in enumerate(tests[split], 1):
            with Image.open(file) as im:
                arr = np.array(im.convert("RGB"))
            if arr.shape != (256, 256, 3):
                raise ValueError(f"Unexpected size in {file}")
            x = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device, torch.float32)
            y = first(x / 127.5 - 1)
            # Keep full precision between generators, then measure the saved RGB results.
            z = second(y)
            translated, recovered = rgb(y), rgb(z)
            fake = f"{file.stem}_fake_{dst}.png"
            rec = f"{file.stem}_rec_{src}.png"
            shutil.copyfile(file, images / file.name)
            Image.fromarray(translated).save(images / fake)
            Image.fromarray(recovered).save(images / rec)
            rows.append(dict(split=split, source=file.name, translation=fake, reconstruction=rec,
                             translation_mae=mae(arr, translated), cycle_mae=mae(arr, recovered)))
            if i % 20 == 0:
                print(f"{split}  {i}/{len(tests[split])}", flush=True)
        group = [r for r in rows if r["split"] == split]
        t = np.array([r["translation_mae"] for r in group])
        c = np.array([r["cycle_mae"] for r in group])
        meta["splits"][split] = dict(n=len(group), translation_mean=float(t.mean()),
                                     cycle_mean=float(c.mean()), cycle_median=float(np.median(c)),
                                     cycle_quartiles=np.percentile(c, [25, 75]).tolist(),
                                     closer_after_cycle=int((c < t).sum()))
    with (OUT / "metrics.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (OUT / "run.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-gallery", type=Path, help="Reuse original JPEGs from an exported gallery")
    evaluate(parser.parse_args().from_gallery)
