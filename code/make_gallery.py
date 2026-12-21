"""Build the full offline gallery and an optional self-contained five-example edition."""
import argparse
import base64
import csv
import html
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent / "results" / "horse2zebra_pretrained" / "test_latest"
EXAMPLES = {
    "n02381460_4530.jpg": (
        "A horse in profile",
        "Stripes run vertically across the ribs and turn across the legs. The horse keeps its lowered head and its stance. The brown coat returns in the last frame, with softer edges along the mane."
    ),
    "n02381460_800.jpg": (
        "Four horses in a meadow",
        "The four heads stay in order, even where the two horses on the left overlap. The flowers change from violet to a muted blue, and the original colour only partly returns."
    ),
    "n02381460_4660.jpg": (
        "Rolling in the grass",
        "Stripes follow the rounded torso and the raised leg. The reconstruction brings back the chestnut coat but smooths the hair and darkens the shadow near the head."
    ),
    "n02381460_20.jpg": (
        "Two horses on the beach",
        "Both animals gain stripes and keep their positions. The sand brightens on the return trip. Across the bottom 32 rows, the mean absolute difference from the original rises from 6.65 to 23.77 levels."
    ),
    "n02391049_1760.jpg": (
        "The reverse direction",
        "The first pass replaces most of the stripes with a brown coat. The second pass restores the striped pattern, though the narrow bands around the face and legs lose definition."
    ),
}


def render_example(row, number, embedded):
    file = row["source"]
    title, note = EXAMPLES.get(file, (Path(file).stem, ""))
    a, b = ("Horse", "Zebra") if row["split"] == "testA" else ("Zebra", "Horse")
    def image(key, label):
        name = row[key]
        path = OUT / "images" / name
        url = "images/" + name
        if embedded:
            fmt = "jpeg" if path.suffix == ".jpg" else "png"
            url = f"data:image/{fmt};base64," + base64.b64encode(path.read_bytes()).decode()
        return f'<figure><figcaption>{label}</figcaption><img loading="lazy" width="256" height="256" src="{url}" alt="{html.escape(label)} · {html.escape(file)}"></figure>'
    num = f'{number:02d}' if note else row["split"]
    info = file if note else f"{a} → {b} → {a}"
    return f"""
    <article data-split="{row['split']}" data-name="{file}" data-error="{row['cycle_mae']}" data-pick="{int(bool(note))}">
    <header><span class="num">{num}</span><h2>{title}</h2><span class="file">{info}</span>
    <button class="compare" aria-label="Compare {file}">⇄ &nbsp; Compare</button></header>
    <div class="strip">
    {image('source', 'Original · ' + a.lower())}
    {image('translation', 'Generated · ' + b.lower())}
    {image('reconstruction', 'Reconstructed · ' + a.lower())}
    </div>
    <div class="notes"><p>{note}</p><div class="scores">
    <span>First pass <b>{float(row['translation_mae']):.2f}</b></span>
    <span>Cycle MAE <b>{float(row['cycle_mae']):.2f}</b></span>
    </div></div></article>"""


def render(compact=None):
    csv_path = OUT / "metrics.csv"
    with csv_path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    stats = json.loads((OUT / "run.json").read_text(encoding="utf-8"))["splits"]
    lookup = {r["source"]: r for r in rows}
    ordered = [lookup[name] for name in EXAMPLES]
    if not compact:
        ordered.extend(r for r in rows if r["source"] not in EXAMPLES)
    figures = "".join(render_example(r, n, bool(compact)) for n, r in enumerate(ordered, 1))
    table = ""
    for split, name in (("testA", "Horse → zebra → horse"), ("testB", "Zebra → horse → zebra")):
        s = stats[split]
        table += f'<tr><th>{name}</th><td>{s["n"]}</td><td>{s["cycle_mean"]:.2f}</td><td>{s["closer_after_cycle"]}/{s["n"]}</td></tr>'
    csv_url = "data:text/csv;base64," + base64.b64encode(csv_path.read_bytes()).decode()
    base = Path(__file__).with_name("gallery_template.html").read_text(encoding="utf-8")
    page = (base.replace("{{TABLE}}", table).replace("{{CSV}}", csv_url)
            .replace("{{MODE}}", "compact" if compact else "full")
            .replace("{{FIGURES}}", figures))
    target = Path(compact) if compact else OUT / "index.html"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(page, encoding="utf-8")
    print(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compact", type=Path, help="Also write a standalone HTML file here")
    args = parser.parse_args()
    render()
    if args.compact:
        render(args.compact)
