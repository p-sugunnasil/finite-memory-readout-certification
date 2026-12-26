"""Rebuild the two SIMAX figures from the frozen tables in the extracted supplement.

Run with Python, NumPy, pandas, Matplotlib 3.10.8, and pypdf, for example:
python rebuild_figures.py --archive /path/to/extracted-supplement --output .
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from pypdf import PdfWriter
from pypdf.generic import ContentStream, FloatObject

FAMILIES = ("dense", "axis", "mixture", "weak", "isotropic", "uci-gas-drift", "uci-beijing-air")
LABELS = ("Dense", "Axis sparse", "Mixture", "Weak gap", "Isotropic", "Gas drift", "Beijing air")
COLORS = ("#1c4c73", "#c2631e", "#419471", "#875484", "#747474", "#2468a8", "#b3444b")
MARKERS = ("o", "s", "^", "D", "v", "P", "X")
MIN_SOURCE_WIDTH = 1.85
GEOMETRY_HASH = "eacef7461e042d8d471a9ae0f6fc05ae13148f0a2d78d547180a02dee3740c6e"
SELECTED_HASH = "c60aa3304b57134c27f5b21739cbe8b98aee07ef70580f3367acc0bdfec607d9"


def verify(path: Path, expected: str) -> None:
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Unexpected source identity: {path}")


def draw_geometry(source: Path, target: Path) -> None:
    rows = pd.read_csv(source)
    core = rows[rows.method == "sharp"].copy().set_index("case_id")
    loss = rows.pivot(index="case_id", columns="method", values="new_loss")
    core = core.join((loss.norm_slack - loss.sharp).rename("improvement"))
    if len(core) != 1440 or len(rows) != 7200:
        raise ValueError("Incomplete policy grid")
    fig, axes = plt.subplots(1, 2, figsize=(7.8, 2.7), layout="constrained")
    for i, (family, label, color, marker) in enumerate(zip(FAMILIES, LABELS, COLORS, MARKERS)):
        by = core[core.panel == family].groupby("n").agg(
            informative=("fallback", lambda x: 1 - x.mean()), benefit=("improvement", "mean"))
        if by.index.tolist() != [64, 256, 2048]:
            raise ValueError(f"Unexpected sketch sizes for {family}")
        for ax, field in zip(axes, ("informative", "benefit")):
            ax.plot([0, 1, 2], by[field], label=label, color=color, lw=1.6, marker=marker,
                    ms=4, linestyle="-" if i <= 4 else "--", alpha=.95)
            ax.set_xticks([0, 1, 2], ["64", "256", "2,048"])
            ax.set_xlabel("Sketch size")
            ax.spines[["right", "top"]].set_visible(False)
    axes[0].set_ylabel("Fraction with resolved gap")
    axes[0].set_ylim(-.04, 1.04)
    axes[1].set_ylabel("Mean reduction in target loss")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=4,
               frameon=False, fontsize=8)
    fig.savefig(target, bbox_inches="tight")
    plt.close(fig)


def regularize(stream, reader):
    content = ContentStream(stream, reader)
    operations = [([FloatObject(MIN_SOURCE_WIDTH)], b"w")]
    for args, operator in content.operations:
        if operator == b"w" and float(args[0]) < MIN_SOURCE_WIDTH:
            args = [FloatObject(MIN_SOURCE_WIDTH)]
        operations.append((args, operator))
    content.operations = operations
    return content


def thicken(source: Path, output: Path) -> None:
    """Adjust only vector width operators and retain paths, text, ticks and transforms."""
    writer = PdfWriter(clone_from=source)
    page = writer.pages[0]
    page.replace_contents(regularize(page.get_contents(), writer))
    seen = set()

    def visit(resources) -> None:
        objects = resources["/XObject"] if "/XObject" in resources else {}
        for name in list(objects):
            ref = objects.raw_get(name)
            if ref.idnum in seen:
                continue
            seen.add(ref.idnum)
            obj = ref.get_object()
            if obj.get("/Subtype") != "/Form":
                continue
            obj.set_data(regularize(obj, writer).get_data())
            if "/Resources" in obj:
                visit(obj["/Resources"])
    visit(page["/Resources"])
    writer.metadata = {"/Title": output.stem, "/Creator": "Matplotlib / SIMAX figure preparation"}
    writer.write(output)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    data = args.archive / "data/archived"
    geometry = data / "geometry/case_results.csv"
    selected = data / "mnist/selected.csv"
    verify(geometry, GEOMETRY_HASH)
    verify(selected, SELECTED_HASH)
    plot_file = args.archive / "source/plot_mnist.py"
    manifest = json.loads((args.archive / "SHA256SUMS.json").read_text(encoding="utf8"))
    verify(plot_file, manifest["source/plot_mnist.py"])
    spec = importlib.util.spec_from_file_location("archived_mnist_plot", plot_file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as temp:
        source = Path(temp)
        draw_geometry(geometry, source / "readout_evidence.pdf")
        module.draw(selected, source / "mnist_transfer.pdf")
        for plot in ["readout_evidence.pdf", "mnist_transfer.pdf"]:
            thicken(source / plot, args.output / plot)


if __name__ == "__main__":
    main()
