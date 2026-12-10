"""Compare real photos with each generator using negative reconstruction MAE."""

import argparse
import json
from itertools import groupby
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

from reconstruct import METHODS, ROOT, SOURCES


MODEL_NAMES = {"sd35": "SD3.5", "flux": "FLUX", "dalle3": "DALL·E 3", "midjourney-v5": "Midjourney v5"}
METHOD_NAMES = {"vae": "VAE only", "one-step": "One-step denoising", "ode": "ODE inversion"}


def roc_panels(grid):
    figure = plt.figure(figsize=(11, 3.35 * len(grid)), layout="constrained", facecolor="#f8fafc")
    rows = [[(model, list(block)) for model, block in groupby(conditions, key=lambda pair: pair[0])]
            for conditions in grid]
    widths = [width for _, block in rows[0] for width in [1] * len(block) + [0.13]]
    layout = figure.add_gridspec(len(rows), len(widths), width_ratios=widths)
    positions = {}
    for row, blocks in enumerate(rows):
        column = 0
        for model, block in blocks:
            for condition in block:
                positions[condition] = figure.add_subplot(layout[row, column], facecolor="white")
                column += 1
            header = figure.add_subplot(layout[row, column], facecolor="#e1e7ed")
            column += 1
            header.set(xticks=[], yticks=[])
            for spine in header.spines.values():
                spine.set_color("#a0a8b0")
            header.text(0.5, 0.5, MODEL_NAMES.get(model, model.upper()), transform=header.transAxes,
                        ha="center", va="center", rotation=270, fontsize=12, fontweight="bold", color="#242a30")

    for (_, method), ax in positions.items():
        ax.set(xlim=(0, 1), ylim=(0, 1), xticks=np.linspace(0, 1, 6), yticks=np.linspace(0, 1, 6))
        ax.set_title(METHOD_NAMES[method], fontsize=11, fontweight="semibold", color="#242a30", pad=8)
        ax.tick_params(labelsize=9, colors="#454b51", length=3)
        ax.label_outer()
        for spine in ax.spines.values():
            spine.set_color("#a0a8b0")
        ax.set_axisbelow(True)
        ax.grid(color="#e5e8eb", linewidth=0.7)
        ax.plot([0, 1], [0, 1], color="#777d82", linestyle=":", linewidth=1.2)
        ax.set_prop_cycle(color=["#303030", "#a14f11", "#a52820", "#70583b"],
                          linestyle=["-", "--", "-.", ":"])
        ax.text(0.5, 0.4, "Pending", ha="center", color="#62676c")

    figure.supxlabel("False positive rate", fontsize=11, color="#242a30")
    figure.supylabel("True positive rate", fontsize=11, color="#242a30")
    return figure, positions


def evaluate(output, require_all, one_method_per_model=False, flow_input=None):
    pairs = []
    cohort = None
    flow_manifest = None
    for model in SOURCES[1:]:
        for method in METHODS:
            split_flow = flow_input is not None and method != "vae"
            folder = (flow_input if split_flow else output) / model / method
            if not (folder / "scores.csv").is_file():
                print(f"Missing scores: {model}/{method}")
                continue
            settings = json.loads((folder / "settings.json").read_text())
            scores = pd.read_csv(folder / "scores.csv")
            sources = tuple(settings.get("sources", SOURCES))
            expected = {(image_id, source) for image_id in settings["image_ids"] for source in sources}
            observed = set(zip(scores["image_id"], scores["source"]))
            if not observed <= expected or len(observed) != len(scores):
                raise ValueError(f"Unexpected or duplicate score rows in {folder}")
            if observed != expected:
                print(f"Incomplete scores: {model}/{method} ({len(observed)}/{len(expected)} images)")
                continue
            if settings["model"] != model or settings["method"] != method:
                raise ValueError(f"Settings disagree with the condition in {folder}")
            if not np.isfinite(scores[["mae", "seconds"]].to_numpy()).all():
                raise ValueError(f"Non-finite scores or runtimes in {folder}")
            manifest_hash = settings["manifest_sha256"]
            if split_flow:
                if flow_manifest is not None and manifest_hash != flow_manifest:
                    raise ValueError(f"The flow methods used different manifests in {folder}.")
                flow_manifest = manifest_hash
                # Empty-caption reruns record the original cohort's manifest as their reference.
                manifest_hash = settings.get("reference_manifest_sha256", manifest_hash)
            fingerprint = (manifest_hash, set(settings["image_ids"]), sources)
            if cohort is not None and fingerprint != cohort:
                raise ValueError(f"Cannot compare a different set of inputs in {folder}.")
            cohort = fingerprint
            pairs.append((model, method, scores, settings))

    if not pairs or (require_all and len(pairs) != 6):
        raise SystemExit(f"{len(pairs)}/6 conditions complete. No report written.")
    if one_method_per_model and (len(pairs) != 2 or {row[0] for row in pairs} != set(SOURCES[1:])):
        raise SystemExit("Expected one completed method for SD3.5 and one for FLUX. No report written.")

    summary = []
    grid = [[(model, method) for model, method, _, _ in pairs]] if one_method_per_model else [
        [(model, method) for method in METHODS] for model in SOURCES[1:]
    ]
    figure, positions = roc_panels(grid)

    for model, method, scores, settings in pairs:
        ax = positions[model, method]
        ax.texts[0].remove()
        for fake in settings.get("sources", SOURCES)[1:]:
            subset = scores[scores["source"].isin(("real", fake))]
            labels = subset["source"].eq(fake)
            fake_score = -subset["mae"]
            auroc = roc_auc_score(labels, fake_score)
            fpr, tpr, _ = roc_curve(labels, fake_score)
            ax.plot(fpr, tpr, linewidth=2.2, label=MODEL_NAMES.get(fake, fake.upper()))
            comparison = "external-generator"
            if fake in SOURCES:
                comparison = "own-model" if model == fake else "cross-model"
            summary.append({
                "reconstructor": model,
                "method": method,
                "generated_by": fake,
                "comparison": comparison,
                "triplets": len(settings["image_ids"]),
                "auroc": auroc,
                "mean_seconds_per_image": scores["seconds"].mean(),
                "median_seconds_per_image": scores["seconds"].median(),
                "hardware": settings["hardware"],
                "dtype": settings["dtype"],
            })
        ax.legend(loc="lower right", title="Generator", title_fontsize=8, fontsize=9,
                  facecolor="white", edgecolor="#d8dce0", framealpha=0.95)

    report = pd.DataFrame(summary)
    report.to_csv(output / "summary.csv", index=False)
    figure.savefig(output / "roc.png", dpi=180, bbox_inches="tight")
    figure.savefig(output / "roc_curves.pdf", bbox_inches="tight")
    plt.close(figure)
    print(report.round(4).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/reconstruction/full")
    parser.add_argument("--flow-input", type=Path,
                        help="Read one-step and ODE scores from a separate run directory.")
    completion = parser.add_mutually_exclusive_group()
    completion.add_argument("--require-all", action="store_true")
    completion.add_argument("--one-method-per-model", action="store_true")
    args = parser.parse_args()
    evaluate(args.output, args.require_all, args.one_method_per_model, args.flow_input)
