"""Compare real photos with each generator using negative reconstruction MAE."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

from reconstruct import METHODS, ROOT, SOURCES


def evaluate(output, require_all):
    pairs = []
    cohort = None
    for model in SOURCES[1:]:
        for method in METHODS:
            folder = output / model / method
            if not (folder / "scores.csv").is_file():
                print(f"Missing scores: {model}/{method}")
                continue
            settings = json.loads((folder / "settings.json").read_text())
            scores = pd.read_csv(folder / "scores.csv")
            expected = {(image_id, source) for image_id in settings["image_ids"] for source in SOURCES}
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
            fingerprint = (settings["manifest_sha256"], set(settings["image_ids"]))
            if cohort is not None and fingerprint != cohort:
                raise ValueError(f"Cannot compare a different set of inputs in {folder}.")
            cohort = fingerprint
            pairs.append((model, method, scores, settings))

    if not pairs or (require_all and len(pairs) != 6):
        raise SystemExit(f"{len(pairs)}/6 conditions complete. No report written.")

    summary = []
    figure, axes = plt.subplots(2, 3, figsize=(11, 6.5), sharex=True, sharey=True,
                                layout="constrained")
    figure.supxlabel("False positive rate")
    figure.supylabel("True positive rate")
    for i, model in enumerate(SOURCES[1:]):
        for j, method in enumerate(METHODS):
            axes[i, j].set_title(f"{model.upper()} · {method}")
            axes[i, j].plot([0, 1], [0, 1], color="0.7", linestyle="--")
            axes[i, j].text(0.5, 0.4, "Pending", ha="center", color="0.4")

    for model, method, scores, settings in pairs:
        ax = axes[SOURCES[1:].index(model), METHODS.index(method)]
        ax.texts[0].remove()
        for fake in SOURCES[1:]:
            subset = scores[scores["source"].isin(("real", fake))]
            labels = subset["source"].eq(fake)
            fake_score = -subset["mae"]
            auroc = roc_auc_score(labels, fake_score)
            fpr, tpr, _ = roc_curve(labels, fake_score)
            ax.plot(fpr, tpr, label=f"{fake.upper()} · {auroc:.3f}")
            summary.append({
                "reconstructor": model,
                "method": method,
                "generated_by": fake,
                "comparison": "own-model" if model == fake else "cross-model",
                "triplets": len(settings["image_ids"]),
                "auroc": auroc,
                "mean_seconds_per_image": scores["seconds"].mean(),
                "median_seconds_per_image": scores["seconds"].median(),
                "hardware": settings["hardware"],
                "dtype": settings["dtype"],
            })
        ax.legend(loc="lower right", fontsize=8, frameon=False)

    report = pd.DataFrame(summary)
    report.to_csv(output / "summary.csv", index=False)
    figure.savefig(output / "roc.png", dpi=180)
    plt.close(figure)
    print(report.round(4).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/reconstruction/full")
    parser.add_argument("--require-all", action="store_true")
    args = parser.parse_args()
    evaluate(args.output, args.require_all)
