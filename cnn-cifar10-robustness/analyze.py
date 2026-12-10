"""Verify saved predictions, aggregate paired runs, and generate figures."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib import font_manager
from torchvision.datasets import CIFAR10

from experiment import CASES, GROUPS, LEVELS, SEEDS, SEEN, UNSEEN, case_key, eval_images, generator


GROUP_LABELS = {"A": "基线", "B": "噪声增强", "C": "模糊增强", "D": "混合增强"}
KIND_LABELS = {
    "noise": "高斯噪声", "gaussian_blur": "高斯模糊",
    "motion_blur": "运动模糊", "low_light": "低亮度",
}
CLASS_LABELS = ("飞机", "汽车", "鸟", "猫", "鹿", "狗", "青蛙", "马", "船", "卡车")
COLORS = {"A": "#4B5563", "B": "#0072B2", "C": "#C65319", "D": "#00856A"}
MARKERS = {"A": "o", "B": "s", "C": "^", "D": "D"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def metric_stats(values):
    return {"mean": float(np.mean(values)), "sd": float(np.std(values, ddof=1))}


def verify_and_aggregate(runs, dataset, manifest):
    truth = np.asarray(dataset.targets)
    records = []
    epochs = []
    class_rows = []
    keys = [case_key(*condition) for condition in CASES]
    for group in GROUPS:
        for seed in SEEDS:
            folder = runs / f"{group}-{seed}"
            record = read_json(folder / "metrics.json")
            history = read_json(folder / "history.json")
            assert (record["group"], record["seed"]) == (group, seed), folder
            assert [row["epoch"] for row in history] == list(range(1, manifest["epochs"] + 1)), folder
            assert np.isfinite([row["train_loss"] for row in history]).all(), folder
            best = max(history, key=lambda row: row["val_accuracy"])
            assert (record["best_epoch"], record["best_val_accuracy"]) == (best["epoch"], best["val_accuracy"]), folder
            epochs.extend({"group": group, "seed": seed, **row} for row in history)
            with np.load(folder / "predictions.npz") as pred:
                assert np.array_equal(pred["labels"], truth), folder
                for key in keys:
                    assert pred[key].shape == truth.shape and ((pred[key] >= 0) & (pred[key] < 10)).all(), (folder, key)
                    accuracy = float(np.mean(pred[key] == truth) * 100)
                    assert np.isclose(accuracy, record["scores"][key]), (folder, key)
                    for index, name in enumerate(dataset.classes):
                        mask = truth == index
                        class_rows.append(
                            {
                                "group": group, "seed": seed, "condition": key, "class": name,
                                "accuracy_pct": float(np.mean(pred[key][mask] == truth[mask]) * 100),
                            }
                        )
            scores = record["scores"]
            for label, kinds in (("seen_mean", SEEN), ("unseen_mean", UNSEEN)):
                expected = np.mean([scores[case_key(kind, level)] for kind in kinds for level in (1, 2, 3)])
                assert np.isclose(expected, scores[label]), (folder, label)
            scores["drop_unseen"] = scores["clean"] - scores["unseen_mean"]
            scores["drop_seen"] = scores["clean"] - scores["seen_mean"]
            for kind in LEVELS:
                scores[f"{kind}_mean"] = float(np.mean([scores[case_key(kind, level)] for level in (1, 2, 3)]))
            records.append(record)
    stats = {
        group: {
            key: metric_stats([row["scores"][key] for row in records if row["group"] == group])
            for key in records[0]["scores"]
        }
        for group in GROUPS
    }
    score_map = {(row["group"], row["seed"]): row["scores"] for row in records}
    paired = []
    for group, reference in (("B", "A"), ("C", "A"), ("D", "A"), ("D", "B"), ("D", "C")):
        for seed in SEEDS:
            pair = score_map[group, seed], score_map[reference, seed]
            row = {"group": group, "reference": reference, "seed": seed}
            row.update({key: pair[0][key] - pair[1][key] for key in pair[0]})
            paired.append(row)
    return records, epochs, class_rows, stats, paired


def configure_style():
    fonts = ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "sans-serif")
    installed = {entry.name for entry in font_manager.fontManager.ttflist}
    selected = next((font for font in fonts if font in installed), "sans-serif")
    plt.rcParams.update(
        {
            "font.family": selected, "font.size": 11, "axes.unicode_minus": False,
            "axes.spines.top": False, "axes.spines.right": False,
            "axes.spines.left": False, "axes.spines.bottom": False,
            "axes.labelcolor": "#27364B", "axes.titlecolor": "#16283B",
            "xtick.color": "#34475B", "ytick.color": "#34475B",
            "text.color": "#172C43", "svg.fonttype": "path",
        }
    )


def save_figure(fig, output, name):
    for suffix in ("png", "svg"):
        fig.savefig(output / f"{name}.{suffix}", dpi=260, facecolor="white")
    plt.close(fig)


def robustness_figure(stats, output):
    fig, axes = plt.subplots(2, 2, figsize=(10.0, 6.3), sharex=True, sharey=True)
    keys = tuple(LEVELS)
    conditions = [case_key(*condition) for condition in CASES]
    minimum = min(
        stats[group][key]["mean"] - stats[group][key]["sd"]
        for group in GROUPS for key in conditions
    )
    maximum = max(stats[group]["clean"]["mean"] + stats[group]["clean"]["sd"] for group in GROUPS)
    for ax, kind in zip(axes.flat, keys):
        title = KIND_LABELS[kind]
        if kind in UNSEEN:
            title += "（训练未见）"
        ax.set_title(title, loc="left", pad=8, weight="bold")
        for group in GROUPS:
            points = [stats[group]["clean"]] + [
                stats[group][case_key(kind, level)] for level in range(1, 4)
            ]
            ax.errorbar(
                range(4), [point["mean"] for point in points], yerr=[point["sd"] for point in points],
                color=COLORS[group], marker=MARKERS[group], capsize=3, lw=1.7, ms=4,
                label=f"{group} {GROUP_LABELS[group]}",
            )
        ax.set_xticks(range(4), ("原图", "轻", "中", "重"))
        ax.set_ylim(max(0, 5 * np.floor((minimum - 2) / 5)), min(100, 5 * np.ceil((maximum + 2) / 5)))
        ax.grid(axis="y", color="#DDE4ED", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
    for ax in axes[:, 0]:
        ax.set_ylabel("准确率（%）")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=4, frameon=False)
    fig.subplots_adjust(left=0.102, right=0.98, top=0.88, bottom=0.08, wspace=0.20, hspace=0.32)
    save_figure(fig, output, "severity_curves")


def class_figure(class_rows, output):
    accuracy = {
        (row["group"], row["seed"], row["condition"], row["class"]): row["accuracy_pct"]
        for row in class_rows
    }
    classes = list(dict.fromkeys(row["class"] for row in class_rows))
    differences = np.array(
        [
            [
                np.mean(
                    [
                        accuracy["D", seed, case_key(kind, level), cls]
                        - accuracy["A", seed, case_key(kind, level), cls]
                        for seed in SEEDS for level in (1, 2, 3)
                    ]
                )
                for cls in classes
            ]
            for kind in UNSEEN
        ]
    )
    fig, ax = plt.subplots(figsize=(10.0, 3.15))
    positions = np.arange(len(classes))
    for index, kind in enumerate(UNSEEN):
        ax.bar(positions + (index - 0.5) * 0.34, differences[index], width=0.32,
               label=KIND_LABELS[kind], color=("#0072B2", "#C65319")[index])
    ax.axhline(0, color="#53637A", linewidth=0.8)
    ax.set_xticks(positions, CLASS_LABELS)
    ax.set_ylabel("D − A（百分点）")
    ax.grid(axis="y", color="#DDE4ED", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.20), ncol=2, frameon=False)
    fig.subplots_adjust(left=0.10, right=0.98, bottom=0.15, top=0.80)
    save_figure(fig, output, "class_deltas")
    return {kind: dict(zip(classes, differences[index].tolist())) for index, kind in enumerate(UNSEEN)}


def case_figure(runs, dataset, output):
    examples = []
    discordance = []
    seed = SEEDS[1]
    level = 2
    with np.load(runs / f"A-{seed}" / "predictions.npz") as base, np.load(
        runs / f"D-{seed}" / "predictions.npz"
    ) as mixed:
        truth = base["labels"]
        both_clean = (base["clean"] == truth) & (mixed["clean"] == truth)
        for kind in UNSEEN:
            key = case_key(kind, level)
            gains = np.flatnonzero(both_clean & (base[key] != truth) & (mixed[key] == truth))
            losses = np.flatnonzero(both_clean & (base[key] == truth) & (mixed[key] != truth))
            discordance.append({"kind": kind, "both_clean": int(both_clean.sum()), "A_wrong_D_right": len(gains), "A_right_D_wrong": len(losses)})
            for direction, indices in (("D 修正", gains), ("D 新增错误", losses)):
                if not len(indices):
                    continue
                index = int(indices[0])
                examples.append(
                    {
                        "kind": kind, "level": level, "direction": direction, "index": index,
                        "truth": int(truth[index]), "A": int(base[key][index]), "D": int(mixed[key][index]),
                    }
                )
    if not examples:
        return {"seed": seed, "examples": examples, "discordance": discordance}
    fig, axes = plt.subplots(2, len(examples), figsize=(9.6, 4.45), squeeze=False)
    for col, example in enumerate(examples):
        index = example["index"]
        raw = torch.as_tensor(dataset.data[index:index + 1])
        kind = example["kind"]
        altered = eval_images(raw, kind, level, generator(raw.device, 23010 + level))
        panels = (raw[0].numpy(), altered[0].permute(1, 2, 0).numpy())
        for row, panel in enumerate(panels):
            ax = axes[row, col]
            ax.imshow(panel, interpolation="nearest")
            ax.set_axis_off()
        axes[0, col].set_title(
            f"{KIND_LABELS[kind]} · {example['direction']}\n#{index} 原图 · 真值 {CLASS_LABELS[example['truth']]}",
            fontsize=10, linespacing=1.5,
        )
        axes[1, col].set_title(
            f"A {CLASS_LABELS[example['A']]}   D {CLASS_LABELS[example['D']]}",
            fontsize=10, pad=5,
        )
    fig.subplots_adjust(left=0.035, right=0.965, top=0.85, bottom=0.03, wspace=0.20, hspace=0.36)
    save_figure(fig, output, "prediction_examples")
    return {"seed": seed, "examples": examples, "discordance": discordance}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    manifest = read_json(args.runs / "manifest.json")
    dataset = CIFAR10(args.data, train=False, download=False)
    if manifest["test_size"] != len(dataset):
        parser.error("analysis requires the complete CIFAR-10 test set")
    records, epochs, class_rows, stats, paired = verify_and_aggregate(args.runs, dataset, manifest)
    args.out.mkdir(parents=True, exist_ok=True)
    figures = args.out / "figures"
    figures.mkdir(exist_ok=True)
    configure_style()
    robustness_figure(stats, figures)
    class_deltas = class_figure(class_rows, figures)
    cases = case_figure(args.runs, dataset, figures)
    run_rows = []
    for row in records:
        run_rows.append({**{key: value for key, value in row.items() if key != "scores"}, **row["scores"]})
    group_rows = [
        {"group": group, "metric": metric, "mean": point["mean"], "sample_sd": point["sd"]}
        for group in GROUPS for metric, point in stats[group].items()
    ]
    for name, rows in (
        ("runs", run_rows), ("group_summary", group_rows), ("paired_deltas", paired),
        ("epoch_history", epochs), ("class_accuracy", class_rows),
    ):
        write_csv(args.out / f"{name}.csv", rows)
    summary = {
        "manifest": manifest, "runs": records, "stats": stats,
        "paired": paired, "class_deltas": class_deltas, "cases": cases,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    for group in GROUPS:
        line = " | ".join(
            f"{key}: {stats[group][key]['mean']:.2f} ± {stats[group][key]['sd']:.2f}"
            for key in ("clean", "seen_mean", "unseen_mean")
        )
        print(f"{group} | {line}")
    print(f"Verified {len(records)} runs, {len(CASES)} test conditions per run.")


if __name__ == "__main__":
    main()
