"""Rebuild the tables and figures in the README from results/*/log.txt.

    python scripts/analyze_results.py
"""
import csv
import json
import math
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
LAMBDA_HOLD_THRESHOLD = 0.0175  # |X/E| needed for D to leave m=1 when lambda=5

LABELS = {
    "confirm_A_s42_v1": "A (control)",
    "confirm_B_s42_v1": "B (cosine)",
    "confirm_C_s42_v1": "C (GradVac)",
    "confirm_D_s42_v1": "D (predictive)",
    "confirm_A_s42_v3": "A, long decay",
    "confirm_C_s42_v3": "C, long decay",
    "confirm_A_s42_v2": "A, 1.5x LR",
}


def load(name):
    text = (ROOT / "results" / name / "log.txt").read_text()
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def probes(epochs):
    return [p for e in epochs for p in e.get("train_gradient_probes", [])]


def mean(values):
    values = list(values)
    return sum(values) / len(values)


runs = {name: load(name) for name in LABELS}
FIG.mkdir(exist_ok=True)

rows = []
for name, epochs in runs.items():
    for e in epochs:
        ap, ap50, ap75, aps, apm, apl = e["test_coco_eval_bbox"][:6]
        common = [p["cosine"] for p in e["train_gradient_probes"]
                  if p["cosine"] is not None and p["step"] % 20 == 0]
        rows.append(dict(
            run=name, epoch=e["epoch"] + 1,
            AP=100 * ap, AP50=100 * ap50, AP75=100 * ap75,
            APs=100 * aps, APm=100 * apm, APl=100 * apl,
            det_loss=e["train_loss_det"], dsi_raw=e["train_loss_dsi_raw"],
            aifi_ratio_pct=e["train_gam_aifi_ratio_pct"],
            lambda_gam=e["train_gam_lambda"],
            lambda_effective=e["train_dsi_lambda_effective"],
            mean_cosine=mean(common),
            conflict_pct=100 * mean(c < 0 for c in common),
            train_min=e["train_epoch_seconds"] / 60,
            probe_sec=e["train_gradient_probe_seconds"],
            peak_mib=e["train_peak_allocated_mib"],
        ))

with open(ROOT / "results" / "summary.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows({k: round(v, 4) if isinstance(v, float) else v
                      for k, v in r.items()} for r in rows)

for r in rows:
    if r["epoch"] == 3:
        print(f'{r["run"]}: AP {r["AP"]:.2f} AP50 {r["AP50"]:.2f} AP75 {r["AP75"]:.2f} '
              f'APs {r["APs"]:.2f} APm {r["APm"]:.2f} APl {r["APl"]:.2f}')
for name, epochs in runs.items():
    print(name, "train min", round(sum(e["train_epoch_seconds"] for e in epochs) / 60, 2),
          "AIFI %", [round(e["train_gam_aifi_ratio_pct"], 2) for e in epochs])

# B: size of the weight change
b = [p for p in probes(runs["confirm_B_s42_v1"]) if p["cosine"] is not None]
ratio = [p["lambda_effective"] / p["lambda_gam"] for p in b]
print("B probes", len(b), "raised", sum(x > 1 for x in ratio), "lowered", sum(x < 1 for x in ratio),
      "mean multiplier", round(mean(ratio), 4))

# C: how far surgery moved the shared AIFI gradient, relative to that gradient
for name in ("confirm_C_s42_v1", "confirm_C_s42_v3"):
    c = [p for p in probes(runs[name]) if p.get("cosine_after") is not None]
    gains = [p["cosine_after"] - p["cosine"] for p in c]
    changed = [g for g in gains if g > 1e-8]
    shares = []
    for p in c:
        cos, after, nd, ns, lam = (p["cosine"], p["cosine_after"], p["det_l2"],
                                   p["dsi_l2"], p["lambda_gam"])
        delta = 0.0
        if after - cos > 1e-8:
            delta = after * math.sqrt(1 - cos ** 2) / math.sqrt(1 - after ** 2) - cos
        total = math.sqrt(nd ** 2 + (lam * ns) ** 2 + 2 * lam * nd * ns * cos)
        shares.append(lam * delta * ns / total)
    shares.sort()
    print(name, "valid", len(c), "corrected", len(changed), "mean gain", round(mean(changed), 4),
          "conflicts removed", sum(p["cosine"] < 0 <= p["cosine_after"] for p in c),
          "correction/AIFI grad: mean %.3f%% median %.3f%%" %
          (100 * mean(shares), 100 * shares[len(shares) // 2]))

# D: decisions, and the quantity that had to cross the threshold
d = probes(runs["confirm_D_s42_v1"])
print("D multipliers", Counter(p.get("multiplier") for p in d))
x_over_e = [p["cosine"] * p["dsi_l2"] / p["det_l2"] for p in d if p["cosine"] is not None]
print("D |X/E| mean %.5f max %.5f over threshold %d of %d" %
      (mean(map(abs, x_over_e)), max(map(abs, x_over_e)),
       sum(abs(v) > LAMBDA_HOLD_THRESHOLD for v in x_over_e), len(x_over_e)))
a = probes(runs["confirm_A_s42_v1"])
print("weighted DSI / detection grad norm, A: %.4f" %
      mean(5 * p["dsi_l2"] / p["det_l2"] for p in a if p["cosine"] is not None))

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25})
COLORS = ["#333333", "#0072B2", "#D55E00", "#009E73"]
main = list(LABELS)[:4]

fig, ax = plt.subplots(figsize=(6.2, 3.2))
for name, color, marker in zip(main, COLORS, "osD^"):
    ax.plot([1, 2, 3], [100 * e["test_coco_eval_bbox"][0] for e in runs[name]],
            marker=marker, color=color, label=LABELS[name])
ax.set(xlabel="Epoch", ylabel="AP (%)", xticks=[1, 2, 3])
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(FIG / "ap_by_epoch.png", dpi=200)

fig, ax = plt.subplots(figsize=(6.2, 3.2))
names = list(LABELS)
values = [100 * runs[n][-1]["test_coco_eval_bbox"][0] for n in names]
ax.barh([LABELS[n] for n in names], values, color="#0072B2")
for i, v in enumerate(values):
    ax.text(v + 0.04, i, f"{v:.2f}", va="center")
ax.set(xlabel="Final-epoch AP (%), axis starts at 53", xlim=(53, 55.4))
ax.invert_yaxis()
ax.grid(axis="y", visible=False)
fig.tight_layout()
fig.savefig(FIG / "final_ap.png", dpi=200)

fig, ax = plt.subplots(figsize=(6.2, 3.0))
ax.hist([p["cosine"] for p in probes(runs["confirm_C_s42_v1"]) if p.get("cosine_after") is not None],
        bins=60, alpha=0.65, color="#333333", label="before surgery")
ax.hist([p["cosine_after"] for p in probes(runs["confirm_C_s42_v1"]) if p.get("cosine_after") is not None],
        bins=60, alpha=0.55, color="#D55E00", label="after surgery")
ax.axvline(0, color="black", linewidth=0.8)
ax.set(xlabel="cos(detection gradient, DSI gradient) on AIFI, run C", ylabel="Steps")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(FIG / "gradvac_cosine.png", dpi=200)

# Held-out evaluation: 1,000 val2017 images, see scripts/extract_heldout.py
HELD = ROOT / "results" / "heldout_val1000"
with open(HELD / "metrics.csv") as f:
    held = {r["model"]: r for r in csv.DictReader(f)}
with open(HELD / "per_class_ap.csv") as f:
    classes = list(csv.DictReader(f))

order = ["pretrained", "A", "B", "C", "D"]
names = ["Pretrained", "A (control)", "B (cosine)", "C (GradVac)", "D (predictive)"]
values = [float(held[m]["AP"]) for m in order]
fig, ax = plt.subplots(figsize=(6.2, 2.8))
ax.barh(names, values, color=["#333333"] + ["#0072B2"] * 4)
for i, v in enumerate(values):
    ax.text(v + 0.4, i, f"{v:.2f}", va="center")
ax.set(xlabel="AP (%) on 1,000 held-out val2017 images", xlim=(0, 56))
ax.invert_yaxis()
ax.grid(axis="y", visible=False)
fig.tight_layout()
fig.savefig(FIG / "heldout_ap.png", dpi=200)

pairs = [(float(r["pretrained"]), float(r["A"])) for r in classes]
pairs = [(x, y) for x, y in pairs if not (math.isnan(x) or math.isnan(y))]
fig, ax = plt.subplots(figsize=(4.4, 4.2))
ax.scatter(*zip(*pairs), s=14, color="#0072B2")
ax.plot([0, 100], [0, 100], color="black", linewidth=0.8)
ax.set(xlabel="Pretrained AP per class (%)", ylabel="Run A AP per class (%)",
       xlim=(0, 100), ylim=(0, 100), aspect="equal")
fig.tight_layout()
fig.savefig(FIG / "heldout_per_class.png", dpi=200)

for m in order:
    print("held-out", m, "AP", held[m]["AP"], "AP50", held[m]["AP50"])
print("classes", len(pairs), "A below pretrained", sum(y < x for x, y in pairs),
      "above", sum(y > x for x, y in pairs))

# Diagnostics: batch norm re-estimation and the gentler fine-tuning recipe
order = ["pretrained", "A_frozen", "bn_recal", "A"]
names = ["Pretrained", "A, frozen BN + low LR", "Pretrained, BN re-estimated", "A, original recipe"]
values = [float(held[m]["AP"]) for m in order]
fig, ax = plt.subplots(figsize=(6.2, 2.4))
ax.barh(names, values, color=["#333333", "#009E73", "#E69F00", "#0072B2"])
for i, v in enumerate(values):
    ax.text(v + 0.4, i, f"{v:.2f}", va="center")
ax.set(xlabel="AP (%) on 1,000 held-out val2017 images", xlim=(0, 56))
ax.invert_yaxis()
ax.grid(axis="y", visible=False)
fig.tight_layout()
fig.savefig(FIG / "diagnostics_ap.png", dpi=200)

for e in load("diag_A_bnfrozen_lowlr"):
    print("gentler A epoch", e["epoch"] + 1, "AIFI %", round(e["train_gam_aifi_ratio_pct"], 2),
          "lambda used", round(e["train_dsi_lambda_effective"], 2),
          "next", round(e["train_gam_lambda_next"], 2),
          "training-split AP", round(100 * e["test_coco_eval_bbox"][0], 2))
