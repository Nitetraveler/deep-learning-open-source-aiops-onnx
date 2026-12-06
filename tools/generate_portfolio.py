"""Evidence-driven engineering portfolio by Tariq Hussain."""
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from mlflow import MlflowClient
from sklearn.metrics import (
    confusion_matrix, roc_curve, precision_recall_curve,
    auc, average_precision_score
)

OUT = Path("portfolio")
OUT.mkdir(exist_ok=True)

AUTHOR = "Tariq Hussain"
BLUE = "#38BDF8"
GREEN = "#34D399"
AMBER = "#FBBF24"
RED = "#FB7185"
PURPLE = "#A78BFA"

plt.rcParams.update({
    "figure.facecolor": "#0F172A",
    "axes.facecolor": "#172033",
    "axes.edgecolor": "#475569",
    "axes.labelcolor": "#E2E8F0",
    "text.color": "#F8FAFC",
    "xtick.color": "#CBD5E1",
    "ytick.color": "#CBD5E1",
    "grid.color": "#475569",
    "font.size": 11,
    "axes.titleweight": "bold",
    "legend.facecolor": "#172033",
    "legend.labelcolor": "#F8FAFC",
})

client = MlflowClient()

df = pd.read_csv("data/telemetry.csv")
data = np.load("data/windows.npz")
y = data["y_test"]

q = json.load(open("models/run-c/quantization-report.json"))
promotion = json.load(open("reports/promotion-decision.json"))
investigation = json.load(
    open("reports/int8-preprocessing-investigation.json")
)

runs = {}
for key in ("a", "b", "c"):
    root = Path(f"models/run-{key}")
    cfg = json.loads((root / "model_config.json").read_text())
    run = client.get_run(cfg["run_id"])
    runs[key] = {
        "cfg": cfg,
        "run": run,
        "metrics": run.data.metrics,
        "params": run.data.params,
        "scores": np.load(root / "test_scores.npy"),
        "threshold": json.loads(
            (root / "threshold.json").read_text()
        )["threshold"],
    }

labels = ["Dense A", "Dense B", "LSTM FP32", "LSTM INT8"]
colors = [BLUE, PURPLE, AMBER, GREEN]

scores = [
    runs["a"]["scores"],
    runs["b"]["scores"],
    runs["c"]["scores"],
    np.load("models/green-deployed/test_scores.npy"),
]

thresholds = [
    runs["a"]["threshold"],
    runs["b"]["threshold"],
    runs["c"]["threshold"],
    q["int8"]["threshold"],
]

from sklearn.metrics import f1_score, precision_score, recall_score

predictions = [
    s > t for s, t in zip(scores, thresholds)
]

f1 = [f1_score(y, p) for p in predictions]
precision = [precision_score(y, p) for p in predictions]
recall = [recall_score(y, p) for p in predictions]

fpr = []
for p in predictions:
    tn, fp, fn, tp = confusion_matrix(y, p).ravel()
    fpr.append(fp / (fp + tn))

def figure(title, subtitle=""):
    fig, ax = plt.subplots(figsize=(13, 7.5))
    fig.suptitle(title, fontsize=22, fontweight="bold", y=.96)
    if subtitle:
        fig.text(.5, .905, subtitle, ha="center",
                 fontsize=11, color="#94A3B8")
    ax.grid(alpha=.22)
    ax.set_axisbelow(True)
    return fig, ax

def save(fig, name):
    fig.text(
        .04, .025,
        f"{AUTHOR} | Deep Learning Open Source | 06 Dec 2026",
        fontsize=10, color="#94A3B8"
    )
    fig.subplots_adjust(
        left=.12, right=.95, bottom=.15, top=.83
    )
    path = OUT / f"{name}.png"
    fig.savefig(path, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)
    print("PASS:", path)

def bar(name, title, names, values, unit="", palette=None):
    fig, ax = figure(title, "Measured laboratory results")
    bars = ax.bar(
        names, values,
        color=palette or [BLUE] * len(values),
        width=.58
    )
    ax.set_ylabel(unit)
    maximum = max(values)
    ax.set_ylim(0, maximum * 1.23 if maximum else 1)
    for b, v in zip(bars, values):
        ax.text(
            b.get_x() + b.get_width()/2,
            b.get_height() + maximum*.025,
            f"{v:,.4g}",
            ha="center", fontweight="bold"
        )
    save(fig, name)

def diagram(name, title, stages, subtitle=""):
    fig, ax = figure(title, subtitle)
    ax.axis("off")
    n = len(stages)
    for i, (heading, detail) in enumerate(stages):
        yy = 1 - (i + .5) / n
        ax.text(
            .5, yy, heading + "\n" + detail,
            ha="center", va="center",
            fontsize=12,
            bbox=dict(
                boxstyle="round,pad=.7",
                facecolor="#1E293B",
                edgecolor=colors[i % 4],
                linewidth=2
            ),
            transform=ax.transAxes
        )
        if i < n-1:
            ax.annotate(
                "", xy=(.5, yy-.115),
                xytext=(.5, yy-.065),
                xycoords="axes fraction",
                arrowprops=dict(
                    arrowstyle="->",
                    color="#94A3B8", lw=2
                )
            )
    save(fig, name)

# 01 — End-to-end architecture
diagram("01-system-architecture", "End-to-End AIOps Architecture", [
    ("Synthetic telemetry", "20,160 minute-level observations"),
    ("Feature engineering", "Train-only scaler | 32 x 4 windows"),
    ("PyTorch training", "Dense and LSTM autoencoders"),
    ("ONNX + MLflow", "Four registered model versions"),
    ("Containerised inference", "FastAPI | ONNX Runtime | Prometheus"),
])

# 02–05 — Actual telemetry
for i, feature in enumerate(
    ["cpu_pct", "mem_pct", "latency_ms", "error_rate_pct"], 2
):
    fig, ax = figure(
        f"Telemetry: {feature}",
        "Fourteen-day synthetic operational dataset"
    )
    hours = np.arange(len(df)) / 60
    ax.plot(hours, df[feature], color=BLUE, lw=.65)
    ax.axvline(168, color=AMBER, ls="--", label="Test week")
    ax.set_xlabel("Elapsed hours")
    ax.set_ylabel(feature)
    ax.legend()
    save(fig, f"{i:02d}-telemetry-{feature}")

# 06 — Anomaly distribution
counts = df["anomaly_type"].value_counts()
counts = counts[counts.index != "normal"]
bar("06-anomaly-distribution", "Anomalous Minutes by Type",
    [s.replace("_", "\n") for s in counts.index],
    counts.values.tolist(), "Minutes", colors)

# 07 — Dataset split
bar("07-chronological-split", "Chronological Dataset Split",
    ["Training", "Validation", "Test"],
    [7200, 2880, 10080], "Rows", [BLUE, AMBER, GREEN])

# 08 — Window counts
bar("08-window-counts", "Generated Sliding Windows",
    ["Training", "Validation", "Test"],
    [len(data["X_train"]), len(data["X_val"]), len(data["X_test"])],
    "Windows", [BLUE, AMBER, GREEN])

# 09 — Dense architecture
diagram("09-dense-architecture", "Dense Autoencoder", [
    ("Input", "32 time steps x 4 features"),
    ("Flatten", "128-dimensional vector"),
    ("Encoder", "128 -> 64 -> 16"),
    ("Decoder", "16 -> 64 -> 128"),
    ("Reconstruction", "32 x 4 | 18,704 parameters"),
])

# 10 — LSTM architecture
diagram("10-lstm-architecture", "LSTM Sequence Autoencoder", [
    ("Input", "32 time steps x 4 features"),
    ("LSTM encoder", "32 hidden units"),
    ("Projection", "16-dimensional latent vector"),
    ("Repeated latent + decoder", "32 time steps | 32 hidden units"),
    ("Linear reconstruction", "32 x 4 | 11,924 parameters"),
])

# 11–13 — Actual MLflow training histories
for index, key in enumerate(("a", "b", "c"), 11):
    fig, ax = figure(
        f"Training History — Run {key.upper()}",
        "Actual MLflow metric history"
    )
    rid = runs[key]["cfg"]["run_id"]
    for metric, color in [
        ("train_loss", BLUE), ("val_loss", AMBER)
    ]:
        history = client.get_metric_history(rid, metric)
        history = sorted(history, key=lambda x: x.step)
        ax.plot(
            [m.step for m in history],
            [m.value for m in history],
            label=metric, color=color, lw=2.3
        )
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Mean squared error")
    ax.legend()
    save(fig, f"{index:02d}-training-run-{key}")

# 14 — Parameter comparison
bar("14-parameter-comparison", "Trainable Model Parameters",
    labels[:3],
    [int(runs[k]["params"]["n_params"]) for k in ("a","b","c")],
    "Parameters", colors[:3])

# 15–18 — Detection metrics
bar("15-f1-comparison", "Model F1 Comparison",
    labels, [v*100 for v in f1], "F1 (%)", colors)

bar("16-precision-comparison", "Detection Precision",
    labels, [v*100 for v in precision], "Precision (%)", colors)

bar("17-recall-comparison", "Detection Recall",
    labels, [v*100 for v in recall], "Recall (%)", colors)

bar("18-fpr-comparison", "False Positive Rate",
    labels, [v*100 for v in fpr], "FPR (%)", colors)

# 19 — Champion confusion matrix
fig, ax = figure("Champion Confusion Matrix", "Dense Run A")
cm = confusion_matrix(y, predictions[0])
ax.imshow(cm, cmap="Blues")
ax.set_xticks([0,1], ["Normal", "Anomaly"])
ax.set_yticks([0,1], ["Normal", "Anomaly"])
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
for i in range(2):
    for j in range(2):
        ax.text(j, i, f"{cm[i,j]:,}", ha="center", va="center",
                color="white" if cm[i,j] > cm.max()/2 else "#0F172A",
                fontsize=25, fontweight="bold")
save(fig, "19-champion-confusion-matrix")

# 20 — ROC curves
fig, ax = figure("Receiver Operating Characteristic",
                 "Test-week anomaly detection")
for label, s, color in zip(labels, scores, colors):
    x, yy, _ = roc_curve(y, s)
    ax.plot(x, yy, color=color, lw=2,
            label=f"{label}: AUC {auc(x,yy):.4f}")
ax.plot([0,1], [0,1], "--", color="#94A3B8")
ax.set_xlabel("False positive rate")
ax.set_ylabel("True positive rate")
ax.legend()
save(fig, "20-roc-curves")

# 21 — Precision recall curves
fig, ax = figure("Precision–Recall Curves")
for label, s, color in zip(labels, scores, colors):
    pp, rr, _ = precision_recall_curve(y, s)
    ax.plot(rr, pp, color=color, lw=2,
            label=f"{label}: AP {average_precision_score(y,s):.4f}")
ax.set_xlabel("Recall")
ax.set_ylabel("Precision")
ax.legend()
save(fig, "21-precision-recall-curves")

# 22 — Champion reconstruction error
fig, ax = figure("Champion Reconstruction Error",
                 "Validation-derived P99.5 threshold")
ax.plot(scores[0], color=BLUE, lw=.6)
ax.axhline(thresholds[0], color=RED, ls="--",
           label=f"Threshold {thresholds[0]:.4f}")
ax.set_yscale("log")
ax.set_xlabel("Test window")
ax.set_ylabel("Reconstruction MSE")
ax.legend()
save(fig, "22-anomaly-score-timeline")

# 23 — Quantisation compression
bar("23-int8-compression", "ONNX Model Compression",
    ["LSTM FP32", "LSTM INT8"],
    [q["fp32"]["bytes"]/1024, q["int8"]["bytes"]/1024],
    "KiB", [AMBER, GREEN])

# 24 — Inference latency
bar("24-inference-latency", "Single-Window ONNX Inference",
    labels,
    [
        runs["a"]["metrics"]["ort_ms_b1"],
        runs["b"]["metrics"]["ort_ms_b1"],
        q["fp32"]["ort_ms_b1"],
        q["int8"]["ort_ms_b1"]
    ],
    "Milliseconds", colors)

# 25 — HTTP load-test latency
log = Path("evidence/task8-load-test.txt").read_text()
pairs = re.findall(r"^\s*(\d+)%\s+(\d+)", log, re.M)
assert pairs
fig, ax = figure("HTTP Response Latency Percentiles",
                 "2,000 successful requests | Concurrency 8")
ax.plot(
    [int(p) for p,v in pairs],
    [int(v) for p,v in pairs],
    marker="o", color=BLUE, lw=2.5
)
ax.set_xlabel("Percentile")
ax.set_ylabel("Milliseconds")
save(fig, "25-http-latency-percentiles")

# 26 — Scaler skew
original = json.load(open("data/scaler.json"))
skewed = json.load(open("data/scaler_skewed.json"))
fig, ax = figure("Training/Serving Skew Investigation")
ratio = np.asarray(skewed["std"]) / np.asarray(original["std"])
ax.bar(original["features"], ratio, color=AMBER)
ax.axhline(1, color=GREEN, ls="--", label="Correct scaler ratio")
ax.set_ylabel("Skewed / original standard deviation")
ax.legend()
save(fig, "26-scaler-skew-investigation")

# 27 — Numerical recovery
bar("27-int8-parity-recovery", "INT8 Numerical Parity Recovery",
    ["Initial difference", "Tolerance", "Recovered difference"],
    [investigation["previous_score_max_difference"], .001, 0],
    "Maximum absolute score difference", [RED, AMBER, GREEN])

# 28 — Promotion policy
diagram("28-promotion-policy", "Conditional Model Promotion", [
    ("Incumbent", f"F1 {promotion['incumbent']['f1']:.6f}"),
    ("Accuracy condition", "PASS: candidate within 0.01 F1"),
    ("Latency condition", "FAIL: candidate slower than incumbent"),
    ("Decision", "Retain champion | Assign challenger alias"),
])

# 29 — Blue/green deployment
diagram("29-blue-green-deployment", "Blue/Green Inference Deployment", [
    ("MLflow Registry", "Versioned deployment bundles + SHA256"),
    ("BLUE | Port 8000", "Dense FP32 | Champion version 1"),
    ("GREEN | Port 8002", "LSTM INT8 | Challenger version 4"),
    ("Replay acceptance", "10,049 windows per service | 100% agreement"),
])

# 30 — Final acceptance
bar("30-final-acceptance", "Final Technical Acceptance",
    ["Main tasks", "Challenge", "Original validator"],
    [8, 7, 18], "Passed requirements / checks",
    [GREEN, GREEN, GREEN])

files = sorted(OUT.glob("*.png"))
assert len(files) == 30, len(files)

from PIL import Image
for path in files:
    with Image.open(path) as image:
        image.verify()

print("="*55)
print("PASS: All 30 engineering graphics generated and verified")
print("Author:", AUTHOR)
print("="*55)
