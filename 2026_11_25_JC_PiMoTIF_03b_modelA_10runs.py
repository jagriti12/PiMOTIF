# %% [markdown]
# # PiMoTIF 03b - Model A repeated 10 times (25 Nov 2026)
#
# **What this does:** runs the Model A baseline 10 times, each with a
# different random seed, and reports every run plus mean ± SD.
#
# **Why:** one run tells you the score; ten runs tell you how much the score
# moves just from randomness (which tracks land in which fold, which trees the
# forest grows). A difference between Models A, B and C only counts if it is
# bigger than this run-to-run spread.
#
# **Rule for the project:** develop with single runs; for the final
# comparison, Models A, B and C are each run 10 times with these same 10 seeds
# and reported as mean ± SD.
#
# **What changes between runs:** only the seed, which sets
#   1. how the library movies are split into the 5 cross-validation folds
#   2. the Random Forest's random choices (bootstrap samples, features tried)
# Everything else is identical to notebook 03 (19 features, fixed settings).
#
# **Output:** `ML_Analysis/classification/model_A_baseline/19_features/repeats/`

# %%
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, recall_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline

HERE = Path(__file__).parent if "__file__" in globals() else Path.cwd()
sys.path.insert(0, str(HERE.parents[1] / "02_features"))   # ML_Codes/02_features
from pimotif_features import FEATURE_NAMES                   # the 19 features

ROOT = Path(os.environ.get("PIMOTIF_ROOT", r"Z:/Lab/Jagriti/DATA_EXTRACTED/ALL_FOVS"))
FEAT = ROOT / "ML" / "ML_Analysis" / "features"
SIM = ROOT / "ML" / "ML_Analysis" / "simulations_v2"
OUT = ROOT / "ML" / "ML_Analysis" / "classification" / "model_A_baseline" / "19_features" / "repeats"
OUT.mkdir(parents=True, exist_ok=True)

SEEDS = list(range(2026, 2036))     # 10 seeds; 2026 is the seed of the original run
CLASSES = ["immobile", "normal", "restricted", "corralled", "directed"]
N_FOLDS = 5


def new_model(seed):
    """Same pipeline and settings as notebook 03; only the seed changes."""
    rf = RandomForestClassifier(n_estimators=500, class_weight="balanced",
                                max_features="sqrt", min_samples_leaf=1,
                                n_jobs=-1, random_state=seed)
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), rf)


# %%
# ---- data (identical to notebook 03) ----------------------------------------
library = pd.read_parquet(FEAT / "features_library.parquet")
live = pd.read_parquet(FEAT / "features_reference_live.parquet")
obstacles = pd.read_parquet(FEAT / "features_heldout_obstacles.parquet")
gate = pd.read_csv(SIM / "tables" / "gate.csv")
SRG_CUTOFF = float(gate.loc[gate["what"] == "95th percentile", "my real fixed"].iloc[0])

X_lib, y_lib = library[FEATURE_NAMES], library.kind.to_numpy()
groups = library.movie_id.to_numpy()
confined = live.kind.isin(["restricted", "corralled"]).to_numpy()
srg_immobile_confined = 100 * np.mean(live.sRg.to_numpy()[confined] < SRG_CUTOFF)
print(f"{len(library):,} library tracks | {len(live):,} live test | {len(obstacles):,} obstacles")

# %%
# ---- the 10 runs ----------------------------------------------------------
def confusion_pct(true, pred):
    """Rows = true motion type, columns = what the model said; each row adds to 100%."""
    cm = confusion_matrix(true, pred, labels=CLASSES).astype(float)
    return 100 * cm / cm.sum(axis=1, keepdims=True)


rows = []
CM_CV, CM_LIVE, IMM, OBS = [], [], [], []      # one entry per run
for seed in SEEDS:
    t0 = time.time()
    # (1) cross-validation on the library, split by movie
    cv = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    cv_pred = np.empty(len(y_lib), dtype=object)
    for tr, te in cv.split(X_lib, y_lib, groups):
        cv_pred[te] = new_model(seed).fit(X_lib.iloc[tr], y_lib[tr]).predict(X_lib.iloc[te])
    # (2) train on the whole library, test on the live-condition test set
    model = new_model(seed).fit(X_lib, y_lib)
    p_live = model.predict(live[FEATURE_NAMES])
    p_obs = model.predict(obstacles[FEATURE_NAMES])
    rec = recall_score(live.kind, p_live, labels=CLASSES, average=None)
    row = {"seed": seed,
           "library CV balanced accuracy": balanced_accuracy_score(y_lib, cv_pred),
           "live test balanced accuracy": balanced_accuracy_score(live.kind, p_live)}
    row.update({f"live recall {k}": r for k, r in zip(CLASSES, rec)})
    row["restricted+corralled called immobile (%)"] = 100 * np.mean(p_live[confined] == "immobile")
    row["obstacles called restricted (%)"] = 100 * np.mean(p_obs == "restricted")
    rows.append(row)
    # keep the full tables of this run too, for the mean ± SD plots
    CM_CV.append(confusion_pct(y_lib, cv_pred))
    CM_LIVE.append(confusion_pct(live.kind.to_numpy(), p_live))
    IMM.append([100 * np.mean(p_live[live.kind.to_numpy() == k] == "immobile") for k in CLASSES])
    OBS.append([100 * np.mean(p_obs == k) for k in CLASSES])
    print(f"run {len(rows):2d} (seed {seed}): CV {row['library CV balanced accuracy']:.3f} | "
          f"live {row['live test balanced accuracy']:.3f} | {time.time() - t0:.0f} s", flush=True)

RUNS = pd.DataFrame(rows).set_index("seed")
SUMMARY = pd.DataFrame({"mean": RUNS.mean(), "SD": RUNS.std(),
                        "min": RUNS.min(), "max": RUNS.max()})
RUNS.round(3).to_csv(OUT / "modelA_10runs_each_run.csv")
SUMMARY.round(3).to_csv(OUT / "modelA_10runs_summary.csv")
print(f"\nsRg cutoff, restricted+corralled called immobile: {srg_immobile_confined:.1f}% (no randomness)")
print(SUMMARY.round(3).to_string())

# the full tables as mean and SD over the 10 runs
CM_CV, CM_LIVE, IMM, OBS = map(np.array, (CM_CV, CM_LIVE, IMM, OBS))
idx_t, idx_s = [f"true {k}" for k in CLASSES], [f"said {k}" for k in CLASSES]
for name, arr in [("confusion_library_cv", CM_CV), ("confusion_live_test", CM_LIVE)]:
    for stat, f in [("mean", np.mean), ("sd", np.std)]:
        pd.DataFrame(f(arr, axis=0, **({"ddof": 1} if stat == "sd" else {})),
                     index=idx_t, columns=idx_s).round(1).to_csv(OUT / f"{name}_pct_{stat}.csv")
SRG_IMM = [100 * np.mean(live.sRg.to_numpy()[live.kind.to_numpy() == k] < SRG_CUTOFF) for k in CLASSES]
pd.DataFrame({"sRg cutoff: % called immobile": SRG_IMM,
              "Model A: mean %": IMM.mean(0), "Model A: SD": IMM.std(0, ddof=1)},
             index=CLASSES).round(1).to_csv(OUT / "called_immobile_srg_vs_modelA_10runs.csv")
pd.DataFrame({"mean %": OBS.mean(0), "SD": OBS.std(0, ddof=1)},
             index=CLASSES).round(1).to_csv(OUT / "heldout_obstacles_calls_10runs.csv")

# %%
# ---- figure: every run as a dot, the mean as a line ------------------------
mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 14, "font.weight": "bold",
                     "axes.labelweight": "bold", "axes.titleweight": "bold"})
COL = {"immobile": "#c81e1e", "normal": "#1d4ed8", "restricted": "#0f766e",
       "corralled": "#7c3aed", "directed": "#b45309"}
rng = np.random.default_rng(0)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5.6), gridspec_kw={"width_ratios": [1, 1.7]})

for i, (col, name, c) in enumerate([("library CV balanced accuracy", "Library\n(5-fold CV by movie)", "#4b5563"),
                                    ("live test balanced accuracy", "Live-condition\ntest set", "#2a78d6")]):
    v = RUNS[col].to_numpy()
    a1.scatter(i + rng.uniform(-0.12, 0.12, len(v)), v, s=70, color=c, zorder=3,
               edgecolor="white", linewidth=1.5)
    a1.hlines(v.mean(), i - 0.25, i + 0.25, color="#111827", lw=2.5, zorder=4)
    a1.text(i + 0.3, v.mean(), f"{v.mean():.3f}\n± {v.std(ddof=1):.3f}", va="center", fontsize=13)
a1.axhline(0.2, color="#9ca3af", ls="--", lw=1.2)
a1.text(1.45, 0.205, "chance (0.20)", ha="right", va="bottom", color="#6b7280", fontsize=12)
a1.set_xticks([0, 1], ["Library\n(5-fold CV by movie)", "Live-condition\ntest set"])
a1.set_xlim(-0.5, 1.6); a1.set_ylim(0, 1)
a1.set_ylabel("Balanced accuracy")
a1.set_title("A. Overall score, 10 runs", loc="left")

for i, k in enumerate(CLASSES):
    v = 100 * RUNS[f"live recall {k}"].to_numpy()
    a2.scatter(i + rng.uniform(-0.12, 0.12, len(v)), v, s=70, color=COL[k], zorder=3,
               edgecolor="white", linewidth=1.5)
    a2.hlines(v.mean(), i - 0.25, i + 0.25, color="#111827", lw=2.5, zorder=4)
    a2.text(i, min(v.max() + 4, 104), f"{v.mean():.1f} ± {v.std(ddof=1):.1f}", ha="center", fontsize=12)
a2.set_xticks(range(5), [k.capitalize() for k in CLASSES])
a2.set_ylim(0, 110)
a2.set_ylabel("Correct (%)")
a2.set_title("B. Correct per motion type, live-condition test set", loc="left")

for ax in (a1, a2):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#e5e7eb"); ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig(OUT / "P4_modelA_10runs.png", dpi=300)
print("saved", OUT / "P4_modelA_10runs.png")

# %%
# ---- P5: confusion matrices, mean ± SD over the 10 runs --------------------
LABELS = [k.capitalize() for k in CLASSES]
fig, axes = plt.subplots(1, 2, figsize=(15, 6.6))
for ax, arr, title in [(axes[0], CM_CV, "Library, cross-validated by movie (%)"),
                       (axes[1], CM_LIVE, "Live-condition test set (%)")]:
    m, s = arr.mean(0), arr.std(0, ddof=1)
    ax.imshow(m, cmap="Blues", vmin=0, vmax=100)
    for i in range(5):
        for j in range(5):
            dark = m[i, j] > 55
            ax.text(j, i - 0.12, f"{m[i, j]:.0f}", ha="center", va="center", fontsize=16,
                    color="white" if dark else "#111827")
            ax.text(j, i + 0.22, f"± {s[i, j]:.1f}", ha="center", va="center", fontsize=10,
                    color="#e5e7eb" if dark else "#4b5563")
    ax.set_xticks(range(5), LABELS, rotation=35, ha="right")
    ax.set_yticks(range(5), LABELS)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(title)
fig.suptitle("Model A: true vs predicted motion type, mean ± SD of 10 runs",
             fontsize=18, fontweight="bold")
fig.tight_layout()
fig.savefig(OUT / "P5_confusion_10runs.png", dpi=300)

# %%
# ---- P6: who gets called immobile, sRg cutoff vs Model A --------------------
fig, ax = plt.subplots(figsize=(12, 6.2))
xs = np.arange(5)
ax.bar(xs - 0.2, SRG_IMM, 0.4, color="#9ca3af", edgecolor="white", lw=2, label="sRg cutoff")
ax.bar(xs + 0.2, IMM.mean(0), 0.4, yerr=IMM.std(0, ddof=1), capsize=5, color="#1d4ed8",
       edgecolor="white", lw=2, error_kw={"lw": 1.8, "ecolor": "#111827"},
       label="Model A (mean ± SD, 10 runs)")
for x, v in zip(xs - 0.2, SRG_IMM):
    ax.text(x, v + 1.5, f"{v:.0f}", ha="center", fontsize=14)
for x, v in zip(xs + 0.2, IMM.mean(0)):
    ax.text(x, v + 3, f"{v:.0f}", ha="center", fontsize=14)
ax.set_xticks(xs, LABELS)
ax.set_ylabel("Called immobile (%)"); ax.set_ylim(0, 112)
ax.set_title("Who gets called immobile? Live-condition test set", loc="left")
ax.legend(frameon=False, loc="upper right")

# %%
# ---- P7: held-out obstacles, what the model called them ---------------------
fig2, ax2 = plt.subplots(figsize=(10, 6.2))
COLS = [COL[k] for k in CLASSES]
ax2.bar(xs, OBS.mean(0), 0.62, yerr=OBS.std(0, ddof=1), capsize=5, color=COLS,
        edgecolor="white", lw=2, error_kw={"lw": 1.8, "ecolor": "#111827"})
for x, v in zip(xs, OBS.mean(0)):
    ax2.text(x, v + 2, f"{v:.0f}%", ha="center", fontsize=15)
ax2.set_xticks(xs, LABELS)
ax2.set_ylabel("Held-out obstacle tracks (%)"); ax2.set_ylim(0, 45)
ax2.set_title("Held-out obstacle tracks (true label: restricted)", loc="left")

for a in (ax, ax2):
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
    a.grid(axis="y", color="#e5e7eb"); a.set_axisbelow(True)
fig.tight_layout(); fig.savefig(OUT / "P6_called_immobile_10runs.png", dpi=300)
fig2.tight_layout(); fig2.savefig(OUT / "P7_heldout_obstacles_10runs.png", dpi=300)
print("saved P5, P6, P7 in", OUT)
