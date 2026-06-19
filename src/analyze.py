"""Analysis & figures for the 'Right Answer, Wrong Reasons' study.
Reads results/*.json, computes statistics (means, 95% CIs, Welch t-tests, Cohen's d,
Mann-Whitney U, Holm correction) and writes figures/ + results/summary.json."""
import json, itertools
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = "results"; F = "figures"
plt.rcParams.update({"figure.dpi": 130, "font.size": 11, "axes.grid": True,
                     "grid.alpha": 0.3})


def load(name):
    return pd.DataFrame(json.load(open(f"{R}/{name}.json")))


def ci95(x):
    x = np.asarray(x, float); n = len(x)
    if n < 2:
        return (float(np.mean(x)), 0.0)
    se = stats.sem(x); h = se * stats.t.ppf(0.975, n - 1)
    return float(np.mean(x)), float(h)


def cohens_d(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    return float((a.mean() - b.mean()) / sp) if sp > 0 else float("inf")


def holm(pvals):
    """Holm-Bonferroni adjusted p-values for a dict {name: p}."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items); adj = {}
    prev = 0.0
    for i, (k, p) in enumerate(items):
        a = min(1.0, (m - i) * p); a = max(a, prev); prev = a; adj[k] = a
    return adj


summary = {}
de = load("data_efficiency")
mit = load("mitigation")
llm = load("llm_clean")
llmn = load("llm_noise")
nesyn = load("nesy_noise")

# ============================================================ Fig 1: data efficiency
fig, axes = plt.subplots(2, 2, figsize=(11, 8))
for col, task in enumerate(["addition", "parity"]):
    for row, metric, ylab in [(0, "task_acc", "Task accuracy"),
                              (1, "digit_acc_raw", "Digit (symbol) accuracy")]:
        ax = axes[row, col]
        # NeSy
        sub = de[(de.task == task) & (de.method == "nesy")]
        sizes = sorted(sub["size"].unique())
        m = [sub[sub["size"] == s][metric].mean() for s in sizes]
        e = [ci95(sub[sub["size"] == s][metric])[1] for s in sizes]
        ax.errorbar(sizes, m, yerr=e, marker="o", capsize=3, label="NeSy (marginalization)")
        # baseline (only has task_acc)
        if metric == "task_acc":
            subb = de[(de.task == task) & (de.method == "baseline")]
            mb = [subb[subb["size"] == s][metric].mean() for s in sizes]
            eb = [ci95(subb[subb["size"] == s][metric])[1] for s in sizes]
            ax.errorbar(sizes, mb, yerr=eb, marker="s", capsize=3, label="CNN baseline")
        if metric == "digit_acc_raw":
            ax.axhline(0.1, ls="--", c="gray", lw=1, label="chance (0.10)")
        ax.set_xscale("log"); ax.set_xlabel("# training pairs"); ax.set_ylabel(ylab)
        ax.set_title(f"{task.capitalize()} — {ylab}"); ax.set_ylim(-0.02, 1.02)
        ax.legend(fontsize=8)
fig.suptitle("Fig 1. Data efficiency: task accuracy (top) and latent symbol grounding (bottom)",
             fontweight="bold")
fig.tight_layout(); fig.savefig(f"{F}/fig1_data_efficiency.png"); plt.close(fig)

# ============================================================ Fig 2: grounding gap
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
full = de[(de.method == "nesy") & (de["size"] == 30000)]
add_gap = full[full.task == "addition"]["grounding_gap"].values
par_gap = full[full.task == "parity"]["grounding_gap"].values
ax = axes[0]
ax.boxplot([add_gap, par_gap], tick_labels=["Addition\n(rigid)", "Parity-Sum\n(permissive)"])
for i, d in enumerate([add_gap, par_gap], 1):
    ax.scatter(np.full(len(d), i) + np.random.uniform(-0.05, 0.05, len(d)), d, c="k", s=20, zorder=3)
ax.axhline(0, ls="--", c="gray"); ax.set_ylabel("Grounding gap (task_acc − digit_acc)")
ax.set_title("Grounding gap at full data (30k pairs)")
# digit acc across seeds & sizes (variance signature)
ax = axes[1]
for task, c in [("addition", "C0"), ("parity", "C1")]:
    sub = de[(de.method == "nesy") & (de.task == task)]
    sizes = sorted(sub["size"].unique())
    for s in sizes:
        vals = sub[sub["size"] == s]["digit_acc_raw"].values
        ax.scatter(np.full(len(vals), s) * (1.1 if task == "parity" else 0.9), vals,
                   c=c, s=22, label=task if s == sizes[0] else None, alpha=0.8)
ax.set_xscale("log"); ax.axhline(0.1, ls="--", c="gray", lw=1)
ax.set_xlabel("# training pairs"); ax.set_ylabel("Digit accuracy (per seed)")
ax.set_title("Per-seed digit accuracy (shortcut variance)"); ax.legend()
fig.suptitle("Fig 2. The grounding gap is structural: rigid vs permissive symbolic knowledge",
             fontweight="bold")
fig.tight_layout(); fig.savefig(f"{F}/fig2_grounding_gap.png"); plt.close(fig)

# stats: addition vs parity gap (full data)
t, p_t = stats.ttest_ind(par_gap, add_gap, equal_var=False)
u, p_u = stats.mannwhitneyu(par_gap, add_gap, alternative="greater")
summary["grounding_gap_full_data"] = {
    "addition_gap_mean_ci": ci95(add_gap), "parity_gap_mean_ci": ci95(par_gap),
    "welch_t": float(t), "welch_p": float(p_t), "mannwhitney_p": float(p_u),
    "cohens_d": cohens_d(par_gap, add_gap),
    "addition_digit_acc": ci95(full[full.task=="addition"]["digit_acc_raw"]),
    "parity_digit_acc": ci95(full[full.task=="parity"]["digit_acc_raw"]),
    "parity_task_acc": ci95(full[full.task=="parity"]["task_acc"]),
}

# ============================================================ Fig 3: mitigations
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
labs = mit[(mit.prior_weight == 0.0)]
ks = sorted(labs["n_digit_labels"].unique())
ax = axes[0]
for metric, mk, lab in [("digit_acc_raw", "o", "Digit accuracy"),
                        ("task_acc", "s", "Task (parity) accuracy")]:
    m = [labs[labs.n_digit_labels == k][metric].mean() for k in ks]
    e = [ci95(labs[labs.n_digit_labels == k][metric])[1] for k in ks]
    ax.errorbar(ks, m, yerr=e, marker=mk, capsize=3, label=lab)
ax.axhline(0.1, ls="--", c="gray", lw=1, label="digit chance")
ax.set_xlabel("# directly-labeled digit images"); ax.set_ylabel("Accuracy")
ax.set_title("Mitigation A: a few digit labels restore grounding")
ax.set_xticks(ks); ax.legend(fontsize=8); ax.set_ylim(-0.02, 1.02)
# prior mitigation
ax = axes[1]
pri = mit[mit.n_digit_labels == 0]
groups, glabels = [], []
for w in sorted(pri["prior_weight"].unique()):
    groups.append(pri[pri.prior_weight == w]["digit_acc_raw"].values)
    glabels.append(f"prior={w}")
ax.boxplot(groups, tick_labels=glabels)
ax.axhline(0.1, ls="--", c="gray", lw=1)
ax.set_ylabel("Digit accuracy"); ax.set_title("Mitigation B: marginal prior (FAILS to ground)")
fig.suptitle("Fig 3. Closing the gap: digit supervision works, a marginal prior does not",
             fontweight="bold")
fig.tight_layout(); fig.savefig(f"{F}/fig3_mitigation.png"); plt.close(fig)

summary["mitigation_labels"] = {
    str(int(k)): {"digit_acc": ci95(labs[labs.n_digit_labels == k]["digit_acc_raw"]),
                  "task_acc": ci95(labs[labs.n_digit_labels == k]["task_acc"]),
                  "gap": ci95(labs[labs.n_digit_labels == k]["grounding_gap"])} for k in ks}
summary["mitigation_prior"] = {
    str(w): ci95(pri[pri.prior_weight == w]["digit_acc_raw"]) for w in sorted(pri["prior_weight"].unique())}

# ============================================================ Fig 4: LLM grounding
fig, ax = plt.subplots(figsize=(8.5, 5))
# bars: grounding gap for trained-NeSy(parity), VLM(parity), VLM(addition)
labels, gaps, digit_accs = [], [], []
labels.append("Trained NeSy\n(parity)")
gaps.append(par_gap.mean()); digit_accs.append(full[full.task=="parity"]["digit_acc_raw"].mean())
for _, row in llm.iterrows():
    labels.append(f"Frozen {row['model']}\n(parity)")
    gaps.append(row["parity_grounding_gap"]); digit_accs.append(row["digit_acc"])
x = np.arange(len(labels)); w = 0.38
ax.bar(x - w/2, gaps, w, label="Grounding gap (task − digit)", color="C3")
ax.bar(x + w/2, digit_accs, w, label="Digit (symbol) accuracy", color="C0")
ax.axhline(0, c="k", lw=0.8); ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
ax.set_ylabel("Value"); ax.legend()
ax.set_title("Fig 4. Frozen foundation-model perception escapes the grounding gap\n"
             "(same symbolic parity layer; zero task-specific training for the VLMs)",
             fontweight="bold")
fig.tight_layout(); fig.savefig(f"{F}/fig4_llm_grounding.png"); plt.close(fig)

summary["llm_clean"] = llm.to_dict(orient="records")

# ============================================================ Fig 5: noise robustness
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
ng = nesyn.groupby("sigma").agg(digit=("digit_acc", "mean"), digit_e=("digit_acc", stats.sem),
                                task=("addition_task_acc", "mean"),
                                task_e=("addition_task_acc", stats.sem)).reset_index()
for ax, mcol, ecol, tcol, ttl in [
        (axes[0], "digit", "digit_e", "digit_acc", "Digit accuracy vs noise"),
        (axes[1], "task", "task_e", "addition_task_acc", "Addition task accuracy vs noise")]:
    ax.errorbar(ng["sigma"], ng[mcol], yerr=ng[ecol], marker="o", capsize=3,
                label="Trained NeSy (CNN)")
    ax.plot(llmn["sigma"], llmn[tcol], marker="s", label="Frozen gpt-4.1-mini")
    ax.set_xlabel("Gaussian noise σ"); ax.set_ylabel("Accuracy"); ax.set_title(ttl)
    ax.legend(); ax.set_ylim(-0.02, 1.02)
fig.suptitle("Fig 5. Noise robustness: trained CNN degrades more gracefully than the frozen VLM",
             fontweight="bold")
fig.tight_layout(); fig.savefig(f"{F}/fig5_noise.png"); plt.close(fig)

summary["noise"] = {"trained_nesy": ng.to_dict(orient="records"),
                    "vlm_gpt41mini": llmn[["sigma", "digit_acc", "addition_task_acc"]].to_dict(orient="records")}

# ============================================================ H1 replication + family of tests
add_full_task = full[full.task == "addition"]["task_acc"].values
cnn_full = de[(de.method=="baseline")&(de.task=="addition")&(de["size"]==30000)]["task_acc"].values
nesy_1k = de[(de.method=="nesy")&(de.task=="addition")&(de["size"]==1000)]["task_acc"].values
cnn_1k = de[(de.method=="baseline")&(de.task=="addition")&(de["size"]==1000)]["task_acc"].values
# low-data NeSy vs CNN
_, p_lowdata = stats.ttest_ind(nesy_1k, cnn_1k, equal_var=False)
summary["H1_replication"] = {
    "nesy_addition_full_task": ci95(add_full_task),
    "literature_targets": {"DeepProbLog": 0.972, "LTN": 0.9804, "CNN_baseline_lit": 0.9595},
    "nesy_vs_cnn_1k": {"nesy": ci95(nesy_1k), "cnn": ci95(cnn_1k),
                       "welch_p": float(p_lowdata), "cohens_d": cohens_d(nesy_1k, cnn_1k)},
}

pfamily = {"gap_addition_vs_parity": p_t, "nesy_vs_cnn_lowdata": p_lowdata}
summary["holm_adjusted_p"] = holm(pfamily)

json.dump(summary, open(f"{R}/summary.json", "w"), indent=2, default=float)

# ---- console digest
print("=" * 70)
print("H1  NeSy addition full-data task acc: %.3f ± %.3f  (DeepProbLog .972, LTN .980)"
      % summary["H1_replication"]["nesy_addition_full_task"])
print("    NeSy vs CNN @1k pairs: %.3f vs %.3f  (d=%.2f, p=%.1e)"
      % (*[ci95(nesy_1k)[0], ci95(cnn_1k)[0]], cohens_d(nesy_1k, cnn_1k), p_lowdata))
print("-" * 70)
g = summary["grounding_gap_full_data"]
print("H2  Grounding gap (full data): addition %.3f vs parity %.3f  (Cohen d=%.1f, Welch p=%.1e)"
      % (g["addition_gap_mean_ci"][0], g["parity_gap_mean_ci"][0], g["cohens_d"], g["welch_p"]))
print("    Parity: task %.3f but digit %.3f" % (g["parity_task_acc"][0], g["parity_digit_acc"][0]))
print("-" * 70)
print("H4  Mitigation (digit labels) digit_acc:")
for k, v in summary["mitigation_labels"].items():
    print(f"     {k:>4} labels -> digit {v['digit_acc'][0]:.3f}  task {v['task_acc'][0]:.3f}  gap {v['gap'][0]:+.3f}")
print("    Prior mitigation digit_acc:", {k: round(v[0],3) for k,v in summary["mitigation_prior"].items()})
print("-" * 70)
print("H5  Frozen-VLM grounding (parity):")
for r in summary["llm_clean"]:
    print(f"     {r['model']:>14}: digit {r['digit_acc']:.3f}  parity_task {r['parity_task_acc']:.3f}  gap {r['parity_grounding_gap']:+.3f}")
print("=" * 70)
print("Holm-adjusted p-values:", {k: f"{v:.2e}" for k, v in summary["holm_adjusted_p"].items()})
print("Figures written to figures/. Summary -> results/summary.json")
