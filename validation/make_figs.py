"""Figs. 2-6 (Fig. 3 also reads the Company D scores in private/)."""
import os, json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from paths import WORK as H; RS = os.path.join(H, "results"); OUT = os.path.join(H, "figs")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
NAVY, GREY, RED, GOLD = "#1F3864", "#8C8C8C", "#C0392B", "#BF9000"
L = lambda fn: [json.loads(l) for l in open(os.path.join(RS, fn), encoding="utf-8") if l.strip()]
M = [m for m in L("main.jsonl") if "k" in m]
DOMS = [("AB", "Attitude &\nBehavior"), ("LD", "Leadership"), ("OC", "Org.\nCulture"), ("ET", "Ethics"), ("HR", "HR\nSystems")]
# Fig. 2: case-level r by domain at k = 5 (box) with k = 1 (open markers)
fig, ax = plt.subplots(figsize=(6.8, 3.4)); rng = np.random.default_rng(3)
for i, (d, lab) in enumerate(DOMS):
    v5 = [m["k"]["5"]["r"] for m in M if m["domain"] == d]; v1 = [m["k"]["1"]["r"] for m in M if m["domain"] == d]
    ax.boxplot([v5], positions=[i], widths=0.5, patch_artist=True, showfliers=False, boxprops=dict(facecolor="#D9E2F3", edgecolor=NAVY), medianprops=dict(color=NAVY, lw=2), whiskerprops=dict(color=NAVY), capprops=dict(color=NAVY))
    j = rng.uniform(-0.12, 0.12, len(v5))
    ax.scatter(i + j - 0.0, v5, s=12, color=NAVY, alpha=0.8, zorder=3, label="k = 5" if i == 0 else None)
    ax.scatter(i + j + 0.3, v1, s=12, facecolor="none", edgecolor=GREY, zorder=3, label="k = 1" if i == 0 else None)
ax.axhline(0.9, color=RED, ls=":", lw=1); ax.text(4.55, 0.902, "r = 0.90", color=RED, fontsize=8, ha="right")
ax.set_xticks(range(5)); ax.set_xticklabels([f"{lab}\n(n={sum(m['domain']==d for m in M)})" for d, lab in DOMS], fontsize=8)
ax.set_ylabel("r with full-form score (evaluation half)"); ax.set_ylim(0.86, 1.0); ax.grid(axis="y", color="#e6e6e6", lw=0.6); ax.legend(frameon=False, fontsize=8, loc="lower left")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig2_dist_k5.png"), dpi=220); plt.close(fig)
# Fig. 3: individual scores, Company D, AB and OC, k = 5
fig, axs = plt.subplots(1, 2, figsize=(6.8, 3.4))
codes = json.load(open(os.path.join(H, "private", "company_codes.json"), encoding="utf-8"))
cd = [m for m in M if m["file"].startswith("031")][0]["company"]
for ax, (d, lab) in zip(axs, [("AB", "Attitude & Behavior"), ("OC", "Organizational Culture")]):
    z = np.load(os.path.join(H, "private", "main", f"{cd}_2020_{d}_k5.npz"))
    ax.scatter(z["full"], z["theta"], s=6, color=NAVY, alpha=0.5); lim = [-3.2, 3.2]; ax.plot(lim, lim, color=RED, lw=0.8, ls="--")
    r = np.corrcoef(z["full"], z["theta"])[0, 1]; rm = np.sqrt(((z["theta"] - z["full"]) ** 2).mean())
    ax.set_xlim(lim); ax.set_ylim(lim); ax.set_title(f"{lab}\nr = {r:.3f}, RMSE = {rm:.3f}, mean {z['n'].mean():.1f} items", fontsize=8)
    ax.set_xlabel("Full-form EAP"); ax.set_ylabel("CAT EAP (k = 5)")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig3_scatter_companyD_k5.png"), dpi=220); plt.close(fig)
# Fig. 5: cross-domain prior
T = {}
for x in L("transfer.jsonl"):
    if "res" in x and x["company"] != "A": T[(x["fid"], x["A"], x["B"])] = x
T = list(T.values())
fig, axs = plt.subplots(1, 2, figsize=(6.8, 2.9))
for p, lab, col, mk in [("P0_standard", "Standard N(0,1) prior", GREY, "o"), ("P1_cat_corrected", "CAT-based prior, corrected variance", NAVY, "s"), ("P2_cat_uncorrected", "CAT-based prior, variance 1 − ρ²", GOLD, "^")]:
    axs[0].plot([1, 3, 5], [np.mean([x["res"][p][f"rmse_L{L_}"] for x in T]) for L_ in (1, 3, 5)], marker=mk, color=col, label=lab)
axs[0].set_xticks([1, 3, 5]); axs[0].set_xlabel("Fixed number of items (target domain)"); axs[0].set_ylabel("RMSE vs full-form score"); axs[0].legend(frameon=False, fontsize=7)
axs[0].set_title(f"(a) Fixed length, {len(T)} domain pairs", fontsize=8, loc="left")
it0 = np.array([x["res"]["P0_standard"]["items"] for x in T]); it1 = np.array([x["res"]["P1_cat_corrected"]["items"] for x in T])
r0 = np.array([x["res"]["P0_standard"]["rmse"] for x in T]); r1 = np.array([x["res"]["P1_cat_corrected"]["rmse"] for x in T])
axs[1].scatter(it0 - it1, r1 - r0, s=10, color=NAVY, alpha=0.7); axs[1].axhline(0, color=GREY, lw=0.8); axs[1].axvline(0, color=GREY, lw=0.8)
axs[1].set_xlabel("Items saved per respondent"); axs[1].set_ylabel("Change in RMSE"); axs[1].set_title("(b) Variable length (SEM 0.35), per domain pair", fontsize=8, loc="left")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig5_transfer.png"), dpi=220); plt.close(fig)
# Fig. 6: per-item administration rate by k, Company A Leadership
E = json.load(open(os.path.join(RS, "companyA_exposure.json")))["LD"]
fig, ax = plt.subplots(figsize=(6.8, 3.0)); w = 0.2
for i, (k, col) in enumerate([("1", RED), ("3", GOLD), ("5", NAVY), ("10", GREY)]):
    c = np.array(E[k]["counts"]) / E[k]["n"] * 100; x = np.arange(1, len(c) + 1)
    ax.bar(x + (i - 1.5) * w, c, w, color=col, label=f"k = {k}")
ax.axhline(10 / E["1"]["n"] * 100, color="black", lw=0.7, ls=":"); ax.text(36.5, 10 / E["1"]["n"] * 100 + 1.5, "10 respondents", fontsize=7, ha="right")
ax.set_xlabel("Item rank (descending administration rate), 36 Leadership items"); ax.set_ylabel("Administered to (% of respondents)")
ax.legend(frameon=False, fontsize=8, ncol=4); ax.set_xlim(0.3, 36.7)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig6_exposure_companyA.png"), dpi=220); plt.close(fig)
# Fig. 4: test-length distribution by domain, k = 1 and k = 5
bins = [("3", lambda L_, J: L_ == 3), ("4", lambda L_, J: L_ == 4), ("5", lambda L_, J: L_ == 5), ("6-10", lambda L_, J: 6 <= L_ <= 10 and L_ < J), ("11+", lambda L_, J: L_ >= 11 and L_ < J), ("whole bank", lambda L_, J: L_ == J)]
cols = ["#1F3864", "#3E5C9A", "#7F9BD0", "#C9D4EC", "#E6C36A", "#C0392B"]
fig, axs = plt.subplots(1, 2, figsize=(6.8, 2.9), sharey=True); res = {}
for ax, k in zip(axs, ("1", "5")):
    for i, (d, lab) in enumerate(DOMS):
        cnt = np.zeros(len(bins))
        for m in [m for m in M if m["domain"] == d]:
            J = m["n_items"]
            for L_, c in enumerate(m["k"][k]["len_hist"]):
                for b, (nm, f) in enumerate(bins):
                    if c and f(L_, J): cnt[b] += c
        sh = cnt / cnt.sum() * 100; res[f"k{k}_{d}"] = dict(zip([b[0] for b in bins], sh.tolist())); left = 0
        for b in range(len(bins)):
            ax.barh(i, sh[b], left=left, color=cols[b], label=bins[b][0] if i == 0 else None); left += sh[b]
    ax.set_yticks(range(5)); ax.set_yticklabels([lab.replace("\n", " ") for _, lab in DOMS], fontsize=8); ax.invert_yaxis()
    ax.set_xlabel("% of respondents"); ax.set_title(f"k = {k}", fontsize=9, loc="left")
axs[1].legend(frameon=False, fontsize=7, title="items administered", title_fontsize=7, bbox_to_anchor=(1.0, 1.0), loc="upper left")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig4_length_dist.png"), dpi=220); plt.close(fig)
json.dump(res, open(os.path.join(RS, "length_dist_by_domain.json"), "w"), indent=1)
print("figs ok")
