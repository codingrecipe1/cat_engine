"""results/registry.json with every number reported in the paper, built from results/ only (run last)."""
import os, json, collections, numpy as np
from scipy.stats import wilcoxon, mannwhitneyu, spearmanr, norm
from paths import WORK as H; RS = os.path.join(H, "results")
L = lambda fn: [json.loads(l) for l in open(os.path.join(RS, fn), encoding="utf-8") if l.strip()]
DOMS = ["AB", "LD", "OC", "ET", "HR"]; REG = {}
ALL = L("main.jsonl"); M = [m for m in ALL if "k" in m]
for m in M: m["fid"] = m["file"][:3]
g = lambda d, k: d.get(k) if d.get(k) is not None else np.nan
mean = lambda xs: float(np.nanmean(xs))
bydom = collections.defaultdict(list)
for m in M: bydom[m["domain"]].append(m)

# case selection (Table 8)
REG["flow"] = dict(domain_cases_ge8=len(ALL), n_ge100=int(sum(1 for r in ALL if r.get("n_complete", 0) >= 100)), cases=len(M),
                   excluded_n=int(sum(1 for r in ALL if "skip" in r and r["skip"].startswith("N="))), excluded_kept=int(sum(1 for r in ALL if "skip" in r and r["skip"].startswith("kept"))),
                   firmyears=len({m["fid"] for m in M}), companies=len({m["company"] for m in M}),
                   largest_company_cases=collections.Counter(m["company"] for m in M).most_common(2),
                   items_raw=int(sum(m["n_items_raw"] for m in M)), items_bank=int(sum(m["n_items"] for m in M)), items_dropped=int(sum(m["n_dropped"] for m in M)),
                   dropped_empty_cat=int(sum(m["dropped_empty_cat"] for m in M)),
                   dropped_by_domain={d: [int(sum(m["n_dropped"] for m in v)), int(sum(m["n_items_raw"] for m in v))] for d, v in bydom.items()},
                   n_train=[int(min(m["n_train"] for m in M)), int(max(m["n_train"] for m in M)), float(np.median([m["n_train"] for m in M]))],
                   n_train_lt100=int(sum(m["n_train"] < 100 for m in M)), n_train_ge300=int(sum(m["n_train"] >= 300 for m in M)),
                   attempts_by_domain={d: int(sum(1 for r in ALL if r["domain"] == d)) for d in DOMS}, success_by_domain={d: len(v) for d, v in bydom.items()})

# main results by k (Tables 9, 10)
def summ(rows, path):
    get = lambda m: m
    for p in path: get = (lambda f, p: (lambda m: f(m)[p]))(get, p)
    X = [get(m) for m in rows]
    o = {k: mean([g(x, k) for x in X]) for k in ("r", "rmse", "bias", "mae", "rmse_tail", "kappa20", "r_crit", "items", "items_sd", "saving", "short", "exhaust", "at_m", "rounds", "r_not_exhausted", "r_rest", "rest_items", "lt10", "median", "max_pct", "mc_sd_r", "mc_sd_items") if any(k in x for x in X)}
    rs = np.array([x["r"] for x in X]); o.update(r_med=float(np.median(rs)), r_min=float(rs.min()), pct90=float((rs >= 0.9).mean() * 100), n=len(X))
    o["absbias"] = mean([abs(x["bias"]) for x in X])
    if "r_crit" in X[0]:
        o["crit_ratio"] = mean([g(x, "r_crit") / g(m, "r_full_crit") for x, m in zip(X, rows)])
    return o
REG["k"] = {k: dict(overall=summ(M, ["k", k]), **{d: summ(v, ["k", k]) for d, v in bydom.items()}) for k in ("1", "3", "5", "10")}
REG["full_short"] = dict(overall=mean([m["full_short"] for m in M]), **{d: mean([m["full_short"] for m in v]) for d, v in bydom.items()})
REG["r_full_crit"] = dict(overall=mean([g(m, "r_full_crit") for m in M]), **{d: mean([g(m, "r_full_crit") for m in v]) for d, v in bydom.items()})
REG["companyD"] = dict(n_test=[m["n_test"] for m in M if m["fid"] == "031"][0])
# length distribution (pooled over respondents) at k=5 and k=1
for k in ("1", "5"):
    hist = collections.Counter()
    for m in M:
        for L_, c in enumerate(m["k"][k]["len_hist"]): hist[min(L_, 21)] += c
        hist["full"] += m["k"][k]["len_hist"][-1]
    tot = sum(v for kk, v in hist.items() if kk != "full")
    REG[f"len_dist_k{k}"] = dict(n=tot, **{str(kk): v / tot * 100 for kk, v in sorted((kk, v) for kk, v in hist.items() if kk != "full")}, exhausted_pct=hist["full"] / tot * 100)
# m sensitivity and SEM sensitivity
REG["m"] = {key: summ(M, ["m", key]) for key in M[0]["m"]}
REG["sem"] = {th: dict(summ(M, ["sem", th]), short_th=mean([m["sem"][th]["short_th"] for m in M])) for th in M[0]["sem"]}
REG["batch"] = {}
for key in M[0]["batch"]:
    o = summ(M, ["batch", key]); k = key.split("_")[0]
    o["rt_reduction"] = mean([(1 - m["batch"][key]["rounds"] / m["batch"][k + "_B1"]["rounds"]) * 100 for m in M])
    o["by_domain_rt_reduction"] = {d: mean([(1 - m["batch"][key]["rounds"] / m["batch"][k + "_B1"]["rounds"]) * 100 for m in v]) for d, v in bydom.items()}
    REG["batch"][key] = o
# fixed forms (Tables 17, 18)
def wil(a, b):
    a, b = np.array(a), np.array(b); w = wilcoxon(a, b); z = norm.isf(w.pvalue / 2)
    return dict(p=float(w.pvalue), eff=float(z / np.sqrt(len(a))), sup=float((a > b).mean() * 100))
F = {name: {k: mean([g(m["fixed"][name], k) for m in M]) for k in ("r", "rmse", "rmse_tail", "kappa20", "r_crit", "short", "r_rest")} for name in M[0]["fixed"]}
for name in F: F[name]["crit_ratio"] = mean([g(m["fixed"][name], "r_crit") / g(m, "r_full_crit") for m in M])
F["L_mean"] = mean([m["L"] for m in M]); F["L_dist"] = dict(collections.Counter(m["L"] for m in M))
for a_, b_ in (("CAT5_k5", "INFO5"), ("CAT5_k5", "ITC5"), ("CAT5_k1", "INFO5"), ("CAT5_k1", "ITC5")):
    F[f"{a_}_vs_{b_}"] = dict(r=wil([m["fixed"][a_]["r"] for m in M], [m["fixed"][b_]["r"] for m in M]),
                              rmse=wil([-m["fixed"][a_]["rmse"] for m in M], [-m["fixed"][b_]["rmse"] for m in M]),
                              tail=wil([-m["fixed"][a_]["rmse_tail"] for m in M], [-m["fixed"][b_]["rmse_tail"] for m in M]))
for a_, b_ in (("CATvar_k5", "INFOL"), ("CATvar_k5", "ITCL"), ("CATL_k5", "INFOL"), ("CATvar_k5", "RANDvar")):
    F[f"{a_}_vs_{b_}"] = dict(rmse=wil([-m["fixed"][a_]["rmse"] for m in M], [-m["fixed"][b_]["rmse"] for m in M]),
                              tail=wil([-m["fixed"][a_]["rmse_tail"] for m in M], [-m["fixed"][b_]["rmse_tail"] for m in M]),
                              kappa=wil([m["fixed"][a_]["kappa20"] for m in M], [m["fixed"][b_]["kappa20"] for m in M]),
                              crit=wil([g(m["fixed"][a_], "r_crit") for m in M], [g(m["fixed"][b_], "r_crit") for m in M]))
F["short_by_domain"] = {d: {n: mean([m["fixed"][n]["short"] for m in v]) for n in ("INFO5", "ITC5", "INFOL", "CATvar_k5", "CAT5_k5")} for d, v in bydom.items()}
F["rmse_by_domain"] = {d: {n: mean([m["fixed"][n]["rmse"] for m in v]) for n in ("INFO5", "ITC5", "INFOL", "ITCL", "CATvar_k5", "CAT5_k5", "RANDvar")} for d, v in bydom.items()}
REG["fixed"] = F
# item-level reporting bias and exposure (k sweep)
REG["item_bias"] = {k: {key: mean([g(m["k"][k]["item_bias"], key) for m in M]) for key in M[0]["k"][k]["item_bias"]} for k in ("1", "3", "5", "10")}
REG["exposure"] = {k: dict(lt10_pct=float(sum(m["k"][k]["lt10"] for m in M) / sum(m["n_items"] for m in M) * 100), median=mean([m["k"][k]["median"] for m in M]),
                           max_pct=mean([m["k"][k]["max_pct"] for m in M]), zero_pct=float(sum(m["k"][k]["zero"] for m in M) / sum(m["n_items"] for m in M) * 100)) for k in ("1", "3", "5", "10")}
# careless (per case at k=1 and k=5)
for k in ("1", "5"):
    C_ = [m["k"][k]["careless"] for m in M]
    inv = [c for c in C_ if c["n_invariant"] > 0]
    REG[f"careless_k{k}"] = dict(n_invariant=int(sum(c["n_invariant"] for c in C_)), cases_with_invariant=len(inv),
                                rho_len_sd_mean=mean([g(c, "rho_len_sd") for c in C_]), rho_pos_sig=int(sum((g(c, "rho_len_sd") > 0) and (g(c, "p") < 0.05) for c in C_)),
                                at_m_invariant=float(np.average([c["at_m_invariant"] for c in inv], weights=[c["n_invariant"] for c in inv])),
                                at_m_other=mean([c["at_m_other"] for c in C_]),
                                len_invariant=float(np.average([c["len_invariant"] for c in inv], weights=[c["n_invariant"] for c in inv])), len_other=mean([c["len_other"] for c in C_]),
                                inv_with_rev=float(np.average([c["inv_with_rev"] for c in inv if c["inv_with_rev"] is not None], weights=[c["n_invariant"] for c in inv if c["inv_with_rev"] is not None])))
# robustness (Table 14)
def robust(k):
    comps = sorted({m["company"] for m in M}); byc = collections.defaultdict(list)
    for m in M: byc[m["company"]].append(m)
    rng = np.random.default_rng(0); br, bs = [], []
    for _ in range(5000):
        rs = [x for c in rng.choice(comps, len(comps)) for x in byc[c]]
        br.append(np.mean([x["k"][k]["r"] for x in rs])); bs.append(np.mean([x["k"][k]["saving"] for x in rs]))
    loco = [(np.mean([x["k"][k]["r"] for x in M if x["company"] != c]), np.mean([x["k"][k]["saving"] for x in M if x["company"] != c])) for c in comps]
    sp = spearmanr([m["n_train"] for m in M], [m["k"][k]["r"] for m in M])
    sm = [m["k"][k]["r"] for m in M if m["n_train"] < 100]; lg = [m["k"][k]["r"] for m in M if m["n_train"] >= 300]
    return dict(boot_r=list(np.percentile(br, [2.5, 97.5])), boot_s=list(np.percentile(bs, [2.5, 97.5])), loco_r=[min(x[0] for x in loco), max(x[0] for x in loco)],
                loco_s=[min(x[1] for x in loco), max(x[1] for x in loco)], sp_n_r=[float(sp.correlation), float(sp.pvalue)], small=[len(sm), float(np.mean(sm))], large=[len(lg), float(np.mean(lg))])
REG["robust"] = {k: robust(k) for k in ("1", "5")}
P = [p for p in L("probe_smalln.jsonl")]; Pk = [p for p in P if "k5" in p]
REG["probe"] = dict(attempted=len(P), ok=len(Pk), **{f"k{k}": dict(r=mean([p[f"k{k}"]["r"] for p in Pk]), rmin=float(min(p[f"k{k}"]["r"] for p in Pk)), pct90=float(np.mean([p[f"k{k}"]["r"] >= 0.9 for p in Pk]) * 100),
                    saving=mean([p[f"k{k}"]["saving"] for p in Pk]), p=float(mannwhitneyu([p[f"k{k}"]["r"] for p in Pk], [m["k"][k]["r"] for m in M]).pvalue)) for k in ("1", "5")})
RC = L("recovery.jsonl")
REG["recovery"] = {t: {k: mean([x[t][k] for x in RC]) for k in RC[0][t]} for t in ("actual", "n500")}
pen = [x["actual"]["rmse_cat_est"] - x["actual"]["rmse_cat_true"] for x in RC]; s = spearmanr([x["n_cal"] for x in RC], pen)
REG["recovery"]["penalty_actual"] = mean(pen); REG["recovery"]["penalty_n500"] = mean([x["n500"]["rmse_cat_est"] - x["n500"]["rmse_cat_true"] for x in RC]); REG["recovery"]["rho_n_penalty"] = [float(s.correlation), float(s.pvalue)]
# Company A (file 060)
A = {m["domain"]: m for m in M if m["fid"] == "060"}
REG["companyA"] = {d: dict(n_complete=m["n_complete"], n_test=m["n_test"], J=m["n_items"], J_raw=m["n_items_raw"],
                           **{f"k{k}": {kk: m["k"][k][kk] for kk in ("r", "rmse", "items", "saving", "short", "exhaust", "at_m", "lt10", "max_pct", "r_rest", "r_crit")} for k in ("1", "3", "5", "10")},
                           batch={key: {kk: m["batch"][key][kk] for kk in ("items", "rounds", "r", "short")} for key in m["batch"]},
                           careless_k5=m["k"]["5"]["careless"], careless_k1=m["k"]["1"]["careless"], len_hist_k1=m["k"]["1"]["len_hist"], len_hist_k5=m["k"]["5"]["len_hist"])
                 for d, m in A.items()}
REG["companyA_exposure"] = json.load(open(os.path.join(RS, "companyA_exposure.json")))
# item parameters (Appendix B)
a_all = [m["a"] for m in M]
REG["params"] = dict(a_mean=float(np.average([a["mean"] for a in a_all], weights=[m["n_items"] for m in M])), a_q_median_of_cases=[float(np.median([a["q"][i] for a in a_all])) for i in range(7)],
                     a_min=float(min(a["q"][0] for a in a_all)), a_max=float(max(a["q"][-1] for a in a_all)),
                     at_lo=int(sum(a["at_lo"] for a in a_all)), at_hi=int(sum(a["at_hi"] for a in a_all)), lt05=int(sum(a["lt05"] for a in a_all)),
                     ordered=int(sum(m["thr_ordered"] for m in M)), modal_all5=int(sum(m["modal_all5"] for m in M)), bank=int(sum(m["n_items"] for m in M)),
                     modal_by_domain={d: [int(sum(m["modal_all5"] for m in v)), int(sum(m["n_items"] for m in v))] for d, v in bydom.items()})
# dimensionality and item fit (Tables 22, 23); rows coded "A" come from the duplicate file
PS = {}
for x in L("psych.jsonl"):
    if x["company"] != "A": PS[(x["fid"], x["domain"])] = x
PS = list(PS.values()); FB = {}
for x in L("fit_boot.jsonl"):
    if x["company"] != "A": FB[(x["fid"], x["domain"])] = x
FB = list(FB.values())
pd_ = collections.defaultdict(list)
for x in PS: pd_[x["domain"]].append(x)
fb_ = collections.defaultdict(list)
for x in FB: fb_[x["domain"]].append(x)
def dimsum(v):
    return dict(n=len(v), nf=dict(collections.Counter(x["nf_pa"] for x in v)), nf1_pct=float(np.mean([x["nf_pa"] == 1 for x in v]) * 100),
                ev_ratio_med=float(np.median([x["ev_ratio"] for x in v])), ev_ratio_min=float(min(x["ev_ratio"] for x in v)), ev2_gt1=int(sum(x["ev2_gt1"] for x in v)),
                ecv_med=float(np.median([x["ecv"] for x in v if x["ecv"] is not None])), omega_h_med=float(np.median([x["omega_h"] for x in v if x["omega_h"] is not None])),
                ecv_ge70=float(np.mean([x["ecv"] >= 0.70 for x in v if x["ecv"] is not None]) * 100), rmsr_med=float(np.median([x["resid_rmsr"] for x in v])),
                lam_mean=float(np.mean([x["lam_mean"] for x in v])))
REG["dim"] = dict(overall=dimsum(PS), **{d: dimsum(v) for d, v in pd_.items()})
def fitsum(v):
    J = sum(x["J"] for x in v)
    return dict(items=J, obs_gt012=float(sum(x["obs_gt012"] for x in v) / J * 100), bc_gt012=float(sum(x["bc_gt012"] for x in v) / J * 100), bc_gt008=float(sum(x["bc_gt008"] for x in v) / J * 100),
                exceed95=float(sum(x["exceed95"] for x in v) / J * 100), obs_med=float(np.median([x["rmsd_obs_med"] for x in v])), boot_med=float(np.median([x["rmsd_boot_med"] for x in v])), bc_med=float(np.median([x["rmsd_bc_med"] for x in v])))
REG["fit"] = dict(overall=fitsum(FB), **{d: fitsum(v) for d, v in fb_.items()})
REG["dif_firms"] = json.load(open(os.path.join(RS, "appendixB_dif.json"), encoding="utf-8"))
# cross-domain prior (Table 16)
T = {}
for x in L("transfer.jsonl"):
    if "res" in x and x["company"] != "A": T[(x["fid"], x["A"], x["B"])] = x
T = list(T.values())
def trs(v):
    o = {p: {k: mean([x["res"][p][k] for x in v]) for k in v[0]["res"][p]} for p in v[0]["res"]}
    o["n"] = len(v); o["rho_abs_med"] = float(np.median([abs(x["rho"]) for x in v])); o["rho_abs_mean"] = mean([abs(x["rho"]) for x in v])
    o["items_saved"] = mean([x["res"]["P0_standard"]["items"] - x["res"]["P1_cat_corrected"]["items"] for x in v])
    o["items_saved_pct"] = mean([(1 - x["res"]["P1_cat_corrected"]["items"] / x["res"]["P0_standard"]["items"]) * 100 for x in v])
    o["rmse_change"] = mean([x["res"]["P1_cat_corrected"]["rmse"] - x["res"]["P0_standard"]["rmse"] for x in v])
    o["w_items"] = wil([x["res"]["P0_standard"]["items"] for x in v], [x["res"]["P1_cat_corrected"]["items"] for x in v])
    o["w_rmse"] = wil([x["res"]["P1_cat_corrected"]["rmse"] for x in v], [x["res"]["P0_standard"]["rmse"] for x in v])
    o["w_disc"] = wil([x["res"]["P1_cat_corrected"]["rmse_discordant"] for x in v], [x["res"]["P0_standard"]["rmse_discordant"] for x in v])
    return o
pairs = collections.defaultdict(list)
for x in T: pairs[f'{x["A"]}-{x["B"]}'].append(x)
REG["transfer"] = dict(overall=trs(T), firmyears=len({x["fid"] for x in T}), **{k: trs(v) for k, v in pairs.items() if len(v) >= 5})
REG["transfer_companyA"] = {f'{x["A"]}-{x["B"]}': dict(rho=x["rho"], **x["res"]) for x in L("transfer.jsonl") if x.get("fid") == "060" and "res" in x}
# prospective validation (Table 21)
PR = [x for x in L("prospective.jsonl") if "k5" in x and x["year_eval"] > x["year_cal"]]
def tost(d, margin):
    d = np.array(d); n = len(d); se = d.std(ddof=1) / np.sqrt(n); from scipy.stats import t as tt
    lo, hi = d.mean() - tt.ppf(0.95, n - 1) * se, d.mean() + tt.ppf(0.95, n - 1) * se
    p1 = tt.sf((d.mean() + margin) / se, n - 1); p2 = tt.cdf((d.mean() - margin) / se, n - 1)
    return dict(mean=float(d.mean()), ci90=[float(lo), float(hi)], p_tost=float(max(p1, p2)), margin=margin, equivalent=bool(lo > -margin and hi < margin))
def clboot(d, groups, reps=5000):
    rng = np.random.default_rng(0); gs = sorted(set(groups)); by = collections.defaultdict(list)
    for x, gg in zip(d, groups): by[gg].append(x)
    bs = [np.mean([x for gg in rng.choice(gs, len(gs)) for x in by[gg]]) for _ in range(reps)]
    return [float(np.percentile(bs, 5)), float(np.percentile(bs, 95))]
pro = dict(cases=len(PR), pairs=len({(x["fid_cal"], x["fid_eval"]) for x in PR}), companies=len({x["company"] for x in PR}),
           gaps=dict(collections.Counter(x["year_eval"] - x["year_cal"] for x in PR)), eval_n_med=float(np.median([x["eval_n"] for x in PR])), scored_n_med=float(np.median([x["n_scored"] for x in PR])))
for k in ("k1", "k5"):
    a = np.array([x[k]["a_prev_prev"]["r"] for x in PR]); b = np.array([x[k]["b_prev_same"]["r"] for x in PR]); c = np.array([x[k]["c_same_same"]["r"] for x in PR])
    rb = np.array([x[k]["b_prev_same"]["rmse_linked"] for x in PR]); rc = np.array([x[k]["c_same_same"]["rmse"] for x in PR])
    pro[k] = dict(r_a=float(a.mean()), r_b=float(b.mean()), r_c=float(c.mean()), r_b_min=float(b.min()), r_b_pct90=float((b >= 0.9).mean() * 100),
                  rmse_a=mean([x[k]["a_prev_prev"]["rmse"] for x in PR]), rmse_b=float(rb.mean()), rmse_c=float(rc.mean()),
                  items_prev=mean([x[k]["items_prev"] for x in PR]), items_same=mean([x[k]["items_same"] for x in PR]), saving_prev=mean([x[k]["saving_prev"] for x in PR]),
                  short_prev=mean([x[k]["short_prev"] for x in PR]), short_same=mean([x[k]["short_same"] for x in PR]),
                  tost_r=tost(b - c, 0.02), tost_rmse=tost(rb - rc, 0.05), clboot_r=clboot(b - c, [x["company"] for x in PR]), clboot_rmse=clboot(rb - rc, [x["company"] for x in PR]),
                  n_b_minus_c_lt_m002=int(((b - c) < -0.02).sum()))
    pro[k]["by_domain"] = {d: dict(n=int(sum(x["domain"] == d for x in PR)), r_b=mean([x[k]["b_prev_same"]["r"] for x in PR if x["domain"] == d]), r_c=mean([x[k]["c_same_same"]["r"] for x in PR if x["domain"] == d]),
                                   rmse_b=mean([x[k]["b_prev_same"]["rmse_linked"] for x in PR if x["domain"] == d]), saving=mean([x[k]["saving_prev"] for x in PR if x["domain"] == d]),
                                   short=mean([x[k]["short_prev"] for x in PR if x["domain"] == d])) for d in DOMS}
pro["full_prev_same_r"] = mean([x["d_full_prev_same"]["r"] for x in PR]); pro["full_prev_same_r_min"] = float(min(x["d_full_prev_same"]["r"] for x in PR))
pro["full_prev_same_rmse"] = mean([x["d_full_prev_same"]["rmse_linked"] for x in PR])
DY = [x for x in L("dif_years.jsonl") if x["year_eval"] > x["year_cal"]]; cls = collections.Counter(x["cls"] for x in DY)
flag_cases = collections.Counter((x["fid_cal"], x["fid_eval"], x["domain"]) for x in DY if x["cls"] != "negligible")
pro["dif"] = dict(tests=len(DY), cases=len({(x["fid_cal"], x["fid_eval"], x["domain"]) for x in DY}), negligible_pct=float(cls["negligible"] / len(DY) * 100), moderate=cls["moderate"], large=cls["large"],
                  median=float(np.median([x["dR2"] for x in DY])), p90=float(np.percentile([x["dR2"] for x in DY], 90)), cases_flagged=len(flag_cases), max_flag_in_case=max(flag_cases.values()) if flag_cases else 0,
                  uniform_dominant=int(sum(x["dR2_unif"] >= x["dR2_nonunif"] for x in DY if x["cls"] != "negligible")))
# drift in cases with and without non-negligible DIF
dmax = collections.defaultdict(float)
for x in DY: dmax[(x["fid_cal"], x["fid_eval"], x["domain"])] = max(dmax[(x["fid_cal"], x["fid_eval"], x["domain"])], x["dR2"])
fl = [(x["k5"]["b_prev_same"]["r"] - x["k5"]["c_same_same"]["r"]) for x in PR if dmax.get((x["fid_cal"], x["fid_eval"], x["domain"]), 0) >= 0.035]
nf = [(x["k5"]["b_prev_same"]["r"] - x["k5"]["c_same_same"]["r"]) for x in PR if (x["fid_cal"], x["fid_eval"], x["domain"]) in dmax and dmax[(x["fid_cal"], x["fid_eval"], x["domain"])] < 0.035]
pro["dif_vs_drift"] = dict(flagged_n=len(fl), flagged_mean=mean(fl) if fl else None, unflagged_n=len(nf), unflagged_mean=mean(nf))
REG["prospective"] = pro
REG["careless_survey"] = json.load(open(os.path.join(RS, "careless.json")))
REG["timing"] = json.load(open(os.path.join(RS, "timing.json")))
REG["mapping"] = json.load(open(os.path.join(RS, "mapping_sensitivity.json")))
json.dump(REG, open(os.path.join(RS, "registry.json"), "w"), indent=1, default=float)
print("registry written", len(json.dumps(REG, default=float)))
