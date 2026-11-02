"""Split-sample analyses of all cases (Tables 6, 8-13, 15, 17, 18, 20). Resumable: python3 run_main.py [max_files]"""
import os, sys, json, time
import numpy as np
from multiprocessing import Pool
import common as C
from scipy.stats import spearmanr

OUT = os.path.join(C.HERE, "results", "main.jsonl")
PRIV = os.path.join(C.HERE, "private", "main")
os.makedirs(PRIV, exist_ok=True)
KS = [1, 3, 5, 10]; REPS = 10


def agree(est, ref):
    e = est - ref
    return dict(r=float(np.corrcoef(est, ref)[0, 1]), rmse=float(np.sqrt(np.mean(e ** 2))), bias=float(np.mean(e)), mae=float(np.mean(np.abs(e))))


def kappa(a, b):
    a = a.astype(int); b = b.astype(int); po = (a == b).mean(); pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return float((po - pe) / (1 - pe)) if pe < 1 else 1.0


def extended(est, full, crit, cut):
    o = agree(est, full)
    ext = np.argsort(full); t = max(1, int(round(0.1 * len(full)))); tail = np.r_[ext[:t], ext[-t:]]
    o["rmse_tail"] = float(np.sqrt(np.mean((est[tail] - full[tail]) ** 2)))
    o["kappa20"] = kappa(est < cut, full < cut)
    ok = np.isfinite(crit)
    o["r_crit"] = float(np.corrcoef(est[ok], crit[ok])[0, 1]) if ok.sum() > 10 else None
    return o


def post_w(bank, R, mask):
    N, J = R.shape; lp = np.broadcast_to(C.logprior(bank), (N, len(bank.theta_grid))).copy(); LP = np.log(bank.probs)
    for j in range(J):
        rr = np.where(mask[:, j])[0]
        if len(rr): lp[rr] += LP[j][:, R[rr, j]].T
    return C.post_stats(lp, bank.theta_grid)[2]


def item_bias(bank, R, used):
    """Organization-level item means: raw mean of those administered the item, and the model-based estimate
    (observed response if administered, posterior expected score otherwise), both against the full-form mean."""
    full = R.mean(0) + 1; cnt = used.sum(0)
    w = post_w(bank, R, used)  # N x G
    E = np.einsum("ng,jgk,k->nj", w, bank.probs, np.arange(1, 6))
    mb = np.where(used, R + 1, E).mean(0)
    raw = np.array([(R[used[:, j], j] + 1).mean() if cnt[j] > 0 else np.nan for j in range(R.shape[1])])
    sel = cnt >= 10
    d_raw = np.abs(raw - full)[sel]; d_mb = np.abs(mb - full)
    return dict(n_items_ge10=int(sel.sum()), raw_mae=float(np.nanmean(d_raw)) if sel.any() else None,
                raw_max=float(np.nanmax(d_raw)) if sel.any() else None, raw_gt010=float(np.mean(d_raw > 0.10)) if sel.any() else None,
                raw_gt020=float(np.mean(d_raw > 0.20)) if sel.any() else None,
                raw_signed=float(np.nanmean((raw - full)[sel])) if sel.any() else None,
                mb_mae=float(d_mb.mean()), mb_max=float(d_mb.max()), mb_gt010=float(np.mean(d_mb > 0.10)),
                mb_mae_ge10=float(d_mb[sel].mean()) if sel.any() else None)


def exposure(used):
    c = used.sum(0); n = used.shape[0]
    return dict(zero=int((c == 0).sum()), lt10=int((c < 10).sum()), median=float(np.median(c)), max_pct=float(c.max() / n * 100))


def summarize_run(S, bank, R, full, crit, cut, m):
    J = bank.n_items(); n = S["n"]
    o = extended(S["theta"], full, crit, cut)
    o.update(items=float(n.mean()), items_sd=float(n.std()), items_med=float(np.median(n)), saving=float((1 - n.mean() / J) * 100),
             short=float((S["psd"] > 0.35).mean() * 100), exhaust=float((n >= J).mean() * 100), at_m=float((n == m).mean() * 100),
             rounds=float(S["rounds"].mean()))
    ne = n < J
    o["r_not_exhausted"] = float(np.corrcoef(S["theta"][ne], full[ne])[0, 1]) if ne.sum() > 10 else None
    o["n_not_exhausted"] = int(ne.sum())
    rest = ~S["used"]; has = rest.sum(1) >= 3
    if has.sum() > 10:
        th_rest, _ = C.eap_mask(bank, R, rest)
        o["r_rest"] = float(np.corrcoef(S["theta"][has], th_rest[has])[0, 1]); o["n_rest"] = int(has.sum())
        o["rest_items"] = float(rest.sum(1)[has].mean())
    return o


def random_matched(bank, R, lengths, rng):
    N, J = R.shape; mask = np.zeros((N, J), bool)
    for i in range(N): mask[i, rng.choice(J, size=min(lengths[i], J), replace=False)] = True
    return mask


def do_file(arg):
    b, f = arg
    t0 = time.time(); co, yr = C.parse(b); codes = C.company_codes(write=False)
    df = C.load(f); doms = C.domains_of(b, set(df.columns))
    preps, recs = {}, []
    for d, cols in doms.items():
        if len(cols) < 8: continue
        P = C.prep_case(b, f, d)
        if P is None: continue
        if "skip" in P:
            recs.append(dict(file=b, company=codes[co], year=yr, domain=C.DOM_EN[d], **P)); continue
        preps[d] = P
    # full-form EAP of every complete respondent in each domain (for the external criterion)
    allfull = {}
    for d, P in preps.items():
        mat = C.complete(df, P["bank"].item_ids)
        for c in P["rev"]:
            if c in mat.columns: mat[c] = 6 - mat[c]
        th, _ = C.eap_mask(P["bank"], mat.values - 1, np.ones(P["bank"].n_items(), bool))
        allfull[d] = dict(zip(mat.index.values, (th - th.mean()) / th.std()))
    # signs of the domains in the criterion composite: first principal component of the domain-score correlations
    ds = list(allfull)
    if len(ds) > 1:
        Cm = np.eye(len(ds))
        for i in range(len(ds)):
            for j in range(i + 1, len(ds)):
                ii = sorted(set(allfull[ds[i]]) & set(allfull[ds[j]]))
                Cm[i, j] = Cm[j, i] = np.corrcoef([allfull[ds[i]][x] for x in ii], [allfull[ds[j]][x] for x in ii])[0, 1]
        v = np.linalg.eigh(Cm)[1][:, -1]; v = v if v.sum() >= 0 else -v
        for d_, s_ in zip(ds, np.sign(v)):
            preps[d_]["sign"] = float(s_ if s_ != 0 else 1.0)
            allfull[d_] = {x: preps[d_]["sign"] * z for x, z in allfull[d_].items()}
    else:
        for d_ in ds: preps[d_]["sign"] = 1.0
    for d, P in preps.items():
        bank, R = P["bank"], P["Rte"]; N, J = R.shape; idx = P["test_index"]
        others = [allfull[o] for o in preps if o != d]
        crit = P["sign"] * np.array([np.nanmean([o.get(i, np.nan) for o in others]) if others else np.nan for i in idx])
        full, full_psd = C.eap_mask(bank, R, np.ones(J, bool)); cut = np.quantile(full, 0.2)
        rec = dict(file=b, company=codes[co], year=yr, domain=C.DOM_EN[d], n_complete=P["n_complete"], n_train=len(P["Rtr"]), n_test=N,
                   n_items=J, n_rev=len(P["rev"]), sign=P["sign"], **P["diag"], full_short=float((full_psd > 0.35).mean() * 100),
                   full_psd_mean=float(full_psd.mean()), crit_n=int(np.isfinite(crit).sum()))
        okc = np.isfinite(crit); rec["r_full_crit"] = float(np.corrcoef(full[okc], crit[okc])[0, 1]) if okc.sum() > 10 else None
        a = bank.a; rec["a"] = dict(mean=float(a.mean()), q=[float(x) for x in np.quantile(a, [0, .1, .25, .5, .75, .9, 1])],
                                    at_lo=int((a <= 0.2 + 1e-3).sum()), at_hi=int((a >= 5 - 1e-3).sum()), lt05=int((a < 0.5).sum()))
        P_ = bank.probs; modal = np.array([len(set(np.argmax(P_[j], 1))) for j in range(J)])
        rec["modal_all5"] = int((modal == 5).sum()); rec["thr_ordered"] = int(sum(np.all(np.diff(bb) > 0) for bb in bank.b))
        # k sweep
        rec["k"] = {}
        for k in KS:
            reps = []
            for rep in range(1 if k == 1 else REPS):
                rng = np.random.default_rng(C.seed_of(b, d, k, rep))
                S = C.simulate(bank, R, k=k, rng=rng)
                s = summarize_run(S, bank, R, full, crit, cut, 3); s.update(exposure(S["used"]))
                if rep == 0:
                    s["len_hist"] = np.bincount(S["n"], minlength=J + 1).tolist()
                    s["item_bias"] = item_bias(bank, R, S["used"])
                    if k in (1, 5):
                        sd_raw = P["test_raw"].std(1); inv = sd_raw == 0
                        rho = spearmanr(S["n"], sd_raw)
                        s["careless"] = dict(n_invariant=int(inv.sum()), rho_len_sd=float(rho.correlation) if np.isfinite(rho.correlation) else None,
                                             p=float(rho.pvalue) if np.isfinite(rho.pvalue) else None,
                                             at_m_invariant=float((S["n"][inv] == 3).mean() * 100) if inv.any() else None,
                                             at_m_other=float((S["n"][~inv] == 3).mean() * 100),
                                             len_invariant=float(S["n"][inv].mean()) if inv.any() else None, len_other=float(S["n"][~inv].mean()),
                                             inv_with_rev=float((S["used"][inv][:, P["rev_mask"]].any(1)).mean() * 100) if inv.any() and P["rev_mask"].any() else None)
                        np.savez_compressed(os.path.join(PRIV, f"{codes[co]}_{yr}_{C.DOM_EN[d]}_k{k}.npz"), full=full, theta=S["theta"], psd=S["psd"], n=S["n"], crit=crit, sd_raw=sd_raw)
                    if k == 5: S5 = S
                reps.append(s)
            agg = {key: float(np.mean([x[key] for x in reps])) for key in reps[0] if isinstance(reps[0][key], (int, float)) and all(x.get(key) is not None for x in reps)}
            agg["mc_sd_r"] = float(np.std([x["r"] for x in reps])); agg["mc_sd_items"] = float(np.std([x["items"] for x in reps]))
            for key in ("len_hist", "item_bias", "careless"):
                if key in reps[0]: agg[key] = reps[0][key]
            rec["k"][str(k)] = agg
        # minimum length, SEM threshold, batch size
        rec["m"] = {}
        for k in (1, 5):
            for m in (1, 2, 3, 4, 5):
                S = C.simulate(bank, R, k=k, m=m, rng=np.random.default_rng(C.seed_of(b, d, "m", k, m)))
                rec["m"][f"k{k}_m{m}"] = summarize_run(S, bank, R, full, crit, cut, m)
        rec["sem"] = {}
        for th in (0.25, 0.30, 0.35, 0.40, 0.45):
            S = C.simulate(bank, R, k=5, sem=th, rng=np.random.default_rng(C.seed_of(b, d, "sem", th)))
            o = summarize_run(S, bank, R, full, crit, cut, 3); o["short_th"] = float((S["psd"] > th).mean() * 100); rec["sem"][str(th)] = o
        rec["batch"] = {}
        for k in (1, 5):
            for B in (1, 2, 3, 5):
                S = C.simulate(bank, R, k=k, B=B, rng=np.random.default_rng(C.seed_of(b, d, "B", k, B)))
                rec["batch"][f"k{k}_B{B}"] = summarize_run(S, bank, R, full, crit, cut, 3)
        # fixed-length comparisons
        L = int(round(rec["k"]["5"]["items"])); fx = {}
        mid = int(np.argmin(np.abs(bank.theta_grid)))
        info0 = np.argsort(-bank.info[:, mid], kind="stable")
        Rk = P["Rtr"] + 1.0; tot = Rk.sum(1)
        itc = np.array([np.corrcoef(Rk[:, j], tot - Rk[:, j])[0, 1] for j in range(J)]); itco = np.argsort(-itc, kind="stable")
        for name, sel in [("INFO5", info0[:5]), ("ITC5", itco[:5]), ("INFOL", info0[:L]), ("ITCL", itco[:L])]:
            msk = np.zeros(J, bool); msk[sel] = True; th_, ps_ = C.eap_mask(bank, R, msk)
            o = extended(th_, full, crit, cut); o["short"] = float((ps_ > 0.35).mean() * 100); o["len"] = int(msk.sum()); fx[name] = o
        for name, k in [("CAT5_k1", 1), ("CAT5_k5", 5), ("CATL_k5", 5)]:
            S = C.simulate(bank, R, k=k, L=5 if name.startswith("CAT5") else L, rng=np.random.default_rng(C.seed_of(b, d, name)))
            o = extended(S["theta"], full, crit, cut); o["short"] = float((S["psd"] > 0.35).mean() * 100); fx[name] = o
        o = extended(S5["theta"], full, crit, cut); o["short"] = float((S5["psd"] > 0.35).mean() * 100); o["len"] = float(S5["n"].mean()); fx["CATvar_k5"] = o
        rng = np.random.default_rng(C.seed_of(b, d, "rand"))
        msk = random_matched(bank, R, S5["n"], rng); th_, ps_ = C.eap_mask(bank, R, msk)
        o = extended(th_, full, crit, cut); o["short"] = float((ps_ > 0.35).mean() * 100)
        rest = ~msk; has = rest.sum(1) >= 3
        if has.sum() > 10:
            tr_, _ = C.eap_mask(bank, R, rest); o["r_rest"] = float(np.corrcoef(th_[has], tr_[has])[0, 1])
        fx["RANDvar"] = o
        rec["fixed"] = fx; rec["L"] = L; rec["sec"] = round(time.time() - t0, 1)
        recs.append(rec)
    return recs


if __name__ == "__main__":
    mx = int(sys.argv[1]) if len(sys.argv) > 1 else None
    C.company_codes(write=True)
    done = set()
    if os.path.exists(OUT):
        for l in open(OUT, encoding="utf-8"):
            if l.strip(): done.add(json.loads(l)["file"])
    todo = [x for x in C.files() if x[0] not in done][:mx]
    t = time.time()
    with Pool(4) as pool:
        for recs in pool.imap_unordered(do_file, todo):
            with open(OUT, "a", encoding="utf-8") as fo:
                for r in recs: fo.write(json.dumps(r, ensure_ascii=False) + "\n")
            print("done", recs[0]["company"] if recs else "-", len(recs), round(time.time() - t), flush=True)
    print("remaining", len([x for x in C.files() if x[0] not in done]) - len(todo))
