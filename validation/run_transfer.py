"""Cross-domain prior (Section V-D, Table 16, Fig. 5).

Consecutive domain pairs within each firm-year. The prior for the target domain comes from the preceding domain's
CAT estimate (k = 5) with variance 1 - rho^2 (1 - s^2) (Eq. (5)); rho is estimated on the calibration half and
disattenuated. Reference: full-form EAP of the target domain under N(0, 1).
"""
import os, sys, json, time, numpy as np
from multiprocessing import Pool
import common as C
OUT = os.path.join(C.HERE, "results", "transfer.jsonl")


def keyed_bank(tr, te):
    rev = C.flips(tr); trk, tek = tr.copy(), te.copy()
    for c in rev: trk[c] = 6 - trk[c]; tek[c] = 6 - tek[c]
    bank, diag = C.calibrate(trk); ids = bank.item_ids
    return bank, trk[ids].values - 1, tek[ids].values - 1


def do_pair(arg):
    b, f, dA, dB = arg
    co, yr = C.parse(b); code = C.company_codes()[co]
    df = C.load(f); doms = C.domains_of(b, set(df.columns))
    mat = C.complete(df, doms[dA] + doms[dB])
    rec = dict(fid=b[:3], company=code, year=yr, A=C.DOM_EN[dA], B=C.DOM_EN[dB], n=len(mat))
    if len(mat) < 100: rec["skip"] = "N<100"; return rec
    tr, te = C.split(mat)
    bA, RtrA, RteA = keyed_bank(tr[doms[dA]], te[doms[dA]]); bB, RtrB, RteB = keyed_bank(tr[doms[dB]], te[doms[dB]])
    if bA.n_items() < 8 or bB.n_items() < 8: rec["skip"] = "kept<8"; return rec
    thA, psA = C.eap_mask(bA, RtrA, np.ones(bA.n_items(), bool)); thB, psB = C.eap_mask(bB, RtrB, np.ones(bB.n_items(), bool))
    r = np.corrcoef(thA, thB)[0, 1]; relA = thA.var() / (thA.var() + (psA ** 2).mean()); relB = thB.var() / (thB.var() + (psB ** 2).mean())
    rho = float(np.clip(r / np.sqrt(relA * relB), -0.95, 0.95))
    fullA, _ = C.eap_mask(bA, RteA, np.ones(bA.n_items(), bool)); fullB, _ = C.eap_mask(bB, RteB, np.ones(bB.n_items(), bool))
    SA = C.simulate(bA, RteA, k=5, rng=np.random.default_rng(C.seed_of(b, dA, dB, "A")))
    mu, ps = SA["theta"], SA["psd"]
    disc = np.abs(fullB - rho * fullA); top = disc >= np.quantile(disc, 0.9)
    priors = {"P0_standard": (0.0, 1.0), "P1_cat_corrected": (rho * mu, np.sqrt(1 - rho ** 2 * (1 - ps ** 2))),
              "P2_cat_uncorrected": (rho * mu, np.full(len(mu), np.sqrt(1 - rho ** 2))),
              "P3_full_uncorrected": (rho * fullA, np.full(len(mu), np.sqrt(1 - rho ** 2)))}
    rec.update(n_test=len(RteA), rho=rho, r_eap=float(r), itemsA=bA.n_items(), itemsB=bB.n_items(), catA_items=float(SA["n"].mean()), catA_psd=float(ps.mean()))
    out = {}
    for name, (m_, s_) in priors.items():
        S = C.simulate(bB, RteB, k=5, mu=m_, sd=s_, rng=np.random.default_rng(C.seed_of(b, dA, dB, "B")))
        e = S["theta"] - fullB
        o = dict(r=float(np.corrcoef(S["theta"], fullB)[0, 1]), rmse=float(np.sqrt((e ** 2).mean())), bias=float(e.mean()),
                 items=float(S["n"].mean()), at_m=float((S["n"] == 3).mean() * 100), short=float((S["psd"] > 0.35).mean() * 100),
                 cover95=float((np.abs(e) <= 1.96 * S["psd"]).mean() * 100), rmse_discordant=float(np.sqrt((e[top] ** 2).mean())))
        for L in (1, 3, 5):
            SL = C.simulate(bB, RteB, k=5, L=L, mu=m_, sd=s_, rng=np.random.default_rng(C.seed_of(b, dA, dB, "L", L)))
            o[f"rmse_L{L}"] = float(np.sqrt(((SL["theta"] - fullB) ** 2).mean()))
        out[name] = o
    rec["res"] = out
    return rec


if __name__ == "__main__":
    order = ["태도와행동", "리더십", "조직문화", "윤리", "인사제도"]
    jobs = []
    for b, f in C.files():
        doms = [d for d in order if len(C.domains_of(b).get(d, [])) >= 8]
        for dA, dB in zip(doms, doms[1:]): jobs.append((b, f, dA, dB))
    done = set()
    if os.path.exists(OUT):
        for l in open(OUT, encoding="utf-8"):
            x = json.loads(l); done.add((x["fid"], x["A"], x["B"]))
    codes = C.company_codes()
    def key(j):
        return (j[0][:3], C.DOM_EN[j[2]], C.DOM_EN[j[3]])
    todo = [j for j in jobs if key(j) not in done]
    todo.sort(key=lambda j: j[1])
    t = time.time(); mx = int(sys.argv[1]) if len(sys.argv) > 1 else len(todo)
    with Pool(4) as pool:
        for rec in pool.imap_unordered(do_pair, todo[:mx]):
            with open(OUT, "a", encoding="utf-8") as fo: fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print("jobs", len(jobs), "remaining", max(len(todo) - mx, 0), round(time.time() - t))
