"""Per-item administration counts by k for Company A (file 060; Table 19, Fig. 6). Its case-level results are
the file-060 rows of results/main.jsonl."""
import os, json, numpy as np
import common as C
b, f = [x for x in C.files() if x[0].startswith("060")][0]
ex = {}
for d in ("리더십", "태도와행동", "조직문화"):
    P = C.prep_case(b, f, d); bank, R = P["bank"], P["Rte"]; o = {}
    for k in (1, 3, 5, 10):
        cnt = np.zeros(bank.n_items())
        for rep in range(1 if k == 1 else 10):
            S = C.simulate(bank, R, k=k, rng=np.random.default_rng(C.seed_of(b, d, k, rep))); cnt += S["used"].sum(0)
        cnt /= (1 if k == 1 else 10)
        o[str(k)] = dict(counts=sorted(cnt.tolist(), reverse=True), n=len(R), lt10=int((cnt < 10).sum()), lt5pct=int((cnt < 0.05 * len(R)).sum()), zero=int((cnt == 0).sum()))
    ex[C.DOM_EN[d]] = o
json.dump(ex, open(os.path.join(C.HERE, "results", "companyA_exposure.json"), "w"), indent=0)
for d, o in ex.items(): print(d, {k: (v["lt10"], v["zero"]) for k, v in o.items()})
