"""Computation cost of cat_engine.CATSession by bank size (Table 5) and calibration time.
Banks of 17 and 36 items are Company A's AB and LD banks; 64 and 128 items are concatenations of its banks."""
import os, json, time, platform, numpy as np
import common as C
from cat_engine.irt_model import ItemBank
from cat_engine.adaptive_session import CATSession
b, f = [x for x in C.files() if x[0].startswith("060")][0]
banks = {C.DOM_EN[d]: C.prep_case(b, f, d) for d in ("태도와행동", "리더십", "조직문화", "인사제도")}
A = np.concatenate([banks[d]["bank"].a for d in ("LD", "OC", "AB", "HR")]); Bm = np.vstack([banks[d]["bank"].b for d in ("LD", "OC", "AB", "HR")])


def make(J):
    if J == 17: return banks["AB"]["bank"]
    if J == 36: return banks["LD"]["bank"]
    idx = np.arange(J) % len(A); return ItemBank([f"i{j}" for j in range(J)], A[idx], Bm[idx])


rng = np.random.default_rng(0); out = {}
for J in (17, 36, 64, 128):
    bank = make(J); sel, upd, sess = [], [], []
    for rep in range(400):
        s = CATSession(bank, exposure_topk=5); t0 = time.perf_counter()
        for _ in range(5):
            t = time.perf_counter(); iid = s.next_item(); sel.append(time.perf_counter() - t)
            t = time.perf_counter(); s.update(iid, int(rng.integers(0, 5))); upd.append(time.perf_counter() - t)
        sess.append(time.perf_counter() - t0)
    st = len(json.dumps(s.to_state()).encode())
    out[J] = dict(select_us=float(np.median(sel) * 1e6), update_us=float(np.median(upd) * 1e6), per_item_ms=float((np.median(sel) + np.median(upd)) * 1e3),
                  session5_ms=float(np.median(sess) * 1e3), state_kb=st / 1024, bank_kb=(bank.probs.nbytes + bank.info.nbytes) / 1024)
cal = []
for bb, ff, d in C.cases()[:60:2][:25]:
    df = C.load(ff); cols = C.domains_of(bb, set(df.columns)).get(d, [])
    m = C.complete(df, cols)
    if len(m) < 100: continue
    t = time.perf_counter(); C.calibrate(m); cal.append((time.perf_counter() - t, len(m), len(cols)))
out["calibration"] = dict(n=len(cal), median_s=float(np.median([c[0] for c in cal])), median_n=float(np.median([c[1] for c in cal])), median_items=float(np.median([c[2] for c in cal])))
out["machine"] = dict(cpu=platform.processor() or platform.machine(), python=platform.python_version(), numpy=np.__version__)
try: out["machine"]["cpu_model"] = [l.split(":")[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")][0]
except Exception: pass
json.dump(out, open(os.path.join(C.HERE, "results", "timing.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
