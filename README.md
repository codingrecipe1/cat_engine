# cat_engine

GRM-based multi-domain adaptive administration for organizational-diagnosis surveys: the psychometric core, the
adaptive-session algorithm, and the validation pipeline behind the results of

> Y. Jo, H. Chu and S. Lee, "Design and Empirical Validation of an IRT-Based Adaptive Organizational Diagnosis Survey System," in IEEE Access, vol. 14, pp. 186292-186315, 2026, doi: 10.1109/ACCESS.2026.3758285..

The batch API endpoints, session persistence, and scheduler are part of the survey operator's backend and are
given as pseudocode in Appendix C of the paper. The repository contains no survey responses, item wording,
calibrated parameters, or case-level results.

## Contents

| Path | |
|---|---|
| `cat_engine/irt_model.py` | GRM probabilities and item information on a 161-point grid on [-4, 4] |
| `cat_engine/calibration.py` | MML calibration with girth 0.8.0 |
| `cat_engine/keying.py` | keying rule for negatively worded items (Section V-A) |
| `cat_engine/adaptive_session.py` | `CATSession`: EAP scoring, posterior-SD stopping, randomesque selection, batches (Algorithm 1), resumable state with parameter-set version |
| `cat_engine/cross_domain.py` | optional cross-domain prior (Eq. (5)) |
| `validation/` | analyses of Section V and the appendices |
| `tests/` | tests on synthetic item banks |
| `examples/synthetic_demo.py` | demonstration on simulated data |

## Install and test

```
pip install -r requirements.txt
python3 -m pytest tests
python3 examples/synthetic_demo.py
```

## Validation pipeline

The inputs are described in `DATA_FORMAT.md`; set `CAT_WORKDIR` to the directory that holds them. Default settings
are those of Section V-A (50/50 split with seed 42, tau = 0.35, m = 3, B = 1, k = 5; 10 replications for k > 1).
The scripts are resumable.

```
cd validation
python3 mapping.py build
python3 run_main.py
python3 run_careless.py; python3 run_timing.py; python3 run_companyA.py
python3 run_recovery.py; python3 run_probe_smalln.py; python3 run_transfer.py
python3 run_prospective.py; python3 run_dif_years.py
python3 run_psych.py; python3 run_fit_boot.py
python3 dif_between_orgs.py; python3 dif_between_orgs.py summarize
python3 mapping.py sensitivity
python3 aggregate.py        # results/registry.json
python3 make_figs.py
```

| Paper | Script |
|---|---|
| Tables 2-4 | `run_careless.py` |
| Table 5 | `run_timing.py` |
| Tables 6, 8-13, 15, 17, 18, 20 | `run_main.py` |
| Table 14 | `run_main.py`, `run_recovery.py`, `run_probe_smalln.py` |
| Table 16, Fig. 5 | `run_transfer.py` |
| Table 19, Fig. 6 | `run_companyA.py` |
| Table 21 | `run_prospective.py`, `run_dif_years.py` |
| Table 22 | `run_psych.py` |
| Table 23 | `run_fit_boot.py` |
| Table 24 | `dif_between_orgs.py` |
| Section V-A, domain mapping | `mapping.py` |
| Figs. 2-6 | `make_figs.py` |

`validation/common.simulate` is a vectorized version of `CATSession` used for the replays. The two produce the same
item sequences, test lengths, estimates, and posterior SDs when given the same random draws (`tests/test_engine.py`).

## License

PolyForm Noncommercial License 1.0.0 (see `LICENSE`): free for research, teaching, and other noncommercial use.
For commercial use, contact the authors.
