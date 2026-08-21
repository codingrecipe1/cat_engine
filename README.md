# cat-engine

An IRT-based Computerized Adaptive Testing (CAT) engine for multi-domain
organizational-diagnosis surveys, implementing the methodology described in:

> [author], "[title]," _IEEE Access_, [year/no/no], [year]. DOI:

This repository accompanies the paper and is provided for **methodological
transparency and reproducibility**. It contains the core CAT algorithm and
example/template scripts. **It does not contain any survey response data,
company identifiers, item content, or trained item-bank parameters** from
the study reported in the paper — those are proprietary to the
organizations that participated in the underlying diagnostic service and
cannot be shared (see Data Availability Statement in the paper).

## What's included

```
cat_engine/
    irt_model.py        GRM category-probability and Fisher-information math
    calibration.py       Offline GRM item-parameter calibration (via `girth`)
    adaptive_session.py  Online adaptive item-selection session (CATSession)
    cross_domain.py      Cross-domain information transfer (informed prior)

examples/
    synthetic_demo.py            Fully self-contained demo on SIMULATED data.
                                  Run this to see the full calibrate -> adapt
                                  -> evaluate pipeline working end to end.
    validate_pipeline_template.py Template showing the split-sample validation
                                  procedure used in the paper (Section V-A/V-B).
                                  Not runnable as-is -- adapt `load_cases()`
                                  to your own data source.
    robustness_analysis.py       Generic bootstrap / leave-one-organization-out
                                  robustness check (paper Section V-B,
                                  "Robustness to Company-Level Influence").
                                  Runnable against any results file matching
                                  the documented JSON-Lines schema.
```

## What's NOT included

- Any raw survey response data (`raw_data/*.xlsx` in the paper's internal
  project) or any file/company-name mapping.
- The specific item bank / questionnaire content used by the diagnostic
  service.
- Calibrated item parameters (discrimination, thresholds) from the real
  data, since these could partially reveal proprietary questionnaire
  structure.
- The exact per-company validation results underlying the paper's tables
  (these are aggregated/anonymized in the paper itself; see Table 7 and
  the robustness subsection for the reported summary statistics).

## Installation

```bash
pip install -r requirements.txt
```

## Quick start

```bash
cd examples
python synthetic_demo.py
```

This simulates a 20-item domain with known ability/item parameters, splits
respondents into a calibration and evaluation set, calibrates a GRM item
bank, and reports the CAT-vs-full-item correlation and item-reduction rate
— the same two headline metrics the paper reports in Table 7. Numbers will
differ from the paper's reported results since this demo uses simulated,
not real, data; its purpose is to demonstrate the pipeline mechanics.

## Relationship to the paper

| Paper section                                          | Code                                     |
| ------------------------------------------------------ | ---------------------------------------- |
| Section IV-B/IV-C (GRM, item selection)                | `cat_engine/irt_model.py`                |
| Section IV-B (offline calibration)                     | `cat_engine/calibration.py`              |
| Section IV-C/IV-D (adaptive session, exposure control) | `cat_engine/adaptive_session.py`         |
| Section IV-E (cross-domain information transfer)       | `cat_engine/cross_domain.py`             |
| Section V-A/V-B (split-sample validation)              | `examples/validate_pipeline_template.py` |
| Section V-B, "Robustness to Company-Level Influence"   | `examples/robustness_analysis.py`        |

## Reproducing the paper's headline results

The paper's reported figures (e.g. mean r = 0.960, mean item reduction =
69.6% across 169 validated company-domain cases) come from the real
organizational-diagnosis dataset described in the paper's Data Availability
Statement and cannot be reproduced from this repository alone, since the
underlying response data is proprietary. What _can_ be verified here is
that the algorithm itself — the calibration, item-selection, and stopping-
rule logic — is implemented exactly as described in the paper's equations
and matches the behavior reported for the synthetic demo above.

## Citation

If you use this code, please cite the paper:

```bibtex
@article{[citekey],
  title   = {[title]},
  author  = {[author]},
  journal = {IEEE Access},
  year    = {[year]},
  doi     = {[DOI]}
}
```

## AI-assisted development disclosure

Portions of this code were implemented and refactored with the assistance
of a generative AI tool (Claude, Anthropic), under the author's direction
and review, consistent with the AI-use disclosure in the accompanying
paper's Acknowledgment section. The author is responsible for the
correctness and behavior of all code in this repository.
