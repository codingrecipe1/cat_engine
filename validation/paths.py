"""Input and output locations. CAT_WORKDIR holds raw_data/ and domain_map.json (see DATA_FORMAT.md);
results/, private/ (respondent-level files) and figs/ are created there."""
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK = os.environ.get("CAT_WORKDIR") or os.path.join(REPO, "work")
for _d in ("results", "private", "figs"):
    os.makedirs(os.path.join(WORK, _d), exist_ok=True)
