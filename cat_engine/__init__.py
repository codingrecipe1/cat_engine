"""
cat_engine
----------
A lightweight IRT-based Computerized Adaptive Testing (CAT) engine for
multi-domain organizational-diagnosis surveys.

This package implements the core algorithmic components described in the
accompanying paper:

    - irt_model.py       : Graded Response Model (GRM) probability / Fisher
                            information computations.
    - calibration.py     : Offline item-parameter calibration (GRM-MML via
                            the `girth` package).
    - adaptive_session.py: Online adaptive item-selection session (max-info
                            selection with optional top-k exposure control,
                            EAP ability updating, SEM-based stopping rule).
    - cross_domain.py    : Cross-domain information transfer (informed prior
                            for a subsequent domain based on the respondent's
                            estimated ability on a completed domain).

No proprietary survey data, company identifiers, or trained item parameters
are included in this package. See README.md for details and for how to
reproduce the paper's validation methodology on your own data.
"""

from .irt_model import ItemBank, category_probabilities, item_information
from .calibration import calibrate_domain, reverse_score
from .adaptive_session import CATSession
from .cross_domain import informed_prior, DomainCorrelationTable

__all__ = [
    "ItemBank",
    "category_probabilities",
    "item_information",
    "calibrate_domain",
    "reverse_score",
    "CATSession",
    "informed_prior",
    "DomainCorrelationTable",
]
