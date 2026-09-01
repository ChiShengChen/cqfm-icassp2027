"""Central paths for the CQFM code base.

Everything resolves relative to the repository root, so a fresh clone
works with no edits. Override any of them with an environment variable
if your data or scratch space lives elsewhere:

    export CQFM_DATA=/path/to/BCICIV_2a_mat
    export CQFM_RESULTS=/big/scratch/cqfm-results
"""
import os
from pathlib import Path

#: repository root (the directory that contains src/, results/, paper/)
ROOT = Path(os.environ.get("CQFM_ROOT", Path(__file__).resolve().parents[1]))

#: experiment outputs (csv / json / npz)
RESULTS = Path(os.environ.get("CQFM_RESULTS", ROOT / "results"))

#: LaTeX sources and generated figures
PAPER = Path(os.environ.get("CQFM_PAPER", ROOT / "paper"))

#: BCI Competition IV-2a .mat files, one pair per subject:
#:   BCIC_S01_T.mat ... BCIC_S09_T.mat  (session T, training)
#:   BCIC_S01_E.mat ... BCIC_S09_E.mat  (session E, held out)
#: NOT redistributable with this repository -- see README.
DATA = Path(os.environ.get("CQFM_DATA", ROOT / "data" / "BCICIV_2a_mat"))

#: third-party code cloned by setup_external.sh (official QuDDPM)
EXTERNAL = Path(os.environ.get("CQFM_EXTERNAL", ROOT / "external"))

for _p in (RESULTS, PAPER):
    _p.mkdir(parents=True, exist_ok=True)
