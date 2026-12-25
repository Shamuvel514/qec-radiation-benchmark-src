"""qecbench: reproducible bit-flip repetition-code benchmark with a correlated-error sensitivity model."""
from . import stats, theory
from .simulate import (DEFAULT_P, DEFAULT_SEED, run_experiment, summarize, sweep_raw)

__all__ = ["stats", "theory", "DEFAULT_P", "DEFAULT_SEED", "run_experiment",
           "summarize", "sweep_raw"]
__version__ = "1.0.0"
