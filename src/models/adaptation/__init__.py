"""Direct and latent UDA models, objectives and schedules."""
from .models import DirectRawEncoder, DirectUDAModel
from .methods import compute_cdan_step, compute_coral_step, compute_dann_step, compute_erm_step

# Declared public surface: these are re-exports, not unused imports. Callers do
# `from models.adaptation import compute_coral_step`.
__all__ = [
    "DirectRawEncoder",
    "DirectUDAModel",
    "compute_cdan_step",
    "compute_coral_step",
    "compute_dann_step",
    "compute_erm_step",
]
