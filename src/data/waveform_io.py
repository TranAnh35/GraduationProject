"""
TDMS waveform ingestion and the two normalisation families this project uses.

Provenance: these five helpers used to be imported from the sibling direction
packages (`src/PECT_JEPA/temporal_1d/data/preprocessing.py` and
`src/PECT_JEPA/spatiotemporal_5x5/data/preprocessing.py`).  Those direction
packages are gone; the functions are reproduced verbatim here so that the
canonical pipeline is self-contained.  Behaviour is unchanged - if a number
moves, it is not because of this file.

Kept deliberately separate from `preprocessing.py` so the loader can be reused
without pulling in the canonical-coordinate transformer.
"""

from typing import Optional

import numpy as np
from nptdms import TdmsFile


def read_tdms_1d_waveforms(
    file_path: str,
    target_time_samples: int = 500,
    normalization: str = "min_max",
    raster_correction: bool = True,
    eps: float = 1e-8,
) -> np.ndarray:
    """
    Reads a TDMS file and extracts all 1D transient waveforms as a 2D array [N_waveforms, target_time_samples].

    Args:
        file_path: Path to .tdms file
        target_time_samples: Resample length (default: 500)
        normalization: 'min_max' or 'none'
        raster_correction: Whether to rearrange bidirectional raster lines
        eps: Small epsilon for numerical stability

    Returns:
        waveforms: np.ndarray of shape [N_waveforms, target_time_samples] (float32)
    """
    try:
        tdms_file = TdmsFile.read(file_path)
    except Exception:
        with open(file_path, "rb", buffering=1024 * 1024) as f:
            tdms_file = TdmsFile(f)

    with tdms_file:
        if "Freq_Sampling_SizeX_SizeY" in tdms_file:
            infor = tdms_file["Freq_Sampling_SizeX_SizeY"].channels()[0][:]
            f = float(infor[0])
            sampling = float(infor[1])
            sX = int(infor[2])
            sY = int(infor[3])
            samples = int(sampling / f)
        else:
            sX, sY, samples = 300, 300, 500

        if "Waveform" in tdms_file:
            raw_data = tdms_file["Waveform"].channels()[0][:]
        else:
            groups = tdms_file.groups()
            raw_data = groups[-1].channels()[0][:]

    n_waveforms = len(raw_data) // samples
    data_2d = np.reshape(raw_data[: n_waveforms * samples], (n_waveforms, samples)).astype(np.float32)

    # Downsample / resample temporal dimension if needed
    if samples != target_time_samples:
        indices = np.linspace(0, samples - 1, target_time_samples).astype(np.int64)
        data_2d = data_2d[:, indices]

    # Rearrange bidirectional raster lines if spatial width sX is known
    if raster_correction and sX > 0 and data_2d.shape[0] >= sX * 2:
        n_rows = data_2d.shape[0] // sX
        grid = data_2d[: n_rows * sX].reshape(n_rows, sX, target_time_samples)
        grid[1::2, :, :] = grid[1::2, ::-1, :]
        data_2d[: n_rows * sX] = grid.reshape(n_rows * sX, target_time_samples)

    if normalization == "min_max":
        f_min = float(np.min(data_2d))
        f_max = float(np.max(data_2d))
        data_2d = (data_2d - f_min) / (f_max - f_min + eps)

    return data_2d.astype(np.float32)


def apply_lowpass_filter(
    waveforms: np.ndarray,
    cutoff_hz: float = 2500.0,
    fs: float = 25600.0,
    order: int = 4,
) -> np.ndarray:
    """
    Apply zero-phase forward-backward Butterworth lowpass filter (scipy.signal.filtfilt).
    Suppresses high-frequency instrumentation noise (EMI, ADC quantization) without
    introducing any phase delay or temporal waveform distortion.

    Args:
        waveforms: [..., T] numpy array
        cutoff_hz: Cutoff frequency in Hz (default: 2500.0)
        fs: Effective sampling rate in Hz (default: 25600.0 for 128 pts / 5ms)
        order: Filter order (default: 4)

    Returns:
        [..., T] float32 numpy array
    """
    from scipy import signal

    nyq = 0.5 * fs
    normal_cutoff = float(np.clip(cutoff_hz / nyq, 0.01, 0.95))
    b, a = signal.butter(order, normal_cutoff, btype="low", analog=False)
    filtered = signal.filtfilt(b, a, waveforms, axis=-1)
    return filtered.astype(np.float32)


def linear_time_resample(x: np.ndarray, n_out: int = 128) -> np.ndarray:
    """
    Resample the temporal dimension (last axis) from T_raw to n_out points
    uniformly using linear interpolation.

    Args:
        x: [..., T_raw] array
        n_out: target number of time steps (default: 128)
    Returns:
        [..., n_out] float32 numpy array
    """
    T = x.shape[-1]
    if T == n_out:
        return x.astype(np.float32, copy=False)

    pos = np.linspace(0, T - 1, n_out)
    lo = np.floor(pos).astype(np.int64)
    hi = np.minimum(lo + 1, T - 1)
    w = (pos - lo).astype(x.dtype)
    out = x[..., lo] * (1.0 - w) + x[..., hi] * w
    return out.astype(np.float32)


def normalize_waveforms(
    x: np.ndarray,
    normalization: str = "peak_early",
    early_window_frac: float = 0.10,
    eps: float = 1e-8,
) -> np.ndarray:
    """
    Per-file waveform normalization on the raw uniform-time axis.

    - 'peak_early': divide by the max |x| over the early-time window.
      Shape-preserving: the absolute decay shape (which carries depth /
      thickness information) is kept, only the nuisance gain is removed.
    - 'zscore': (x - mean) / std over the whole record.
    - 'min_max': legacy [0, 1] scaling (kept for ablation; destroys amplitude).
    """
    if normalization == "peak_early":
        T = x.shape[-1]
        w = max(1, int(early_window_frac * T))
        peak = np.max(np.abs(x[..., :w]), axis=-1, keepdims=True)
        global_peak = np.max(np.abs(x), axis=-1, keepdims=True)
        # Fallback to global peak if early window has negligible amplitude (e.g. Gaussian or Chirp)
        effective_peak = np.where(peak > 0.05 * global_peak, peak, global_peak)
        return (x / (effective_peak + eps)).astype(np.float32)
    elif normalization == "zscore":
        mu = x.mean(axis=-1, keepdims=True)
        sd = x.std(axis=-1, keepdims=True)
        return ((x - mu) / (sd + eps)).astype(np.float32)
    elif normalization == "min_max":
        mn = x.min(axis=-1, keepdims=True)
        mx = x.max(axis=-1, keepdims=True)
        return ((x - mn) / (mx - mn + eps)).astype(np.float32)
    else:
        raise ValueError(f"Unknown normalization: {normalization}")


def normalize_waveforms_linear(
    x: np.ndarray,
    normalization: str = "file_peak",
    scale_factor: Optional[float] = None,
    eps: float = 1e-8,
) -> np.ndarray:
    """
    Normalize waveforms along the temporal and spatial dimensions.
    - 'file_peak': divide by single scalar max |x| across the ENTIRE C-scan record
      (preserves 100% spatial amplitude contrast Delta V, universal for Absolute and Diffensors).
    - 'dataset_peak': divide by a constant scalar scale_factor across the entire dataset split.
    - 'per_sample_peak': legacy per-sample peak normalization (np.max(abs(x), axis=-1)).
    - 'global_peak': alias for 'file_peak' (true file-level peak).
    - 'zscore': (x - mean) / std.
    - 'min_max': scale to [0, 1].
    - 'none': pass-through.
    """
    if normalization in ("energy_rms", "file_rms"):
        # Waveform-Invariant Root-Mean-Square Energy Normalization (EXP-29):
        # Normalizes the entire C-scan record by its scalar root-mean-square amplitude:
        # Ensures unit signal energy E_rms = 1.0 identically across Square, Gauss, and Chirp
        # while preserving 100% of spatial relative defect perturbation contrast Delta V.
        rms = float(np.sqrt(np.mean(x ** 2) + eps))
        return (x / (rms + eps)).astype(np.float32)
    elif normalization in ("file_peak", "global_peak"):
        # True scalar peak over the entire C-scan record / array
        peak = float(np.max(np.abs(x)))
        return (x / (peak + eps)).astype(np.float32)
    elif normalization == "dataset_peak":
        if scale_factor is None or scale_factor <= 0:
            peak = float(np.max(np.abs(x)))
        else:
            peak = float(scale_factor)
        return (x / (peak + eps)).astype(np.float32)
    elif normalization == "per_sample_peak":
        # Legacy mode for strict backward compatibility
        peak = np.max(np.abs(x), axis=-1, keepdims=True)
        return (x / (peak + eps)).astype(np.float32)
    elif normalization == "zscore":
        mu = x.mean(axis=-1, keepdims=True)
        sd = x.std(axis=-1, keepdims=True)
        return ((x - mu) / (sd + eps)).astype(np.float32)
    elif normalization == "min_max":
        mn = x.min(axis=-1, keepdims=True)
        mx = x.max(axis=-1, keepdims=True)
        return ((x - mn) / (mx - mn + eps)).astype(np.float32)
    elif normalization == "none":
        return x.astype(np.float32)
    else:
        return normalize_waveforms(x, normalization=normalization, eps=eps)


__all__ = [
    "read_tdms_1d_waveforms",
    "apply_lowpass_filter",
    "linear_time_resample",
    "normalize_waveforms",
    "normalize_waveforms_linear",
]
