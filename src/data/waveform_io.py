"""TDMS waveform ingestion cho đường rebuild: đọc, lọc thông thấp, nội suy
thời gian, và chuẩn hoá thang toàn file (global peak).

Chỉ giữ đúng nhánh chuẩn hoá mà đường sống dùng (`global_peak`); các mode
zscore/min_max/per_sample_peak trước đây chỉ được test hợp đồng cũ pin và
đã bị xoá ngày 2026-12-17 cùng test đó.
"""

import numpy as np
from nptdms import TdmsFile


def read_tdms_1d_waveforms(
    file_path: str,
    target_time_samples: int = 500,
    raster_correction: bool = True,
) -> np.ndarray:
    """Đọc toàn bộ waveform 1D từ TDMS thành mảng [N_waveforms, target_time_samples]."""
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
            samples = int(sampling / f)
        else:
            sX, _, samples = 300, 300, 500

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

    return data_2d.astype(np.float32)


def apply_lowpass_filter(
    waveforms: np.ndarray,
    cutoff_hz: float = 2500.0,
    fs: float = 25600.0,
    order: int = 4,
) -> np.ndarray:
    """Lọc thông thấp Butterworth zero-phase (filtfilt) theo trục thời gian cuối."""
    from scipy import signal

    nyq = 0.5 * fs
    normal_cutoff = float(np.clip(cutoff_hz / nyq, 0.01, 0.95))
    b, a = signal.butter(order, normal_cutoff, btype="low", analog=False)
    filtered = signal.filtfilt(b, a, waveforms, axis=-1)
    return filtered.astype(np.float32)


def linear_time_resample(x: np.ndarray, n_out: int = 128) -> np.ndarray:
    """Nội suy tuyến tính trục thời gian (cuối) về `n_out` mẫu."""
    T = x.shape[-1]
    if T == n_out:
        return x.astype(np.float32, copy=False)

    pos = np.linspace(0, T - 1, n_out)
    lo = np.floor(pos).astype(np.int64)
    hi = np.minimum(lo + 1, T - 1)
    w = (pos - lo).astype(x.dtype)
    out = x[..., lo] * (1.0 - w) + x[..., hi] * w
    return out.astype(np.float32)


def normalize_global_peak(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Chia cho một hằng số duy nhất: max|x| trên toàn bộ C-scan.

    Giữ nguyên 100% tương phản biên độ không gian trong file; đây là nhánh
    chuẩn hoá duy nhất đường rebuild dùng.
    """
    peak = float(np.max(np.abs(x)))
    return (x / (peak + eps)).astype(np.float32)


__all__ = [
    "read_tdms_1d_waveforms",
    "apply_lowpass_filter",
    "linear_time_resample",
    "normalize_global_peak",
]
