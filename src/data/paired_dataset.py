"""Dataset cặp patch A/B cùng toạ độ cho đường rebuild.

Toàn bộ mẫu = (cặp file có hướng cùng specimen) × (toạ độ lưới). Để một
epoch không phải nạp toàn bộ universe, mẫu được chia thành K partition
(`num_partitions`, mặc định 10): mỗi epoch thấy đúng một partition của một
hoán vị cố định theo cycle, và sau K epoch toàn bộ universe được phủ đúng
một lần không trùng không sót (xem `set_epoch`). Khi `samples_per_epoch`
được đặt tường minh, dataset lấy mẫu phân tầng theo cặp thay thế.

`allowed_file_pairs` (từ `src/data/pairs.py`) xác định trực tiếp các cặp có
hướng train — mọi họ S/C/M đều được hỗ trợ, kể cả cặp xuyên specimen; khi
None dataset tự sinh mọi cặp cùng specimen.
"""

import os
import random
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from rich.console import Console
from rich.progress import (BarColumn, Progress, SpinnerColumn, TextColumn,
                           TimeRemainingColumn)
from torch.utils.data import Dataset

from .preprocessing import get_transform_table, preprocess_file
from .split import extract_file_metadata
from .topologies import get_spatial_topology_offsets


class PairedPECTDataset(Dataset):
    """Nạp toàn bộ C-scan canonical vào RAM, trả patch cặp (x_a, x_b) cùng toạ độ."""

    def __init__(
        self,
        file_paths: Sequence[str],
        grid_stride: int = 4,
        samples_per_epoch: Optional[int] = None,
        num_partitions: int = 10,
        star_radii: Tuple[int, int, int] = (2, 4, 7),
        grid_size: int = 5,
        temporal_samples: int = 128,
        transform_csv: str = "data/ground_truth/raw_tdms_rotate_crop.csv",
        seed: int = 42,
        allowed_file_pairs: Optional[Sequence[Tuple[str, str]]] = None,
    ):
        super().__init__()
        if not file_paths:
            raise ValueError("file_paths rỗng: dataset không có đường dẫn mặc định tự nạp mọi file")
        self.num_partitions = max(1, int(num_partitions))
        self.seed = seed
        self.file_paths = list(file_paths)
        self.grid_size = grid_size
        self.temporal_samples = temporal_samples
        self.grid_stride = max(1, int(grid_stride))
        self.rng = random.Random(seed)

        self.offsets = get_spatial_topology_offsets("concentric_star", star_radii, grid_size)
        self.max_off = int(np.max(np.abs(self.offsets)))
        self.pad = max(grid_size // 2, self.max_off)

        print(f"\n[Loading & Standardizing {len(file_paths)} C-scans into RAM...]")
        transform_table = get_transform_table(transform_csv)
        self.scans_by_specimen: Dict[str, List[Dict]] = {}
        loaded = []
        if os.environ.get("PECT_RICH_TERMINAL"):
            _console = Console(force_terminal=True)
        else:
            _console = Console()
        with Progress(
                SpinnerColumn(), TextColumn("[bold blue]{task.description}"),
                BarColumn(), TextColumn("{task.completed}/{task.total}"),
                TimeRemainingColumn(), console=_console) as progress:
            task = progress.add_task("Loading canonical C-scans", total=len(self.file_paths))
            for fpath in self.file_paths:
                meta = extract_file_metadata(fpath)
                cscan = preprocess_file(
                    fpath,
                    temporal_samples=temporal_samples,
                    transform_table=transform_table,
                )
                progress.advance(task)
                sY, sX, C = cscan.shape
                padded = np.pad(cscan, ((self.pad, self.pad), (self.pad, self.pad), (0, 0)), mode="edge")
                loaded.append((fpath, meta, {
                    "file_path": fpath,
                    "meta": meta,
                    "sY": sY,
                    "sX": sX,
                    "C": C,
                    "padded": padded,
                }))

        # Stable per-FILE identity (0..len(loaded)-1), NOT the directed-pair index:
        # scan_id dùng làm nhóm VICReg theo scan, phải là file chứ không phải cặp.
        for scan_idx, (_fpath, meta, entry) in enumerate(loaded):
            entry["scan_id"] = scan_idx
            self.scans_by_specimen.setdefault(meta["specimen"], []).append(entry)

        # Cặp có hướng: khi `allowed_file_pairs` được truyền (đường train luôn
        # truyền, gồm mọi họ S/C/M), dựng trực tiếp từ danh sách đó qua tra
        # file_path -> entry, cho phép cặp xuyên specimen. Khi None, mặc định
        # mọi cặp cùng specimen (A != B).
        self.directed_pairs: List[Tuple[Dict, Dict]] = []
        if allowed_file_pairs is not None:
            entry_by_path = {e["file_path"]: e for _fp, _m, e in loaded}
            missing = [(a, b) for a, b in allowed_file_pairs
                       if a not in entry_by_path or b not in entry_by_path]
            if missing:
                raise ValueError(
                    f"allowed_file_pairs chứa {len(missing)} cặp không khớp file "
                    f"trong dataset, ví dụ {missing[0]}")
            self.directed_pairs = [
                (entry_by_path[a], entry_by_path[b]) for a, b in allowed_file_pairs
            ]
        else:
            for scan_list in self.scans_by_specimen.values():
                for i, scan_a in enumerate(scan_list):
                    for j, scan_b in enumerate(scan_list):
                        if i != j:
                            self.directed_pairs.append((scan_a, scan_b))
            if not self.directed_pairs:
                raise ValueError("dataset không sinh được cặp nào")

        num_pairs = len(self.directed_pairs)
        print(f"Loaded {len(self.scans_by_specimen)} specimens with total {num_pairs} directed condition pairs (A -> B != B -> A).")

        min_sY = min(min(s["sY"] for s in scans) for scans in self.scans_by_specimen.values())
        min_sX = min(min(s["sX"] for s in scans) for scans in self.scans_by_specimen.values())
        self.coords = np.array(
            [(r, c) for r in range(0, min_sY, self.grid_stride) for c in range(0, min_sX, self.grid_stride)],
            dtype=np.int32,
        )
        self.coords_per_pair = len(self.coords)
        self.total_exhaustive_samples = num_pairs * self.coords_per_pair

        if samples_per_epoch is not None:
            self.samples_per_epoch = int(samples_per_epoch)
            self.use_partitioning = False
            self.stratified_subsampling = True
            print(f"Dataset configured: explicitly capped to {self.samples_per_epoch:,} samples/epoch (Universe: {self.total_exhaustive_samples:,}, pair-stratified).")
        else:
            self.samples_per_epoch = self.total_exhaustive_samples // self.num_partitions
            self.use_partitioning = (self.num_partitions > 1)
            self.stratified_subsampling = False
            if self.use_partitioning:
                print(f"Dataset configured: MACRO-CYCLE PARTITIONING (K={self.num_partitions}) -> {self.samples_per_epoch:,} patch pairs per sub-epoch.")
                print(f"  Complete 100% traversal of {self.total_exhaustive_samples:,} universe achieved every {self.num_partitions} sub-epochs without duplicates or omissions.")
            else:
                print(f"Dataset configured: 100% EXHAUSTIVE COVERAGE -> {self.samples_per_epoch:,} patch pairs per epoch ({self.coords_per_pair:,} pixels x {num_pairs} condition pairs).")

        self.current_cycle_idx = -1
        self.current_cycle_perm = None
        self.active_indices = None
        self.set_epoch(1)

    def set_epoch(self, epoch: int):
        """Đặt partition của epoch hiện tại trong macro-cycle (hoặc mẫu phân tầng khi cap)."""
        if getattr(self, "stratified_subsampling", False):
            self.epoch = epoch
            rng = np.random.RandomState(self.seed + int(epoch) * 10007)
            num_pairs = max(1, len(self.directed_pairs))
            n_req = int(self.samples_per_epoch)
            if n_req >= self.total_exhaustive_samples:
                reps = (n_req + self.total_exhaustive_samples - 1) // self.total_exhaustive_samples
                pool = np.concatenate(
                    [
                        np.random.RandomState(self.seed + int(epoch) * 10007 + r).permutation(
                            self.total_exhaustive_samples
                        )
                        for r in range(reps)
                    ],
                    axis=0,
                )
                self.active_indices = pool[:n_req].astype(np.int64, copy=False)
                return

            base = n_req // num_pairs
            rem = n_req % num_pairs
            pair_order = rng.permutation(num_pairs)
            chunks = []
            for idx_i, p_idx in enumerate(pair_order):
                k = base + (1 if idx_i < rem else 0)
                if k <= 0:
                    continue
                coords = rng.choice(
                    self.coords_per_pair,
                    size=k,
                    replace=(k > self.coords_per_pair),
                )
                chunks.append(int(p_idx) * self.coords_per_pair + coords.astype(np.int64))
            indices = np.concatenate(chunks, axis=0) if chunks else np.empty((0,), dtype=np.int64)
            rng.shuffle(indices)
            self.active_indices = indices
            return

        if not getattr(self, "use_partitioning", False):
            return

        self.epoch = epoch
        cycle_idx = (epoch - 1) // self.num_partitions
        sub_epoch_idx = (epoch - 1) % self.num_partitions

        if cycle_idx != self.current_cycle_idx or self.current_cycle_perm is None:
            self.current_cycle_idx = cycle_idx
            rng = np.random.RandomState(self.seed + cycle_idx * 10007)
            self.current_cycle_perm = rng.permutation(self.total_exhaustive_samples)

        start = sub_epoch_idx * self.samples_per_epoch
        end = start + self.samples_per_epoch if sub_epoch_idx < (self.num_partitions - 1) else self.total_exhaustive_samples
        self.active_indices = self.current_cycle_perm[start:end]

    def __len__(self):
        if self.active_indices is not None:
            return len(self.active_indices)
        return self.samples_per_epoch

    def __getitem__(self, idx: int):
        if self.active_indices is not None:
            eff_idx = int(self.active_indices[idx])
        else:
            eff_idx = idx % self.total_exhaustive_samples

        pair_idx = eff_idx // self.coords_per_pair
        coord_idx = eff_idx % self.coords_per_pair

        scan_a, scan_b = self.directed_pairs[pair_idx]
        r, c = self.coords[coord_idx]

        r_pad = r + self.pad
        c_pad = c + self.pad
        sample_r = r_pad + self.offsets[:, 0]
        sample_c = c_pad + self.offsets[:, 1]

        patch_a = scan_a["padded"][sample_r, sample_c, :].reshape(self.grid_size, self.grid_size, -1)
        patch_b = scan_b["padded"][sample_r, sample_c, :].reshape(self.grid_size, self.grid_size, -1)

        return {
            "x_a": torch.from_numpy(patch_a).float(),
            "x_b": torch.from_numpy(patch_b).float(),
            "coord": torch.tensor([r, c], dtype=torch.long),
            "scan_id": torch.tensor(scan_a["scan_id"], dtype=torch.long),
            "scan_id_b": torch.tensor(scan_b["scan_id"], dtype=torch.long),
        }
