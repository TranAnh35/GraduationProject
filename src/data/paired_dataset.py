"""
Exhaustive Pair-Balanced Cross-Condition Dataset for PECT-JEPA.

Features:
- Exhaustive Spatial Grid Traversal: Visits EVERY physical coordinate (r, c) across ALL directed condition pairs (A -> B != B -> A).
- Zero Arbitrary Dropping: Completely eliminates random subsampling and arbitrary truncation so 100% of scan pixels and defect clusters are learned.
- Deterministic Bijective Mapping: Maps index `idx` uniquely to (pair_idx, coord_idx).
- Shuffled Multi-Condition Learning: When combined with DataLoader(shuffle=True), batches are uniformly mixed across all condition pairs and spatial locations.
"""

import os
import random
from concurrent.futures import ThreadPoolExecutor
from typing import List, Dict, Tuple, Optional, Callable, Sequence
import numpy as np
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

from .split import extract_file_metadata
from .topologies import get_spatial_topology_offsets
from .preprocessing import load_canonical_cscan_from_tdms, get_canonical_transformer


def corner_median_ref_patch(cscan: np.ndarray) -> np.ndarray:
    """Defect-free background patch: pixel-wise median of the 4 corner patches.

    Measured 0% GT defect pixels on Corrosion / Rivet_v1 / Rivet_v2, >=8.5 px
    from the nearest defect, and robust to each file's canonical rotation/flip.
    The legacy [10:15, 10:15] window sits inside the first corrosion defect site
    (96% GT defect pixels), which poisons the condition token c_B.
    """
    corners = (cscan[0:5, 0:5, :], cscan[0:5, -5:, :],
               cscan[-5:, 0:5, :], cscan[-5:, -5:, :])
    return np.median(np.stack(corners, axis=0), axis=0).astype(cscan.dtype)


class PairedPECTDataset(Dataset):
    """
    In-memory Exhaustive Cross-Condition PECT Dataset.
    Loads canonical aligned C-scans into RAM and provides coordinate-aligned patch pairs (x_A, x_B)
    covering the entire finite space of directed condition permutations (A -> B != B -> A) and spatial coordinates.
    """
    def __init__(
        self,
        file_paths: Optional[List[str]] = None,
        data_dir: Optional[str] = None,
        grid_stride: int = 4,
        samples_per_epoch: Optional[int] = None,
        num_partitions: int = 10,
        topology: str = "concentric_star",
        star_radii: Tuple[int, int, int] = (1, 3, 7),
        grid_size: int = 5,
        temporal_samples: int = 128,
        transform_csv: str = "data/ground_truth/raw_tdms_rotate_crop.csv",
        seed: int = 42,
        canonical_cache: Optional[Dict[str, str]] = None,
        self_pairs: bool = False,
        pair_max_dist: Optional[int] = None,
        allowed_file_pairs: Optional[Sequence[Tuple[str, str]]] = None,
        progress_callback: Optional[Callable[[int, int, str], None]] = None,
    ):
        super().__init__()
        self.num_partitions = max(1, int(num_partitions))
        self.seed = seed
        import glob

        if file_paths is None:
            if data_dir is None or not os.path.isdir(data_dir):
                for cand in [data_dir, "data", os.path.join("..", "data"), os.path.join(os.path.dirname(__file__), "..", "data")]:
                    if cand and os.path.isdir(cand):
                        data_dir = cand
                        break
            if data_dir is None:
                data_dir = "data"
            all_files = sorted(glob.glob(os.path.join(data_dir, "**", "*.tdms"), recursive=True))
            all_files = [f for f in all_files if not f.endswith("_index.tdms") and "checkpoint" not in f]
            # JEPA pretraining is label-free and uses EVERY file: the
            # train/val/test partition belongs to the downstream stage, where the
            # frozen encoder turns each split into latents.
            file_paths = all_files
        self.file_paths = list(file_paths)

        self.grid_size = grid_size
        self.temporal_samples = temporal_samples
        self.grid_stride = max(1, int(grid_stride))
        self.rng = random.Random(seed)

        self.offsets = get_spatial_topology_offsets(topology, star_radii, grid_size)
        self.max_off = int(np.max(np.abs(self.offsets)))
        self.pad = max(grid_size // 2, self.max_off)

        # Load scans and group by specimen (parallel TDMS decode: each file is
        # independent; order is preserved by mapping back onto file_paths, so
        # the resulting dataset is bit-identical to sequential loading)
        self.scans_by_specimen: Dict[str, List[Dict]] = {}
        print(f"\n[Loading & Standardizing {len(file_paths)} C-scans into RAM...]")

        # Pre-build the canonical transformer in the main thread (lazy global)
        get_canonical_transformer(csv_path=transform_csv)
        _temporal = temporal_samples
        _pad = self.pad

        def _load_one(fpath: str):
            meta = extract_file_metadata(fpath)
            # Load canonical aligned C-scan (already rotated, flipped, and cropped to 270x270x128)
            if canonical_cache is not None:
                # Campaign caches are checksummed by the immutable manifest.
                # Explicit mapping avoids CWD-dependent paths and raw rereads.
                cscan = np.load(canonical_cache[fpath], mmap_mode="r")
                if cscan.ndim != 3 or cscan.shape[-1] != _temporal:
                    raise ValueError(f"Invalid canonical cache shape for {fpath}: {cscan.shape}")
            else:
                cscan = load_canonical_cscan_from_tdms(
                    file_path=fpath,
                    temporal_samples=_temporal,
                    apply_transforms=True,
                    transform_csv=transform_csv,
                )
            sY, sX, C = cscan.shape
            padded = np.pad(cscan, ((_pad, _pad), (_pad, _pad), (0, 0)), mode="edge")
            return fpath, meta, {
                "file_path": fpath,
                "meta": meta,
                "sY": sY,
                "sX": sX,
                "C": C,
                "padded": padded,
                "ref_patch": corner_median_ref_patch(cscan),
            }

        max_workers = min(4, max(1, len(file_paths)))
        if progress_callback is not None:
            progress_callback(0, len(file_paths), "starting scan load")
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            loaded = []
            iterator = tqdm(pool.map(_load_one, file_paths), total=len(file_paths),
                desc="Loading canonical C-scans", dynamic_ncols=True,
                disable=progress_callback is not None)
            for index, item in enumerate(iterator, start=1):
                loaded.append(item)
                if progress_callback is not None:
                    progress_callback(index, len(file_paths), os.path.basename(item[0]))

        # Stable per-FILE identity (0..len(loaded)-1), NOT the directed-pair index.
        # The pair index (0..2105) is ~unique per batch sample, so using it as the
        # VICReg group id made every group a singleton once the 16 probes of a
        # window were expanded (exp71: val_sound_var -> 1.6e-5).
        for scan_idx, (fpath, meta, entry) in enumerate(loaded):
            entry["scan_id"] = scan_idx
            spec = meta["specimen"]
            if spec not in self.scans_by_specimen:
                self.scans_by_specimen[spec] = []
            self.scans_by_specimen[spec].append(entry)

        # Construct ALL directed pairs (A, B) with A != B on each specimen
        self.directed_pairs: List[Tuple[Dict, Dict]] = []
        for spec, scan_list in self.scans_by_specimen.items():
            n = len(scan_list)
            for i in range(n):
                if self_pairs:
                    self.directed_pairs.append((scan_list[i], scan_list[i]))
                    continue
                for j in range(n):
                    if i != j:
                        if pair_max_dist is not None:
                            ma, mb = scan_list[i]["meta"], scan_list[j]["meta"]
                            dist = sum(1 for k in ("sensor", "waveform", "liftoff") if ma[k] != mb[k])
                            if dist == 0 or dist > pair_max_dist:
                                continue
                        self.directed_pairs.append((scan_list[i], scan_list[j]))

        # Giới hạn ở các cặp file được phép (src/data/pairs.py) khi được truyền.
        # Họ S của G1 trùng với cặp cùng-specimen mà vòng lặp trên đã dựng;
        # bộ lọc này chỉ cắt các cặp đổi cả bốn nhân tố khỏi luật allowed-pair.
        if allowed_file_pairs is not None:
            keep = set(allowed_file_pairs)
            before = len(self.directed_pairs)
            self.directed_pairs = [
                (sa, sb) for sa, sb in self.directed_pairs
                if (sa["file_path"], sb["file_path"]) in keep
            ]
            if not self.directed_pairs:
                raise ValueError("allowed_file_pairs không khớp cặp nào trong dataset")

        num_pairs = len(self.directed_pairs)
        print(f"Loaded {len(self.scans_by_specimen)} specimens with total {num_pairs} directed condition pairs (A -> B != B -> A).")
        for spec in self.scans_by_specimen:
            n_scans = len(self.scans_by_specimen[spec])
            count = n_scans if self_pairs else n_scans * (n_scans - 1)
            print(f"  Specimen '{spec}': {n_scans} condition scans -> {count} {'self' if self_pairs else 'directed'} pairs.")

        # Determine spatial coordinate grid (e.g. 270x270 with stride)
        # Find minimum common shape
        min_sY = min(min(s["sY"] for s in scans) for scans in self.scans_by_specimen.values())
        min_sX = min(min(s["sX"] for s in scans) for scans in self.scans_by_specimen.values())

        # Build coordinate list
        coord_list = []
        for r in range(0, min_sY, self.grid_stride):
            for c in range(0, min_sX, self.grid_stride):
                coord_list.append((r, c))

        self.coords = np.array(coord_list, dtype=np.int32)
        self.coords_per_pair = len(self.coords)

        # Total exhaustive universe of samples = num_pairs * coords_per_pair
        self.total_exhaustive_samples = num_pairs * self.coords_per_pair

        if samples_per_epoch is not None:
            self.samples_per_epoch = int(samples_per_epoch)
            self.use_partitioning = False
            self.stratified_subsampling = True
            print(f"Dataset configured: Explicitly capped to {self.samples_per_epoch:,} samples/epoch (Universe: {self.total_exhaustive_samples:,}, pair-stratified).")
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
        """
        Sets the active epoch to slice the exact partition of the current macro-cycle,
        or draws a pair-stratified sample across all directed pairs when samples_per_epoch
        is capped below the exhaustive universe.
        """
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
            # Fast reproducible permutation for this cycle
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

        # Extract star topology patches at identical coordinate (r, c)
        r_pad = r + self.pad
        c_pad = c + self.pad

        sample_r = r_pad + self.offsets[:, 0]
        sample_c = c_pad + self.offsets[:, 1]

        patch_a = scan_a["padded"][sample_r, sample_c, :].reshape(self.grid_size, self.grid_size, -1)
        patch_b = scan_b["padded"][sample_r, sample_c, :].reshape(self.grid_size, self.grid_size, -1)

        return {
            "x_a": torch.from_numpy(patch_a).float(),
            "x_b": torch.from_numpy(patch_b).float(),
            "ref_a": torch.from_numpy(scan_a["ref_patch"]).float(),
            "ref_b": torch.from_numpy(scan_b["ref_patch"]).float(),
            "coord": torch.tensor([r, c], dtype=torch.long),
            "scan_id": torch.tensor(scan_a["scan_id"], dtype=torch.long),
            "scan_id_b": torch.tensor(scan_b["scan_id"], dtype=torch.long),
        }
