import json
import os
from typing import Dict, Optional, Sequence

import numpy as np
import pytorch_lightning as pl
import torch
from ase import Atoms
from fairchem.core.datasets import AseDBDataset
from torch.utils.data import DataLoader, Dataset, Sampler


class NoPadDistributedSampler(Sampler):
    def __init__(self, dataset):
        self.dataset = dataset

    def _rank_world(self):
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            return torch.distributed.get_rank(), torch.distributed.get_world_size()

        rank = int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0")))
        world = int(os.environ.get("WORLD_SIZE", "1"))
        return rank, world

    def __iter__(self):
        rank, world = self._rank_world()
        n = len(self.dataset)
        return iter(range(rank, n, world))

    def __len__(self):
        rank, world = self._rank_world()
        n = len(self.dataset)
        return (n - rank + world - 1) // world


def collate_point_cloud(batch):
    B = len(batch)
    X_full = torch.stack([it["X"] for it in batch])

    E_norm_full = torch.stack([it["E_norm"] for it in batch])
    num_part = torch.stack([it["num_part"] for it in batch])
    Fp_full = torch.stack([it["Fp"] for it in batch])
    data_id = [it["data_id"] for it in batch]
    baseline = torch.stack([it["baseline"] for it in batch])
    m_id = [it["m_id"] for it in batch]
    E_true = torch.stack([it["E_true"] for it in batch])

    has_add = all(("add_info" in it and it["add_info"] is not None) for it in batch)

    PID_full = torch.stack([it["pid"] for it in batch])
    valid = PID_full != 0

    max_particles = int(valid.sum(dim=1).max().item())
    M = min(max_particles, 400)

    X = X_full[:, :M, :]
    E_norm = E_norm_full[:, :M]
    Fp = Fp_full[:, :M, :]
    pid = PID_full[:, :M]

    if has_add:
        ADD_full = torch.stack([it["add_info"] for it in batch])
        add_info = ADD_full[:, :M, :]
    else:
        add_info = None

    out = {
        "X": X,
        "E_norm": E_norm,
        "Fp": Fp,
        "pid": pid,
        "add_info": add_info,
        "num_part": num_part,
        "data_id": data_id,
        "baseline": baseline,
        "m_id": m_id,
        "E_true": E_true,
    }

    return out


def _pad_or_clip(arr, M, fill=0, min_part=20):
    arr = np.asarray(arr)
    if arr.ndim == 1:
        N = arr.shape[0]
        if N >= M:
            return arr
        out = np.full((M,), fill, dtype=arr.dtype)
        out[:N] = arr
        return out
    elif arr.ndim == 2:
        N, C = arr.shape
        if N >= M:
            return arr
        out = np.full((M, C), fill, dtype=arr.dtype)
        out[:N, :] = arr
        return out
    else:
        raise ValueError("Expected 1D or 2D array for padding.")


def _load_elem_ref_map(path: str):
    if not path or not os.path.isfile(path):
        return None
    with open(path, "r") as f:
        d = json.load(f)

    Zmax = max(int(k) for k in d.keys())
    vec = np.zeros((Zmax + 1,), dtype=np.float64)
    for k, v in d.items():
        vec[int(k)] = float(v)
    return vec


def _load_stats(path: str):
    if not path or not os.path.isfile(path):
        return None
    with open(path, "r") as f:
        s = json.load(f)
    return {
        "Zmax": int(s.get("Zmax", 0)),
        "energy_mean_residual": float(s.get("energy_mean_residual", 0.0)),
        "energy_std_residual": float(s.get("energy_std_residual", 1.0)),
        "force_std": float(s.get("force_std", 1.0)),
    }


class OMol25FairchemDataset(Dataset):
    def __init__(
        self,
        ase_src: str,
        max_atoms: int = 400,
        element_offsets: Optional[np.ndarray] = None,
        energy_mean: float = 0.0,
        energy_std: float = 1.0,
        force_std: float = 1.0,
        include_extras: Sequence[str] = (
            "mulliken_charges",
            "lowdin_charges",
            "nbo_charges",
            "mulliken_spins",
            "lowdin_spins",
            "nbo_spins",
            "formal_charge",
            "ox_state",
        ),
        subset_size: Optional[int] = None,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
        seed: int = 1234,
        test_set=False,
    ):
        self.ase_src = ase_src
        self._ase_ds = None
        self.max_atoms = int(max_atoms)
        self.element_offsets = element_offsets
        self.energy_mean = float(energy_mean)
        self.energy_std = float(max(energy_std, 1e-12))
        self.force_std = float(max(force_std, 1e-12))
        self.include_extras = tuple(include_extras) if include_extras else ()
        self.device = device
        self.dtype = dtype
        self.test_set = test_set

        self.seed = int(seed)

        tmp = AseDBDataset({"src": self.ase_src})
        base_len = len(tmp) if subset_size is None else min(subset_size, len(tmp))
        self.length = base_len
        self.add_mean = np.array(
            [-0.7085, -0.7085, -0.7087, -0.7084, -0.7084, -0.7087, -0.7089, -0.7089]
        )
        self.add_std = np.array(
            [0.5571, 0.4725, 0.4661, 0.4564, 0.4562, 0.4551, 0.4543, 0.4543]
        )
        del tmp

    def _ase(self) -> AseDBDataset:
        if self._ase_ds is None:
            self._ase_ds = AseDBDataset({"src": self.ase_src})
        return self._ase_ds

    def __len__(self):
        return self.length

    def _to_tensor(self, x, dtype=None):
        t = torch.tensor(x, dtype=dtype or self.dtype)
        return t

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        base_idx, aug_k = idx, 0

        atoms: Atoms = self._ase().get_atoms(int(base_idx))
        data_id = atoms.info.get("data_id", None)
        m_id = atoms.info["source"]

        Z = np.asarray(atoms.get_atomic_numbers(), dtype=np.int64)
        pos = np.asarray(atoms.get_positions(), dtype=np.float32)

        if self.test_set:
            E = float(0)
            F = np.zeros_like(pos)
        else:
            E = float(atoms.get_potential_energy())
            F = np.asarray(atoms.get_forces(), dtype=np.float64)
        N = pos.shape[0]

        if pos.size:
            pos = pos - pos.mean(axis=0, keepdims=True)

        baseline = 0.0
        if getattr(self, "element_offsets", None) is not None:
            offs = self.element_offsets
            if isinstance(offs, torch.Tensor):
                offsets_vec = offs.detach().cpu().numpy().astype(np.float64)
            else:
                offsets_vec = np.asarray(offs, dtype=np.float64)

            if offsets_vec.size > 0 and Z.size:
                zmax = offsets_vec.size - 1
                Zc = np.clip(Z, 0, zmax)
                baseline = float(offsets_vec[Zc].sum())

        def _col_or_zeros(key: str) -> np.ndarray:
            arr = atoms.info.get(key, None)
            if arr is None:
                return np.zeros((N, 1), dtype=np.float32)

            arr = np.asarray(arr, dtype=np.float32)
            if arr.ndim == 1:
                arr = arr[:, None]
            return arr

        if len(self.include_extras) > 0:
            extras_list = [_col_or_zeros(k) for k in self.include_extras]
            extras = np.concatenate(extras_list, axis=1)
            extras_norm = (extras - self.add_mean) / self.add_std
        else:
            extras = None

        E_res = E - baseline
        E_res = E_res / pos.shape[0]
        E_norm = (E_res - float(self.energy_mean)) / float(max(self.energy_std, 1e-12))
        F_norm = F / float(max(self.force_std, 1e-12)) if self.force_std > 0 else F

        M = int(self.max_atoms)
        X = self._to_tensor(_pad_or_clip(pos, M), dtype=self.dtype)
        pid = self._to_tensor(_pad_or_clip(Z, M), dtype=torch.long)
        Fp = self._to_tensor(_pad_or_clip(F_norm, M), dtype=self.dtype)
        E_norm = torch.tensor([E_norm])

        if extras is None:
            add_info = torch.zeros((M, 0), dtype=self.dtype, device=X.device)
        else:
            add_info = self._to_tensor(_pad_or_clip(extras_norm, M), dtype=self.dtype)

        num_part = torch.tensor([pos.shape[0]])

        return {
            "X": X,
            "E_norm": E_norm,
            "Fp": Fp,
            "pid": pid,
            "add_info": add_info,
            "num_part": num_part,
            "data_id": data_id,
            "baseline": torch.tensor(baseline),
            "m_id": m_id,
            "E_true": torch.tensor(E),
        }


class OMol25DataModule(pl.LightningDataModule):
    def __init__(
        self,
        data_roots: Dict[str, str],
        max_atoms: int = 400,
        batch_size: int = 32,
        num_workers: int = 4,
        include_extras: Sequence[str] = (
            "mulliken_charges",
            "lowdin_charges",
            "nbo_charges",
            "mulliken_spins",
            "lowdin_spins",
            "nbo_spins",
            "formal_charge",
            "ox_state",
        ),
        broadcast_globals: bool = True,
        subset_train: Optional[int] = None,
        subset_val: Optional[int] = None,
        subset_test: Optional[int] = None,
        fit_stats_on: int = 200_000,
        seed: int = 42,
        pin_memory: bool = True,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
        offsets_dir: Optional[str] = None,
        prefer_precomputed: bool = True,
        scan_zmax_on_load: bool = True,
        rotation_augment: bool = False,
    ):
        super().__init__()
        self.data_roots = data_roots
        self.max_atoms = max_atoms
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory

        self.include_extras = include_extras
        self.broadcast_globals = broadcast_globals
        self.subset_train = subset_train
        self.subset_val = subset_val
        self.subset_test = subset_test
        self.fit_stats_on = fit_stats_on
        self.seed = seed
        self.device = device
        self.dtype = dtype

        self.offsets_dir = offsets_dir
        self.prefer_precomputed = prefer_precomputed
        self.scan_zmax_on_load = scan_zmax_on_load
        self.rotation_augment = rotation_augment

        self._ase_train = None
        self._ase_val = None
        self._ase_test = None

        self.element_offsets = None
        self.energy_mean = 0.0
        self.energy_std = 1.0
        self.force_std = 1.0

        self.train_ds = None
        self.val_ds = None
        self.test_ds = None

    def prepare_data(self):
        if "train" not in self.data_roots:
            raise FileNotFoundError("Missing data_roots['train'] path.")
        for k, p in self.data_roots.items():
            if p is not None and not os.path.isdir(p):
                raise FileNotFoundError(f"Split '{k}' not found at: {p}")

    def _try_load_precomputed(self) -> bool:
        if not self.offsets_dir or not os.path.isdir(self.offsets_dir):
            return False
        combined = _load_elem_ref_map(
            os.path.join(self.offsets_dir, "combined_offsets.json")
        )

        stats = _load_stats(os.path.join(self.offsets_dir, "stats.json"))
        if combined is None or stats is None:
            return False

        self.element_offsets = combined
        self.energy_mean = float(stats["energy_mean_residual"])
        self.energy_std = float(max(stats["energy_std_residual"], 1e-12))
        self.force_std = float(max(stats["force_std"], 1e-12))
        self._used_precomputed_offsets = True
        return True

    def setup(self, stage: Optional[str] = None):
        val_src = None
        train_src = self.data_roots["train"]
        val_src = self.data_roots.get("validation")
        self.test_src = self.data_roots.get("test")

        loaded = self._try_load_precomputed()
        if not loaded:
            raise Exception

        self.train_ds = OMol25FairchemDataset(
            ase_src=train_src,
            max_atoms=self.max_atoms,
            element_offsets=self.element_offsets,
            energy_mean=self.energy_mean,
            energy_std=self.energy_std,
            force_std=self.force_std,
            include_extras=self.include_extras,
            subset_size=self.subset_train,
            device=self.device,
            dtype=self.dtype,
            n_augments=0 if not self.rotation_augment else 2,
            do_augment=self.rotation_augment,
            seed=self.seed,
        )

        self.val_ds = OMol25FairchemDataset(
            ase_src=val_src,
            max_atoms=self.max_atoms,
            element_offsets=self.element_offsets,
            energy_mean=self.energy_mean,
            energy_std=self.energy_std,
            force_std=self.force_std,
            include_extras=self.include_extras,
            subset_size=self.subset_val,
            device=self.device,
            dtype=self.dtype,
            n_augments=0,
            do_augment=False,
            seed=self.seed,
        )

    def train_dataloader(self):
        return DataLoader(
            self.train_ds,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            collate_fn=collate_point_cloud,
            drop_last=False,
            persistent_workers=self.num_workers > 0,
        )

    def val_dataloader(self):
        if self.val_ds is None:
            return None
        sampler = NoPadDistributedSampler(self.val_ds)
        return DataLoader(
            self.val_ds,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            collate_fn=collate_point_cloud,
            drop_last=False,
            persistent_workers=self.num_workers > 0,
            sampler=sampler,
        )

    def test_dataloader(self):
        self.test_ds = OMol25FairchemDataset(
            ase_src=self.test_src,
            max_atoms=self.max_atoms,
            element_offsets=self.element_offsets,
            energy_mean=self.energy_mean,
            energy_std=self.energy_std,
            force_std=self.force_std,
            include_extras=self.include_extras,
            subset_size=self.subset_val,
            device=self.device,
            dtype=self.dtype,
            n_augments=0,
            do_augment=False,
            seed=self.seed,
            test_set=True,
        )
        sampler = NoPadDistributedSampler(self.test_ds)
        return DataLoader(
            self.test_ds,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            collate_fn=collate_point_cloud,
            drop_last=False,
            persistent_workers=self.num_workers > 0,
            sampler=sampler,
        )
