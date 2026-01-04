#!/usr/bin/env python3

import argparse
import json
import math
import os

import numpy as np
from fairchem.core.datasets import AseDBDataset
from tqdm import tqdm


def _get_energy_eV(atoms) -> float:
    """Robustly get total DFT energy in eV from ASE Atoms (OMol25 style)."""
    if "energy" in atoms.info:
        return float(atoms.info["energy"])
    if "total_energy" in atoms.info:
        return float(atoms.info["total_energy"])
    try:
        return float(atoms.get_potential_energy())
    except Exception:
        raise KeyError("Energy not found in atoms.info nor via ASE getters.")


def _get_forces_eV_A(atoms):
    """Get forces in eV/Å (for reporting global force std)."""
    if "forces" in atoms.arrays:
        return np.asarray(atoms.arrays["forces"], dtype=np.float64)
    return np.asarray(atoms.get_forces(), dtype=np.float64)


def save_dict(path: str, vec: np.ndarray):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    d = {int(i): float(vec[i]) for i in range(len(vec))}
    with open(path, "w") as f:
        json.dump(d, f, indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--train",
        default="/pscratch/sd/i/ibrahime/OmniCross_Datasets/oMol/train/train_4M/",
        help="Path to OMol25 train split (e.g., /.../train_4M)",
    )
    ap.add_argument(
        "--out",
        default="/global/homes/i/ibrahime/OmniMol/OmniMol/assets/temp/",
        help="Output directory for JSON files",
    )
    ap.add_argument(
        "--fit_on",
        type=int,
        default=4_000_000,
        help="Max # of training structures to fit on",
    )
    args = ap.parse_args()

    print(f"[INFO] Loading AseDBDataset from: {args.train}")
    ds = AseDBDataset({"src": args.train})
    N = len(ds)
    if N == 0:
        raise SystemExit(f"No structures found under: {args.train}")
    print(f"[INFO] Found {N} structures in dataset.")

    n = min(args.fit_on, N)
    rng = np.random.default_rng(42)
    idx = rng.choice(N, size=n, replace=False) if n < N else np.arange(N)
    print(f"[INFO] Fitting linear references on {n} randomly selected structures.")

    counts_list = []
    energies = []
    maxZ = 0

    force_sq_sum = 0.0
    force_num = 0

    for i in tqdm(idx, desc="Scanning structures"):
        atoms = ds.get_atoms(int(i))
        Z = np.asarray(atoms.get_atomic_numbers(), dtype=np.int64)
        if Z.size:
            maxZ = max(maxZ, int(Z.max()))
            u, c = np.unique(Z, return_counts=True)
            counts_list.append(
                {int(uu): int(cc) for uu, cc in zip(u.tolist(), c.tolist())}
            )
        else:
            counts_list.append({})
        energies.append(float(_get_energy_eV(atoms)))

        F = _get_forces_eV_A(atoms)
        force_sq_sum += float((F**2).sum())
        force_num += int(F.size)

    Zmax = int(maxZ)
    if Zmax == 0:
        raise SystemExit(
            "Zmax is 0 (no atoms found?) — cannot fit per-element coefficients."
        )

    print(f"[INFO] Max atomic number (Zmax): {Zmax}")

    A = np.zeros((len(counts_list), Zmax + 1), dtype=np.float64)
    y = np.asarray(energies, dtype=np.float64)

    for i, row in enumerate(counts_list):
        for z, cnt in row.items():
            if 0 <= z <= Zmax:
                A[i, z] = cnt

    print(f"[INFO] Design matrix A shape: {A.shape}")
    print(f"[INFO] Example row (first structure): {A[0]}")

    hof_vec = np.zeros((Zmax + 1,), dtype=np.float64)

    mask = A.sum(axis=0) != 0.0  
    print(
        f"[INFO] Non-zero element columns (including index 0): {int(mask.sum())} / {Zmax + 1}"
    )

    A_reduced = A[:, mask]  
    print(f"[INFO] Reduced design matrix shape: {A_reduced.shape}")

    print("[INFO] Solving linear least squares for element references...")
    solution, residuals, rank, s = np.linalg.lstsq(A_reduced, y, rcond=None)

    print(f"[INFO] Rank of reduced matrix: {rank}")
    if residuals.size > 0:
        print(f"[INFO] Sum of squared residuals from lstsq: {residuals[0]:.4e}")
    else:
        print(
            "[WARN] np.linalg.lstsq did not return residuals (possibly rank-deficient)."
        )

    lin_vec = np.zeros((Zmax + 1,), dtype=np.float64)
    lin_vec[mask] = solution
    lin_vec[0] = 0.0

    combined = hof_vec + lin_vec

    resid = y - (A @ combined)
    energy_mean = float(resid.mean())
    energy_std = float(resid.std(ddof=1) if resid.size >= 2 else 1.0)
    energy_std = float(max(energy_std, 1e-12))

    print(f"[INFO] Residual energy mean: {energy_mean:.6f} eV")
    print(f"[INFO] Residual energy std:  {energy_std:.6f} eV")

    force_std = float(math.sqrt(force_sq_sum / max(force_num, 1)))
    force_std = float(max(force_std, 1e-12))
    print(f"[INFO] Global force std: {force_std:.6f} eV/Å")

    os.makedirs(args.out, exist_ok=True)

    save_dict(os.path.join(args.out, "hof_baseline.json"), hof_vec)
    save_dict(os.path.join(args.out, "linear_correction.json"), lin_vec)
    save_dict(os.path.join(args.out, "combined_offsets.json"), combined)

    with open(os.path.join(args.out, "stats.json"), "w") as f:
        json.dump(
            {
                "Zmax": Zmax,
                "num_fitted": int(n),
                "ridge": 0.0,
                "energy_mean_residual": energy_mean,
                "energy_std_residual": energy_std,
                "force_std": force_std,
            },
            f,
            indent=2,
        )

    print(f"[DONE] Wrote offsets and stats to: {args.out}")
    print(
        " Use 'combined_offsets.json' as your dataset's element_offsets (in eV)."
    )


if __name__ == "__main__":
    main()
