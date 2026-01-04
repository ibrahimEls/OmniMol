from typing import Any, Dict, Tuple
import os
import shutil
import numpy as np

import torch
import torch.amp as amp
import torch.nn as nn
import torch.nn.functional as F
from diffusers.optimization import get_cosine_schedule_with_warmup
from pytorch_lightning import LightningModule
from torch.backends.cuda import sdp_kernel
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.optim.lr_scheduler import OneCycleLR

from OmniMol.network import PET2
from OmniMol.utils import _make_mask_from_X

LAMBDA_ENERGY = 1.0
LAMBDA_FORCES = 10.0

S2EF_BUCKETS = {
    "metal_complexes": {"metal_complexes"},
    "electrolytes": {"elytes"},
    "biomolecules": {"biomolecules"},
    "neutral_organics": {"ani2x", "orbnet_denali", "geom_orca6", "trans1x", "rgd"},
}
BUCKET_NAMES = ["metal_complexes", "electrolytes", "biomolecules", "neutral_organics"]


class PETLightning(LightningModule):
    def __init__(
        self,
        input_dim: int = 4,
        num_classes: int = 2,
        hidden_size: int = 64,
        num_transformers: int = 6,
        num_heads: int = 8,
        attn_drop: float = 0.1,
        mlp_drop: float = 0.1,
        mlp_ratio: int = 2,
        feature_drop: float = 0.0,
        num_tokens: int = 4,
        K: int = 15,
        radius: float = 0.4,
        lr: float = 5e-4,
        lr_factor: float = 10.0,
        b1: float = 0.95,
        b2: float = 0.98,
        weight_decay: float = 0.3,
        warmup_steps: int = 1000,
        total_steps: int = 10000,
        use_clip: bool = False,
        use_event_loss: bool = False,
        event_threshold: int = 200,
        use_amp: bool = False,
        fine_tune: bool = False,
        ckpt_loaded: str = "",
        resume=False,
        scale=1,
        LoRARank=64,
        LoRA_only=False,
        full_finetune=False,
        use_add=True,
        force_std=1,
        energy_mean=0,
        energy_std=1,
        wE_start: float = 1.0,
        wE_end: float = 50.0,
        wF_start: float = 10.0,
        wF_end: float = 1.0,
        ef_schedule_type: str = "linear",
        use_one_cyle=False,
        equivar=True,
        conservative=False,
        save_test = False,
        save_tag = "",
        use_test_set = False,
        **kwargs,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.resume = resume
        self.mode = kwargs.get("mode", "classifier")

        self.wE_start = wE_start
        self.wE_end = wE_end
        self.wF_start = wF_start
        self.wF_end = wF_end
        self.ef_schedule_type = ef_schedule_type
        self.save_test = save_test
        self.save_tag = save_tag
        self.use_test_set = use_test_set

        if not LoRA_only:
            LoRARank = 0

        self.model = PET2(
            input_dim=input_dim - 3,
            hidden_size=hidden_size,
            num_transformers=num_transformers,
            num_heads=num_heads,
            attn_drop=attn_drop,
            mlp_drop=mlp_drop,
            mlp_ratio=mlp_ratio,
            feature_drop=feature_drop,
            num_tokens=num_tokens,
            add_info=use_add,
            K=K,
            add_dim=4,
            conditional=False,
            pid=kwargs.get("use_pid", True),
            num_classes=num_classes,
            mode=kwargs.get("mode", "classifier"),
            fine_tune=fine_tune,
            LoRARank=LoRARank,
            equivar=equivar,
            conservative=conservative,
        )

        self.loss_class = nn.CrossEntropyLoss(reduction="none")
        self.loss_gen = nn.L1Loss(reduction="none")

        self.use_clip = use_clip
        self.use_event_loss = use_event_loss
        self.event_threshold = event_threshold
        self.use_amp = use_amp
        self.fine_tune = fine_tune
        self.ckpt_loaded = ckpt_loaded

        self.lr = lr
        self.betas = (b1, b2)
        self.weight_decay = weight_decay
        self.lr_factor = lr_factor
        self.scale = scale
        self.num_transformers = num_transformers
        self.LoRA_only = LoRA_only
        self.extensive_energy = extensive_energy
        self.force_std = force_std
        self.energy_mean = energy_mean
        self.energy_std = energy_std
        self.use_one_cyle = use_one_cyle
        self.conservative = conservative

    def forward(self, x, **kwargs):
        return self.model(x, **kwargs)

    def _get_EF_weights(self):
        w_E, w_F = self.wE_start, self.wF_start

        return w_E, w_F

    def _compute_losses(self, outputs, batch):
        X, E_norm, F_norm = (
            batch["X"].float(),
            batch["E_norm"].float(),
            batch["Fp"].float(),
        )
        X, E_norm, F_norm = (
            X.to(self.device),
            E_norm.to(self.device),
            F_norm.to(self.device),
        )

        n_atoms_per_sys = batch["num_part"].float().view(-1).to(self.device)
        E_true_norm = E_norm.squeeze(-1)

        mask_atoms, mask_forces = _make_mask_from_X(X)
        if self.extensive_energy:
            E_pred_per_atom_norm = outputs["e_pred"] * mask_atoms
            E_pred_norm = E_pred_per_atom_norm.sum(dim=(1, 2)) / n_atoms_per_sys
        else:
            E_pred_norm = outputs["e_pred"].squeeze(-1)

        if self.conservative:
            grad_E_norm = torch.autograd.grad(
                E_pred_norm.sum(), X, create_graph=self.training
            )[0][..., :3]

            scale = (self.energy_std / self.force_std) * n_atoms_per_sys.view(
                outputs["e_pred"].shape[0], 1, 1
            )
            F_pred_norm = -scale * grad_E_norm
        else:
            F_pred_norm = outputs["f_pred"]
        F_true_norm = F_norm

        loss_E = F.l1_loss(E_pred_norm, E_true_norm)

        diff2 = torch.abs(F_pred_norm - F_true_norm) * mask_forces
        denom = mask_forces.sum().clamp_min(1.0)
        loss_F = diff2.sum() / denom

        w_E, w_F = self._get_EF_weights()

        loss = w_E * loss_E + w_F * loss_F

        E_pred_pa_eV = E_pred_norm * self.energy_std + self.energy_mean
        E_true_pa_eV = E_true_norm * self.energy_std + self.energy_mean

        per_atom_E_meV = 1000.0 * (E_pred_pa_eV - E_true_pa_eV).abs()
        mae_E_meV_per_atom = per_atom_E_meV.mean()

        F_pred = F_pred_norm * self.force_std
        F_true = F_true_norm * self.force_std
        mask = mask_atoms.squeeze(-1)

        per_atom_vec_err = (F_pred - F_true).abs().mean(dim=-1) * mask

        sum_err_per_sys = per_atom_vec_err.sum(dim=1)
        n_valid_atoms = mask.sum(dim=1).clamp_min(1.0)
        mae_F_meV_per_A = 1000.0 * (sum_err_per_sys / n_valid_atoms)
        mae_F_meV_per_A_mean = mae_F_meV_per_A.mean()

        return {
            "loss": loss,
            "loss_energy": loss_E,
            "loss_forces": loss_F,
            "MAE_E_meV_per_atom": mae_E_meV_per_atom,
            "MAE_F_meV_per_ang": mae_F_meV_per_A_mean,
            "W_E": w_E,
            "w_F": w_F,
        }

    def _step(self, batch, test=False):
        X = batch["X"].float()
        X = X.to(self.device)

        model_kwargs = {}
        if "pid" in batch and batch["pid"] is not None:
            model_kwargs["pid"] = batch["pid"].to(self.device)
        if "add_info" in batch and batch["add_info"] is not None:
            model_kwargs["add_info"] = batch["add_info"].to(self.device)

        with amp.autocast(enabled=self.use_amp, device_type="cuda"):
            if self.conservative:
                X = X.contiguous().clone().detach().requires_grad_(True)
                batch["X"] = X
                with sdp_kernel(
                    enable_flash=False, enable_mem_efficient=False, enable_math=True
                ):
                    out = self(X, **model_kwargs)
            else:
                with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
                    out = self(X, **model_kwargs)

            if test:
                return out
            else:
                losses = self._compute_losses(out, batch)
                return losses

    def training_step(self, batch, batch_idx):
        metrics = self._step(batch)

        for name, value in metrics.items():
            self.log(
                f"train_{name}",
                value,
                on_step=True,
                on_epoch=False,
                prog_bar=(name == "loss"),
                logger=True,
            )

        return metrics["loss"]

    def validation_step(self, batch, batch_idx):
        if self.conservative:
            with torch.enable_grad():
                metrics = self._step(batch)
        else:
            metrics = self._step(batch)

        for name, value in metrics.items():
            self.log(
                f"val_{name}",
                value,
                on_step=False,
                on_epoch=True,
                prog_bar=(name == "loss"),
                logger=True,
                sync_dist=True,
            )

        return metrics["loss"]

    def _get_bucket_for_id(self, data_id: str) -> str | None:
        for bucket, id_set in S2EF_BUCKETS.items():
            if data_id in id_set:
                return bucket
        return None

    def _merge_s2ef_rank_shards(self):
        out_dir = self.s2ef_out_dir
        base = self.s2ef_out_name
        world = int(self.trainer.world_size)

        merged_stem = os.path.join(out_dir, self.s2ef_merged_name)
        merged_ids_path    = merged_stem + "_ids.txt"
        merged_energy_path = merged_stem + "_energy.bin"
        merged_natoms_path = merged_stem + "_natoms.bin"
        merged_forces_path = merged_stem + "_forces.bin"
        merged_npz_path    = merged_stem + ".npz"

        def _copy_bytes(src, dst_fh):
            with open(src, "rb") as fsrc:
                shutil.copyfileobj(fsrc, dst_fh, length=64 * 1024 * 1024)

        def _safe_unlink(path: str):
            try:
                os.remove(path)
            except FileNotFoundError:
                pass
            except OSError as e:
                print(f"[S2EF] warning: failed to delete {path}: {e}")

        shard_paths = []

        max_id_len = 1
        with open(merged_ids_path, "w") as f_ids, \
            open(merged_energy_path, "wb") as f_e, \
            open(merged_natoms_path, "wb") as f_n, \
            open(merged_forces_path, "wb") as f_f:

            for r in range(world):
                stem = os.path.join(out_dir, f"{base}_rank{r}")
                ids_p = stem + "_ids.txt"
                e_p   = stem + "_energy.bin"
                n_p   = stem + "_natoms.bin"
                f_p   = stem + "_forces.bin"

                shard_paths.extend([ids_p, e_p, n_p, f_p]) 

                # ids (text)
                with open(ids_p, "r") as fr:
                    for line in fr:
                        s = line.rstrip("\n")
                        if len(s) > max_id_len:
                            max_id_len = len(s)
                        f_ids.write(s + "\n")

                _copy_bytes(e_p, f_e)
                _copy_bytes(n_p, f_n)
                _copy_bytes(f_p, f_f)

        energy = np.fromfile(merged_energy_path, dtype=self.s2ef_energy_dtype)
        natoms = np.fromfile(merged_natoms_path, dtype=np.int32)

        with open(merged_ids_path, "r") as f:
            ids_list = [ln.rstrip("\n") for ln in f]
        ids = np.asarray(ids_list, dtype=f"<U{max_id_len}")

        total_atoms = int(natoms.sum())
        forces_mm = np.memmap(
            merged_forces_path,
            mode="r",
            dtype=self.s2ef_force_dtype,
            shape=(total_atoms, 3),
        )

        np.savez_compressed(
            merged_npz_path,
            ids=ids,
            energy=energy,
            forces=forces_mm,
            natoms=natoms,
        )
        print(f"[S2EF] wrote merged file: {merged_npz_path}")

        try:
            del forces_mm
        except Exception:
            pass

        for p in shard_paths:
            _safe_unlink(p)

        _safe_unlink(merged_ids_path)
        _safe_unlink(merged_energy_path)
        _safe_unlink(merged_natoms_path)
        _safe_unlink(merged_forces_path)

    def on_test_start(self) -> None:
        device = self.device
        self.s2ef_stats = {}
        for name in BUCKET_NAMES + ["all"]:
            self.s2ef_stats[name] = {
                "sum_per_atom_energy_mev": torch.zeros(1, device=device),
                "sum_energy_mev": torch.zeros(1, device=device),
                "sum_force_vec_err_meVA": torch.zeros(1, device=device),
                "n_systems": torch.zeros(1, device=device, dtype=torch.long),
                "n_force_atoms": torch.zeros(1, device=device, dtype=torch.long),
            }
        
        if self.save_test:
            self.s2ef_merged_name = "s2ef_predictions_merged"   
            self.s2ef_dump_npz = bool(getattr(self, "s2ef_dump_npz", True))  
            self.s2ef_out_dir = str(getattr(self, "s2ef_out_dir",  f"/pscratch/sd/i/ibrahime/OmniCross_Datasets/out/{self.save_tag}/"))      # NEW
            self.s2ef_out_name = str(getattr(self, "s2ef_out_name", f"s2ef_predictions")) 
            self.s2ef_force_dtype = np.dtype(getattr(self, "s2ef_force_dtype", np.float32))  
            self.s2ef_energy_dtype = np.dtype(getattr(self, "s2ef_energy_dtype", np.float64)) 
            self.s2ef_merge_ranks = bool(getattr(self, "s2ef_merge_ranks", True))  

            if not self.s2ef_dump_npz:
                return

            os.makedirs(self.s2ef_out_dir, exist_ok=True) 

            rank = int(getattr(self, "global_rank", 0))  
            self._s2ef_rank = rank  
            stem = os.path.join(self.s2ef_out_dir, f"{self.s2ef_out_name}_rank{rank}") 

            self._s2ef_ids_path = stem + "_ids.txt"        
            self._s2ef_energy_path = stem + "_energy.bin"  
            self._s2ef_natoms_path = stem + "_natoms.bin"   
            self._s2ef_forces_path = stem + "_forces.bin"  

            self._s2ef_ids_fh = open(self._s2ef_ids_path, "w", buffering=1)  
            self._s2ef_energy_fh = open(self._s2ef_energy_path, "wb")      
            self._s2ef_natoms_fh = open(self._s2ef_natoms_path, "wb")      
            self._s2ef_forces_fh = open(self._s2ef_forces_path, "wb")        

            self._s2ef_n_sys = 0                 
            self._s2ef_n_atoms = 0               
            self._s2ef_max_id_len = 1

    def test_step(self, batch, batch_idx):
        with torch.enable_grad() if self.conservative else torch.no_grad():
            X = batch["X"].float().to(self.device)
            E_norm = batch["E_norm"].float().to(self.device)
            F_norm = batch["Fp"].float().to(self.device)
            n_atoms_per_sys = batch["num_part"].float().view(-1).to(self.device)
            E_true = batch["E_true"].float().to(self.device)
            B, N, _ = X.shape
            data_ids = batch.get("data_id", None)
            ids_batch = batch.get("m_id", None)
            baselines = batch.get("baseline", None)

            if data_ids is None:
                raise RuntimeError(
                    "Batch is missing 'data_id'; cannot compute S2EF buckets."
                )

            model_kwargs = {}
            if "pid" in batch and batch["pid"] is not None:
                model_kwargs["pid"] = batch["pid"].to(self.device)
            if "add_info" in batch and batch["add_info"] is not None:
                model_kwargs["add_info"] = batch["add_info"].to(self.device)

            if self.conservative:
                X = X.contiguous().clone().detach().requires_grad_(True)
                batch["X"] = X
                outputs = self(X, **model_kwargs)
            else:
                outputs = self(X, **model_kwargs)

            mask_atoms, mask_forces = _make_mask_from_X(X)
            mask = mask_atoms.squeeze(-1)

            if self.extensive_energy:
                E_pred_per_atom_norm = outputs["e_pred"] * mask_atoms
                E_pred_norm = E_pred_per_atom_norm.sum(dim=(1, 2)) / n_atoms_per_sys
            else:
                E_pred_norm = outputs["e_pred"].squeeze(-1)

            E_true_norm = E_norm.squeeze(-1)

            if self.conservative:
                grad_E_norm = torch.autograd.grad(
                    E_pred_norm.sum(), X, create_graph=True
                )[0][..., :3]
                scale = (self.energy_std / self.force_std) * n_atoms_per_sys.view(
                    outputs["e_pred"].shape[0], 1, 1
                )
                F_pred_norm = -scale * grad_E_norm
            else:
                F_pred_norm = outputs["f_pred"]

            F_true_norm = F_norm

        E_pred_pa_eV = E_pred_norm * self.energy_std + self.energy_mean
        E_true_pa_eV = E_true_norm * self.energy_std + self.energy_mean

        per_atom_E_meV = 1000.0 * (E_pred_pa_eV - E_true_pa_eV).abs()
        total_E_err_meV = per_atom_E_meV * n_atoms_per_sys

        F_pred = F_pred_norm * self.force_std
        F_true = F_true_norm * self.force_std

        if self.save_test: 
            for s in ids_batch:  # NEW
                if len(s) > self._s2ef_max_id_len:
                    self._s2ef_max_id_len = len(s)

            natoms_t = torch.round(n_atoms_per_sys).to(torch.long)                      
            natoms_i = natoms_t.detach().cpu().numpy().astype(np.int32, copy=False)     

            E_pred_total_eV = (E_pred_pa_eV * n_atoms_per_sys + baselines ).detach().cpu().numpy() 
            E_pred_total_eV = E_pred_total_eV.astype(self.s2ef_energy_dtype, copy=False)         

            F_cpu = F_pred.detach().cpu().numpy()                                     
            forces_list = []                                                        
            for b in range(F_cpu.shape[0]):                                          
                na = int(natoms_i[b])                                                
                forces_list.append(F_cpu[b, :na, :])                                  
            F_cat = np.concatenate(forces_list, axis=0).astype(self.s2ef_force_dtype, copy=False)  

            for s in ids_batch:                                                                   
                self._s2ef_ids_fh.write(s + "\n")
            E_pred_total_eV.tofile(self._s2ef_energy_fh)                                          
            natoms_i.tofile(self._s2ef_natoms_fh)                                                
            F_cat.tofile(self._s2ef_forces_fh)                                                  

            self._s2ef_n_sys += int(len(ids_batch))                                               
            self._s2ef_n_atoms += int(natoms_i.sum())    

        per_atom_vec_err_eVA = (F_pred - F_true).abs().mean(dim=-1) * mask

        sum_per_atom_energy_mev_batch = per_atom_E_meV.sum()
        sum_energy_mev_batch = total_E_err_meV.sum()
        F_vec_err_sum_eVA_batch = per_atom_vec_err_eVA.sum()
        n_force_atoms_batch = mask.sum().to(torch.long)

        stats_all = self.s2ef_stats["all"]
        stats_all["sum_per_atom_energy_mev"] += sum_per_atom_energy_mev_batch.detach()
        stats_all["sum_energy_mev"] += sum_energy_mev_batch.detach()
        stats_all["sum_force_vec_err_meVA"] += (
            1000.0 * F_vec_err_sum_eVA_batch
        ).detach()
        stats_all["n_systems"] += torch.tensor(B, device=self.device, dtype=torch.long)
        stats_all["n_force_atoms"] += n_force_atoms_batch.detach()

        bucket_to_indices = {name: [] for name in BUCKET_NAMES}
        for i, did in enumerate(data_ids):
            bucket_name = self._get_bucket_for_id(did)
            if bucket_name is not None:
                bucket_to_indices[bucket_name].append(i)

        for bname, idxs in bucket_to_indices.items():
            if not idxs:
                continue

            idx_tensor = torch.tensor(idxs, device=self.device, dtype=torch.long)

            sum_pa_E_b = per_atom_E_meV[idx_tensor].sum()
            sum_E_b = total_E_err_meV[idx_tensor].sum()

            per_atom_vec_err_eVA_b = per_atom_vec_err_eVA[idx_tensor]
            F_vec_err_sum_eVA_b = per_atom_vec_err_eVA_b.sum()
            mask_b = mask[idx_tensor]
            n_force_atoms_b = mask_b.sum().to(torch.long)

            stats_b = self.s2ef_stats[bname]
            stats_b["sum_per_atom_energy_mev"] += sum_pa_E_b.detach()
            stats_b["sum_energy_mev"] += sum_E_b.detach()
            stats_b["sum_force_vec_err_meVA"] += (1000.0 * F_vec_err_sum_eVA_b).detach()
            stats_b["n_systems"] += torch.tensor(
                len(idxs), device=self.device, dtype=torch.long
            )
            stats_b["n_force_atoms"] += n_force_atoms_b.detach()

            n_sys_b = max(1, len(idxs))
            mae_E_b = sum_pa_E_b / float(n_sys_b)

            n_atoms_b = n_force_atoms_b.clamp_min(1)
            mae_F_b_meVA = 1000.0 * (F_vec_err_sum_eVA_b / n_atoms_b)

            self.log(
                f"{bname}_MAE_E_meV/A",
                mae_E_b,
                prog_bar=True,
            )
            self.log(
                f"{bname}_MAE_F_meV/A",
                mae_F_b_meVA,
                prog_bar=True,
            )

        mae_E_batch = per_atom_E_meV.mean()
        n_atoms_all = n_force_atoms_batch.clamp_min(1)
        mae_F_batch_meVA = 1000.0 * (F_vec_err_sum_eVA_batch / n_atoms_all)

        self.log(
            "MAE_E_meV/A",
            mae_E_batch,
            prog_bar=True,
        )
        self.log(
            "MAE_F_meV/A",
            mae_F_batch_meVA,
            prog_bar=True,
        )

        return {
            "MAE_E_meV_per_atom": mae_E_batch,
            "MAE_F_meV_per_A": mae_F_batch_meVA,
        }

    def on_test_epoch_end(self):
            
        results = {}
        for name, stats in self.s2ef_stats.items():
            n_sys = int(stats["n_systems"].item())
            n_atoms = int(stats["n_force_atoms"].item())

            if n_sys == 0:
                continue

            sum_E_pa = stats["sum_per_atom_energy_mev"]
            sum_E = stats["sum_energy_mev"]
            sum_F = stats["sum_force_vec_err_meVA"]

            E_meV_per_atom = (sum_E_pa / n_sys).item()
            E_meV = (sum_E / n_sys).item()
            if n_atoms > 0:
                F_meV_per_A = (sum_F / n_atoms).item()
            else:
                F_meV_per_A = 0.0

            results[name] = {
                "E_meV_per_atom": E_meV_per_atom,
                "E_meV": E_meV,
                "F_meV_per_A": F_meV_per_A,
                "N_sys": n_sys,
                "N_force_atoms": n_atoms,
            }

            label = "all" if name == "all" else name
            self.log(
                f"test_{label}_E_meV_per_atom",
                E_meV_per_atom,
                prog_bar=True,
            )
            self.log(
                f"test_{label}_F_meV_per_A",
                F_meV_per_A,
                prog_bar=True,
            )

        if self.trainer.is_global_zero:
            print("\n[OMol25 S2EF-style metrics]")
            for name in BUCKET_NAMES + ["all"]:
                if name not in results:
                    continue
                r = results[name]
                label = "all (leaderboard)" if name == "all" else name
                print(
                    f"{label:17s} | "
                    f"E(meV/atom): {r['E_meV_per_atom']:8.3f} | "
                    f"E(meV): {r['E_meV']:8.3f} | "
                    f"F(meV/Å): {r['F_meV_per_A']:8.3f} | "
                    f"N_sys: {r['N_sys']:7d} | N_atoms(F): {r['N_force_atoms']:9d}"
                )

        self.test_s2ef_results = results

        if self.save_test:
            self._s2ef_ids_fh.close()
            self._s2ef_energy_fh.close()
            self._s2ef_natoms_fh.close()
            self._s2ef_forces_fh.close()

            energy = np.fromfile(self._s2ef_energy_path, dtype=self.s2ef_energy_dtype)  
            natoms = np.fromfile(self._s2ef_natoms_path, dtype=np.int32)               

            # ids from text
            with open(self._s2ef_ids_path, "r") as f: 
                ids_list = [line.rstrip("\n") for line in f]
            maxlen = max(self._s2ef_max_id_len, 1)
            ids = np.asarray(ids_list, dtype=f"<U{maxlen}") 

            total_atoms = int(natoms.sum())
            forces = np.memmap(self._s2ef_forces_path, mode="r", dtype=self.s2ef_force_dtype)  
            forces = np.asarray(forces).reshape(total_atoms, 3)  

            # sanity
            assert len(ids) == len(energy) == len(natoms), (len(ids), len(energy), len(natoms)) 

            out_npz = os.path.join(self.s2ef_out_dir, f"{self.s2ef_out_name}_rank{self._s2ef_rank}.npz")  
            np.savez_compressed(out_npz, ids=ids, energy=energy, forces=forces, natoms=natoms)  

            if getattr(self, "trainer", None) is not None and getattr(self.trainer, "is_global_zero", False):
                print(f"[S2EF] wrote: {out_npz}")
            self.trainer.strategy.barrier() 

            if bool(getattr(self, "s2ef_merge_ranks", False)) and self.trainer.is_global_zero:
                self._merge_s2ef_rank_shards()

            self.trainer.strategy.barrier()

    @torch.no_grad()
    def load_body_from_non_lightning_ckpt_with_head(
        self,
        ckpt_path: str,
        body_key: str = "body",
        generator_key: str = "generator_head",
        verbose: bool = True,
        print_first_n_missing_model_keys: int = 200,
    ) -> Dict[str, Any]:
        raw = torch.load(ckpt_path, map_location="cpu")

        if hasattr(raw, "state_dict") and callable(raw.state_dict):
            raw = raw.state_dict()

        if not isinstance(raw, dict):
            print(f"[WARN] Checkpoint is not a dict (got {type(raw)}). Skipping load.")
            self._loaded_param_names = set()
            return {
                "body": {},
                "energy_head": {},
                "force_head": {},
                "loaded_param_names": [],
            }

        def _as_state_dict(x: Any) -> Any:
            if hasattr(x, "state_dict") and callable(x.state_dict):
                return x.state_dict()
            return x

        body_sd = _as_state_dict(raw.get(body_key, None))
        gen_sd = _as_state_dict(raw.get(generator_key, None))

        def _shape(x) -> Tuple[int, ...]:
            try:
                return tuple(x.shape)
            except Exception:
                return tuple()

        def _strip_prefixes(k: str, prefixes: Tuple[str, ...]) -> str:
            changed = True
            while changed:
                changed = False
                for p in prefixes:
                    if k.startswith(p):
                        k = k[len(p) :]
                        changed = True
            return k

        def _normalize_sd(sd: Any, kind: str) -> Dict[str, torch.Tensor]:
            if sd is None:
                if verbose:
                    print(f"[WARN] ckpt[{kind!r}] missing. Skipping.")
                return {}

            if not isinstance(sd, dict):
                if verbose:
                    print(
                        f"[WARN] ckpt[{kind!r}] is not a dict (got {type(sd)}). Skipping."
                    )
                return {}

            if kind == "body":
                prefixes = (
                    "body.",
                    "model.",
                    "model.body.",
                    "module.",
                    "module.body.",
                    "net.",
                )
            else:
                prefixes = (
                    "generator_head.",
                    "model.generator_head.",
                    "module.generator_head.",
                    "net.generator_head.",
                    "model.",
                    "module.",
                    "net.",
                )

            out: Dict[str, torch.Tensor] = {}
            for k, v in sd.items():
                if not isinstance(k, str):
                    continue
                nk = _strip_prefixes(k, prefixes)
                out[nk] = v
            return out

        def _load_into_module(
            module: torch.nn.Module,
            module_attr_name: str,
            ckpt_sd: Dict[str, torch.Tensor],
            label: str,
        ) -> Dict[str, Any]:
            params = dict(module.named_parameters())
            bufs = dict(module.named_buffers())

            loaded_tensors = 0
            skipped = 0
            missing_in_model = 0
            loaded_param_rel_keys = set()

            for k, v in ckpt_sd.items():
                if isinstance(v, torch.nn.Parameter):
                    v = v.data
                if not torch.is_tensor(v):
                    if verbose:
                        print(
                            f"[SKIP] {label}.{k}: ckpt value not tensor (type={type(v)})"
                        )
                    skipped += 1
                    continue

                if k in params:
                    t = params[k]
                    if _shape(t) != _shape(v):
                        if verbose:
                            print(
                                f"[SKIP] {label}.{k}: shape mismatch ckpt={_shape(v)} vs model={_shape(t)} (kept init)"
                            )
                        skipped += 1
                        continue

                    params[k].data.copy_(v.to(device=t.device, dtype=t.dtype))
                    loaded_param_rel_keys.add(k)
                    loaded_tensors += 1
                    if verbose:
                        print(f"[OK]   {label}.{k} (param)  shape={_shape(v)}")

                elif k in bufs:
                    t = bufs[k]
                    if _shape(t) != _shape(v):
                        if verbose:
                            print(
                                f"[SKIP] {label}.{k}: buffer shape mismatch ckpt={_shape(v)} vs model={_shape(t)} (kept init)"
                            )
                        skipped += 1
                        continue

                    bufs[k].data.copy_(v.to(device=t.device, dtype=t.dtype))
                    loaded_tensors += 1
                    if verbose:
                        print(f"[OK]   {label}.{k} (buffer) shape={_shape(v)}")

                else:
                    missing_in_model += 1
                    if verbose:
                        print(
                            f"[MISS] {label}.{k}: not found in {module_attr_name} (kept init)"
                        )

            model_keys = set(list(params.keys()) + list(bufs.keys()))
            ckpt_keys = set(ckpt_sd.keys())
            missing_in_ckpt = sorted(list(model_keys - ckpt_keys))

            if verbose:
                print(f"\n {label} load summary ")
                print(f"Loaded tensors:    {loaded_tensors}")
                print(f"Skipped tensors:   {skipped}")
                print(f"Missing in model:  {missing_in_model}")
                print(f"Missing in ckpt:   {len(missing_in_ckpt)} (kept init)")
                if missing_in_ckpt:
                    preview = missing_in_ckpt[:print_first_n_missing_model_keys]
                    print(f"Example missing model keys (first {len(preview)}):")
                    for kk in preview:
                        print(f"  - {kk}")

            loaded_full_names = set()
            for rel in loaded_param_rel_keys:
                loaded_full_names.add(rel)
                loaded_full_names.add(f"{module_attr_name}.{rel}")

            return {
                "loaded": loaded_tensors,
                "skipped": skipped,
                "missing_in_model": missing_in_model,
                "missing_in_ckpt": len(missing_in_ckpt),
                "loaded_param_rel_keys": sorted(list(loaded_param_rel_keys)),
                "loaded_param_full_names": sorted(list(loaded_full_names)),
            }

        body_ckpt = _normalize_sd(body_sd, "body")
        gen_ckpt = _normalize_sd(gen_sd, "generator_head")

        all_loaded_full_names = set()

        results: Dict[str, Any] = {}

        # body
        if hasattr(self.model, "body") and isinstance(self.model.body, torch.nn.Module):
            results["body"] = _load_into_module(
                module=self.model.body,
                module_attr_name="body",
                ckpt_sd=body_ckpt,
                label="body",
            )
            all_loaded_full_names |= set(results["body"]["loaded_param_full_names"])
        else:
            if verbose:
                print(
                    "[WARN] self.model.body not found or not a Module. Skipping body load."
                )
            results["body"] = {}

        if hasattr(self.model, "energy_head") and isinstance(
            self.model.energy_head, torch.nn.Module
        ):
            results["energy_head"] = _load_into_module(
                module=self.model.energy_head,
                module_attr_name="energy_head",
                ckpt_sd=gen_ckpt,
                label="generator_head->energy_head",
            )
            all_loaded_full_names |= set(
                results["energy_head"]["loaded_param_full_names"]
            )
        else:
            if verbose:
                print(
                    "[WARN] self.model.energy_head not found or not a Module. Skipping energy_head load."
                )
            results["energy_head"] = {}

        if hasattr(self.model, "force_head") and isinstance(
            self.model.force_head, torch.nn.Module
        ):
            results["force_head"] = _load_into_module(
                module=self.model.force_head,
                module_attr_name="force_head",
                ckpt_sd=gen_ckpt,
                label="generator_head->force_head",
            )
            all_loaded_full_names |= set(
                results["force_head"]["loaded_param_full_names"]
            )
        else:
            if verbose:
                print(
                    "[WARN] self.model.force_head not found or not a Module. Skipping force_head load."
                )
            results["force_head"] = {}

        self._loaded_param_names = set(all_loaded_full_names)

        results["loaded_param_names"] = sorted(list(self._loaded_param_names))
        return results

    @torch.no_grad()
    def load_body_from_non_lightning_ckpt(
        self,
        ckpt_path: str,
        ckpt_key: str = "body",
        verbose: bool = True,
        print_first_n_missing_model_keys: int = 30,
    ) -> Dict[str, Any]:
        raw = torch.load(ckpt_path, map_location="cpu")

        sd = raw.get(ckpt_key, raw) if isinstance(raw, dict) else raw
        if hasattr(sd, "state_dict") and callable(sd.state_dict):
            sd = sd.state_dict()

        if not isinstance(sd, dict):
            print(
                f"[WARN] ckpt[{ckpt_key!r}] is not a dict (got {type(sd)}). Skipping load."
            )
            self._loaded_param_names = set()
            return {
                "loaded": 0,
                "skipped": 0,
                "missing_in_model": 0,
                "missing_in_ckpt": 0,
                "loaded_param_names": [],
            }

        def _strip_prefixes(k: str) -> str:
            prefixes = (
                "body.",
                "model.",
                "model.body.",
                "module.",
                "module.body.",
                "net.",
            )
            changed = True
            while changed:
                changed = False
                for p in prefixes:
                    if k.startswith(p):
                        k = k[len(p) :]
                        changed = True
            return k

        ckpt_sd: Dict[str, torch.Tensor] = {}
        for k, v in sd.items():
            if isinstance(k, str):
                ckpt_sd[_strip_prefixes(k)] = v

        body = self.model.body
        params = dict(body.named_parameters())
        bufs = dict(body.named_buffers())

        def _shape(x) -> Tuple[int, ...]:
            try:
                return tuple(x.shape)
            except Exception:
                return tuple()

        loaded = 0
        skipped = 0
        missing_in_model = 0

        loaded_param_rel_keys = set()

        for k, v in ckpt_sd.items():
            if isinstance(v, torch.nn.Parameter):
                v = v.data
            if not torch.is_tensor(v):
                if verbose:
                    print(f"[SKIP] {k}: ckpt value not tensor (type={type(v)})")
                skipped += 1
                continue

            if k in params:
                t = params[k]
                if _shape(t) != _shape(v):
                    if verbose:
                        print(
                            f"[SKIP] param {k}: shape mismatch ckpt={_shape(v)} vs model={_shape(t)} (kept init)"
                        )
                    skipped += 1
                    continue

                params[k].data.copy_(v.to(device=t.device, dtype=t.dtype))
                loaded_param_rel_keys.add(k)
                if verbose:
                    print(f"[OK]   param  {k} shape={_shape(v)}")
                loaded += 1

            elif k in bufs:
                t = bufs[k]
                if _shape(t) != _shape(v):
                    if verbose:
                        print(
                            f"[SKIP] buffer {k}: shape mismatch ckpt={_shape(v)} vs model={_shape(t)} (kept init)"
                        )
                    skipped += 1
                    continue

                bufs[k].data.copy_(v.to(device=t.device, dtype=t.dtype))
                if verbose:
                    print(f"[OK]   buffer {k} shape={_shape(v)}")
                loaded += 1

            else:
                if verbose:
                    print(f"[MISS] {k}: not found in self.model.body (kept init)")
                missing_in_model += 1

        model_keys = set(list(params.keys()) + list(bufs.keys()))
        ckpt_keys = set(ckpt_sd.keys())
        missing_in_ckpt = sorted(list(model_keys - ckpt_keys))

        loaded_full = set()
        for rel in loaded_param_rel_keys:
            loaded_full.add(rel)
            loaded_full.add(f"body.{rel}")

        self._loaded_param_names = loaded_full

        if verbose:
            print("\n Load summary")
            print(f"Loaded tensors:    {loaded}")
            print(f"Skipped tensors:   {skipped}")
            print(f"Missing in model:  {missing_in_model}")
            print(f"Missing in ckpt:   {len(missing_in_ckpt)} (kept init)")
            print(f"Loaded PARAM keys: {len(loaded_param_rel_keys)}")
            if missing_in_ckpt:
                preview = missing_in_ckpt[:print_first_n_missing_model_keys]
                print(f"Example missing model keys (first {len(preview)}):")
                for kk in preview:
                    print(f"  - {kk}")

        return {
            "loaded": loaded,
            "skipped": skipped,
            "missing_in_model": missing_in_model,
            "missing_in_ckpt": len(missing_in_ckpt),
            "loaded_param_names": sorted(list(loaded_full)),
        }

    def group_params_for_full_ft(self):
        loaded_names = getattr(self, "_loaded_param_names", set())

        loaded_params = []
        other_params = []

        for n, p in self.model.named_parameters():
            if not p.requires_grad:
                continue

            if n in loaded_names and "body.in_blocks" in n:
                loaded_params.append(p)
            else:
                other_params.append(p)

        if len(loaded_params) == 0:
            print(
                "[WARN] No 'loaded' params detected. Did you call load_body_from_non_lightning_ckpt() before configuring the optimizer?"
            )

        param_groups = []
        if loaded_params:
            param_groups.append(
                {
                    "params": loaded_params,
                    "lr": self.lr * self.lr_factor,
                    "weight_decay": self.weight_decay,
                }
            )
        if other_params:
            param_groups.append(
                {
                    "params": other_params,
                    "lr": self.lr,
                    "weight_decay": self.weight_decay,
                }
            )

        print(f"[ParamGroups] loaded={len(loaded_params)}  other={len(other_params)}")
        return param_groups

    def group_params_for_lora(self):
        base_params = []
        other_params = []
        lora_params = []
        align_params = []

        for n, p in self.model.named_parameters():
            is_base = "base" in n
            is_lora = "lora" in n
            is_align = "align" in n
            if is_base:
                base_params.append(p)
            elif is_lora:
                lora_params.append(p)
            elif is_align:
                align_params.append(p)
            else:
                other_params.append(p)

        if self.LoRA_only:
            base_lr = 0
            for p in base_params:
                p.requires_grad = False
        else:
            base_lr = self.lr * self.lr_factor

        param_groups = []
        param_groups.append(
            {"params": other_params, "lr": self.lr, "weight_decay": self.weight_decay}
        )
        param_groups.append({"params": lora_params, "lr": self.lr, "weight_decay": 0})
        param_groups.append(
            {
                "params": align_params,
                "lr": self.lr,
                "weight_decay": self.weight_decay,
            }
        )
        param_groups.append({"params": base_params, "lr": base_lr, "weight_decay": 0.0})
        print(f"base_par_lr: {base_lr}")
        return param_groups

    def configure_optimizers(self):
        if self.fine_tune and self.LoRA_only:
            param_groups = self.group_params_for_lora()
            optimizer = torch.optim.AdamW(param_groups)
        elif self.fine_tune and not self.LoRA_only:
            param_groups = self.group_params_for_full_ft()
            optimizer = torch.optim.AdamW(param_groups)
        else:
            optimizer = torch.optim.AdamW(
                self.model.parameters(),
                lr=self.lr,
                betas=self.betas,
                weight_decay=self.hparams.weight_decay,
            )

        if self.use_one_cyle:
            max_lrs = [g.get("lr", self.lr) for g in optimizer.param_groups]

            scheduler = OneCycleLR(
                optimizer,
                max_lr=max_lrs,
                total_steps=self.trainer.estimated_stepping_batches,
                pct_start=0.1,
                anneal_strategy="cos",
                div_factor=25.0,
                final_div_factor=1e4,
                cycle_momentum=False,
            )

            name = "one_cycle"
        else:
            scheduler = get_cosine_schedule_with_warmup(
                optimizer,
                num_warmup_steps=self.hparams.warmup_steps,
                num_training_steps=self.hparams.total_steps,
            )
            name = "cos"

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
                "name": name,
            },
        }
