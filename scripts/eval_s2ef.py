import argparse
import os

import pytorch_lightning as pl
import torch
from pytorch_lightning.strategies import DDPStrategy

from OmniMol.dataloader import OMol25DataModule
from OmniMol.model import PETLightning

S2EF_BUCKETS = {
    "metal_complexes": {"metal_complexes"},
    "electrolytes": {"elytes"},
    "biomolecules": {"biomolecules"},
    "neutral_organics": {"ani2x", "orbnet_denali", "geom_orca6", "trans1x", "rgd"},
}
BUCKET_NAMES = ["metal_complexes", "electrolytes", "biomolecules", "neutral_organics"]

def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ("yes", "true", "t", "y", "1"):
        return True
    elif v.lower() in ("no", "false", "f", "n", "0"):
        return False
    else:
        raise argparse.ArgumentTypeError("Boolean value expected.")


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate PETLightning on OMol25 (S2EF buckets via Lightning test)"
    )
    parser.add_argument(
        "--data_root",
        type=str,
        default="/pscratch/sd/i/ibrahime/OmniCross_Datasets/",
        help="Root path to OmniCross datasets",
    )
    parser.add_argument(
        "--ckpt_path",
        type=str,
        required=True,
        help="Path to model checkpoint (.ckpt)",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=64,
        help="Validation/Test batch size",
    )
    parser.add_argument(
        "--max_atoms",
        type=int,
        default=512,
        help="Maximum atoms per system",
    )
    parser.add_argument(
        "--subset_val",
        type=int,
        default=10_000_000,
        help="Number of validation samples to load",
    )
    parser.add_argument(
        "--subset_train",
        type=int,
        default=10_000,
        help="Number of training samples (used only for stats loading)",
    )
    parser.add_argument(
        "--subset_test",
        type=int,
        default=2_000_000,
        help="Number of test samples (unused here but passed to DM)",
    )
    parser.add_argument(
        "--offsets_dir",
        type=str,
        default="/global/homes/i/ibrahime/OmniMol/oMol_dataset_params",
        help="Directory containing oMol offset / stats files",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="'cuda' or 'cpu'",
    )

    parser.add_argument(
        "--tag",
        type=str,
        default="medium_val",
    )

    parser.add_argument(
        "--no_forces",
        action="store_true",
        help="If set, skip force metrics (not used for S2EF leaderboard).",
    )
    parser.add_argument("--use_test", type=str2bool, default=False)
    parser.add_argument("--conservative", type=str2bool, default=False)
    parser.add_argument("--save_test", type=str2bool, default=False)

    args = parser.parse_args()

    data_roots = {
        "train": os.path.join(args.data_root, "oMol/train/train_4M/"),
        "validation": os.path.join(args.data_root, "oMol/val/val/"),
        "test": os.path.join(args.data_root, "oMol/test/test/"),
    }

    dm = OMol25DataModule(
        data_roots=data_roots,
        max_atoms=args.max_atoms,
        batch_size=args.batch_size,
        num_workers=0,
        subset_train=args.subset_train,
        offsets_dir=args.offsets_dir,
        subset_val=args.subset_val,
        subset_test=args.subset_test,
        fit_stats_on=200_000,
        device="cpu",
    )
    dm.prepare_data()
    dm.setup("fit")

    model = PETLightning.load_from_checkpoint(args.ckpt_path, save_test=args.save_test, 
                                              save_tag=args.tag, use_test_set=args.use_test)
    model.conservative = args.conservative
    model.eval_no_forces = args.no_forces

    if torch.cuda.is_available() and args.device.startswith("cuda"):
        n_gpus = min(4, torch.cuda.device_count())
        accelerator = "gpu"
        devices = n_gpus
        strategy = DDPStrategy(
            find_unused_parameters=True, gradient_as_bucket_view=True
        )
        print(f"Using {n_gpus} GPU(s) with strategy='{strategy}'.")
    else:
        raise ("NO GPU!")

    trainer = pl.Trainer(
        accelerator=accelerator,
        devices=devices,
        strategy=strategy,
        logger=True,
        enable_checkpointing=False,
        inference_mode=False,
        precision="32-true",
        use_distributed_sampler=False
    )

    if args.use_test:
        dl = dm.test_dataloader()
    else:
        dl = dm.val_dataloader()

    trainer.test(model=model, dataloaders=dl)
    trainer.strategy.barrier()

    if hasattr(model, "test_s2ef_results"):
        results = model.test_s2ef_results
        print("\n[OMol25 S2EF-style metrics (from Lightning test)]")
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

        print(f"CKPT: {args.ckpt_path}")


if __name__ == "__main__":
    main()
