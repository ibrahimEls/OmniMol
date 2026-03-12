import argparse
import os

import torch
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import (
    EarlyStopping,
    LearningRateMonitor,
    ModelCheckpoint,
)
from pytorch_lightning.loggers import CSVLogger, WandbLogger
from pytorch_lightning.strategies import DDPStrategy
from pytorch_lightning.utilities import rank_zero_only
from torch.distributed.algorithms.ddp_comm_hooks.default_hooks import bf16_compress_hook

from OmniMol.dataloader import OMol25DataModule
from OmniMol.model import PETLightning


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
    torch.set_float32_matmul_precision("medium")

    parser = argparse.ArgumentParser(
        description="Train PET model in PyTorch Lightning on OMol"
    )

    parser.add_argument(
        "--outdir",
        type=str,
        default="",
        help="Output directory",
    )
    parser.add_argument(
        "--ckpt",
        type=str,
        default="",
        help="Path to the model checkpoint to load",
    )

    parser.add_argument(
        "--path",
        type=str,
        default="",
        help="Path to dataset",
    )
    parser.add_argument(
        "--data_prop_path",
        type=str,
        default="",
        help="Path to dataset",
    )

    parser.add_argument(
        "--scheduler_warmup_steps",
        type=int,
        default=1_000,
        help="Number of steps for learning rate warmup.",
    )
    parser.add_argument(
        "--scheduler_total_steps",
        type=int,
        default=500_000,
        help="Number of steps after which the learning rate scheduler reaches minimum LR. Will go back up afterwards.",
    )

    parser.add_argument("--num_nodes", type=int, default=1, help="Number of Nodes")
    parser.add_argument("--model_size", type=str, default="micro")

    parser.add_argument(
        "--num_workers", type=int, default=4, help="Number of DataLoader workers"
    )

    parser.add_argument("--epoch", type=int, default=100, help="Number of epochs")
    parser.add_argument("--grad_acc", type=int, default=2, help="Number of epochs")

    parser.add_argument("--lr", type=float, default=1e-3, help="Learning Rate")
    parser.add_argument("--batch_size", type=int, default=64, help="Learning Rate")
    parser.add_argument("--lr_factor", type=float, default=1e-6, help="Learning Rate")
    parser.add_argument("--LoRARank", type=float, default=64, help="Learning Rate")
    parser.add_argument(
        "--val_check_interval", type=float, default=1.0, help="Learning Rate"
    )

    parser.add_argument(
        "--dataset_size", type=int, default=100_000, help="dataset_size"
    )
    parser.add_argument("--use_amp", type=str2bool, default=False)

    parser.add_argument("--fine_tune", type=str2bool, default=False)
    parser.add_argument("--LoRA_only", type=str2bool, default=False)
    parser.add_argument("--full_finetune", type=str2bool, default=False)
    parser.add_argument("--extensive_energy", type=str2bool, default=False)
    parser.add_argument("--resume", type=str2bool, default=False)
    parser.add_argument("--resume_weights_only", type=str2bool, default=False)
    parser.add_argument("--rotation_augment", type=str2bool, default=False)
    parser.add_argument("--equivar", type=str2bool, default=False)
    parser.add_argument("--conservative", type=str2bool, default=False)
    parser.add_argument("--gradient_checkpointing", type=str2bool, default=False)
    parser.add_argument("--direct_forces", type=str2bool, default=False)
    parser.add_argument("--use_100M", type=str2bool, default=False)

    parser.add_argument(
        "--use_wandb", action="store_true", help="Use Weights & Biases logging"
    )

    parser.add_argument(
        "--wandb_project",
        type=str,
        default="OmniMol",
        help="Weights & Biases project name",
    )

    parser.add_argument(
        "--wandb_entity",
        type=str,
        default="ibra-shark-university-of-toronto",
        help="Weights & Biases team name",
    )

    parser.add_argument(
        "--wandb_tags",
        type=str,
        nargs="+",
        default=None,
        help="Weights & Biases tags for the run",
    )

    args = parser.parse_args()

    if args.model_size == "micro":
        hidden_size = 32
        num_transformers = 3
        num_heads = 4

    elif args.model_size == "small":
        hidden_size = 128
        num_transformers = 8
        num_heads = 8
        ckpt_path = "pretrained/best_model_pretrain_s.pt"

    elif args.model_size == "medium":
        hidden_size = 512
        num_transformers = 12
        num_heads = 16
        ckpt_path = "pretrained/best_model_pretrain_m.pt"

    elif args.model_size == "large":
        hidden_size = 1024
        num_transformers = 28
        num_heads = 32
        ckpt_path = "pretrained/best_model_pretrain_l.pt"

    if not args.fine_tune:
        save_tag = f"{args.model_size}_oMol_{args.dataset_size}_from_scratch"
    else:
        save_tag = f"{args.model_size}_oMol_{args.dataset_size}_finetune_{args.fine_tune}_LoRA_only_{args.LoRA_only}_lr_factor_{args.lr_factor}"

    data_roots = {
        "train": args.path + "oMol/train_full/"
        if args.use_100M
        else args.path + "oMol/train_4M/",
        "validation": args.path + "oMol/val/",
    }

    dm = OMol25DataModule(
        data_roots=data_roots,
        max_atoms=512,
        batch_size=args.batch_size,
        num_workers=2 if args.use_100M else args.num_workers,
        subset_train=args.dataset_size,
        offsets_dir=args.data_prop_path,
        subset_val=100_000,
        subset_test=2_000_000,
        fit_stats_on=200_000,
        device=f"cpu",
        rotation_augment=args.rotation_augment,
    )

    dm.prepare_data()
    dm.setup("fit")
    scale = dm.energy_std / dm.force_std

    # Model
    model = PETLightning(
        input_dim=3,
        num_classes=1,
        hidden_size=hidden_size,
        num_transformers=num_transformers,
        num_heads=num_heads,
        attn_drop=0,
        mlp_drop=0,
        mlp_ratio=2,
        feature_drop=0.1,
        num_tokens=4,
        K=15,
        radius=0.4,
        lr=args.lr,
        lr_factor=args.lr_factor,
        b1=0.95,
        b2=0.99,
        weight_decay=1e-4,
        use_clip=False,
        mode="regressor",
        use_amp=args.use_amp,
        use_pid=True,
        use_add=True,
        fine_tune=args.fine_tune,
        total_steps=args.scheduler_total_steps,
        warmup_steps=args.scheduler_warmup_steps,
        ckpt_loaded="",
        scale=scale,
        LoRARank=args.LoRARank,
        LoRA_only=args.LoRA_only,
        extensive_energy=args.extensive_energy,
        energy_mean=dm.energy_mean,
        energy_std=dm.energy_std,
        force_std=dm.force_std,
        use_one_cyle=args.use_amp,
        equivar=args.equivar,
        conservative=args.conservative,
        gradient_checkpointing=args.gradient_checkpointing,
        direct_forces=args.direct_forces,
    )

    if args.fine_tune and not args.LoRA_only:
        model.load_body_from_non_lightning_ckpt(ckpt_path)

    if args.resume_weights_only:
        model = PETLightning.load_from_checkpoint(
            args.ckpt,
            lr=args.lr,
            use_one_cyle=True,
            fine_tune=args.fine_tune,
            ef_schedule_type=None,
        )
        model = model.float()
        p = next(model.parameters())
        print("param dtype:", p.dtype)
        print("buffer dtypes:", {b.dtype for b in model.buffers()})

    patience_val = 100
    early_stop_callback = EarlyStopping(
        monitor="val_loss",
        patience=patience_val,
        mode="min",
        verbose=False,
    )

    out_dir_save_tag = os.path.join(args.outdir, save_tag)
    version = 0
    for name in (
        os.listdir(out_dir_save_tag) if os.path.exists(out_dir_save_tag) else []
    ):
        if os.path.isdir(os.path.join(out_dir_save_tag, name)) and name.startswith("v"):
            try:
                ver_num = int(name.split("_")[0][1:])
                if ver_num >= version:
                    version = ver_num + 1
            except ValueError:
                pass

    save_tag = f"v{version}_" + save_tag
    run_dir = os.path.join(out_dir_save_tag, save_tag)
    if rank_zero_only.rank == 0:
        os.makedirs(run_dir, exist_ok=True)
        print(f"Output directory of this run: {run_dir}")

    loggers = []

    # Always include CSV logger for local logging
    csv_logger = CSVLogger(
        save_dir=run_dir,
        name=save_tag,
    )
    loggers.append(csv_logger)

    # Add wandb logger if requested
    if args.use_wandb:
        hparams = {
            k: (v if isinstance(v, (int, float, str, bool)) or v is None else str(v))
            for k, v in vars(args).items()
        }
        hparams.update({"run_dir": run_dir})
        # add SLURM job id if it exists
        if "SLURM_JOB_ID" in os.environ:
            hparams["slurm_job_id"] = os.environ["SLURM_JOB_ID"]

        wandb_logger = WandbLogger(
            project=args.wandb_project,
            name=save_tag,
            tags=args.wandb_tags,
            save_dir=args.outdir,
            entity=args.wandb_entity,
        )

        wandb_logger.log_hyperparams(hparams)
        loggers.append(wandb_logger)

    pseudo_epoch_len = 10_000
    checkpoint_step = ModelCheckpoint(
        filename=save_tag + "-{step:06d}-{train_loss_step:.4f}",
        monitor="train_loss",
        mode="min",
        save_top_k=5,
        every_n_train_steps=pseudo_epoch_len,
        save_last=True,
    )

    ckpt_val = ModelCheckpoint(
        filename=f"{save_tag}-epoch{{epoch:06d}}-MAE-E-{{MAE_E_meV_per_atom:06d}}",
        monitor="val_loss",
        mode="min",
        save_top_k=5,
        save_last=True,
        save_on_train_epoch_end=True,
        every_n_epochs=1,
    )

    lr_monitor = LearningRateMonitor(logging_interval="step")
    strategy = DDPStrategy(
        find_unused_parameters=args.LoRA_only,
        gradient_as_bucket_view=True,
        ddp_comm_hook=bf16_compress_hook if args.use_amp else None,
    )

    trainer = Trainer(
        max_epochs=args.epoch,
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=4 if torch.cuda.is_available() else None,
        precision="bf16-mixed" if args.use_amp else 32,
        callbacks=[checkpoint_step, ckpt_val, lr_monitor, early_stop_callback],
        default_root_dir="checkpoints/",
        logger=loggers,
        strategy=strategy,
        gradient_clip_val=1,
        gradient_clip_algorithm="norm",
        accumulate_grad_batches=args.grad_acc,
        num_nodes=args.num_nodes,
        enable_progress_bar=True,
        check_val_every_n_epoch=1,
        val_check_interval=float(args.val_check_interval)
        if args.val_check_interval == 1.0
        else int(args.val_check_interval),
    )

    trainer.fit(
        model,
        dm,
        ckpt_path=args.ckpt if args.resume and not args.resume_weights_only else None,
    )


if __name__ == "__main__":
    main()
