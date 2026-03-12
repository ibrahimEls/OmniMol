# OmniMol

**Transformer-based machine-learned interatomic potential (MLIP) for molecular dynamics, adapted from the [OmniLearned](https://github.com/ViniciusMikuni/OmniLearned) particle physics foundation model.**

[[Paper]](https://arxiv.org/abs/2601.10791)

## Overview

OmniMol adapts OmniLearned, a Point-Edge Transformer (PET) foundation model pre-trained on over one billion particle jets from high-energy physics, to predict molecular energies and forces.
![Architecture](./OmniMol/assets/images/OmniMolArch.png)

Pre-training provides +29% energy and +27% force improvements when fine-tuning data is limited.

![Architecture](./OmniMol/assets/images/omnimol_energy_zoom.png)

## Setup

### Docker

```bash
cd docker
docker build -t omnimol .
docker run --gpus all -it -v /path/to/data:/data omnimol
```

### Manual install

```bash
pip install -r docker/requirements.txt
```

Requires PyTorch 2.8+ with CUDA 12.x.

## Dataset

OmniMol trains on the [OMol25 dataset](https://fair-chem.github.io/). Download it via the `fairchem-data-omol` package:

```bash
pip install fairchem-data-omol
python -m fairchem.data.omol.download --help
```

Organize the data so that training and validation splits are accessible at paths like:

```
<data_root>/oMol/train_4M/    # 4M subset
<data_root>/oMol/train_full/  # full 100M set
<data_root>/oMol/val/
```

### Reference energies

Per-element reference energies are pre-computed in `OmniMol/assets/OMol_dataset_params/`. To recompute from your training split:

```bash
python scripts/fit_references.py --train <path_to_train_split> --out <output_dir>
```

## Training

### From scratch

```bash
python scripts/train.py \
    --model_size small \
    --path <data_root> \
    --data_prop_path <path_to_offset_stats> \
    --batch_size 64 \
    --epoch 100 \
    --lr 1e-3 \
    --outdir checkpoints/ \
    --use_amp True
```

## Evaluation

Evaluate on OMol25 S2EF buckets (metal complexes, electrolytes, biomolecules, neutral organics):

```bash
python scripts/eval_s2ef.py \
    --ckpt_path <checkpoint.ckpt> \
    --data_root <path_to_eval_data> \
    --batch_size 32 \
    --save_test True \
    --tag my_eval
```

## Citation

```bibtex
@article{elsharkawy2025omnimol,
    title={OmniMol: Omnilearned Interatomic Potentials for Molecular Dynamics},
    author={Elsharkawy, Ibrahim and Mikuni, Vinicius and Bhimji, Wahid and Nachman, Benjamin},
    journal={arXiv preprint arXiv:2601.10791},
    year={2025}
}
```
