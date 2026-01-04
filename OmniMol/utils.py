import torch

def _make_mask_from_X(X: torch.Tensor):
    mask_atoms = (X[:, :, 2] != 0).unsqueeze(-1).float()
    mask_forces = mask_atoms.expand(-1, -1, 3)
    return mask_atoms, mask_forces
