import einops
import torch
import torch.nn as nn

from OmniMol.layers import MLP, AttBlock, GaussianRBF
from OmniMol.layers_LoRA import AttBlockLoRA, EmbeddingAlign


class InteractionBlock_Equiv(nn.Module):
    def __init__(
        self,
        hidden_features,
        out_features,
        act_layer=nn.LeakyReLU,
        mlp_drop=0.0,
        norm_layer=nn.LayerNorm,
        use_pid: bool = True,
        n_rbf: int = 64,
        r_cut: float = 20.0,
        add_priors: bool = True,
    ):
        super().__init__()
        self.use_pid = use_pid
        self.add_priors = add_priors
        self.rbf = GaussianRBF(n_rbf=n_rbf, r_cut=r_cut)

        self.pid_mlp = MLP(
            in_features=hidden_features * 2,
            hidden_features=hidden_features,
            out_features=1,
            norm_layer=norm_layer,
            act_layer=act_layer,
            drop=mlp_drop,
        )

        in_dim = n_rbf
        self.prior_dims = 0
        if add_priors:
            self.prior_dims = 6
            in_dim += self.prior_dims

        self.pre_norm = norm_layer(in_dim)
        self.mlp = MLP(
            in_features=in_dim,
            hidden_features=2 * hidden_features,
            out_features=out_features,
            drop=mlp_drop,
            act_layer=act_layer,
        )
        self.r_eps = 2e-2
        self.r_cut = float(r_cut)

    def forward(self, x, mask, pid=None, add_info=None):
        B, M, C = x.shape
        coords = x[..., :3]
        mask = mask.float()
        mask_mm = (mask @ mask.transpose(-1, -2)).unsqueeze(-1)

        pid = torch.cat([pid, add_info], dim=-1)

        Z = self.pid_mlp(pid.float()).squeeze(-1)
        Zi = Z.unsqueeze(2).expand(-1, -1, M).unsqueeze(-1)
        Zj = Z.unsqueeze(1).expand(-1, M, -1).unsqueeze(-1)

        xi = coords.unsqueeze(2)
        xj = coords.unsqueeze(1)
        rij_vec = xj - xi
        r = torch.sqrt((rij_vec**2).sum(dim=-1, keepdim=True) + 1e-12)

        rbf_ij = self.rbf(r)

        feats = [rbf_ij.squeeze(0)]
        if self.add_priors:
            r_soft = torch.sqrt(r[..., 0] ** 2 + self.r_eps**2).unsqueeze(-1)
            inv1 = 1 / r_soft
            inv2 = 1 / (r_soft**2)
            inv6 = 1 / (r_soft**6)

            coulomb = (Zi * Zj) * inv1
            coulomb2 = (Zi * Zj) * inv2
            coulomb6 = (Zi * Zj) * inv6

            feats.extend([inv1, inv2, inv6, coulomb, coulomb2, coulomb6])

        feats = torch.cat(feats, dim=-1) * mask_mm

        x_int = self.pre_norm(feats)
        out = self.mlp(x_int) * mask_mm
        out = einops.rearrange(out, "b n1 n2 h -> (b h) n1 n2")
        return out, feats


class LocalEmbeddingBlock_Equiv(nn.Module):
    def __init__(
        self,
        in_features,
        hidden_features=None,
        out_features=None,
        act_layer=nn.GELU,
        mlp_drop=0.0,
        attn_drop=0.0,
        norm_layer=nn.LayerNorm,
        K=16,
        num_heads=4,
        physics=True,
        num_transformers=2,
        n_rbf: int = 64,
        r_cut: float = 20.0,
        L_max: int = 2,
        add_priors: bool = True,
        fine_tune=False,
        ckpt_path="",
        LoRARank=64,
    ):
        super().__init__()
        self.K = int(K)
        self.num_heads = num_heads
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.physics = physics

        self.rbf = GaussianRBF(n_rbf=n_rbf, r_cut=r_cut)
        self.r_eps = 2e-2
        self.fine_tune = fine_tune

        prior_dims = 7 if add_priors else 0
        fused_in = n_rbf + prior_dims + 105

        self.mlp = MLP(
            in_features=fused_in,
            hidden_features=hidden_features,
            out_features=out_features,
            norm_layer=norm_layer,
            act_layer=act_layer,
            drop=mlp_drop,
        )

        self.pid_mlp = MLP(
            in_features=hidden_features,
            hidden_features=hidden_features,
            out_features=1,
            norm_layer=norm_layer,
            act_layer=act_layer,
            drop=mlp_drop,
        )
        
        if self.fine_tune:
            self.in_blocks = nn.ModuleList(
                [
                    AttBlockLoRA(
                        dim=out_features,
                        num_heads=num_heads,
                        mlp_ratio=2,
                        attn_drop=attn_drop,
                        mlp_drop=mlp_drop,
                        act_layer=act_layer,
                        norm_layer=norm_layer,
                        num_tokens=0,
                        skip=False,
                        use_int=False,
                        block_idx=i,
                        ckpt_path=ckpt_path,
                        lora_rank=LoRARank,
                        lora_rank_mlp=LoRARank // 4,
                        prefix="local_physics.in_blocks",
                    )
                    for i in range(num_transformers)
                ]
            )

            self.embed_align = EmbeddingAlign(
                dim=out_features, mlp_hidden=int(2 * out_features)
            )
        else:
            self.in_blocks = nn.ModuleList(
                [
                    AttBlock(
                        dim=out_features,
                        num_heads=num_heads,
                        mlp_ratio=2,
                        attn_drop=attn_drop,
                        mlp_drop=mlp_drop,
                        act_layer=act_layer,
                        norm_layer=norm_layer,
                        num_tokens=0,
                        skip=False,
                        use_int=False,
                    )
                    for _ in range(num_transformers)
                ]
            )

    @staticmethod
    def _pairwise_dist(points):
        r = torch.sum(points * points, dim=2, keepdim=True)
        m = torch.bmm(points, points.transpose(1, 2))
        return torch.sqrt((r - 2 * m + r.transpose(1, 2)).clamp_min_(0.0))

    def forward(self, points, features, mask, indices=None, pid=None, add_info=None):
        B, N, F = features.shape
        device = features.device
        mask = mask.float()
        valid = mask[..., 0] > 0

        D2 = self._pairwise_dist(points)
        D2 = D2 + (~valid).unsqueeze(1) * 1e12
        K_eff = min(self.K + 1, N)
        _, idx = torch.topk(-D2, k=K_eff, dim=-1)
        indices = idx[:, :, 1:]

        K_cur = indices.size(-1)
        K_target = self.K

        flat = torch.arange(B, device=device).view(B, 1, 1) * N
        flat_idx = (indices + flat).reshape(-1)

        neigh_X_small = points.reshape(B * N, 3)[flat_idx, :].reshape(B, N, K_cur, 3)
        neigh_m_small = mask.reshape(B * N, 1)[flat_idx, :].reshape(B, N, K_cur, 1)
        ctr_X_small = points.unsqueeze(2).expand(B, N, K_cur, 3)

        if K_cur < K_target:
            pad_K = K_target - K_cur

            pad_neigh_X = points.new_zeros(B, N, pad_K, 3)
            pad_neigh_m = mask.new_zeros(B, N, pad_K, 1)

            neigh_X = torch.cat([neigh_X_small, pad_neigh_X], dim=2)
            neigh_m = torch.cat([neigh_m_small, pad_neigh_m], dim=2)

            ctr_X = points.unsqueeze(2).expand(B, N, K_target, 3)
            K = K_target
        else:
            neigh_X = neigh_X_small
            neigh_m = neigh_m_small
            ctr_X = ctr_X_small
            K = K_cur

        rij_vec = (neigh_X - ctr_X) * neigh_m
        rij = torch.sqrt((rij_vec**2).sum(dim=-1, keepdim=True) + 1e-12)
        rbf_ij = self.rbf(rij)

        dir_ij = rij_vec / (rij + 1e-12)

        cos_theta = torch.einsum("bnkd,bnld->bnkl", dir_ij, dir_ij)
        cos_theta = cos_theta.clamp(-1.0, 1.0)

        triu_idx = torch.triu_indices(K, K, offset=1, device=device)
        angles_flat = cos_theta[:, :, triu_idx[0], triu_idx[1]]
        angle_feat = angles_flat.unsqueeze(2).expand(-1, -1, K, -1)

        r_soft = torch.sqrt(rij[..., 0] ** 2 + self.r_eps**2).unsqueeze(-1)
        priors_ij = [
            r_soft,
            1 / r_soft,
            1 / (r_soft**2),
            1 / (r_soft**6),
        ]

        pid = torch.cat([pid, add_info], dim=-1)
        neigh_pid = pid.reshape(B * N, -1)[flat_idx].reshape(B, N, K_cur, -1)
        if K_cur < K_target:
            pad_pid = pid.new_zeros(B, N, pad_K, neigh_pid.size(-1))
            neigh_pid_full = torch.cat([neigh_pid, pad_pid], dim=2)
        else:
            neigh_pid_full = neigh_pid

        ctr_pid = pid.unsqueeze(2).expand_as(neigh_pid_full)

        Zi = self.pid_mlp(ctr_pid.float())
        Zj = self.pid_mlp(neigh_pid_full.float())
        ZiZj = Zi * Zj

        coulomb = ZiZj * priors_ij[1]
        coulomb2 = ZiZj * priors_ij[2]
        coulomb6 = ZiZj * priors_ij[3]
        priors_ij += [coulomb, coulomb2, coulomb6]

        priors_ij = torch.cat(priors_ij, dim=-1) * neigh_m

        parts = [priors_ij, rbf_ij.squeeze(0), angle_feat]
        parts = torch.cat(parts, dim=-1) * neigh_m

        neigh_feat = self.mlp(parts) * neigh_m
        if self.fine_tune:
            neigh_feat = self.embed_align(neigh_feat, neigh_m) * neigh_m

        m2 = neigh_m.view(B * N, K, 1)
        attn_mask = m2 @ m2.transpose(-1, -2)
        attn_mask = ~(attn_mask.bool()).repeat_interleave(self.num_heads, dim=0)
        attn_mask = attn_mask.float() * -1e9

        x = neigh_feat.view(B * N, K, -1)
        neighbors = [dir_ij, rij, rij_vec, x.view(B, N, K, -1)]
        for blk in self.in_blocks:
            x = blk(x, mask=m2, attn_mask=attn_mask)

        x = x.view(B, N, K, -1)

        denom_knn = neigh_m.sum(dim=2, keepdim=True) + 1e-9
        x = (x.sum(dim=2, keepdim=False) / denom_knn.squeeze(2)) * mask

        return x, neighbors, indices
