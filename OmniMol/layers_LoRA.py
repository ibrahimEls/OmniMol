from math import sqrt

import torch
import torch.nn as nn
import torch.nn.functional as F


class DynamicTanh(nn.Module):
    def __init__(self, normalized_shape, channels_last=True, alpha_init_value=0.5):
        super().__init__()
        self.normalized_shape = normalized_shape
        self.alpha_init_value = alpha_init_value
        self.channels_last = channels_last

        self.alpha = nn.Parameter(torch.ones(1) * alpha_init_value)
        self.weight = nn.Parameter(torch.ones(normalized_shape))

    def forward(self, x):
        x = torch.tanh(self.alpha * x)
        if self.channels_last:
            x = x * self.weight
        else:
            x = x * self.weight[:, None, None]
        return x

    def extra_repr(self):
        return f"normalized_shape={self.normalized_shape}, alpha_init_value={self.alpha_init_value}, channels_last={self.channels_last}"


class LoRALinear(nn.Module):
    def __init__(
        self,
        in_features,
        out_features,
        r=8,
        alpha=8.0,
        dropout=0.0,
        bias=True,
        freeze_base=False,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.r = int(r)
        self.scaling = (alpha / max(1, self.r)) if self.r > 0 else 0.0
        self.drop = nn.Dropout(dropout) if dropout and dropout > 0 else nn.Identity()

        self.base_weight = nn.Parameter(torch.empty(out_features, in_features))
        self.base_bias = nn.Parameter(torch.zeros(out_features)) if bias else None
        nn.init.kaiming_uniform_(self.base_weight, a=sqrt(5))
        if self.base_bias is not None:
            bound = 1 / sqrt(in_features)
            nn.init.uniform_(self.base_bias, -bound, bound)

        if self.r > 0:
            self.lora_B = nn.Parameter(torch.zeros(in_features, self.r))
            self.lora_A = nn.Parameter(torch.zeros(out_features, self.r))
            nn.init.kaiming_uniform_(self.lora_B, a=sqrt(5))
            nn.init.zeros_(self.lora_A)
        else:
            self.register_parameter("lora_B", None)
            self.register_parameter("lora_A", None)

    def forward(self, x):
        y = F.linear(x, self.base_weight, self.base_bias)
        if self.r > 0:
            y = y + self.scaling * (self.drop(x) @ self.lora_B) @ self.lora_A.T
        return y


class MLPLoRA(nn.Module):
    def __init__(
        self,
        in_features,
        hidden_features=None,
        out_features=None,
        act_layer=nn.LeakyReLU,
        drop=0.0,
        norm_layer=None,
        bias=True,
        lora_rank=0,
        lora_alpha=8.0,
        lora_dropout=0.0,
        freeze_base=False,
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features

        self.fc1 = LoRALinear(
            in_features,
            hidden_features,
            r=lora_rank,
            alpha=lora_alpha,
            dropout=lora_dropout,
            bias=bias,
            freeze_base=freeze_base,
        )
        self.act = act_layer()
        self.fc2 = LoRALinear(
            hidden_features,
            out_features,
            r=lora_rank,
            alpha=lora_alpha,
            dropout=lora_dropout,
            bias=bias,
            freeze_base=freeze_base,
        )
        self.drop = nn.Dropout(drop) if drop and drop > 0.0 else nn.Identity()
        self.norm = (
            norm_layer(hidden_features) if norm_layer is not None else nn.Identity()
        )

    def forward(self, x, mask=None):
        x = self.fc1(x)
        x = self.act(x)
        x = self.norm(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        if mask is not None:
            x = x * mask
        return x


class LoRAAttention(nn.Module):
    def __init__(
        self,
        dim,
        num_heads,
        attn_drop=0.0,
        proj_drop=0.0,
        lora_rank=8,
        lora_alpha=8.0,
        lora_dropout=0.0,
        freeze_base=False,
    ):
        super().__init__()
        assert dim % num_heads == 0, "dim must be divisible by num_heads"
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = 1.0 / sqrt(self.head_dim)

        lora_rank_qk = lora_rank
        lora_rank_vo = lora_rank
        print(f"lora_rank_qk: {lora_rank_qk}")
        print(f"lora_rank_vo: {lora_rank_vo}")

        self.q = LoRALinear(
            dim,
            dim,
            r=lora_rank_qk,
            alpha=lora_alpha,
            dropout=lora_dropout,
            bias=False,
            freeze_base=freeze_base,
        )
        self.k = LoRALinear(
            dim,
            dim,
            r=lora_rank_qk,
            alpha=lora_alpha,
            dropout=lora_dropout,
            bias=False,
            freeze_base=freeze_base,
        )
        self.v = LoRALinear(
            dim,
            dim,
            r=lora_rank_vo,
            alpha=lora_alpha,
            dropout=lora_dropout,
            bias=False,
            freeze_base=freeze_base,
        )
        self.o = LoRALinear(
            dim,
            dim,
            r=lora_rank_vo,
            alpha=lora_alpha,
            dropout=lora_dropout,
            bias=False,
            freeze_base=freeze_base,
        )

        self.attn_drop = nn.Dropout(attn_drop) if attn_drop > 0 else nn.Identity()
        self.proj_drop = nn.Dropout(proj_drop) if proj_drop > 0 else nn.Identity()

    def _reshape_to_heads(self, x):
        B, N, D = x.shape
        x = x.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        return x

    def _reshape_from_heads(self, x):
        B, H, N, Dh = x.shape
        x = x.transpose(1, 2).contiguous().view(B, N, H * Dh)
        return x

    def forward(self, x, attn_mask=None):
        q = self._reshape_to_heads(self.q(x))
        k = self._reshape_to_heads(self.k(x))
        v = self._reshape_to_heads(self.v(x))

        attn = (q * self.scale) @ k.transpose(-2, -1)

        if attn_mask is not None:
            attn = attn + attn_mask.reshape(
                (attn.shape[0], attn.shape[1], attn.shape[2], attn.shape[3])
            )

        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        out = attn @ v
        out = self._reshape_from_heads(out)
        out = self.o(out)
        out = self.proj_drop(out)
        return out


class AttBlockLoRA(nn.Module):
    def __init__(
        self,
        dim,
        num_heads,
        mlp_ratio=4.0,
        attn_drop=0.0,
        mlp_drop=0.0,
        act_layer=nn.GELU,
        norm_layer=DynamicTanh,
        num_tokens=1,
        use_int=False,
        skip=False,
        lora_rank=32,
        lora_dropout=0.01,
        lora_rank_mlp=32,
        lora_dropout_mlp=0.01,
        freeze_base=False,
        ckpt_path="/pscratch/sd/i/ibrahime/checkpoints/pretrained-small/best_model_pretrain_s.pt",
        block_idx=0,
        key="body",
        prefix="in_blocks",
    ):
        super().__init__()
        self.num_tokens = num_tokens
        self.use_int = use_int
        self.num_heads = num_heads

        self.norm1 = norm_layer(dim)
        self.norm2 = norm_layer(dim)

        lora_alpha = lora_rank
        self.attn = LoRAAttention(
            dim=dim,
            num_heads=num_heads,
            attn_drop=attn_drop,
            proj_drop=0.0,
            lora_rank=lora_rank,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            freeze_base=freeze_base,
        )

        lora_alpha_mlp = lora_rank_mlp
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = MLPLoRA(
            in_features=dim,
            hidden_features=mlp_hidden_dim,
            out_features=dim,
            act_layer=act_layer,
            drop=mlp_drop,
            norm_layer=norm_layer,
            lora_rank=lora_rank_mlp,
            lora_alpha=lora_alpha_mlp,
            lora_dropout=lora_dropout_mlp,
            freeze_base=freeze_base,
        )

        self.skip_linear = nn.Linear(2 * dim, dim) if skip else None
        self.load_base_from_checkpoint(ckpt_path, block_idx, key, prefix=prefix)

    def forward(self, x, mask=None, attn_mask=None, skip=None):
        if mask is None:
            mask = torch.ones(x.shape[0], x.shape[1], 1, device=x.device, dtype=x.dtype)

        if self.skip_linear is not None and skip is not None:
            x = self.skip_linear(torch.cat([x, skip], dim=-1)) * mask

        x_norm = self.norm1(x * mask)
        x = x + self.attn(x_norm, attn_mask=attn_mask) * mask

        x_mlp_in = self.norm2(x)
        x = x + self.mlp(x_mlp_in, mask)
        return x

    @torch.no_grad()
    def load_base_from_checkpoint(self, ckpt_path, block_idx, key, prefix="in_blocks"):
        sd = torch.load(ckpt_path, map_location="cpu")[key]
        base = f"{prefix}.{block_idx}"

        def get(subkey, default=None):
            return sd.get(f"{base}.{subkey}", default)

        in_proj = get("attn.in_proj_weight")
        out_w = get("attn.out_proj.weight")
        out_b = sd.get(f"{base}.attn.out_proj.bias")

        D = self.attn.q.in_features  # = dim
        if in_proj is not None and in_proj.shape[0] == 3 * D and in_proj.shape[1] == D:
            q_w = in_proj[0:D, :]
            k_w = in_proj[D : 2 * D, :]
            v_w = in_proj[2 * D : 3 * D, :]
            self.attn.q.base_weight.copy_(q_w)
            self.attn.k.base_weight.copy_(k_w)
            self.attn.v.base_weight.copy_(v_w)
        else:
            print(
                f"[AttBlock.load] WARNING: missing or mismatched in_proj_weight for {base}"
            )

        if out_w is not None and out_w.shape == self.attn.o.base_weight.shape:
            self.attn.o.base_weight.copy_(out_w)
        else:
            print(
                f"[AttBlock.load] WARNING: missing or mismatched out_proj.weight for {base}"
            )
        if out_b is not None:
            pass

        # ---- MLP: fc1/fc2 ----
        fc1_w = get("mlp.fc1.weight")
        fc1_b = get("mlp.fc1.bias")
        fc2_w = get("mlp.fc2.weight")
        fc2_b = get("mlp.fc2.bias")

        if fc1_w is not None and fc1_w.shape == self.mlp.fc1.base_weight.shape:
            self.mlp.fc1.base_weight.copy_(fc1_w)
        else:
            print(
                f"[AttBlock.load] WARNING: missing or mismatched mlp.fc1.weight for {base}"
            )
        if (
            fc1_b is not None
            and (self.mlp.fc1.base_bias is not None)
            and fc1_b.shape == self.mlp.fc1.base_bias.shape
        ):
            self.mlp.fc1.base_bias.copy_(fc1_b)

        if fc2_w is not None and fc2_w.shape == self.mlp.fc2.base_weight.shape:
            self.mlp.fc2.base_weight.copy_(fc2_w)
        else:
            print(
                f"[AttBlock.load] WARNING: missing or mismatched mlp.fc2.weight for {base}"
            )
        if (
            fc2_b is not None
            and (self.mlp.fc2.base_bias is not None)
            and fc2_b.shape == self.mlp.fc2.base_bias.shape
        ):
            self.mlp.fc2.base_bias.copy_(fc2_b)

        norm1_w = get("norm1.weight")
        norm1_alpha = get("norm1.alpha")
        norm2_w = get("norm2.weight")
        norm2_alpha = get("norm2.alpha")

        if (
            norm1_w is not None
            and hasattr(self.norm1, "weight")
            and self.norm1.weight.shape == norm1_w.shape
        ):
            self.norm1.weight.copy_(norm1_w)
        if (
            norm1_alpha is not None
            and hasattr(self.norm1, "alpha")
            and self.norm1.alpha.shape == norm1_alpha.shape
        ):
            self.norm1.alpha.copy_(norm1_alpha)
        if norm1_w is not None or norm1_alpha is not None:
            print(
                f"{key} [AttBlock.load]: loaded norm1 (weight/alpha) for {base} "
                f"from keys like '{base}.norm1.weight', '{base}.norm1.alpha'"
            )

        if (
            norm2_w is not None
            and hasattr(self.norm2, "weight")
            and self.norm2.weight.shape == norm2_w.shape
        ):
            self.norm2.weight.copy_(norm2_w)
        if (
            norm2_alpha is not None
            and hasattr(self.norm2, "alpha")
            and self.norm2.alpha.shape == norm2_alpha.shape
        ):
            self.norm2.alpha.copy_(norm2_alpha)
        if norm2_w is not None or norm2_alpha is not None:
            print(
                f"{key} [AttBlock.load]: loaded norm2 (weight/alpha) for {base} "
                f"from keys like '{base}.norm2.weight', '{base}.norm2.alpha'"
            )

        mlp_norm_w = get("mlp.norm.weight")
        mlp_norm_alpha = get("mlp.norm.alpha")

        if (
            mlp_norm_w is not None
            and hasattr(self.mlp, "norm")
            and hasattr(self.mlp.norm, "weight")
            and self.mlp.norm.weight.shape == mlp_norm_w.shape
        ):
            self.mlp.norm.weight.copy_(mlp_norm_w)

        if (
            mlp_norm_alpha is not None
            and hasattr(self.mlp, "norm")
            and hasattr(self.mlp.norm, "alpha")
            and self.mlp.norm.alpha.shape == mlp_norm_alpha.shape
        ):
            self.mlp.norm.alpha.copy_(mlp_norm_alpha)

        if mlp_norm_w is not None or mlp_norm_alpha is not None:
            print(
                f"{key} [AttBlock.load]: loaded mlp.norm (weight/alpha) for {base} "
                f"from keys like '{base}.mlp.norm.weight', '{base}.mlp.norm.alpha'"
            )

        print(f"{key} [AttBlock.load] Loaded base weights for {base} from {ckpt_path}")


class EmbeddingAlign(nn.Module):
    def __init__(
        self,
        dim: int,
        mlp_hidden: int | None = None,
        norm_layer=nn.LayerNorm,
    ):
        super().__init__()
        self.align_norm = norm_layer(dim)

        h = mlp_hidden
        self.align_mlp = nn.Sequential(
            nn.Linear(dim, h),
            nn.GELU(),
            nn.Linear(h, dim),
        )
        nn.init.zeros_(self.align_mlp[-1].weight)
        nn.init.zeros_(self.align_mlp[-1].bias)

        self.align_gate = nn.Parameter(torch.tensor(0.0))

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        y = self.align_norm(x * mask)
        y = self.align_mlp(y)

        x = x + torch.tanh(self.align_gate) * y * mask
        return x
