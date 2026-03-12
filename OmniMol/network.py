import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from OmniMol.layers import (
    MLP,
    AttBlock,
    DynamicTanh,
    InputBlock,
    InteractionBlock,
    LocalEmbeddingBlock,
    NoScaleDropout,
    TokenAttBlock,
)
from OmniMol.layers_equivar import (
    InteractionBlock_Equiv,
    LocalEmbeddingBlock_Equiv,
)
from OmniMol.layers_LoRA import AttBlockLoRA, EmbeddingAlign


class PET2(nn.Module):
    def __init__(
        self,
        input_dim,
        hidden_size,
        num_transformers=2,
        num_transformers_head=2,
        num_heads=4,
        mlp_ratio=2,
        norm_layer=DynamicTanh,
        act_layer=nn.GELU,
        mlp_drop=0.1,
        attn_drop=0.1,
        feature_drop=0.0,
        num_tokens=4,
        K=15,
        use_int=True,
        conditional=False,
        cond_dim=3,
        pid=False,
        pid_dim=118,
        add_info=False,
        add_dim=4,
        mode="classifier",
        num_classes=2,
        fine_tune=False,
        LoRARank=64,
        equivar=True,
        conservative=False,
        gradient_checkpointing=False,
    ):
        super().__init__()
        self.mode = mode

        self.body = PET_body(
            input_dim,
            hidden_size,
            num_transformers=num_transformers,
            num_transf_local=num_transformers_head,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            norm_layer=norm_layer,
            act_layer=act_layer,
            mlp_drop=mlp_drop,
            attn_drop=attn_drop,
            feature_drop=feature_drop,
            num_tokens=num_tokens,
            K=K,
            use_int=use_int,
            conditional=conditional,
            cond_dim=cond_dim,
            pid=pid,
            pid_dim=pid_dim,
            add_info=add_info,
            add_dim=add_dim,
            fine_tune=fine_tune,
            LoRARank=LoRARank,
            equivar=equivar,
            gradient_checkpointing=gradient_checkpointing,
        )

        self.num_add = self.body.num_add
        self.classifier = None
        self.generator = None
        self.conservative = conservative

        self.energy_head = PET_EnergyHead(
            1,
            hidden_size,
            num_transformers=num_transformers_head,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            norm_layer=norm_layer,
            act_layer=act_layer,
            mlp_drop=mlp_drop,
            attn_drop=attn_drop,
            num_tokens=num_tokens,
            num_add=self.num_add,
        )

        if not self.conservative:
            self.force_head = PET_ForceHead_Direct(
                3,
                hidden_size,
                num_transformers=num_transformers_head,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                norm_layer=norm_layer,
                act_layer=act_layer,
                mlp_drop=mlp_drop,
                attn_drop=attn_drop,
                num_tokens=num_tokens,
                num_add=self.num_add,
            )

        self.initialize_weights()

    def initialize_weights(self):
        def _init_weights(m):
            if isinstance(m, nn.Linear):
                torch.nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

        self.apply(_init_weights)

    def no_weight_decay(self):
        return {"norm", "scale", "token"}

    def forward(self, x, pid=None, add_info=None):
        x_body, feats = self.body(x, pid=pid, add_info=add_info)

        e_pred = self.energy_head(x_body)
        if not self.conservative:
            f_pred = self.force_head(x_body, feats)
            return {"e_pred": e_pred, "f_pred": f_pred}
        else:
            return {"e_pred": e_pred}


class PET_EnergyHead(nn.Module):
    def __init__(
        self,
        output_size,
        hidden_size,
        num_transformers=2,
        num_heads=4,
        mlp_ratio=2,
        norm_layer=DynamicTanh,
        act_layer=nn.LeakyReLU,
        mlp_drop=0.1,
        attn_drop=0.1,
        num_tokens=4,
        num_add=1,
    ):
        super().__init__()
        self.num_tokens = num_tokens
        self.num_add = num_add

        self.in_blocks = nn.ModuleList(
            [
                AttBlock(
                    dim=hidden_size,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    attn_drop=attn_drop,
                    mlp_drop=mlp_drop,
                    act_layer=act_layer,
                    norm_layer=norm_layer,
                    num_tokens=num_tokens,
                    skip=False,
                    use_int=False,
                )
                for _ in range(num_transformers)
            ]
        )

        self.fc = nn.Sequential(
            MLP(
                hidden_size,
                int(mlp_ratio * hidden_size),
                act_layer=act_layer,
                drop=mlp_drop,
            ),
        )

        self.out = nn.Linear(hidden_size, output_size)

        self.initialize_weights()

    def initialize_weights(self):
        def _init_weights(m):
            if isinstance(m, nn.Linear):
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

        self.apply(_init_weights)

    def forward(self, x):
        mask = x[:, :, 2:3] != 0

        for ib, blk in enumerate(self.in_blocks):
            x = blk(x, mask=mask)

        x = self.fc(x[:, self.num_tokens :]) * mask[:, self.num_tokens :]
        return self.out(x) * mask[:, self.num_tokens :]


class PET_EnergyHeadToken(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_transformers: int = 2,
        num_heads: int = 4,
        mlp_ratio: int = 2,
        norm_layer=DynamicTanh,
        act_layer=nn.GELU,
        mlp_drop: float = 0.1,
        attn_drop: float = 0.1,
        num_tokens: int = 4,
        out_dim: int | None = None,
    ):
        super().__init__()
        self.num_tokens = num_tokens
        self.hidden_size = hidden_size
        self.out_dim = 1

        self.in_blocks = nn.ModuleList(
            [
                TokenAttBlock(
                    dim=hidden_size,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    attn_drop=attn_drop,
                    mlp_drop=mlp_drop,
                    act_layer=act_layer,
                    norm_layer=norm_layer,
                    num_tokens=self.num_tokens,
                    skip=False,
                )
                for _ in range(num_transformers)
            ]
        )

        self.fc = MLP(
            hidden_size * self.num_tokens,
            int(mlp_ratio * self.num_tokens * hidden_size),
            act_layer=act_layer,
            drop=mlp_drop,
            norm_layer=norm_layer,
        )

        self.out = nn.Linear(self.num_tokens * hidden_size, self.out_dim)

        self.initialize_weights()

    def initialize_weights(self):
        def _init_weights(m):
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)

        self.apply(_init_weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        mask = x[:, self.num_tokens :, 2:3] != 0

        for blk in self.in_blocks:
            x = blk(x, mask=mask)

        x = self.fc(x[:, : self.num_tokens].reshape(B, -1))
        return self.out(x)


class PET_ForceHead_Direct(nn.Module):
    def __init__(
        self,
        output_size,
        hidden_size,
        num_transformers=2,
        num_heads=4,
        mlp_ratio=2,
        norm_layer=DynamicTanh,
        act_layer=nn.LeakyReLU,
        mlp_drop=0.1,
        attn_drop=0.1,
        num_tokens=4,
        num_add=1,
    ):
        super().__init__()
        self.num_tokens = num_tokens
        self.num_add = num_add

        self.in_blocks = nn.ModuleList(
            [
                AttBlock(
                    dim=hidden_size,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    attn_drop=attn_drop,
                    mlp_drop=mlp_drop,
                    act_layer=act_layer,
                    norm_layer=norm_layer,
                    num_tokens=num_tokens,
                    skip=False,
                    use_int=False,
                )
                for _ in range(num_transformers)
            ]
        )

        self.fc = nn.Sequential(
            MLP(
                hidden_size,
                int(mlp_ratio * hidden_size),
                act_layer=act_layer,
                drop=mlp_drop,
            ),
        )

        self.out = nn.Linear(hidden_size, output_size)

        self.initialize_weights()

    def initialize_weights(self):
        def _init_weights(m):
            if isinstance(m, nn.Linear):
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

        self.apply(_init_weights)

    def forward(self, x, feats):
        mask = x[:, :, 2:3] != -1

        for ib, blk in enumerate(self.in_blocks):
            x = blk(x, mask=mask)

        x = self.fc(x[:, self.num_tokens :]) * mask[:, self.num_tokens :]
        return self.out(x) * mask[:, self.num_tokens :]


class PET_body(nn.Module):
    def __init__(
        self,
        input_dim,
        hidden_size,
        num_transformers=2,
        num_transf_local=2,
        num_heads=4,
        mlp_ratio=2,
        norm_layer=DynamicTanh,
        act_layer=nn.GELU,
        mlp_drop=0.1,
        attn_drop=0.1,
        feature_drop=0.0,
        num_tokens=4,
        K=15,
        use_int=True,
        conditional=False,
        cond_dim=3,
        pid=False,
        pid_dim=83,
        add_info=False,
        add_dim=4,
        fine_tune=False,
        LoRARank=64,
        equivar=True,
        gradient_checkpointing=False,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.use_int = use_int
        self.conditional = conditional
        self.pid = pid
        self.add_info = add_info
        self.fine_tune = fine_tune
        self.equivar = equivar
        self.gradient_checkpointing = gradient_checkpointing

        if num_transformers == 8:
            ckpt_path = "pretrained/best_model_pretrain_s.pt"
        elif num_transformers == 12:
            ckpt_path = "pretrained/best_model_pretrain_m.pt"
        elif num_transformers == 28:
            ckpt_path = "pretrained/best_model_pretrain_l.pt"

        if not self.equivar:
            self.embed = InputBlock(
                in_features=3,
                hidden_features=int(mlp_ratio * hidden_size),
                out_features=hidden_size,
                norm_layer=norm_layer,
                act_layer=act_layer,
                use_cond=conditional,
            )
            self.interaction = InteractionBlock(
                hidden_features=hidden_size,
                out_features=num_heads,
                act_layer=act_layer,
                norm_layer=norm_layer,
            )

            self.local_physics = LocalEmbeddingBlock(
                in_features=3,
                hidden_features=mlp_ratio * hidden_size,
                out_features=hidden_size,
                act_layer=act_layer,
                K=K,
                mlp_drop=mlp_drop,
                attn_drop=attn_drop,
                norm_layer=norm_layer,
                num_heads=num_heads,
                physics=True,
                num_transformers=num_transf_local,
                fine_tune=self.fine_tune,
                ckpt_path=ckpt_path,
                LoRARank=LoRARank,
            )
        else:
            self.interaction = InteractionBlock_Equiv(
                hidden_features=hidden_size,
                out_features=num_heads,
                act_layer=act_layer,
                norm_layer=norm_layer,
            )

            self.local_physics = LocalEmbeddingBlock_Equiv(
                in_features=3,
                hidden_features=mlp_ratio * hidden_size,
                out_features=hidden_size,
                act_layer=act_layer,
                K=K,
                mlp_drop=mlp_drop,
                attn_drop=attn_drop,
                norm_layer=norm_layer,
                num_heads=num_heads,
                physics=True,
                num_transformers=num_transf_local,
                fine_tune=self.fine_tune,
                ckpt_path=ckpt_path,
                LoRARank=LoRARank,
            )

        self.num_add = 0
        self.add_embed = nn.Sequential(
            MLP(
                in_features=8,
                hidden_features=int(mlp_ratio * hidden_size),
                out_features=hidden_size,
                norm_layer=norm_layer,
                act_layer=act_layer,
                bias=False,
            ),
            NoScaleDropout(feature_drop),
        )

        self.pid_embed = nn.Sequential(
            nn.Embedding(pid_dim, hidden_size, padding_idx=0),
        )

        self.num_tokens = num_tokens
        self.token = nn.Parameter(1e-3 * torch.ones(1, self.num_tokens, hidden_size))

        self.num_heads = num_heads

        if self.fine_tune and LoRARank != 0:
            self.in_blocks = nn.ModuleList(
                [
                    AttBlockLoRA(
                        dim=hidden_size,
                        num_heads=num_heads,
                        mlp_ratio=mlp_ratio,
                        attn_drop=attn_drop,
                        mlp_drop=mlp_drop,
                        act_layer=act_layer,
                        norm_layer=norm_layer,
                        num_tokens=num_tokens + self.num_add,
                        skip=False,
                        use_int=use_int,
                        block_idx=i,
                        ckpt_path=ckpt_path,
                        lora_rank=LoRARank,
                        lora_rank_mlp=LoRARank // 4,
                    )
                    for i in range(num_transformers)
                ]
            )

            self.embed_align = EmbeddingAlign(
                dim=hidden_size, mlp_hidden=int(mlp_ratio * hidden_size)
            )
        else:
            self.fine_tune = False
            self.in_blocks = nn.ModuleList(
                [
                    AttBlock(
                        dim=hidden_size,
                        num_heads=num_heads,
                        mlp_ratio=mlp_ratio,
                        attn_drop=attn_drop,
                        mlp_drop=mlp_drop,
                        act_layer=act_layer,
                        norm_layer=norm_layer,
                        num_tokens=num_tokens + self.num_add,
                        skip=False,
                        use_int=use_int,
                    )
                    for _ in range(num_transformers)
                ]
            )

        self.norm = norm_layer(hidden_size)

        self.initialize_weights()

    def initialize_weights(self):
        nn.init.trunc_normal_(self.token, mean=0.0, std=0.02, a=-2.0, b=2.0)

        def _init_weights(m):
            if isinstance(m, nn.Linear):
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

        self.apply(_init_weights)

    def forward(self, x, cond=None, pid=None, add_info=None):
        B = x.shape[0]
        mask = x[:, :, 2:3] != 0
        pid_mask = pid != -1

        token = self.token.expand(B, -1, -1)

        pids = self.pid_embed(pid * pid_mask) * mask
        if add_info is not None and self.add_info:
            add_info = self.add_embed(add_info) * mask

        x_int, _ = self.interaction(x, mask, pid=pids, add_info=add_info)

        coord_shift = 999.0 * (~mask).float()
        local_features, neighbors, indices = self.local_physics(
            coord_shift + x, x, mask, pid=pids, add_info=add_info
        )

        if not self.equivar:
            x = self.embed(x, mask)
            x += local_features + pids
        else:
            x = local_features + pids

        if add_info is not None and self.add_info:
            x = x + add_info

        if cond is not None and self.conditional:
            x = torch.cat([self.cond_embed(cond).unsqueeze(1), x], 1)

        x = x * mask
        x = torch.cat([token, x], 1)

        mask = x[:, :, 2:3] != 0

        attn_mask = mask.float() @ mask.float().transpose(-1, -2)
        attn_mask = ~(attn_mask.bool()).repeat_interleave(self.num_heads, dim=0)
        attn_mask = attn_mask.float() * -1e9

        attn_mask[
            :, self.num_tokens + self.num_add :, self.num_tokens + self.num_add :
        ] = (
            x_int
            + attn_mask[
                :,
                self.num_tokens + self.num_add :,
                self.num_tokens + self.num_add :,
            ]
        )
        if self.fine_tune:
            x = self.embed_align(x, mask)

        for ib, blk in enumerate(self.in_blocks):
            if self.training and self.gradient_checkpointing:
                x = grad_checkpoint(blk, x, mask, attn_mask, use_reentrant=False)
            else:
                x = blk(x, mask=mask, attn_mask=attn_mask)

        x = self.norm(x) * mask
        return x, neighbors
