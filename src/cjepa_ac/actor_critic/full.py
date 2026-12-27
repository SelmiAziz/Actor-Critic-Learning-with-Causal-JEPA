from copy import deepcopy

import torch

from torch import nn

from .uniform import TD3BC, align, mlp


class AttentionBlock(nn.Module):

    def __init__(self):
        super().__init__()

        self.norm1 = nn.LayerNorm(128)

        self.attention = nn.MultiheadAttention(
            128, 4, dropout=0.0, batch_first=True
        )

        self.norm2 = nn.LayerNorm(128)

        self.ffn = nn.Sequential(
            nn.Linear(128, 256),
            nn.GELU(),
            nn.Linear(256, 128),
        )

    def forward(self, x):

        h = self.norm1(x)

        h = self.attention(
            h, h, h, need_weights=False
        )[0]

        x = x + h

        return x + self.ffn(self.norm2(x))


class FullSetEncoder(nn.Module):

    def __init__(self):
        super().__init__()

        self.slot_mlp = nn.Sequential(
            nn.Linear(385, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, 128),
            nn.LayerNorm(128),
        )

        self.proprio_mlp = nn.Sequential(
            nn.Linear(12, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, 128),
            nn.LayerNorm(128),
        )

        self.visual_type = nn.Parameter(
            torch.zeros(1, 1, 128)
        )

        self.proprio_type = nn.Parameter(
            torch.zeros(1, 1, 128)
        )

        nn.init.normal_(self.visual_type, std=0.02)
        nn.init.normal_(self.proprio_type, std=0.02)

        self.blocks = nn.ModuleList([
            AttentionBlock(),
            AttentionBlock(),
        ])

        self.norm = nn.LayerNorm(128)

        self.query = nn.Parameter(
            torch.zeros(1, 1, 128)
        )

        nn.init.normal_(self.query, std=0.02)

        self.pool = nn.MultiheadAttention(
            128, 4, dropout=0.0, batch_first=True
        )

        self.readout = nn.Sequential(
            nn.Linear(384, 256),
            nn.LayerNorm(256),
            nn.GELU(),
        )

    def forward(self, z, goal, p, pg):

        z = z.float()
        goal = align(z, goal.float())

        d = z - goal

        visual = self.slot_mlp(torch.cat([
            z,
            goal,
            d,
            torch.linalg.vector_norm(
                d, dim=-1, keepdim=True
            ),
        ], dim=-1)) + self.visual_type

        prop = self.proprio_mlp(
            torch.cat([p, pg, p - pg], dim=-1)
        )[:, None] + self.proprio_type

        tokens = torch.cat(
            [visual, prop], dim=1
        )

        for block in self.blocks:
            tokens = block(tokens)

        tokens = self.norm(tokens)

        visual = tokens[:, :-1]
        prop = tokens[:, -1]

        pooled = self.pool(
            self.query.expand(z.shape[0], -1, -1),
            visual,
            visual,
            need_weights=False,
        )[0][:, 0]

        return self.readout(
            torch.cat([
                pooled,
                visual.mean(dim=1),
                prop,
            ], dim=-1)
        )


class FullActor(nn.Module):

    def __init__(self):
        super().__init__()

        self.encoder = FullSetEncoder()

        self.head = mlp(256, 256, 10)

        nn.init.uniform_(
            self.head[-1].weight, -0.003, 0.003
        )

        nn.init.zeros_(self.head[-1].bias)

    def forward(self, z, g, p, pg):
        return 5.0 * torch.tanh(
            self.head(self.encoder(z, g, p, pg))
        )


class FullCritic(nn.Module):

    def __init__(self):
        super().__init__()

        self.encoder = FullSetEncoder()

        self.q1 = mlp(266, 256, 1)
        self.q2 = mlp(266, 256, 1)

    def forward(self, z, g, p, pg, a):

        h = torch.cat([
            self.encoder(z, g, p, pg),
            a.float(),
        ], dim=-1)

        return (
            self.q1(h).squeeze(-1),
            self.q2(h).squeeze(-1),
        )


class FullAgent(TD3BC):

    def __init__(self, device, config):

        self.actor = FullActor().to(device)

        self.target_actor = (
            deepcopy(self.actor)
            .eval()
            .requires_grad_(False)
        )

        self.critic = FullCritic().to(device)

        self.target_critic = (
            deepcopy(self.critic)
            .eval()
            .requires_grad_(False)
        )

        self.actor_opt = torch.optim.AdamW(
            self.actor.parameters(),
            lr=config["actor_lr"],
            weight_decay=1e-4,
        )

        self.critic_opt = torch.optim.AdamW(
            self.critic.parameters(),
            lr=config["critic_lr"],
            weight_decay=1e-4,
        )

        self.actor_sched = (
            torch.optim.lr_scheduler.CosineAnnealingLR(
                self.actor_opt,
                T_max=config["total_steps"] // 2,
                eta_min=config["min_lr"],
            )
        )

        self.critic_sched = (
            torch.optim.lr_scheduler.CosineAnnealingLR(
                self.critic_opt,
                T_max=config["total_steps"],
                eta_min=config["min_lr"],
            )
        )

    def state_dict(self):

        names = (
            "actor",
            "critic",
            "target_actor",
            "target_critic",
            "actor_opt",
            "critic_opt",
            "actor_sched",
            "critic_sched",
        )

        return {
            name: getattr(self, name).state_dict()
            for name in names
        }

    def load_state_dict(self, state):

        for name, value in state.items():
            getattr(self, name).load_state_dict(value)
