from copy import deepcopy
from functools import lru_cache
from itertools import permutations

import torch
from torch import nn
from torch.nn import functional as F


# ============================================================
# SLOT MATCHING AND UNIFORM LATENT REWARD
# ============================================================

@lru_cache(maxsize=32)
def _permutations(n, device):
    if n > 7:
        raise ValueError("Exact matching requires a small slot set")

    return torch.tensor(
        list(permutations(range(n))),
        device=device,
    )


def align(reference, slots):
    if reference.shape != slots.shape or reference.ndim != 3:
        raise ValueError("Expected tensors of shape (B,S,D)")

    n = reference.shape[1]

    order = _permutations(n, reference.device)

    cost = (
        reference.float()[:, :, None]
        - slots.float()[:, None]
    ).square().sum(-1)

    rows = torch.arange(n, device=reference.device)

    best = cost[:, rows, order].sum(-1).argmin(-1)

    indices = order[best]

    return slots.gather(
        1,
        indices[..., None].expand_as(slots),
    )


def uniform_reward(next_slots, goal_slots, current_slots=None):

    if current_slots is not None:
        next_slots = align(current_slots, next_slots)

    goal_slots = align(next_slots, goal_slots)

    distances = (
        next_slots.float() - goal_slots.float()
    ).square().sum(-1)

    return -distances.mean(-1)


# ============================================================
# SET ATTENTION NETWORK
# ============================================================

def mlp(inp, hidden, out):
    return nn.Sequential(
        nn.Linear(inp, hidden),
        nn.LayerNorm(hidden),
        nn.GELU(),
        nn.Linear(hidden, hidden),
        nn.LayerNorm(hidden),
        nn.GELU(),
        nn.Linear(hidden, out),
    )


class SetEncoder(nn.Module):

    def __init__(self, slot_dim=128, proprio_dim=4):
        super().__init__()

        self.slot = nn.Sequential(
            nn.Linear(3 * slot_dim + 1, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, 128),
            nn.LayerNorm(128),
        )

        self.prop = nn.Sequential(
            nn.Linear(3 * proprio_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, 128),
            nn.LayerNorm(128),
        )

        self.visual_type = nn.Parameter(
            torch.randn(1, 1, 128) * 0.02
        )

        self.proprio_type = nn.Parameter(
            torch.randn(1, 1, 128) * 0.02
        )

        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=128,
                nhead=4,
                dim_feedforward=256,
                dropout=0,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            for _ in range(2)
        ])

        self.norm = nn.LayerNorm(128)

        self.query = nn.Parameter(
            torch.randn(1, 1, 128) * 0.02
        )

        self.pool = nn.MultiheadAttention(
            128, 4, batch_first=True
        )

        self.out = nn.Sequential(
            nn.Linear(384, 256),
            nn.LayerNorm(256),
            nn.GELU(),
        )

    def forward(self, z, goal, p, pg):

        goal = align(z, goal)

        delta = z - goal

        visual = self.slot(
            torch.cat(
                (
                    z,
                    goal,
                    delta,
                    delta.norm(dim=-1, keepdim=True),
                ),
                dim=-1,
            )
        ) + self.visual_type

        proprio = self.prop(
            torch.cat((p, pg, p - pg), dim=-1)
        )[:, None] + self.proprio_type

        tokens = torch.cat((visual, proprio), dim=1)

        for block in self.blocks:
            tokens = block(tokens)

        tokens = self.norm(tokens)

        visual = tokens[:, :-1]
        proprio = tokens[:, -1]

        pooled = self.pool(
            self.query.expand(len(z), -1, -1),
            visual,
            visual,
            need_weights=False,
        )[0][:, 0]

        return self.out(
            torch.cat(
                (pooled, visual.mean(1), proprio),
                dim=-1,
            )
        )


# ============================================================
# ACTOR AND TWIN CRITIC
# ============================================================

class Actor(nn.Module):

    def __init__(
        self,
        slot_dim=128,
        proprio_dim=4,
        action_dim=10,
    ):
        super().__init__()

        self.encoder = SetEncoder(
            slot_dim, proprio_dim
        )

        self.head = mlp(256, 256, action_dim)

        nn.init.uniform_(
            self.head[-1].weight, -0.003, 0.003
        )

        nn.init.zeros_(self.head[-1].bias)

    def forward(self, z, g, p, pg):
        return 5 * torch.tanh(
            self.head(self.encoder(z, g, p, pg))
        )


class Critic(nn.Module):

    def __init__(
        self,
        slot_dim=128,
        proprio_dim=4,
        action_dim=10,
    ):
        super().__init__()

        self.encoder = SetEncoder(
            slot_dim, proprio_dim
        )

        self.q1 = mlp(256 + action_dim, 256, 1)
        self.q2 = mlp(256 + action_dim, 256, 1)

    def forward(self, z, g, p, pg, a):

        x = torch.cat(
            (self.encoder(z, g, p, pg), a),
            dim=-1,
        )

        return (
            self.q1(x).squeeze(-1),
            self.q2(x).squeeze(-1),
        )


def observation(batch, next_state=False):
    return (
        batch["z_next" if next_state else "z_t"],
        batch["z_goal"],
        batch["p_next" if next_state else "p_t"],
        batch["p_goal"],
    )


# ============================================================
# TD3 + BEHAVIOR CLONING
# ============================================================

class TD3BC:

    def __init__(self, dimensions, device, steps):

        self.actor = Actor(*dimensions).to(device)
        self.critic = Critic(*dimensions).to(device)

        self.target_actor = (
            deepcopy(self.actor)
            .eval()
            .requires_grad_(False)
        )

        self.target_critic = (
            deepcopy(self.critic)
            .eval()
            .requires_grad_(False)
        )

        self.actor_opt = torch.optim.AdamW(
            self.actor.parameters(),
            lr=3e-4,
            weight_decay=1e-4,
        )

        self.critic_opt = torch.optim.AdamW(
            self.critic.parameters(),
            lr=3e-4,
            weight_decay=1e-4,
        )

        self.actor_sched = (
            torch.optim.lr_scheduler.CosineAnnealingLR(
                self.actor_opt,
                max(1, steps // 2),
                eta_min=3e-5,
            )
        )

        self.critic_sched = (
            torch.optim.lr_scheduler.CosineAnnealingLR(
                self.critic_opt,
                steps,
                eta_min=3e-5,
            )
        )

    def critic_loss(self, batch, reward):

        with torch.no_grad():

            next_obs = observation(batch, True)

            a = self.target_actor(*next_obs)

            noise = (
                torch.randn_like(a) * 0.2
            ).clamp(-0.5, 0.5)

            a = (a + noise).clamp(-5, 5)

            q1, q2 = self.target_critic(
                *next_obs, a
            )

            target = (
                reward
                + 0.95 * torch.minimum(q1, q2)
            )

        q1, q2 = self.critic(
            *observation(batch),
            batch["a_t"],
        )

        return (
            F.huber_loss(q1, target, delta=10)
            + F.huber_loss(q2, target, delta=10)
        )

    def update(self, batch, imagined, step):

        reward = uniform_reward(
            batch["z_next"],
            batch["z_goal"],
            batch["z_t"],
        )

        loss = self.critic_loss(batch, reward)

        if imagined is not None:
            loss = loss + 0.5 * self.critic_loss(
                imagined,
                imagined["reward"],
            )

        if not torch.isfinite(loss):
            raise FloatingPointError(
                "Non-finite critic loss"
            )

        self.critic_opt.zero_grad(set_to_none=True)

        loss.backward()

        nn.utils.clip_grad_norm_(
            self.critic.parameters(), 10
        )

        self.critic_opt.step()
        self.critic_sched.step()

        metrics = {
            "critic_loss": float(loss.detach()),
            "reward": float(reward.mean()),
        }

        if step % 2 == 0:

            self.critic.requires_grad_(False)

            a = self.actor(*observation(batch))

            q = self.critic(
                *observation(batch), a
            )[0]

            lam = 2.5 / (
                q.detach().abs().mean().clamp_min(1e-6)
            )

            mask = (
                batch["goal_offset"] > 0
            ).float()

            bc = (
                (a - batch["a_t"]).square().mean(-1)
                * mask
            ).sum() / mask.sum().clamp_min(1)

            actor_loss = -lam * q.mean() + bc

            if imagined is not None:

                ai = self.actor(
                    *observation(imagined)
                )

                qi = self.critic(
                    *observation(imagined), ai
                )[0]

                actor_loss -= 0.25 * lam * qi.mean()

            if not torch.isfinite(actor_loss):
                raise FloatingPointError(
                    "Non-finite actor loss"
                )

            self.actor_opt.zero_grad(set_to_none=True)

            actor_loss.backward()

            nn.utils.clip_grad_norm_(
                self.actor.parameters(), 10
            )

            self.actor_opt.step()
            self.actor_sched.step()

            self.critic.requires_grad_(True)

            with torch.no_grad():

                for src, dst in (
                    (self.actor, self.target_actor),
                    (self.critic, self.target_critic),
                ):
                    for p, q in zip(
                        src.parameters(),
                        dst.parameters(),
                    ):
                        q.lerp_(p, 0.005)

            metrics.update(
                actor_loss=float(actor_loss.detach()),
                bc_loss=float(bc.detach()),
            )

        if imagined is not None:
            metrics["imagined_reward"] = float(
                imagined["reward"].mean()
            )

        return metrics


# ============================================================
# C-JEPA LATENT IMAGINATION
# ============================================================

@torch.no_grad()
def imagine(model, actor, batch, horizon=3, max_batch=64):

    good = torch.where(batch["goal_offset"] > 0)[0]
    other = torch.where(batch["goal_offset"] <= 0)[0]

    ids = torch.cat((good, other))[:max_batch]

    b = {k: v[ids] for k, v in batch.items()}

    zh = b["z_hist"]
    ph = b["p_hist"]
    ah = b["a_hist"]

    z = b["z_t"]
    p = b["p_t"]
    g = b["z_goal"]
    pg = b["p_goal"]

    h = torch.cat(
        (
            zh,
            model.proprio_encoder(ph).float().unsqueeze(2),
            model.action_encoder(ah).float().unsqueeze(2),
        ),
        dim=2,
    )

    conv = model.proprio_encoder.patch_embed

    inverse = torch.linalg.pinv(
        conv.weight.detach().float().squeeze(-1)
    ).T

    bias = (
        conv.bias.detach().float()
        if conv.bias is not None
        else 0.0
    )

    output = []

    for _ in range(horizon):

        a = (
            actor(z, g, p, pg)
            + torch.randn_like(ah[:, -1]) * 0.15
        ).clamp(-5, 5)

        ae = model.action_encoder(
            a[:, None]
        ).float()

        h = h.clone()
        h[:, -1, -1] = ae[:, 0]

        with torch.autocast(
            "cuda",
            dtype=torch.float16,
            enabled=h.is_cuda,
        ):
            pred = model.predictor.inference(h)[:, 0].float()

        n = z.shape[1]

        zn = align(z, pred[:, :n])

        pe = pred[:, n:n + 1]

        pn = (
            (pe[:, 0] - bias) @ inverse
        ).clamp(-8, 8)

        output.append({
            "z_t": z,
            "p_t": p,
            "a_t": a,
            "z_goal": g,
            "p_goal": pg,
            "z_next": zn,
            "p_next": pn,
            "reward": uniform_reward(zn, g, z),
        })

        h = torch.cat(
            (
                h[:, 1:],
                torch.cat((zn, pe, ae), 1)[:, None],
            ),
            dim=1,
        )

        z, p = zn, pn

    return {
        k: torch.cat([x[k] for x in output])
        for k in output[0]
    }
