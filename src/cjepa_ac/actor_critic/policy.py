from collections import deque

import numpy as np
import torch

from torchvision import tv_tensors


class UniformPolicy:

    type = "actor_critic"

    def __init__(
        self,
        model,
        actor,
        stats,
        transform,
        device,
    ):

        self.model = model
        self.actor = actor.eval()

        self.stats = stats
        self.transform = transform

        self.device = torch.device(device)

        self.env = None
        self._action_buffer = deque()

        self.pm = torch.tensor(
            stats["proprio_mean"],
            device=device,
            dtype=torch.float32,
        )

        self.ps = torch.tensor(
            stats["proprio_std"],
            device=device,
            dtype=torch.float32,
        ).clamp_min(1e-6)

        self.am = np.asarray(
            stats["action_mean"], dtype=np.float32
        )

        self.astd = np.maximum(
            np.asarray(
                stats["action_std"],
                dtype=np.float32,
            ),
            1e-6,
        )

        self.reset()

    def set_env(self, env):
        self.env = env

    def set_seed(self, seed):
        self.seed = seed

    def reset(self):

        self._action_buffer.clear()

        self.previous = None
        self.goal = None
        self.goal_proprio = None

    def encode(self, obs, previous):

        x = (
            obs if torch.is_tensor(obs)
            else torch.as_tensor(np.asarray(obs))
        )

        if x.ndim == 5:
            x = x[:, -1]

        if (
            x.shape[-1] in (1, 3, 4)
            and x.shape[1] not in (1, 3, 4)
        ):
            x = x.permute(0, 3, 1, 2)

        frames = torch.stack([
            self.transform(tv_tensors.Image(i))
            for i in x
        ])[:, None].to(self.device)

        features = self.model.encoder(
            frames.float()
        )["features"]

        if previous is None:
            previous = self.model.initializer(
                batch_size=len(frames)
            )

        return self.model.slot_attention(
            previous, features
        )["state"][:, -1].float()

    def normalize_proprio(self, p):

        p = torch.as_tensor(
            p,
            device=self.device,
            dtype=torch.float32,
        )

        if p.ndim >= 3:
            p = p[:, -1]

        return (p - self.pm) / self.ps

    @torch.no_grad()
    def get_action(self, info, **kwargs):

        # Only sensory observations are used.

        z = self.encode(
            info["pixels"], self.previous
        )

        self.previous = z.detach()

        if self.goal is None:

            self.goal = self.encode(
                info["goal"], self.previous
            ).detach()

            self.goal_proprio = (
                self.normalize_proprio(
                    info["goal_proprio"]
                )
            )

        p = self.normalize_proprio(
            info["proprio"]
        )

        chunk = self.actor(
            z, self.goal, p, self.goal_proprio
        ).cpu().numpy().reshape(len(z), 5, -1)

        # Execute one action, then recompute the policy.

        action = (
            chunk[:, 0] * self.astd + self.am
        ).astype(np.float32)

        if self.env is not None:
            return action.reshape(
                self.env.action_space.shape
            )

        return action
