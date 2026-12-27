import json
from pathlib import Path

import numpy as np
import torch

from torchvision import tv_tensors


class Replay:

    def __init__(
        self,
        slots,
        actions,
        proprio,
        starts,
        lengths,
        stats=None,
    ):

        self.slots = slots
        self.actions = actions
        self.proprio = proprio

        self.starts = np.asarray(starts)
        self.lengths = np.asarray(lengths)

        self.valid = np.concatenate([
            np.column_stack(
                (
                    np.full(n - 15, i),
                    np.arange(10, n - 5),
                )
            )
            for i, n in enumerate(self.lengths)
            if n > 15
        ]).astype(np.int64)

        if stats is None:

            stats = {
                "action_mean": actions.mean(0).tolist(),
                "action_std": actions.std(0).tolist(),
                "proprio_mean": proprio.mean(0).tolist(),
                "proprio_std": proprio.std(0).tolist(),
            }

        self.stats = stats

        self.am = np.asarray(
            stats["action_mean"], dtype=np.float32
        )

        self.astd = np.maximum(
            np.asarray(
                stats["action_std"], dtype=np.float32
            ),
            1e-6,
        )

        self.pm = np.asarray(
            stats["proprio_mean"], dtype=np.float32
        )

        self.pstd = np.maximum(
            np.asarray(
                stats["proprio_std"], dtype=np.float32
            ),
            1e-6,
        )

    @classmethod
    def from_episodes(cls, episodes):

        lengths = np.asarray([
            len(x[0]) for x in episodes
        ])

        starts = np.r_[0, np.cumsum(lengths)[:-1]]

        arrays = [
            np.concatenate([x[i] for x in episodes])
            for i in range(3)
        ]

        return cls(*arrays, starts, lengths)

    @classmethod
    def from_staged(cls, root):

        root = Path(root)
        split = root / "train"

        stats = json.loads(
            (root / "norm_stats.json").read_text()
        )

        arrays = [
            np.load(
                split / f"{name}.npy",
                mmap_mode="r",
            )
            for name in (
                "slots",
                "actions",
                "proprios",
                "ep_starts",
                "ep_lengths",
            )
        ]

        return cls(*arrays, stats=stats)

    def sample(self, size, rng, device):

        ep, t = self.valid[
            rng.integers(len(self.valid), size=size)
        ].T

        start = self.starts[ep]
        length = self.lengths[ep]

        hist = (
            start[:, None]
            + t[:, None]
            + np.array([-10, -5, 0])
        )

        nxt = start + t + 5

        # HER:
        # 80% future goal
        # 10% final goal
        # 10% random episode goal

        u = rng.random(size)

        random_goal = (
            (u >= 0.9) & (len(self.lengths) > 1)
        )

        lo = t + 5
        hi = np.minimum(length - 1, t + 40)

        local = lo + (
            rng.random(size)
            * np.maximum(hi - lo + 1, 1)
        ).astype(int)

        local = np.where(
            u < 0.8,
            np.minimum(local, length - 1),
            length - 1,
        )

        if len(self.lengths) > 1:

            other = rng.integers(
                len(self.lengths) - 1,
                size=size,
            )

            other += other >= ep

            gep = np.where(random_goal, other, ep)

            local = np.where(
                random_goal,
                (
                    rng.random(size)
                    * self.lengths[gep]
                ).astype(int),
                local,
            )

        else:
            gep = ep

        goal = self.starts[gep] + local

        z = np.asarray(
            self.slots[hist], dtype=np.float32
        )

        p = (
            self.proprio[hist] - self.pm
        ) / self.pstd

        a = (
            (
                self.actions[
                    hist[..., None] + np.arange(5)
                ] - self.am
            ) / self.astd
        ).reshape(size, 3, -1)

        values = {
            "z_hist": z,
            "p_hist": p,
            "a_hist": a,
            "z_t": z[:, -1],
            "p_t": p[:, -1],
            "a_t": a[:, -1],
            "z_next": self.slots[nxt],
            "p_next": (
                self.proprio[nxt] - self.pm
            ) / self.pstd,
            "z_goal": self.slots[goal],
            "p_goal": (
                self.proprio[goal] - self.pm
            ) / self.pstd,
            "goal_offset": np.where(
                random_goal, -1, local - t
            ),
        }

        return {
            k: torch.as_tensor(
                v,
                device=device,
                dtype=(
                    torch.long
                    if k == "goal_offset"
                    else torch.float32
                ),
            )
            for k, v in values.items()
        }


@torch.no_grad()
def encode_video(
    model,
    path,
    transform,
    device,
    frames_count,
    chunk_size=8,
):

    from torchcodec.decoders import VideoDecoder

    video = VideoDecoder(str(path), device="cpu")

    n = min(len(video), frames_count)

    previous = None
    parts = []

    for i in range(0, n, chunk_size):

        frames = video[i:min(i + chunk_size, n)]

        images = torch.stack([
            transform(tv_tensors.Image(frame))
            for frame in frames
        ])[None].to(device)

        features = model.encoder(
            images.float()
        )["features"]

        initial = (
            model.initializer(batch_size=1)
            if previous is None
            else previous
        )

        slots = model.slot_attention(
            initial, features
        )["state"]

        previous = slots[:, -1].detach()

        parts.append(
            slots[0].float().cpu().numpy()
        )

    return np.concatenate(parts)


def stage_quick(
    model,
    raw,
    transform,
    device,
    train_ids,
    root,
):

    root = Path(root)

    cache = Path("checkpoints/uniform_slots")
    cache.mkdir(parents=True, exist_ok=True)

    eps = np.asarray(raw["episode_idx"][:])
    steps = np.asarray(raw["step_idx"][:])

    actions = np.asarray(
        raw["action"][:], dtype=np.float32
    )

    proprio = np.asarray(
        raw["proprio"][:], dtype=np.float32
    )

    output = []

    for i, ep in enumerate(train_ids, 1):

        rows = np.flatnonzero(eps == ep)

        rows = rows[np.argsort(steps[rows])]

        if not np.array_equal(
            steps[rows], np.arange(len(rows))
        ):
            raise ValueError(
                f"Non-contiguous steps for episode {ep}"
            )

        file = cache / f"{ep}.npy"

        print(
            f"[SLOTS] {i}/{len(train_ids)} episode={ep}",
            flush=True,
        )

        if file.exists():

            slots = np.load(
                file, allow_pickle=False
            )

        else:

            slots = encode_video(
                model,
                root / "videos" / f"{ep}_pixels.mp4",
                transform,
                device,
                len(rows),
            )

            temporary = file.with_suffix(".tmp.npy")

            np.save(
                temporary, slots,
                allow_pickle=False,
            )

            temporary.replace(file)

        n = min(len(slots), len(rows))

        if n > 15:

            a = np.nan_to_num(
                actions[rows[:n]],
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )

            p = np.nan_to_num(
                proprio[rows[:n]],
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )

            if not np.isfinite(slots[:n]).all():
                raise FloatingPointError(
                    f"Invalid slots for episode {ep}"
                )

            output.append((slots[:n], a, p))

    if not output:
        raise ValueError(
            "No valid training episodes"
        )

    return Replay.from_episodes(output)
