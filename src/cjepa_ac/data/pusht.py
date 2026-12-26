from pathlib import Path

import datasets
import numpy as np
import stable_pretraining as spt
import stable_worldmodel as swm
import torch

from sklearn.preprocessing import StandardScaler
from torchvision.transforms import v2


def prepare_evaluation(cache_dir="checkpoints",
                       seed=0,
                       num_episodes=50,
                       goal_offset=25):

    cache_dir = Path(cache_dir).resolve()
    dataset_path = cache_dir / "pusht_expert_train"

    raw = datasets.load_from_disk(
        str(dataset_path)
    ).with_format("numpy")

    action_scaler = StandardScaler().fit(
        raw["action"][:]
    )

    proprio_scaler = StandardScaler().fit(
        raw["proprio"][:]
    )

    process = {
        "action": action_scaler,
        "proprio": proprio_scaler,
        "goal_proprio": proprio_scaler,
    }

    image_transform = v2.Compose([
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(**spt.data.dataset_stats.ImageNet),
        v2.Resize(196),
        v2.CenterCrop(196),
    ])

    transform = {
        "pixels": image_transform,
        "goal": image_transform,
    }

    episodes = np.asarray(raw["episode_idx"][:])
    steps = np.asarray(raw["step_idx"][:])

    valid = np.zeros(len(raw), dtype=bool)

    video_ids = {
        int(p.name.split("_")[0])
        for p in (dataset_path / "videos").glob("*_pixels.mp4")
        if p.stat().st_size > 0
    }

    if not video_ids:
        raise RuntimeError("Dataset videos not found")

    for episode in np.unique(episodes):
        if episode not in video_ids:
            continue

        mask = episodes == episode
        last_step = steps[mask].max()

        valid |= mask & (steps <= last_step - goal_offset)

    candidates = np.flatnonzero(valid)

    rng = np.random.default_rng(seed)

    selected = candidates[
        rng.choice(
            len(candidates) - 1,
            size=num_episodes,
            replace=False,
        )
    ]

    dataset = swm.data.VideoDataset(
        "pusht_expert_train",
        cache_dir=str(cache_dir),
    )

    return (
        dataset,
        process,
        transform,
        episodes[selected],
        steps[selected],
    )
