"""Push-T integration following Nam's evaluation pipeline."""

from dataclasses import dataclass

import stable_worldmodel as swm


@dataclass(frozen=True)
class PushTConfig:
    num_envs: int = 4
    image_shape: tuple[int, int] = (224, 224)
    history_size: int = 1
    frame_skip: int = 1
    eval_budget: int = 50


def make_world(config: PushTConfig | None = None):
    """Initialize the vectorized Push-T world."""
    config = config or PushTConfig()

    return swm.World(
        env_name="swm/PushT-v1",
        num_envs=config.num_envs,
        image_shape=config.image_shape,
        render_mode="rgb_array",
        history_size=config.history_size,
        frame_skip=config.frame_skip,
        max_episode_steps=2 * config.eval_budget,
    )
