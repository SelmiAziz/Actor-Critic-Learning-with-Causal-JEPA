"""Tests for the Push-T world configuration."""

from unittest.mock import patch

from cjepa_ac.envs import PushTConfig, make_world


def test_default_config():
    config = PushTConfig()

    assert config.num_envs == 4
    assert config.image_shape == (224, 224)
    assert config.history_size == 1
    assert config.frame_skip == 1
    assert config.eval_budget == 50


@patch("cjepa_ac.envs.pusht.swm.World")
def test_make_world(world):
    make_world()

    world.assert_called_once_with(
        env_name="swm/PushT-v1",
        num_envs=4,
        image_shape=(224, 224),
        render_mode="rgb_array",
        history_size=1,
        frame_skip=1,
        max_episode_steps=100,
    )


@patch("cjepa_ac.envs.pusht.swm.World")
def test_custom_config(world):
    make_world(PushTConfig(num_envs=1, eval_budget=25))

    assert world.call_args.kwargs["num_envs"] == 1
    assert world.call_args.kwargs["max_episode_steps"] == 50
