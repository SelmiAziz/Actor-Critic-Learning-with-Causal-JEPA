import numpy as np
import torch

from cjepa_ac.actor_critic.uniform import (
    Actor,
    TD3BC,
    align,
    uniform_reward,
)

from cjepa_ac.actor_critic.replay import Replay


def test_uniform_reward():

    z = torch.tensor([
        [[1., 0.], [3., 0.], [7., 0.], [11., 0.]]
    ])

    shuffled = z[:, [2, 0, 3, 1]]

    assert torch.equal(align(z, shuffled), z)

    assert uniform_reward(z, shuffled).item() == 0

    assert torch.allclose(
        uniform_reward(z + 1, z),
        torch.tensor([-2.]),
    )


def test_actor_permutation_invariance():

    torch.manual_seed(0)

    actor = Actor(8, 4, 10).eval()

    z = torch.randn(2, 4, 8)
    g = torch.randn(2, 4, 8)

    p = torch.randn(2, 4)
    pg = torch.randn(2, 4)

    with torch.no_grad():

        original = actor(z, g, p, pg)

        shuffled = actor(
            z[:, [3, 1, 0, 2]],
            g[:, [1, 3, 2, 0]],
            p,
            pg,
        )

        assert torch.allclose(
            original,
            shuffled,
            atol=1e-5,
        )


def test_replay_and_td3_update():

    rng = np.random.default_rng(1)

    episodes = [
        (
            rng.normal(size=(30, 4, 8)).astype("float32"),
            rng.normal(size=(30, 2)).astype("float32"),
            rng.normal(size=(30, 4)).astype("float32"),
        )
        for _ in range(3)
    ]

    replay = Replay.from_episodes(episodes)

    batch = replay.sample(4, rng, "cpu")

    assert batch["a_hist"].shape == (4, 3, 10)
    assert batch["z_hist"].shape == (4, 3, 4, 8)

    agent = TD3BC((8, 4, 10), "cpu", 2)

    before = agent.actor.head[-1].weight.detach().clone()

    agent.update(batch, None, 1)

    metrics = agent.update(batch, None, 2)

    assert np.isfinite(metrics["actor_loss"])

    assert not torch.equal(
        before,
        agent.actor.head[-1].weight,
    )
