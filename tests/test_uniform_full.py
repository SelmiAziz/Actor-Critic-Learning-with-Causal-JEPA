import json
from pathlib import Path

import torch

from cjepa_ac.actor_critic.full import (
    FullActor,
    FullCritic,
    FullAgent,
)


def test_full_actor():

    actor = FullActor().eval()

    z = torch.randn(4, 4, 128)

    goal = torch.randn(4, 4, 128)

    p = torch.randn(4, 4)

    pg = torch.randn(4, 4)

    with torch.no_grad():

        action = actor(z, goal, p, pg)

        shuffled = actor(
            z[:, [3, 1, 0, 2]],
            goal[:, [1, 3, 2, 0]],
            p,
            pg,
        )

    assert action.shape == (4, 10)

    assert torch.all(action.abs() <= 5)

    assert torch.allclose(
        action, shuffled, atol=1e-5
    )


def test_full_critic():

    critic = FullCritic()

    q1, q2 = critic(
        torch.randn(4, 4, 128),
        torch.randn(4, 4, 128),
        torch.randn(4, 4),
        torch.randn(4, 4),
        torch.randn(4, 10),
    )

    assert q1.shape == (4,)
    assert q2.shape == (4,)


def test_full_agent_updates():

    cfg = json.loads(
        Path("configs/uniform_full.json").read_text()
    )

    agent = FullAgent("cpu", cfg)

    b = {
        "z_t": torch.randn(4, 4, 128),
        "z_next": torch.randn(4, 4, 128),
        "z_goal": torch.randn(4, 4, 128),
        "p_t": torch.randn(4, 4),
        "p_next": torch.randn(4, 4),
        "p_goal": torch.randn(4, 4),
        "a_t": torch.randn(4, 10),
        "goal_offset": torch.ones(4),
    }

    agent.update(b, None, 1)

    result = agent.update(b, None, 2)

    assert "actor_loss" in result

    state = agent.state_dict()

    restored = FullAgent("cpu", cfg)

    restored.load_state_dict(state)

    for a, b in zip(
        agent.actor.parameters(),
        restored.actor.parameters(),
    ):
        assert torch.equal(a, b)
