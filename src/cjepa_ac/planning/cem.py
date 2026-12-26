"""Cross-Entropy Method planning with Causal-JEPA."""

from dataclasses import dataclass

import stable_worldmodel as swm


@dataclass(frozen=True)
class CEMConfig:
    horizon: int = 5
    receding_horizon: int = 5
    action_block: int = 5
    num_samples: int = 300
    iterations: int = 30
    topk: int = 30
    var_scale: float = 1.0
    seed: int = 0


def make_cem_solver(model, config, device):
    """Create the original Stable World Model CEM solver."""

    return swm.solver.CEMSolver(
        model=model,
        batch_size=1,
        num_samples=config.num_samples,
        var_scale=config.var_scale,
        n_steps=config.iterations,
        topk=config.topk,
        device=device,
        seed=config.seed,
    )


def make_cem_policy(model, config, device, process, transform):
    """Create the goal-conditioned world model policy."""

    plan_config = swm.PlanConfig(
        horizon=config.horizon,
        receding_horizon=config.receding_horizon,
        action_block=config.action_block,
    )

    solver = make_cem_solver(model, config, device)

    return swm.policy.WorldModelPolicy(
        solver=solver,
        config=plan_config,
        process=process,
        transform=transform,
    )
