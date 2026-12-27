import time
from copy import deepcopy

import numpy as np
import torch

from shapely.geometry import Polygon
from shapely.ops import unary_union
from shapely.affinity import rotate, translate


def compute_coverage(env):
    block = env.block
    goal = env.goal_state

    polygons = [
        Polygon([
            tuple(block.local_to_world(v))
            for v in shape.get_vertices()
        ])
        for shape in block.shapes
        if hasattr(shape, "get_vertices")
    ]

    current = unary_union(polygons)

    target = rotate(
        current,
        float(goal[4]) - float(block.angle),
        origin=tuple(block.position),
        use_radians=True,
    )

    target = translate(
        target,
        xoff=float(goal[2]) - block.position.x,
        yoff=float(goal[3]) - block.position.y,
    )

    if target.area == 0:
        return 0.0

    return float(np.clip(
        100 * current.intersection(target).area / target.area,
        0, 100,
    ))


class MeasuredPolicy:

    def __init__(self, policy, device):
        self.policy = policy
        self.device = torch.device(device)
        self.latencies = []
        self.decisions = []

    def __getattr__(self, name):
        return getattr(self.policy, name)

    def set_env(self, env):
        self.env = env
        self.policy.set_env(env)

    def reset_batch(self):
        buffer = getattr(self.policy, "_action_buffer", None)

        if buffer is not None:
            buffer.clear()

        if hasattr(self.policy, "_next_init"):
            self.policy._next_init = None

        if callable(getattr(self.policy, "reset", None)):
            self.policy.reset()

        model = getattr(self.policy, 'model', None)
        if model is None:
            model = getattr(getattr(self.policy, 'solver', None), 'model', None)
        if model is None:
            return

        for name in ("_init_cached_info", "_goal_cached_info"):
            if hasattr(model, name):
                delattr(model, name)

    def sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def get_action(self, *args, **kwargs):
        buffer = getattr(self.policy, "_action_buffer", None)
        decision = buffer is None or len(buffer) == 0

        if decision:
            print("Policy inference...", flush=True)

        self.sync()
        start = time.perf_counter()

        actions = self.policy.get_action(*args, **kwargs)

        self.sync()
        elapsed = (time.perf_counter() - start) * 1000

        self.latencies.append(elapsed)

        if decision:
            self.decisions.append(elapsed)
            print(f"Inference completed: {elapsed:.1f} ms",
                  flush=True)

        return actions


def prepare_batch(dataset, episodes, starts, offset):
    chunks = dataset.load_chunk(
        np.asarray(episodes),
        np.asarray(starts),
        np.asarray(starts) + offset,
    )

    initial = {}
    goals = {}

    for column in dataset.dataset.column_names:
        if column.startswith("goal"):
            continue

        values = []

        for chunk in chunks:
            value = chunk[column]

            if isinstance(value, torch.Tensor):
                if column.startswith("pixels") and value.ndim == 4:
                    value = value.permute(0, 2, 3, 1)
                value = value.detach().cpu().numpy()

            values.append(value)

        initial[column] = np.stack([v[0] for v in values])

        goal_key = (
            "goal" if column == "pixels"
            else f"goal_{column}"
        )

        goals[goal_key] = np.stack([v[-1] for v in values])

    return initial, goals


def update_infos(world, values):
    for key, value in values.items():
        if key not in world.infos:
            continue

        target = world.infos[key]
        value = np.asarray(value)

        if hasattr(target, "shape") and value.shape != target.shape:
            value = np.broadcast_to(
                value[:, None, ...], target.shape
            )

        world.infos[key] = value.copy()


def evaluate(world, policy, dataset, episodes, starts,
             device, budget=50, offset=25):

    measured = MeasuredPolicy(policy, device)
    world.set_policy(measured)

    n_envs = world.num_envs

    successes = []
    solved_steps = []
    coverage_history = []
    reward_history = []

    begin = time.perf_counter()

    for index in range(0, len(episodes), n_envs):

        ep = np.asarray(episodes[index:index + n_envs])
        st = np.asarray(starts[index:index + n_envs])

        count = len(ep)
        padding = n_envs - count

        ep = np.pad(ep, (0, padding), mode="edge")
        st = np.pad(st, (0, padding), mode="edge")

        initial, goals = prepare_batch(
            dataset, ep, st, offset
        )

        seeds = initial.get("seed")

        variations = [
            key.removeprefix("variation.")
            for key in initial
            if key.startswith("variation.")
        ]

        world.reset(
            seed=None if seeds is None else seeds.tolist(),
            options={"variations": variations or None},
        )

        vector = world.envs.unwrapped
        envs = [env.unwrapped for env in vector.envs]

        for i, env in enumerate(envs):
            env._set_state(deepcopy(initial["state"][i]))
            env._set_goal_state(deepcopy(goals["goal_state"][i]))

        update_infos(world, initial)
        update_infos(world, goals)

        measured.reset_batch()

        first_success = [None] * count
        cov = np.zeros((count, budget))
        rew = np.zeros((count, budget))

        for step in range(budget):
            update_infos(world, goals)
            world.step()

            if hasattr(vector, "_autoreset_envs"):
                vector._autoreset_envs = np.zeros_like(
                    vector._autoreset_envs
                )

            for i in range(count):
                cov[i, step] = compute_coverage(envs[i])
                rew[i, step] = float(world.rewards[i])

                if world.terminateds[i] and first_success[i] is None:
                    first_success[i] = step + 1

            print(
                f"Step {step + 1}/{budget} | "
                f"Coverage: {cov[:, step].mean():.2f}%",
                flush=True,
            )

        successes.extend(s is not None for s in first_success)
        solved_steps.extend(first_success)
        coverage_history.extend(cov.tolist())
        reward_history.extend(rew.tolist())

    coverage = np.asarray(coverage_history)
    rewards = np.asarray(reward_history)

    solved = [s for s in solved_steps if s is not None]

    return {
        "num_episodes": len(episodes),
        "episodes_idx": np.asarray(episodes).tolist(),
        "start_steps": np.asarray(starts).tolist(),
        "eval_budget": budget,
        "goal_offset_steps": offset,
        "success_rate": 100 * float(np.mean(successes)),
        "episode_successes": successes,
        "coverage_pct": {
            "final_mean": float(coverage[:, -1].mean()),
            "max_mean": float(coverage.max(axis=1).mean()),
            "final_per_episode": coverage[:, -1].tolist(),
            "max_per_episode": coverage.max(axis=1).tolist(),
        },
        "steps_to_success": {
            "mean_solved": float(np.mean(solved)) if solved else None,
            "num_solved": len(solved),
            "per_episode": solved_steps,
        },
        "inference_time_ms": {
            "per_env_step_ms": float(
                np.mean(measured.latencies) / n_envs
            ),
            "per_decision_ms_mean": float(
                np.mean(measured.decisions)
            ) if measured.decisions else None,
            "num_decisions": len(measured.decisions),
            "total_eval_wall_time_sec": time.perf_counter() - begin,
        },
        "returned_reward_history": {
            "env_reward_mean_curve": rewards.mean(axis=0).tolist(),
            "coverage_pct_mean_curve": coverage.mean(axis=0).tolist(),
            "env_return_mean": float(rewards.sum(axis=1).mean()),
            "env_return_per_episode": rewards.sum(axis=1).tolist(),
        },
    }
