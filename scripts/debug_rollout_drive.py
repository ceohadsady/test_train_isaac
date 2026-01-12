# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Minimal rollout script to sanity-check robot motion (official IsaacLab style)."""

import argparse
import sys

from isaaclab.app import AppLauncher


def _parse_args():
    parser = argparse.ArgumentParser(description="Debug rollout for a Direct RL environment.")
    parser.add_argument("--task", type=str, default="Template-Charee001-Direct-v0", help="Gym task name.")
    parser.add_argument("--num_envs", type=int, default=4, help="Number of envs.")
    parser.add_argument("--steps", type=int, default=200, help="Number of steps to run.")
    parser.add_argument("--zero_actions", action="store_true", default=False, help="Use zero actions (no drive).")

    # IsaacLab app launcher args (includes --headless, --device, etc.)
    AppLauncher.add_app_launcher_args(parser)

    args_cli, hydra_args = parser.parse_known_args()
    # clear out sys.argv for Hydra
    sys.argv = [sys.argv[0]] + hydra_args
    return args_cli


def main():
    args_cli = _parse_args()

    app_launcher = AppLauncher(args_cli)
    simulation_app = app_launcher.app

    import torch
    import gymnasium as gym

    from isaaclab_tasks.utils.hydra import hydra_task_config

    import isaaclab_tasks  # noqa: F401
    import Charee001.tasks  # noqa: F401

    @hydra_task_config(args_cli.task, "")
    def _run(env_cfg, _agent_cfg):
        env_cfg.scene.num_envs = args_cli.num_envs
        if getattr(args_cli, "device", None) is not None:
            env_cfg.sim.device = args_cli.device

        env = gym.make(args_cli.task, cfg=env_cfg)
        env.reset()

        unwrapped = env.unwrapped

        num_envs = env_cfg.scene.num_envs
        device = unwrapped.device

        def _print_stats(tag: str):
            root_z = unwrapped.root_pos[:, 2]
            vx = unwrapped.root_lin_vel[:, 0]
            wz = unwrapped.root_ang_vel[:, 2]
            lw = unwrapped.joint_vel[:, unwrapped._left_wheel_dof_idx[0]]
            rw = unwrapped.joint_vel[:, unwrapped._right_wheel_dof_idx[0]]
            print(
                f"[{tag}] z(min/mean/max)={root_z.min().item():+.4f}/{root_z.mean().item():+.4f}/{root_z.max().item():+.4f} "
                f"vx(mean)={vx.mean().item():+.4f} wz(mean)={wz.mean().item():+.4f} "
                f"wheel_vel(mean)=(L {lw.mean().item():+.4f}, R {rw.mean().item():+.4f})"
            )

        _print_stats("reset")

        for i in range(args_cli.steps):
            if args_cli.zero_actions:
                actions = torch.zeros((num_envs, 2), device=device)
            else:
                # fixed forward drive action with slight noise
                actions = torch.zeros((num_envs, 2), device=device)
                actions[:, 0] = 0.8
                actions[:, 1] = 0.8
                actions += 0.02 * torch.randn_like(actions)
                actions = torch.clamp(actions, -1.0, 1.0)

            _obs, _rew, terminated, truncated, _info = env.step(actions)

            if (i + 1) % 20 == 0:
                term_rate = terminated.float().mean().item() if torch.is_tensor(terminated) else float(terminated)
                trunc_rate = truncated.float().mean().item() if torch.is_tensor(truncated) else float(truncated)
                _print_stats(f"step {i+1:04d} term={term_rate:.2f} trunc={trunc_rate:.2f}")

        env.close()

    _run()
    simulation_app.close()


if __name__ == "__main__":
    main()
