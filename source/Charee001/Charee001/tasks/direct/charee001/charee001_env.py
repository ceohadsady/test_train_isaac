# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch
from collections.abc import Sequence

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.envs import DirectRLEnv
from isaaclab.sensors.ray_caster import MultiMeshRayCaster
from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane
 

from .charee001_env_cfg import Charee001EnvCfg


class Charee001Env(DirectRLEnv):
    cfg: Charee001EnvCfg

    def __init__(self, cfg: Charee001EnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        self._left_wheel_dof_idx, left_names = self.robot.find_joints(self.cfg.left_wheel_dof_name)
        self._right_wheel_dof_idx, right_names = self.robot.find_joints(self.cfg.right_wheel_dof_name)
        if len(self._left_wheel_dof_idx) != 1 or len(self._right_wheel_dof_idx) != 1:
            raise ValueError(
                "Failed to uniquely resolve wheel joints. "
                f"left={left_names} ({self._left_wheel_dof_idx}), right={right_names} ({self._right_wheel_dof_idx})."
            )

        self.joint_pos = self.robot.data.joint_pos
        self.joint_vel = self.robot.data.joint_vel
        self.root_pos = self.robot.data.root_pos_w
        self.root_lin_vel = self.robot.data.root_lin_vel_w
        self.root_ang_vel = self.robot.data.root_ang_vel_w

    def _setup_scene(self):
        self.robot = Articulation(self.cfg.robot_cfg)
        # เพิ่มพื้น (ground plane)
        spawn_ground_plane(prim_path="/World/ground", cfg=GroundPlaneCfg())

        # เพิ่มสิ่งกีดขวาง (obstacles) ใต้ env_0 เพื่อให้ถูก clone ไปทุก environment
        # ใช้ primitive shape ของ IsaacLab (CuboidCfg) + CollisionPropertiesCfg (static collider)
        obstacle_cfg = sim_utils.CuboidCfg(
            size=(0.5, 0.5, 0.5),
            collision_props=sim_utils.CollisionPropertiesCfg(),
        )
        obstacle_cfg.func("/World/envs/env_0/obstacle_0", obstacle_cfg, translation=(1.5, 0.0, 0.25))
        obstacle_cfg.func("/World/envs/env_0/obstacle_1", obstacle_cfg, translation=(3.0, 0.8, 0.25))

        # โคลนสภาพแวดล้อมและทำซ้ำ (replicate) สำหรับหลาย env
        self.scene.clone_environments(copy_from_source=False)
        # สำหรับการจำลองบน CPU ต้องกรองการชน (collision) แบบชัดเจน
        if self.device == "cpu":
            self.scene.filter_collisions(global_prim_paths=[])
        # เพิ่ม articulation เข้าไปใน scene
        self.scene.articulations["robot"] = self.robot

        # เพิ่ม LiDAR (MultiMeshRayCaster) เข้าไปใน scene
        self.lidar = MultiMeshRayCaster(self.cfg.lidar_cfg)
        self.scene.sensors["lidar"] = self.lidar
        # เพิ่มแสง
        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self.actions = actions.clone()

    def _apply_action(self) -> None:
        # แอ็กชันจาก policy อยู่ในช่วง [-1, 1] ตีความเป็น:
        #   actions[:, 0] -> คันเร่ง (เดินหน้า/ถอยหลัง)
        #   actions[:, 1] -> เลี้ยว (yaw)
        # จากนั้นแปลงเป็นคำสั่งล้อแบบ differential drive
        throttle = self.actions[:, 0:1]
        steering = self.actions[:, 1:2]

        # การผสม (mixing) แบบรถยนต์สำหรับ differential drive:
        # - ถ้าคันเร่งเป็นบวก (throttle > 0) ให้ล้อทั้งสองข้างไม่ติดลบ (>= 0)
        # - ถ้าคันเร่งเป็นลบ (throttle < 0) ให้ล้อทั้งสองข้างไม่เป็นบวก (<= 0)
        # ช่วยหลีกเลี่ยงการสั่งให้ล้อข้างหนึ่งหมุนย้อนตอนเลี้ยว ซึ่งดูไม่เป็นธรรมชาติ
        steering = torch.clamp(steering, min=-1.0, max=1.0)
        left_cmd = throttle * (1.0 - steering)
        right_cmd = throttle * (1.0 + steering)
        left_cmd = torch.clamp(left_cmd, min=-1.0, max=1.0)
        right_cmd = torch.clamp(right_cmd, min=-1.0, max=1.0)

        wheel_cmd = torch.cat((left_cmd, right_cmd), dim=-1)

        # แปลงคำสั่งล้อที่ถูก normalize ไปเป็นค่าเป้าหมายความเร็วเชิงมุมของล้อ
        wheel_speed_targets = torch.clamp(
            wheel_cmd * self.cfg.action_scale,
            min=-self.cfg.max_wheel_speed,
            max=self.cfg.max_wheel_speed,
        )

        # รูปร่างเทนเซอร์: (num_envs, 2) -> (num_envs, 1) สำหรับแต่ละล้อ
        self.robot.set_joint_velocity_target(wheel_speed_targets[:, 0:1], joint_ids=self._left_wheel_dof_idx)
        self.robot.set_joint_velocity_target(wheel_speed_targets[:, 1:2], joint_ids=self._right_wheel_dof_idx)

    def _get_observations(self) -> dict:
        # สังเกตการณ์ (กรอบโลก / world frame): [z, v_x, v_y, w_z, vel_l, vel_r]
        base_obs = torch.cat(
            (
                self.root_pos[:, 2:3],
                self.root_lin_vel[:, 0:2],
                self.root_ang_vel[:, 2:3],
                self.joint_vel[:, self._left_wheel_dof_idx[0]].unsqueeze(dim=1),
                self.joint_vel[:, self._right_wheel_dof_idx[0]].unsqueeze(dim=1),
            ),
            dim=-1,
        )

        # LiDAR: คำนวณระยะจาก ray hit positions (miss = inf) แล้วสรุปเป็น 3 โซน (ซ้าย/กลาง/ขวา)
        lidar_data = self.lidar.data
        ray_hits_w = lidar_data.ray_hits_w  # (N, B, 3)
        sensor_pos_w = lidar_data.pos_w.unsqueeze(1)  # (N, 1, 3)
        ray_dist = torch.linalg.norm(ray_hits_w - sensor_pos_w, dim=-1)  # (N, B)
        ray_dist = torch.nan_to_num(ray_dist, nan=float("inf"))
        ray_dist = torch.clamp(ray_dist, max=self.cfg.lidar_max_distance)

        num_rays = ray_dist.shape[1]
        third = max(1, num_rays // 3)
        left_min = torch.min(ray_dist[:, :third], dim=1).values
        center_min = torch.min(ray_dist[:, third : 2 * third], dim=1).values
        right_min = torch.min(ray_dist[:, 2 * third :], dim=1).values
        lidar_obs = torch.stack((left_min, center_min, right_min), dim=-1)

        obs = torch.cat((base_obs, lidar_obs), dim=-1)
        observations = {"policy": obs}
        return observations

    def _get_rewards(self) -> torch.Tensor:
        # re-compute sector mins (same logic as obs) for reward shaping
        lidar_data = self.lidar.data
        ray_hits_w = lidar_data.ray_hits_w
        sensor_pos_w = lidar_data.pos_w.unsqueeze(1)
        ray_dist = torch.linalg.norm(ray_hits_w - sensor_pos_w, dim=-1)
        ray_dist = torch.nan_to_num(ray_dist, nan=float("inf"))
        ray_dist = torch.clamp(ray_dist, max=self.cfg.lidar_max_distance)
        num_rays = ray_dist.shape[1]
        third = max(1, num_rays // 3)
        left_min = torch.min(ray_dist[:, :third], dim=1).values
        center_min = torch.min(ray_dist[:, third : 2 * third], dim=1).values
        right_min = torch.min(ray_dist[:, 2 * third :], dim=1).values

        total_reward = compute_rewards(
            self.cfg.rew_scale_alive,
            self.cfg.rew_scale_forward_vel,
            self.cfg.rew_scale_yaw_rate,
            self.cfg.rew_scale_action_l2,
            self.cfg.rew_scale_terminated,
            self.cfg.obstacle_dist_threshold,
            self.cfg.rew_scale_obstacle_forward_close,
            self.cfg.rew_scale_obstacle_turn_close,
            self.root_lin_vel[:, 0],
            self.root_ang_vel[:, 2],
            self.actions,
            left_min,
            center_min,
            right_min,
            self.reset_terminated,
        )
        return total_reward

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        self.joint_pos = self.robot.data.joint_pos
        self.joint_vel = self.robot.data.joint_vel
        self.root_pos = self.robot.data.root_pos_w
        self.root_lin_vel = self.robot.data.root_lin_vel_w
        self.root_ang_vel = self.robot.data.root_ang_vel_w

        time_out = self.episode_length_buf >= self.max_episode_length - 1
        fell = self.root_pos[:, 2] < self.cfg.termination_min_z
        return fell, time_out

    def _reset_idx(self, env_ids: Sequence[int] | None):
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES
        super()._reset_idx(env_ids)

        joint_pos = self.robot.data.default_joint_pos[env_ids]
        joint_vel = self.robot.data.default_joint_vel[env_ids]

        default_root_state = self.robot.data.default_root_state[env_ids]
        default_root_state[:, :3] += self.scene.env_origins[env_ids]

        self.joint_pos[env_ids] = joint_pos
        self.joint_vel[env_ids] = joint_vel

        self.robot.write_root_pose_to_sim(default_root_state[:, :7], env_ids)
        self.robot.write_root_velocity_to_sim(default_root_state[:, 7:], env_ids)
        self.robot.write_joint_state_to_sim(joint_pos, joint_vel, None, env_ids)


@torch.jit.script
def compute_rewards(
    rew_scale_alive: float,
    rew_scale_forward_vel: float,
    rew_scale_yaw_rate: float,
    rew_scale_action_l2: float,
    rew_scale_terminated: float,
    obstacle_dist_threshold: float,
    rew_scale_obstacle_forward_close: float,
    rew_scale_obstacle_turn_close: float,
    forward_vel: torch.Tensor,
    yaw_rate: torch.Tensor,
    actions: torch.Tensor,
    lidar_left_min: torch.Tensor,
    lidar_center_min: torch.Tensor,
    lidar_right_min: torch.Tensor,
    reset_terminated: torch.Tensor,
):
    rew_alive = rew_scale_alive * (1.0 - reset_terminated.float())
    rew_termination = rew_scale_terminated * reset_terminated.float()

    rew_forward = rew_scale_forward_vel * forward_vel
    rew_yaw = rew_scale_yaw_rate * torch.abs(yaw_rate)
    rew_action = rew_scale_action_l2 * torch.sum(torch.square(actions), dim=-1)

    # Obstacle avoidance shaping:
    # - ถ้าใกล้สิ่งกีดขวาง (< threshold) ให้ลดการเดินหน้าตรง และให้รางวัลกับการเลี้ยวหนีด้านที่ใกล้กว่า
    throttle = actions[:, 0]
    steering = actions[:, 1]

    min_dist = torch.minimum(torch.minimum(lidar_left_min, lidar_center_min), lidar_right_min)
    close = min_dist < obstacle_dist_threshold

    # obstacle on left -> steer right (negative), obstacle on right -> steer left (positive)
    prefer_sign = torch.where(lidar_left_min < lidar_right_min, -1.0, 1.0)
    turn_score = torch.clamp(prefer_sign * steering, min=0.0, max=1.0)
    rew_turn_close = rew_scale_obstacle_turn_close * close.float() * turn_score

    forward_close = torch.clamp(throttle, min=0.0, max=1.0)
    rew_forward_close = rew_scale_obstacle_forward_close * close.float() * forward_close

    total_reward = rew_alive + rew_termination + rew_forward + rew_yaw + rew_action + rew_turn_close + rew_forward_close
    return total_reward