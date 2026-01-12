# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors.ray_caster import MultiMeshRayCasterCfg, patterns
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass


@configclass
class Charee001EnvCfg(DirectRLEnvCfg):
    # ค่าพื้นฐานของสภาพแวดล้อม (env)
    decimation = 2
    episode_length_s = 10.0
    # - กำหนดขนาดของ space
    action_space = 2
    # base obs 6 + lidar sectors 3
    observation_space = 9
    state_space = 0

    # การจำลอง (simulation)
    sim: SimulationCfg = SimulationCfg(
        dt=1 / 120,
        render_interval=decimation,
        enable_scene_query_support=True,
        physx=sim_utils.PhysxCfg(
            enable_external_forces_every_iteration=True,
            min_velocity_iteration_count=1,
        ),
    )

    # หุ่นยนต์ (robot)
    robot_cfg: ArticulationCfg = ArticulationCfg(
        prim_path="/World/envs/env_.*/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path="/home/bomload/Desktop/isaacSim/RobotCharee.usd",
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(enabled_self_collisions=False),
            activate_contact_sensors=False,
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            joint_pos={
                "left_wheel_joint": 0.0,
                "right_wheel_joint": 0.0,
                "caster_front_joint": 0.0,
                "caster_front_wheel_joint": 0.0,
            },
            joint_vel={".*": 0.0},
        ),
        actuators={
            "wheels": ImplicitActuatorCfg(
                joint_names_expr=["left_wheel_joint", "right_wheel_joint"],
                effort_limit_sim=80.0,
                # สำหรับการสั่งแบบ velocity target ให้ใช้ damping (velocity drive) และตั้ง stiffness เป็นศูนย์
                stiffness=0.0,
                damping=10.0,
                # ตั้งเพดานความเร็วในตัวแก้สมการ (solver) ให้สอดคล้องกับการ clamp คำสั่ง
                velocity_limit_sim=8.0,
                # เพิ่ม armature เล็กน้อยเพื่อลดอาการสั่น/กระชากของ solver
                armature=0.01,
            ),
            # ข้อต่อ caster ด้านหน้าตั้งให้ไม่ขับ (passive/free) โดยให้กำลังขับเป็นศูนย์
            "casters": ImplicitActuatorCfg(
                joint_names_expr=["caster_front_joint", "caster_front_wheel_joint"],
                effort_limit_sim=0.0,
                stiffness=0.0,
                damping=0.0,
            ),
        },
    )

    # ฉาก (scene)
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=256, env_spacing=4.0, replicate_physics=True)

    # LiDAR (Ray-caster)
    # ใช้ MultiMeshRayCaster ตามตัวอย่างทางการใน IsaacLab (check_multi_mesh_ray_caster.py)
    lidar_max_distance = 5.0
    lidar_num_sectors = 3  # left / center / right
    lidar_cfg: MultiMeshRayCasterCfg = MultiMeshRayCasterCfg(
        prim_path="/World/envs/env_.*/Robot",
        mesh_prim_paths=[
            MultiMeshRayCasterCfg.RaycastTargetCfg(prim_expr="/World/ground", track_mesh_transforms=False, is_shared=True),
            MultiMeshRayCasterCfg.RaycastTargetCfg(
                prim_expr="/World/envs/env_.*/obstacle_.*",
                track_mesh_transforms=True,
            ),
        ],
        offset=MultiMeshRayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 0.20)),
        ray_alignment="yaw",
        max_distance=lidar_max_distance,
        pattern_cfg=patterns.LidarPatternCfg(
            channels=1,
            vertical_fov_range=(0.0, 0.0),
            horizontal_fov_range=(-90.0, 90.0),
            horizontal_res=5.0,
        ),
        debug_vis=False,
    )

    # พารามิเตอร์/สเกลเพิ่มเติม
    # - ข้อต่อที่ควบคุมได้
    left_wheel_dof_name = "left_wheel_joint"
    right_wheel_dof_name = "right_wheel_joint"

    # - action scale (เป้าหมายความเร็วเชิงมุมของล้อ)
    # ตั้งค่าให้ไม่แรงเกินไป เพื่อการขับที่ดูเป็นธรรมชาติขึ้น
    # หมายเหตุ: action 2 มิติ ตีความเป็น (คันเร่ง, เลี้ยว) แล้วแปลงเป็นความเร็วล้อซ้าย/ขวา
    action_scale = 6.0  # [rad/s]
    max_wheel_speed = 8.0  # [rad/s]

    # - สเกลของรางวัล (reward)
    rew_scale_alive = 0.1
    rew_scale_forward_vel = 1.0
    rew_scale_yaw_rate = -0.05
    rew_scale_action_l2 = -0.001
    rew_scale_terminated = -2.0

    # - หลีกสิ่งกีดขวางด้วย LiDAR
    obstacle_dist_threshold = 0.4
    rew_scale_obstacle_forward_close = -0.5
    rew_scale_obstacle_turn_close = 0.3

    # - เงื่อนไขจบ episode (termination)
    # หมายเหตุ: articulation root ของ RobotCharee รายงานค่า z=0.0 ตอนอยู่นิ่ง
    # จึงใช้ค่า threshold ติดลบเล็กน้อยเพื่อไม่ให้จบทุกสเต็ป
    termination_min_z = -0.2