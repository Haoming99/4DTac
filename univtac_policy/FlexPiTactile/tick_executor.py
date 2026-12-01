"""Demo-paced slot executor shared by UniVTac plug-ins (copied verbatim from
univtac_policy/N0TWAM/deploy_policy.py @53ec30f, so both adapters execute
identically; unify into one module when N0TWAM is next touched).

UniVTac's own `delta_ee` runs one full cuRobo plan per action and executes it to
convergence (~31-35 physics ticks). The demos were recorded at one HDF5 frame per
2 ticks; replaying them through full-plan fails lift_can / lift_bottle /
put_bottle_in_shelf (0/4 vs 6/6 at 2 ticks). A FlexPi action is one HDF5 frame
(converter: action[t] = pose[t+1] - pose[t] at 20 fps, no stride) -> 2 ticks.
"""
from pathlib import Path

import numpy as np

GRIPPER_STEP = 0.0005          # m per tick, UniVTac's plan_gripper rate


class TickExecutor:
    """Execute one slot the way UniVTac's expert trajectories were executed.

    The expert moves the arm by writing each planned joint position directly
    (`set_arm(..., force=True)`, see BaseTask.take_dense_action) once per tick,
    and the HDF5 keeps every 2nd tick. So a slot target is reached by solving IK
    for it (seeded at the current joints, no world collision: this is tracking,
    not planning) and writing joints linearly interpolated to the solution over
    `ticks` ticks. The gripper moves toward its target at UniVTac's own
    plan_gripper rate (0.5 mm/tick).
    """

    def __init__(self, task, ticks):
        import yaml
        from curobo.types.base import TensorDeviceType
        from curobo.wrap.reacher.ik_solver import IKSolver, IKSolverConfig
        self.task, self.ticks = task, int(ticks)
        rm = task._robot_manager
        pl = rm.planner
        yml = yaml.safe_load(open(pl.cfg.yaml_path))
        root = Path(pl.cfg.yaml_path).parent
        kin = yml["robot_cfg"]["kinematics"]
        for key in ("urdf_path", "collision_spheres"):    # same fix-up as CuroboPlanner
            if isinstance(kin.get(key), str) and not Path(kin[key]).is_absolute():
                kin[key] = str(root / kin[key])
        cfg = IKSolverConfig.load_from_robot_config(
            yml, None, TensorDeviceType(), num_seeds=20,
            position_threshold=0.001, rotation_threshold=0.01,
            self_collision_check=False, self_collision_opt=False, use_cuda_graph=False)
        self.ik = IKSolver(cfg)
        self.joint_idx = [pl.all_joints.index(n) for n in pl.active_joints_name
                          if n in pl.all_joints]
        self.n_arm = rm.robot.num_joints - 2
        self.ik_fail = 0

    def _goal(self, p, q):
        """Slot target -> cuRobo goal, with exactly CuroboPlanner.plan_path's transform."""
        from curobo.types.math import Pose as CuroboPose
        from envs.utils.transforms import Pose, calculate_target_pose
        rm = self.task._robot_manager
        pl = rm.planner
        tp = calculate_target_pose(rm.root_pose, pl.robot_origin_pose, Pose(p=p, q=q))
        tp = tp.rebase(to_coord=pl.robot_origin_pose).add_bias(
            pl.frame_bias, coord="world", clone=False)
        return CuroboPose.from_list(tp.tolist())

    def __call__(self, p_tgt, q_tgt, grip_tgt):
        import torch
        task, rm = self.task, self.task._robot_manager
        q_now = rm.robot.data.joint_pos[0, :self.n_arm][self.joint_idx].clone().reshape(1, -1)
        res = self.ik.solve_single(self._goal(p_tgt, q_tgt), retract_config=q_now,
                                   seed_config=q_now.reshape(1, 1, -1))
        if bool(res.success.reshape(-1)[0]):
            q_star = res.solution.reshape(-1, q_now.shape[-1])[0].to(q_now.dtype)
        else:                                   # unreachable: hold the arm this slot
            self.ik_fail += 1
            q_star = q_now[0]
        dt = task.cfg.sim.dt
        vel = (q_star - q_now[0]) / (self.ticks * dt)
        g = float(rm.get_gripper_qpos())
        for k in range(1, self.ticks + 1):
            rm.set_arm(q_now[0] + (q_star - q_now[0]) * (k / self.ticks), vel)
            g += float(np.clip(grip_tgt - g, -GRIPPER_STEP, GRIPPER_STEP))
            rm.set_gripper(torch.tensor(g, device=q_now.device),
                           torch.tensor(0.0, device=q_now.device))
            task._step()


def execute_target(task, xyz, quat_wxyz, gripper, ticker=None):
    """Drive the robot to one absolute EE target; returns take_action's (exec_ok, success).

    One call = one counted action (`take_action_cnt`), whichever executor runs.
    """
    p_tgt = np.asarray(xyz, np.float64)
    q_tgt = np.asarray(quat_wxyz, np.float64)
    q_tgt = q_tgt / (np.linalg.norm(q_tgt) + 1e-12)
    if ticker is not None:
        if task.take_action_cnt >= task.cfg.step_lim or task.eval_success:
            return True, task.eval_success
        task.take_action_cnt += 1
        ticker(p_tgt, q_tgt, float(gripper))
        if task.check_success():
            task.eval_success = True
        return True, task.eval_success
    raise ValueError('tick_executor.execute_target is the demo-paced path only; pass a ticker')
