"""RM75 在 LIBERO 场景里跑决策模型的闭环。**每一步都是真推理，不是回放。**

架构照 Jev-as-Policy 的 app.py：
    模型只输出「intent + 三轴方向 + 手指」→ 本地算目标点 → 本地 IK 把目标变成关节角
    → 位置执行器驱动 + mj_step

和之前两个 demo 的区别：
  —— 之前是我手写航点，机器臂照着走（回放）；
     这里是模型每一步真的问一次（两次 API 调用：先 intent，再三轴方向+手指），
     机器人走到哪，状态就从仿真里重新读，全闭环。

和被照搬的 libero_bridge 的区别只有数据来源和执行器：
  原来 tcp = robot0_eef_pos、动作用 OSC_POSE；
  现在 tcp = LIBERO 的 gripper0_eef、动作走 IK + 关节位置。
  INTENTS / geometry() / motor_context() / evaluate() 的结构和常量一个字没动。
"""
import io
import os
import sys
import time

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, "/root/autodl-tmp/LIBERO")
sys.path.insert(0, "/root/autodl-tmp")
sys.path.insert(0, "/root/autodl-tmp/rm75work")

import cv2
import itertools
import mujoco
import numpy as np

from libero_bridge import INTENTS, geometry, motor_context, evaluate   # 照搬的三段
from libero_rm75_render import dump_env, swap, OUT, ARCHIVE, W, H

FPS = 25
SUBSTEPS = 8
OUTMP4 = "/root/autodl-tmp/rm75work/rm75_libero_policy_guardfix.mp4"
SRC = "akita_black_bowl_1_main"
TGT = "plate_1_main"
TGT_GEOM_PREFIX = "plate_1"  # 碰撞 geom 名是 {base}_gN；body 名才是 {base}_main
Z0 = 0.8984                      # 支撑面（碗底，实测）—— 换到 Jev 的坐标原点用
GRIP_MOVING_EPS_M = 0.002  # from libero_bridge.py
SETTLE_STEPS = 4            # 夹住后连续确认这么多个决策才允许 lift
GRIP_CLAMPED_M = 0.010      # 手指开合量 < 10mm 视为已合拢压到壁（碰撞壁厚 3.4mm）


class Sim:
    """把换过机器人的 LIBERO 场景包一层，提供照搬那段代码要的 state。"""

    def __init__(self):
        m = mujoco.MjModel.from_xml_path(OUT)
        self.m, self.d = m, mujoco.MjData(m)
        self.d.qpos[:] = np.load(ARCHIVE)["qpos"]
        mujoco.mj_forward(self.m, self.d)

        self.jq = [m.joint(f"joint_{i}").qposadr[0] for i in range(1, 8)]
        self.jdof = [m.joint(f"joint_{i}").dofadr[0] for i in range(1, 8)]
        self.jlo = np.array([m.jnt_range[m.joint(f"joint_{i}").id][0] for i in range(1, 8)])
        self.jhi = np.array([m.jnt_range[m.joint(f"joint_{i}").id][1] for i in range(1, 8)])
        aid = {m.joint(m.actuator_trnid[i, 0]).name: i for i in range(m.nu)}
        self.act = [aid[f"joint_{i}"] for i in range(1, 8)]
        self.kp = np.array([m.actuator_gainprm[a, 0] for a in self.act], float)
        self.grip = [aid[f"gripper0_{n}"] for n in ("finger_joint1", "finger_joint2")]
        # 两个指关节量程相反：joint1 ∈ [0, .04]，joint2 ∈ [-.04, 0]。
        # 张开的定义是 joint1=上限、joint2=下限（差值 0.08）。
        self.r1 = m.jnt_range[m.joint("gripper0_finger_joint1").id]
        self.r2 = m.jnt_range[m.joint("gripper0_finger_joint2").id]
        # 夹爪执行器的 ctrlrange 在 XML 里抠不准，加载后直接按关节行程设。
        for a, jn in zip(self.grip, ("gripper0_finger_joint1", "gripper0_finger_joint2")):
            m.actuator_ctrlrange[a] = m.jnt_range[m.joint(jn).id]
        # ---- 指力增强（诊断 Q4）：原 grip kp=400、指关节 frictionloss=1N，----
        # 稳态挤压力只有 ~0.2–1N/指，压不实碗壁、更提不起 ~0.3kg 的碗。
        # 把 grip 位置增益提到 3000（kv 按 dampratio≈1 同步放大），并把指关节
        # Coulomb 摩擦降到 0.1N，让 kp·(ctrl−q) 的力真正传到碗壁上。
        for a in self.grip:
            m.actuator_gainprm[a, 0] = 3000.0                       # kp
            m.actuator_biasprm[a, 1] = -3000.0                      # -kp
            m.actuator_biasprm[a, 2] = -2.0 * (3000.0 * 1.0) ** 0.5  # -kv, dampratio≈1 (armature=1)
        for jn in ("gripper0_finger_joint1", "gripper0_finger_joint2"):
            m.dof_frictionloss[m.joint(jn).dofadr[0]] = 0.1
        self.sid = m.site("gripper0_grip_site").id
        self.eef_id = m.body("gripper0_eef").id
        # ---- tcp 改成**指尖垫中点**（真正的抓取点）----
        # 两个 pad_collision 盒挂在 gripper0_finger_joint{1,2}_tip 上，它们几何中心的中点
        # 就是两指之间的抓取点。gripper0_eef / grip_site 在归档姿态下离它只有 3.6mm
        # （实测，二者都已在指尖端，不是"腕部"）；真正的腕 gripper0_right_gripper 还要再高 97mm。
        # off_local = 抓取点相对 grip_site 的偏移，表达在 site 坐标系里 —— 刚体固连，是常数。
        self.pad_ids = [m.geom("gripper0_finger1_pad_collision").id,
                        m.geom("gripper0_finger2_pad_collision").id]
        _Rs = np.asarray(self.d.site_xmat[self.sid], float).reshape(3, 3)
        self.off_local = _Rs.T @ (0.5 * (np.asarray(self.d.geom_xpos[self.pad_ids[0]])
                                         + np.asarray(self.d.geom_xpos[self.pad_ids[1]]))
                                  - np.asarray(self.d.site_xpos[self.sid]))
        # 零空间姿态基准：加载后的初始姿态（渲染验证过肘部不碰桌面的那个）
        self.q_pref = np.array([self.d.qpos[k] for k in self.jq], float)
        # 肘部（joint_3 所在 body）：IK 里要约束它不能掉到桌面以下
        # ⚠️ 这个 mujoco 版本里 .bodyid 返回 array([5]) 不是 int，要取 [0] 转 int
        self.elbow_id = int(m.joint("joint_3").bodyid[0])
        # Route B 的 6-DOF 姿态基准（竖直朝下的 R_des）——Route C 的 IK 已不再引用：
        # 6-DOF 锁姿态实测不收敛（test10 日志：残差 330-596mm，仿真发散）。
        # 保留作参考，后续路线（如 5-DOF 锁接近轴）可能复用。
        self.R_des = self._upright_desired_rot()
        self.prev_intent = None

    def _upright_desired_rot(self):
        """期望姿态：**夹爪竖直朝下抓**，只保留初始的偏航(yaw)。

        为什么不用初始姿态：实测初始那姿势本身就是歪的
        （grip_site 的 z 轴 = [-0.37, 0, +0.93]，腕部相机因此拍到天花板），
        照抄它等于把错的姿势锁死。俯视抓取里竖直向下是唯一说得通的默认。
        MuJoCo 里 site 的 **-z 是接近方向**，所以让 +z = 世界上方。
        """
        R0 = np.asarray(self.d.site_xmat[self.sid], float).reshape(3, 3).copy()
        x = R0[:, 0] - np.dot(R0[:, 0], [0, 0, 1]) * np.array([0, 0, 1])   # 初始 x 轴投到水平面
        if np.linalg.norm(x) < 1e-6:
            x = np.array([1.0, 0.0, 0.0])
        x = x / np.linalg.norm(x)
        z = np.array([0.0, 0.0, 1.0])          # site +z 朝上 → 接近方向 = -z = 朝下
        y = np.cross(z, x)
        y = y / np.linalg.norm(y)
        x = np.cross(y, z)
        return np.column_stack([x, y, z])
        self.prev_intent = None

    def _body_center(self, name):
        """物体 body 的几何中心（AABB 中心），补回 libero_bridge.object_center_offset 的换算。

        诊断结论：之前 cube/goal 直接用 body 原点。LIBERO 的 body 原点是物体底面
        （碗的原点=碗底=桌面），不是几何中心。照搬的 libero_bridge 里 cube/goal 都是
        「原点 + 几何中心偏移」；这里用同一套 AABB 算法直接算中心（碗：0.8984→0.9247，
        上移 26.3mm）。mesh 用顶点算，box 用 8 角点算，与 libero_bridge 完全一致。
        """
        m, d = self.m, self.d
        b = m.body(name).id
        corners = np.array(list(itertools.product((-1., 1.), repeat=3)))
        lo = np.full(3, np.inf); hi = np.full(3, -np.inf)
        for g in range(int(m.body_geomadr[b]), int(m.body_geomadr[b]) + int(m.body_geomnum[b])):
            t = int(m.geom_type[g])
            R = d.geom_xmat[g].reshape(3, 3); c = np.asarray(d.geom_xpos[g], float)
            if t == int(mujoco.mjtGeom.mjGEOM_BOX):
                pts = c + (R @ (corners * m.geom_size[g]).T).T
            elif t == int(mujoco.mjtGeom.mjGEOM_MESH):
                mesh = int(m.geom_dataid[g])
                va, vn = int(m.mesh_vertadr[mesh]), int(m.mesh_vertnum[mesh])
                pts = np.asarray(m.mesh_vert[va:va + vn], float) @ R.T + c
            else:
                pts = c + corners * float(m.geom_rbound[g])
            lo = np.minimum(lo, pts.min(axis=0)); hi = np.maximum(hi, pts.max(axis=0))
        return (lo + hi) / 2.0

    # ---- 相机之外，只有这一层是"数据源" ----
    def state(self):
        m, d = self.m, self.d
        # tcp = 指尖垫中点（抓取点），不再是 eef/grip_site
        tcp = 0.5 * (np.asarray(d.geom_xpos[self.pad_ids[0]], float)
                     + np.asarray(d.geom_xpos[self.pad_ids[1]], float))
        cube = self._body_center(SRC)
        goal = self._body_center(TGT)
        tcp[2] -= Z0; cube[2] -= Z0; goal[2] -= Z0

        src_geoms = {g for g in range(m.ngeom) if m.geom_bodyid[g] == m.body(SRC).id}
        contacts, cgeoms = [], []
        for c in d.contact:
            g1, g2 = int(c.geom1), int(c.geom2)
            if g1 in src_geoms or g2 in src_geoms:
                o = g2 if g1 in src_geoms else g1
                contacts.append(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[o]))
                                or mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, o) or "")
                cgeoms.append(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, o))
        both = (any("leftfinger" in x or "finger_joint1" in x for x in contacts)
                and any("rightfinger" in x or "finger_joint2" in x for x in contacts))
        on_goal = bool(any(g and g.startswith(TGT_GEOM_PREFIX) for g in cgeoms)
                       and np.linalg.norm(cube[:2] - goal[:2]) < .045)
        open_m = float(d.qpos[m.joint("gripper0_finger_joint1").qposadr[0]]
                       - d.qpos[m.joint("gripper0_finger_joint2").qposadr[0]])
        bowl_width_m = 0.107  # 实测黑碗直径
        grip_open_m = float(self.r1[1] - self.r2[0])  # 两指全开间距
        wider = bowl_width_m > grip_open_m
        offset = (0.018, 0.0, 0.0) if wider else (0.0, 0.0, 0.0)
        # 顶抓的两个目标点（Jev 坐标）+ 径向向量，供 motor_context/geometry 做抓取语义
        appr, pinch, u_lat = self._lateral_waypoints()
        return {"task": "pick up the black bowl and place it on the plate",
                "task_mode": "place",
                "tcp_xyz": tcp.round(4).tolist(),
                "cube_xyz": cube.round(4).tolist(),
                "goal_cube_center_xyz": goal.round(4).tolist(),
                "cube_contacts": sorted(set(contacts)),
                "cube_contact_geoms": cgeoms,
                "fingers_opening_m": round(open_m, 4),
                "both_fingers_contact": bool(both),
                "cube_on_goal": on_goal,
                "previous_intent": self.prev_intent,
                "sim_time_s": float(d.time),
                "object_wider_than_gripper": wider,
                "lateral_offset_xyz": offset,
                "lateral_grasp_pt_xyz": pinch.round(4).tolist(),
                "lateral_approach_pt_xyz": appr.round(4).tolist(),
                # 竖直接近：没有水平接近方向 → None。geometry() 据此把「对齐」判成
                # 「水平上已在捏取点正上方」，而不是沿某条水平接近线的推进量。
                "lateral_approach_dir_xy": None}

    @staticmethod
    def _rotvec(R):
        """SO(3) -> 角轴旋转向量，模长 = 旋转角(rad)。"""
        ang = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))
        if ang < 1e-9:
            return np.zeros(3)
        v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
        return ang / (2 * np.sin(ang)) * v

    @staticmethod
    def _R_from_yz(y, z):
        """由 y、z 两轴构造右手正交旋转矩阵（x = y×z，再正交化）。"""
        y = y / np.linalg.norm(y)
        z = z / np.linalg.norm(z)
        x = np.cross(y, z)
        x = x / np.linalg.norm(x)
        y = np.cross(z, x)
        return np.column_stack([x, y, z])

    def _lateral_waypoints(self):
        """俯视顶抓的两个目标点（Jev 坐标）+ 径向单位向量。

        底座已抬到碗口上方（MOUNT=(-0.08,-0.05,1.25)），竖直向下接近、开合轴径向。
        捏取点 = 碗轴心 − u·47.6mm、z = 碗壁环中高 0.932（碗心 z + 7.4mm）。
        返回 (approach, pinch, u)，z 都已减 Z0 转成 Jev 坐标。

        47.6mm / z=0.932 是**碰撞**壁环（geoms g17..g35，contype>0）的中线实测：
        横截面半径 45.9..49.3mm、中 47.6mm、壁厚 3.4mm。旧的 52mm / 碗心+20mm 瞄的是
        **视觉** mesh（g0，contype=0）的外壁，比碰撞壁向外 ~2mm 且偏高到唇边
        （z=0.945），两指垫合拢后直接互相碰到（开合 1.1–1.9mm），全程捏空气、0 接触。
        现在捏取点放到碰撞壁中线、z 压到环中高（唇边 0.951 以下 ~19mm），两指垫合拢后
        一指骑壁内、一指骑壁外，真正夹在 3.4mm 的碰撞壁上。
        """
        base = np.asarray(self.d.xpos[self.m.body("rm75_base").id], float)
        bowl = self._body_center(SRC)
        u = np.array([bowl[0] - base[0], bowl[1] - base[1], 0.0])
        u = u / (np.linalg.norm(u) + 1e-9)
        pinch = bowl - 0.0476 * u + np.array([0.0, 0.0, 0.0074])
        appr = pinch + np.array([0.0, 0.0, 0.060])
        return appr - np.array([0.0, 0.0, Z0]), pinch - np.array([0.0, 0.0, Z0]), u

    def _lateral_grasp_rot(self):
        """俯视顶抓姿态：**接近轴竖直向下**、**开合轴（site +x）径向**。

        +z（接近轴/手指延伸方向）= 世界竖直向下（手指朝下伸进碗口）；
        +x（开合轴）= 径向 u（base→碗心水平方向），两指从径向两侧合拢——
        一指进碗口（壁内）、一指留在壁外，夹住碗壁。
        实测（MOUNT=(-0.08,-0.05,1.25)）：这个方向 IK 残差 0.0mm，可达；
        合拢后 pad1 半径 43mm（壁内）、pad2 半径 58mm（壁外），骑住壁（壁 48.4–55.5mm），
        both_fingers_contact=True。旧底座下竖直朝下不可达（残差 330–596mm），所以旧代码
        退而用「接近轴水平、开合轴切向」的侧向捏取——但切向开合夹不住壁，只会捏空气。
        """
        u = self._lateral_waypoints()[2]
        x = u                                   # 开合轴 = 径向
        z = np.array([0.0, 0.0, -1.0])          # 接近轴 = 竖直向下
        y = np.cross(z, x); y = y / np.linalg.norm(y)
        x = np.cross(y, z)
        return np.column_stack([x, y, z])

    def _ik_single(self, target, q0, iters=2000):
        """6 自由度阻尼最小二乘 IK（Route D）：位置 + 夹爪姿态（6×7 堆叠雅可比）。

        位置：把指尖垫中点（抓取点）驱动到 target，和旧 3-DOF 版完全一致
        （位置参考点 = 指尖垫中点 0.5*(pad1+pad2)，按当前 q 的正运动学直接读
        geom_xpos，和 state() 的 tcp_xyz 同一处几何、同一算法；位置雅可比由
        grip_site 的 jacSite 平移到垫中点：jp - skew(r) @ jr）。
        姿态：把 grip_site 驱动到 _lateral_grasp_rot() 的侧向抓取姿态
        （接近轴 = base→碗的水平方向，site +y 竖直 → 开合轴 site +x 切向水平）。
        这是诊断里验证过可达的方向；旧的 3-DOF IK 姿态自由、旧 6-DOF「竖直朝下」都不可达（残余 330-596mm）。

        姿态误差用角轴 rotvec(R_des @ R^T)，权重 0.6（rad），与诊断里收敛到
        0/0 的求解器一致。返回 (q, 位置残差模长[m])，调用方仍按位置误差判门限。
        """
        m, d = self.m, self.d
        R_des = self._lateral_grasp_rot()
        work = mujoco.MjData(m)
        work.qpos[:] = d.qpos
        q = np.array(q0, float)
        jp = np.zeros((3, m.nv)); jr = np.zeros((3, m.nv))
        lam = 1e-2
        epos = np.zeros(3)
        for _ in range(iters):
            for k, v in zip(self.jq, q):
                work.qpos[k] = v
            mujoco.mj_kinematics(m, work)
            mujoco.mj_comPos(m, work)
            R = np.asarray(work.site_xmat[self.sid], float).reshape(3, 3)
            # tcp 参考点 = 指尖垫中点，和 state() 用同一处几何、同一算法：
            # 当前 q 的正运动学直接读 0.5*(pad1+pad2)。旧的 off_local 是在 __init__
            # 一次性冻结在 init 指姿下的常量，手指开合后不再等于真实垫中点
            # （实测闭合时差 20mm），所以这里改成每次迭代按当前 q 重算。
            cur = 0.5 * (np.asarray(work.geom_xpos[self.pad_ids[0]], float)
                         + np.asarray(work.geom_xpos[self.pad_ids[1]], float))
            epos = np.asarray(target, float) - cur
            eori = 0.6 * self._rotvec(R_des @ R.T)
            err = np.concatenate([epos, eori])
            if np.linalg.norm(err) < 1e-3:
                break
            mujoco.mj_jacSite(m, work, jp, jr, self.sid)
            # 垫中点固连在 eef 上（手指在 IK 期间冻结），把位置雅可比从 grip_site
            # 平移到垫中点：v_pad = v_site + w x (pad - site)  =>  Jp = jp - skew(r) @ jr
            r = cur - np.asarray(work.site_xpos[self.sid], float)
            skew = np.array([[0., -r[2], r[1]],
                             [r[2], 0., -r[0]],
                             [-r[1], r[0], 0.]])
            jp_pad = jp - skew @ jr
            J = np.vstack([jp_pad[:, self.jdof], jr[:, self.jdof]])  # 6×7
            A = J.T @ J + lam * np.eye(7)
            dq = np.linalg.solve(A, J.T @ err)
            q = np.clip(q + np.clip(dq, -0.08, 0.08), self.jlo, self.jhi)
            lam = 1e-3 if np.linalg.norm(err) < 0.05 else 1e-2
        return q, float(np.linalg.norm(epos))

    def ik(self, target, q0, iters=2000):
        """多启动 6-DOF IK：先温启动（上一帧关节角）解一次，残差够小就返回；
        卡住（lift 阶段 DLS 陷进局部极小，单启动残差 35/163mm）时再从初始姿态、
        关节中位、零位和若干固定随机种子重解，取位置残差最小的解。
        诊断实测把 lift +50/+100/+150mm 压到 2.7/6.0/7.2mm。随机种子固定 → 可复现。
        """
        q, e = self._ik_single(target, np.array(q0, float), iters)
        if e < 0.020:                      # 温启动已经够好，走快路径
            return q, e
        rng = np.random.default_rng(0)
        rest = [self.q_pref, (self.jlo + self.jhi) / 2.0, np.zeros(7)]
        rest += [rng.uniform(self.jlo, self.jhi) for _ in range(6)]
        for s in rest:
            q2, e2 = self._ik_single(target, s, iters)
            if e2 < e:
                q, e = q2, e2
                if e < 0.009:
                    break
        return q, e

    def grav_comp(self):
        """重力前馈：把当前配置的 qfrc_bias/kp 加到位置伺服目标上，抵消稳态下垂。

        位置执行器（biasprm=[0,-kp,-kv,0,...]，无重力前馈）稳态满足
        kp*(ctrl - q) = qfrc_bias（qdd=0 时重力矩=执行器力矩），所以纯弹簧伺服
        稳态误差 q = ctrl - qfrc_bias/kp。把目标前移 qfrc_bias/kp：
        ctrl = q_goal + qfrc_bias/kp，稳态就落在 q_goal，下垂归零。
        qfrc_bias 按 dof 地址（self.jdof）索引，kp 用模型里读到的实际增益（self.kp）。
        """
        return np.asarray(self.d.qfrc_bias[self.jdof], float) / self.kp


def main():
    if not os.path.exists(OUT) or not os.path.exists(ARCHIVE):
        dump_env(); swap()
    sim = Sim()
    print(f"nq={sim.m.nq} nu={sim.m.nu} 夹爪指关节 {sim.r1} / {sim.r2}", flush=True)

    renderer = mujoco.Renderer(sim.m, H, W)
    vw = cv2.VideoWriter(OUTMP4, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W * 2, H))
    frames = 0

    def shoot(intent, dirs):
        nonlocal frames
        sim.m  # noop
        renderer.update_scene(sim.d, camera="agentview")
        left = renderer.render()
        renderer.update_scene(sim.d, camera="robot0_eye_in_hand")
        right = renderer.render()
        for img, txt in ((left, f"RM75-6F  intent={intent}"),
                         (right, f"motor {dirs}")):
            cv2.putText(img, txt, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, .62,
                        (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(img, txt, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, .62,
                        (255, 255, 255), 1, cv2.LINE_AA)
        vw.write(cv2.cvtColor(np.concatenate([left, right], axis=1), cv2.COLOR_RGB2BGR))
        frames += 1

    prev_grip = None
    held_steps = 0
    q_now = np.array([sim.d.qpos[k] for k in sim.jq])
    for step in range(100):
        st = sim.state()
        g = geometry(st)
        # 夹持确认：两指都接触 + 手指已合拢压到壁（防住"擦过即判 True"的假阳性）
        clamped = bool(st['both_fingers_contact']) and st['fingers_opening_m'] < GRIP_CLAMPED_M
        held_steps = held_steps + 1 if clamped else 0
        print(f"[{step:03d}] intent 前: tcp={np.round(st['tcp_xyz'],3).tolist()} "
              f"cube={np.round(st['cube_xyz'],3).tolist()} "
              f"held={g['cube_held_by_both_fingers']} on_goal={g['cube_resting_on_goal']} "
              f"open={st['fingers_opening_m']} settle={held_steps}/{SETTLE_STEPS}", flush=True)

        t0 = time.time()
        res = evaluate(st)                      # ← 两次真 API 调用
        dt = time.time() - t0
        intent, motor = res["intent"], res["motor"]
        print(f"[{step:03d}] -> intent={intent:9s} motor={motor}  ({dt:.2f}s)", flush=True)

        if intent == "finish":
            break

        # 夹持确认门：模型想 lift，但夹住还没连续确认满 SETTLE_STEPS 个决策——
        # 原地保持闭指（臂不升），等夹持连续坐实再放行，杜绝"捏着空气就 lift"。
        if intent == "lift" and held_steps < SETTLE_STEPS:
            q_goal = q_now.copy()
            ierr = 0.0
            motor = dict(motor)
            motor["fingers"] = "close"
            print(f"[{step:03d}]    lift 被夹持门拦住 ({held_steps}/{SETTLE_STEPS})，原地合指稳住", flush=True)
        # 闭合时先停稳（手指还在动就不更新 IK 目标）
        elif (motor["fingers"] == "close" and prev_grip is not None
                and abs(st['fingers_opening_m'] - prev_grip) > GRIP_MOVING_EPS_M):
            q_goal = q_now.copy()  # 保持当前关节角
            ierr = 0.0
            print(f"[{step:03d}]    手指合拢中，臂暂停", flush=True)
        else:
            target = np.asarray(res["reference_target_xyz"], float) + np.array([0, 0, Z0])
            q_goal, ierr = sim.ik(target, q_now)
            if ierr > 0.050:  # 50mm 门槛
                print(f"[{step:03d}]    !! IK 残差过大 {ierr*1000:.1f}mm，保持当前姿态", flush=True)
                q_goal = q_now.copy()
            else:
                print(f"[{step:03d}]    IK 目标 {np.round(target,3).tolist()} 误差 {ierr*1000:.1f} mm", flush=True)
        # 一个 intent 持续多久：按这次推理实际花的时间折算（app.py 就是这个语义）
        n = max(1, min(int(round(dt / (SUBTESTS_DT := SUBSTEPS * sim.m.opt.timestep))), 60))
        for i in range(n):
            e = 0.5 - 0.5 * np.cos(np.pi * (i + 1) / n)
            sim.d.ctrl[sim.act] = q_now + (q_goal - q_now) * e + sim.grav_comp()
            if motor["fingers"] == "open":
                g1, g2 = sim.r1[1], sim.r2[0]
            elif motor["fingers"] == "close":
                g1, g2 = sim.r1[0], sim.r2[1]
            else:
                g1 = sim.d.qpos[sim.m.joint("gripper0_finger_joint1").qposadr[0]]
                g2 = sim.d.qpos[sim.m.joint("gripper0_finger_joint2").qposadr[0]]
            sim.d.ctrl[sim.grip[0]] = g1
            sim.d.ctrl[sim.grip[1]] = g2
            for _ in range(SUBSTEPS):
                mujoco.mj_step(sim.m, sim.d)
            shoot(intent, motor)
        q_now = np.array([sim.d.qpos[k] for k in sim.jq])
        prev_grip = st['fingers_opening_m']
        sim.prev_intent = intent

    vw.release(); renderer.close()
    print(f"\n帧数={frames} 时长={frames/FPS:.1f}s\nVIDEO: {OUTMP4}", flush=True)


if __name__ == "__main__":
    main()
