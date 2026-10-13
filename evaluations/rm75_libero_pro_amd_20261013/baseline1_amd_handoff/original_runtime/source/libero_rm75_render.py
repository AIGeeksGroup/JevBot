"""把 LIBERO 场景里的 Panda 换成 RM75 并出图。

关键点：不能只导出 XML —— 物体的位置在 free joint 的 qpos 里，脱离 env 单独加载
XML 会让所有物体落回原点。所以要 **XML + qpos 一起导**。

RM75 和 Panda 的关节数一样（7 臂 + 2 夹爪 = 9），而且我是**就地**替换机器人子树，
所以 qpos 的布局完全一致，可以直接套用。
"""
import io
import os
import re
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, "/root/autodl-tmp/LIBERO")

import cv2
import mujoco
import numpy as np

sys.path.insert(0, "/root/autodl-tmp/rm75work")
from swap_robot import subtree, rm75_arm_body, SCENE, OUT, RM75_MESH   # noqa: E402

W = H = 640
ARCHIVE = "/root/autodl-tmp/rm75work/env_dump.npz"


def dump_env():
    """跑一遍 LIBERO env，导出合体 XML + 当前 qpos。"""
    from libero.libero.envs import OffScreenRenderEnv
    B = "/root/autodl-tmp/LIBERO/libero/libero/bddl_files/libero_spatial"
    f = sorted(x for x in os.listdir(B) if x.endswith(".bddl"))[0]
    env = OffScreenRenderEnv(bddl_file_name=os.path.join(B, f),
                             camera_heights=256, camera_widths=256)
    env.reset()
    for _ in range(30):                      # 让物体落定
        a = np.zeros(7); a[6] = -1.0
        env.step(a)
    u = env.env
    xml = u.sim.model.get_xml()
    io.open(SCENE, "w", encoding="utf-8").write(xml)
    np.savez(ARCHIVE, qpos=np.asarray(u.sim.data.qpos, float))
    print(f"导出: XML {len(xml)} 字符, qpos {len(u.sim.data.qpos)} 维", flush=True)
    env.close()
    return f


def swap():
    s = io.open(SCENE, encoding="utf-8").read()

    # 离屏渲染要放得下 640x640（默认 framebuffer 只有 480 高）
    s = s.replace("<visual>",
                  f'<visual>\n    <global offwidth="{W}" offheight="{H}"/>', 1)

    hi, hj = subtree(s, "robot0_right_hand")
    hand = s[hi:hj]
    hand_indent = re.match(r"\s*", s[s.rfind("\n", 0, hi) + 1:hi]).group(0)

    ai, aj = subtree(s, "robot0_base")
    arm = rm75_arm_body()
    arm_indent = re.match(r"\s*", s[s.rfind("\n", 0, ai) + 1:ai]).group(0)
    arm = "\n".join(arm_indent + ln.strip() for ln in arm.strip().splitlines())

    li, lj = subtree(arm, "link_7")
    arm = arm[:lj - len("</body>")] + hand + "\n" + arm_indent + "  </body>" + arm[lj:]
    s = s[:ai] + arm + s[aj:]

    # 执行器：手臂换成 RM75 的；夹爪沿用原来的关节名，但改成位置控制
    k = s.find("<actuator")
    k2 = s.find("</actuator>") + len("</actuator>")
    grip_joints = re.findall(r'joint="(gripper0_[^"]+)"', s[k:k2])
    acts = "".join(
        f'    <position name="rm75_act_{i}" joint="joint_{i}" kp="{kp}" '
        f'dampratio="1.2" ctrlrange="-4 4"/>\n'
        for i, kp in zip(range(1, 8), (260, 260, 220, 140, 90, 55, 35)))
    # 指关节是 prismatic (0, 0.04)。ctrlrange 必须是关节行程本身，
    # 给 -1~1 会被夹到 0，手指根本不动。
    _r = re.search(r'joint="%s"[^>]*range="([^"]+)"'
                   % re.escape(grip_joints[0]), s)
    _glo, _ghi = _r.group(1).split() if _r else ('0', '0.04')
    acts += "".join(
        f'    <position name="grip_act_{n}" joint="{j}" kp="3000" dampratio="1" '
        f'ctrlrange="{_glo} {_ghi}"/>\n' for n, j in enumerate(grip_joints))
    s = s[:k] + "<actuator>\n" + acts + "  </actuator>" + s[k2:]

    # RM75 的 mesh
    meshes = "".join(
        f'    <mesh name="rm75_{n}" file="{RM75_MESH}/{n}.obj"/>\n'
        for n in ("base_link", "link_1", "link_2", "link_3", "link_4",
                  "link_5", "link_6", "link_7"))
    s = s.replace("</asset>", meshes + "  </asset>", 1)
    arm_i = s.find('<body name="rm75_base"')
    s = s[:arm_i] + re.sub(r'mesh="(base_link|link_[1-7])"', r'mesh="rm75_\1"', s[arm_i:])

    io.open(OUT, "w", encoding="utf-8").write(s)
    print(f"写出 {OUT}（{len(s)} 字符）", flush=True)


def main():
    task = dump_env()
    swap()
    m = mujoco.MjModel.from_xml_path(OUT)
    d = mujoco.MjData(m)
    q = np.load(ARCHIVE)["qpos"]
    if len(q) != m.nq:
        raise ValueError(f"qpos 维度对不上: dump {len(q)} vs 模型 {m.nq}")
    d.qpos[:] = q
    mujoco.mj_forward(m, d)
    print(f"nbody={m.nbody} njnt={m.njnt} nu={m.nu} ncam={m.ncam} nq={m.nq}", flush=True)
    print("碗", np.round(d.body("akita_black_bowl_1_main").xpos, 3).tolist())
    print("盘", np.round(d.body("plate_1_main").xpos, 3).tolist())
    print("RM75 末端", np.round(d.xpos[m.body("link_7").id], 3).tolist())

    r = mujoco.Renderer(m, H, W)
    for c in ("agentview", "frontview", "robot0_eye_in_hand"):
        r.update_scene(d, camera=c)
        cv2.imwrite(f"/root/autodl-tmp/rm75work/swap_{c}.png",
                    cv2.cvtColor(r.render(), cv2.COLOR_RGB2BGR))
        print("写出 swap_%s.png" % c, flush=True)


if __name__ == "__main__":
    main()
