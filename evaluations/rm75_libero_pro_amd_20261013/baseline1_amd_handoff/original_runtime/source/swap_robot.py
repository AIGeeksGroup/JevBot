"""把 LIBERO 拼好的场景里的 Panda 换成 RM75，其余一字不动。

LIBERO 的 env 本来就是把「场地 + 机器人」拼成一份 MJCF 的，所以正确做法是
对那份合体 XML 做手术，而不是自己另搭一套：

  1. 把 `robot0_base` 那棵子树（Panda 的 7 个 link）整段换成 RM75 的
  2. **保留** `robot0_right_hand` 子树 —— 它里面同时装着夹爪的几何和
     `robot0_eye_in_hand` 相机，原样挂到 RM75 的 link_7 上就行
  3. 执行器换成 RM75 的
  4. 把 RM75 的 mesh 加进 asset

相机（agentview / eye_in_hand）、材质、贴图、桌子、物体 —— 全部原封不动。
"""
import io
import os
import re
import sys

SCENE = "/root/autodl-tmp/libero_scene.xml"          # LIBERO 的合体 XML
OUT = "/root/autodl-tmp/rm75work/libero_rm75.xml"
RM75_XML = "/root/autodl-tmp/rm75work/rm75.xml"
RM75_MESH = "/root/autodl-tmp/rm_models/RM75/urdf/RM75-6F/meshes"
MOUNT = (-0.08, -0.05, 1.25)                         # RM75 底座抬到碗口上方 + 移到碗的净空侧（南侧 -y）：
                                                      # 只有从这里「俯视顶抓」（接近轴竖直向下、开合轴径向）才能让
                                                      # 两指垫骑在碗壁上（一指在壁内、一指在壁外）。旧 MOUNT (-0.70,0,0.912)
                                                      # 的侧向抓取开合轴只能是切向，实测径向开合 IK 残差 121–230mm 不可达。


def subtree(s, tag):
    """返回某个 <body name="tag" ...> 子树在 s 里的 [起, 止) 范围。"""
    i = s.find('<body name="%s"' % tag)
    if i < 0:
        raise ValueError(f"找不到 body {tag}")
    depth, j = 0, i
    pat = re.compile(r"<body\b|</body>")
    while True:
        m = pat.search(s, j)
        if not m:
            raise ValueError(f"body {tag} 的标签不配对")
        depth += 1 if m.group(0).startswith("<body") else -1
        j = m.end()
        if depth == 0:
            return i, j


def rm75_arm_body():
    """从我们转出来的 rm75.xml 里取出 base_link 那棵子树，改成装在 MOUNT 上。"""
    x = io.open(RM75_XML, encoding="utf-8").read()
    inner = x.split("<worldbody>")[1].split("</worldbody>")[0].strip()
    return inner.replace('<body name="base_link">',
                         '<body name="rm75_base" pos="%g %g %g">' % MOUNT, 1)


def main():
    s = io.open(SCENE, encoding="utf-8").read()

    # --- 1. 取出手和夹爪那棵子树（含 eye_in_hand 相机），从 Panda 上切下来 ---
    hi, hj = subtree(s, "robot0_right_hand")
    hand = s[hi:hj]
    hand_indent = re.match(r"\s*", s[s.rfind("\n", 0, hi) + 1:hi]).group(0)

    # --- 2. 手臂子树换成 RM75 ---
    ai, aj = subtree(s, "robot0_base")
    arm = rm75_arm_body()
    arm_indent = re.match(r"\s*", s[s.rfind("\n", 0, ai) + 1:ai]).group(0)
    # 把每行按目标缩进重新排一下，纯粹为了文件可读
    arm = "\n".join(arm_indent + ln.strip() for ln in arm.strip().splitlines())

    # 手挂到 link_7 里面（RM75 的) —— link_7 的结束标签前插入
    li, lj = subtree(arm, "link_7")
    arm = arm[:lj - len("</body>")] + hand + "\n" + arm_indent + "  </body>" + arm[lj:]
    s = s[:ai] + arm + s[aj:]

    # --- 3. 执行器：只换手臂那 7 个，夹爪的用位置控制重写 ---
    k = s.find("<actuator")
    k2 = s.find("</actuator>") + len("</actuator>")
    gripper_joints = re.findall(r'joint="(gripper0_[^"]+)"', s[k:k2])
    acts = "".join(
        f'    <position name="rm75_act_{i}" joint="joint_{i}" kp="{kp}" '
        f'dampratio="1.2" ctrlrange="-4 4"/>\n'
        for i, kp in zip(range(1, 8), (260, 260, 220, 140, 90, 55, 35)))
    # 指关节是 prismatic (0, 0.04)。ctrlrange 必须是关节行程本身，
    # 给 -1~1 会被夹到 0，手指根本不动。
    _r = re.search(r'joint="%s"[^>]*range="([^"]+)"'
                   % re.escape(gripper_joints[0]), s)
    _glo, _ghi = _r.group(1).split() if _r else ('0', '0.04')
    acts += "".join(
        f'    <position name="grip_act_{n}" joint="{j}" kp="400" dampratio="1" '
        f'ctrlrange="{_glo} {_ghi}"/>\n' for n, j in enumerate(gripper_joints))
    s = s[:k] + "<actuator>\n" + acts + "  </actuator>" + s[k2:]

    # --- 4. 把 RM75 的 mesh 加进 asset ---
    meshes = "".join(
        f'    <mesh name="rm75_{n}" file="{RM75_MESH}/{n}.obj"/>\n'
        for n in ("base_link", "link_1", "link_2", "link_3", "link_4",
                  "link_5", "link_6", "link_7"))
    s = s.replace("</asset>", meshes + "  </asset>", 1)
    # 手臂子树里引用的 mesh 名要跟着加前缀
    for n in ("base_link", "link_1", "link_2", "link_3", "link_4",
              "link_5", "link_6", "link_7"):
        arm_i = s.find('<body name="rm75_base"')
        head, tail = s[:arm_i], s[arm_i:]
        tail = tail.replace(f'mesh="{n}"', f'mesh="rm75_{n}"')
        s = head + tail

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    io.open(OUT, "w", encoding="utf-8").write(s)
    print(f"写出 {OUT}（{len(s)} 字符）")

    import mujoco
    m = mujoco.MjModel.from_xml_path(OUT)
    print(f"加载成功: nbody={m.nbody} njnt={m.njnt} nu={m.nu} ngeom={m.ngeom} "
          f"ntex={m.ntex} ncam={m.ncam}")
    print("关节:", [m.joint(i).name for i in range(m.njnt)][:14])


if __name__ == "__main__":
    main()
