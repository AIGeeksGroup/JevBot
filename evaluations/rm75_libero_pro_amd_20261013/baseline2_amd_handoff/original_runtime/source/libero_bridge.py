"""LIBERO 桥接层。

原则：**结构、常量、判据一律不动，只改数据来源。**

  第一段  Jev-as-Policy/jev_policy.py 的 INTENTS / geometry() / motor_context() / evaluate()
          —— 逐字照搬。唯一改动：TypeSafeClient.system_one  →  本地 HTTP。
  第二段  Jev-as-Policy/app.py 的 Lab.observation() 与 physics_loop() 的伺服
          —— 照搬，只把 MuJoCo 场景自带的 cube_geom / 'goal' / qpos[7:9]
             换成 LIBERO 的物体 body / 目标物体 geom 前缀 / robot0_gripper_qpos。

  伺服语义（app.py 原文）：**模型只给每轴一个方向符号**，真正的位移由本地
  伺服朝 intent 端点（controller_target_xyz）限速推进，端点由 motor_context() 算出。
  不是"模型输出一个固定步长"。
"""
import json
import time
import urllib.request
import os
import numpy as np

MODEL = 'matilda-jev-fp4'
SERVER = 'http://127.0.0.1:8899/decide'

# ============================================================================
# 第一段：逐字照搬 Jev-as-Policy/jev_policy.py
# ============================================================================
INTENTS = {
    'approach': 'Cube not held, not on goal; gripper not horizontally aligned over cube. Move open gripper above cube.',
    'grasp': 'Cube not held, not on goal; gripper horizontally aligned over cube. Descend to surround cube, then close fingers.',
    'lift': 'Cube held by BOTH fingers, below carrying height, and NOT above goal. Raise vertically before transporting sideways. If already above goal choose lower instead.',
    'carry': 'Cube held and raised to carrying height, but not horizontally aligned over goal. Transport above goal.',
    'lower': 'Cube held, horizontally aligned over goal, but not resting on goal. Lower it onto pad.',
    'release': 'Cube resting on goal, fingers still closed or gripping it. Open fingers in place.',
    'withdraw': 'Cube resting on goal, fingers open, gripper still near cube. Raise empty gripper.',
    'finish': 'Cube resting on goal, fingers open, empty gripper already withdrawn above it.'}

def geometry(state):
    """Known geometry arithmetic belongs in the harness, not in the model."""
    tcp=np.array(state['tcp_xyz']);cube=np.array(state['cube_xyz']);goal=np.array(state['goal_cube_center_xyz'])
    held=bool(state['both_fingers_contact']);on_goal=bool(state['cube_on_goal'])
    # 「抓碗沿」：夹爪是**故意**偏开的，所以"对齐"要跟"该去的那个点"比，不是跟物体真实位置比。
    # 下面 cube_horizontally_aligned_with_goal 是另一回事（物体对目标），保持用真实位置。
    # RM75 显式捏取：给了捏取点/approach 点就走这套语义（抓取高度=到捏取点 12mm 内）。
    # 有水平接近方向时「对齐」=在 approach 线上且已越过 beside；没有（竖直接近）时
    # 「对齐」=水平上已在捏取点正上方。没给点则回退旧逻辑（lateral_offset_xyz）。
    lgp = state.get('lateral_grasp_pt_xyz'); lap = state.get('lateral_approach_pt_xyz')
    u2 = state.get('lateral_approach_dir_xy')
    if lgp is not None and lap is not None:
        lgp = np.asarray(lgp, float); lap = np.asarray(lap, float)
        if u2 is not None:
            u2 = np.asarray(u2, float)
            d = tcp[:2] - lap[:2]
            proj = float(d @ u2)                 # 沿接近方向的推进量（beside=0, pinch=0.12）
            d_perp = float(np.linalg.norm(d - proj * u2))
            aligned = bool(d_perp < .012 and proj >= -.005)
        else:
            # 竖直接近（RM75 顶抓）：没有水平接近线，对齐 = 水平上已在捏取点正上方
            aligned = bool(np.linalg.norm(tcp[:2] - lgp[:2]) < .012)
        at_grasp = bool(np.linalg.norm(tcp - lgp) < .012)
    else:
        _grasp_pt = cube[:2] + np.asarray(state.get('lateral_offset_xyz', (0.,0.,0.)), float)[:2]
        aligned = bool(np.max(np.abs(tcp[:2]-_grasp_pt))<.012)
        at_grasp = bool(abs(tcp[2]-cube[2])<.009)
    return {'cube_held_by_both_fingers':held,'cube_resting_on_goal':on_goal,
        'gripper_horizontally_aligned_with_cube':aligned,
        'cube_horizontally_aligned_with_goal':bool(np.max(np.abs(cube[:2]-goal[:2]))<.014),
        'cube_at_carrying_height':bool(cube[2]>=.165),
        'fingers_open':bool(state['fingers_opening_m']>.065),
        'gripper_at_grasp_height':at_grasp,
        'gripper_withdrawn':bool(tcp[2]>.15),'cube_contacts':state['cube_contacts']}


def motor_context(state,intent):
    tcp=np.array(state['tcp_xyz']);cube=np.array(state['cube_xyz']);goal=np.array(state['goal_cube_center_xyz'])
    # lift 目标每决策最多抬 60mm（min(0.06, ...)）：旧写法 .18-cube[2] 会在一次 IK 里
    # 一步跳 ~154mm，把「提」变成单次大跳；现在拆成多次温和上提，避免抬升发散。
    targets={'approach':np.r_[cube[:2],max(.14,float(cube[2]+.10))],
        'grasp':cube.copy(),'lift':np.r_[tcp[:2],tcp[2]+min(0.06,max(0.,.18-cube[2]))],
        'carry':tcp+np.r_[goal[:2]-cube[:2],.18-cube[2]],
        'lower':tcp+goal-cube,'release':tcp.copy(),
        'withdraw':np.r_[tcp[:2],.20],'finish':tcp.copy()}
    target=targets[intent]
    if state.get('task_mode')=='lift' and intent=='finish':target=tcp.copy()
    # Approach above obstacles before any lateral translation from a low pose.
    # DISABLED (RM75 droop bug): if intent=='approach' and tcp[2]<.12:target=np.r_[tcp[:2],.14]
    # ==== 本组加的：抓碗沿 ====
    # 沿 Jev-as-Policy 的思路，只改目标点，不改结构/判据。
    # Jev 原来那个场景的物体是 5cm 方块，对着中心抓就行；LIBERO 的碗比夹爪开口还宽，
    # 正对中心压下去，指垫会正好卡在碗沿上（实测 0/10）。
    # 横向偏一点让一指进碗口、一指在碗外，合拢就能夹住碗壁（实测偏 12–25mm 可夹住并提起 13cm）。
    # 只在"物体比夹爪开口宽"时生效 —— 小物体（罐子等）走原来的逻辑，不受影响。
    # RM75 侧向捏取：approach = 近沿外侧 120mm（beside），grasp = 近沿捏取点；
    # 显式给了这两个点就用它们（RM75），否则回退旧的固定 18mm 偏移（LIBERO OSC）。
    if intent in ('approach','grasp') and state.get('object_wider_than_gripper'):
        lgp = state.get('lateral_grasp_pt_xyz'); lap = state.get('lateral_approach_pt_xyz')
        if lgp is not None and lap is not None:
            target = np.asarray(lap if intent == 'approach' else lgp, float)
        else:
            target = target + np.asarray(state.get('lateral_offset_xyz', (0.,0.,0.)), float)
    offset=target-tcp
    positive=('forward','left','up');negative=('backward','right','down')
    relation={a:('aligned' if abs(offset[i])<.007 else (positive[i] if offset[i]>0 else negative[i])) for i,a in enumerate('xyz')}
    return {'selected_intent':intent,'intent_definition':INTENTS[intent],
        'target_relative_to_gripper':relation,'target_offset_m':dict(zip('xyz',offset.round(4).tolist())),
        'facts':geometry(state)},target


# --- system_one 的传输替代：本地 HTTP（结构对齐 TypeSafeClient 的返回）---
class _Choice:
    def __init__(self, d): self.choice=d['choice']; self.confidence=d['confidence']; self.probabilities=d['probabilities']
class _Resp:
    def __init__(self, d): self.choices={k:_Choice(v) for k,v in d['answers'].items()}
def Choice(instructions, criteria): return {'instructions': instructions, 'criteria': criteria}

def system_one(model, state, questions, timeout=300.):
    body=json.dumps({'state': state, 'questions': questions}, ensure_ascii=False).encode('utf-8')
    req=urllib.request.Request(SERVER, data=body, headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return _Resp(json.loads(r.read().decode('utf-8')))


def evaluate(state,observe=None):
    started=time.perf_counter()
    lift_only=state.get('task_mode')=='lift'
    intents={k:INTENTS[k] for k in ('approach','grasp','lift')} if lift_only else dict(INTENTS)
    if lift_only:
        intents['lift']='Cube held by BOTH fingers, below carrying height. Raise vertically.'
        intents['finish']='Cube held by BOTH fingers and already raised to carrying height. Hold the cube still with fingers closed; lifting task complete.'
    intent_state={'task':state['task'],'observed_facts':geometry(state),
        'previous_intent':state.get('previous_intent'),'object_height_m':state['cube_xyz'][2]}
    intent=system_one(model=MODEL,state=intent_state,questions={
        'intent':Choice(instructions='Select the next manipulation intent whose conditions match the observed facts. Use current contact and alignment, not an imagined successful action. '+('Task is ONLY lift: finish only when cube held by both fingers and raised to carrying height.' if lift_only else 'Once cube is held and aligned over goal, lower it; do not choose lift again while lowering. Once cube rests on goal: release, withdraw, finish.'),criteria=intents)})
    intent_done=time.perf_counter();chosen=intent.choices['intent'].choice
    # The arm keeps moving during intent inference. Sample actual geometry again
    # before the dependent motor request instead of using an already old frame.
    motor_observation=observe() if observe else state
    motor_state,target=motor_context(motor_observation,chosen)
    motor_state['intent_definition']=intents[chosen]
    motor_state['task']=state['task']
    questions={}
    for axis,pos,neg in zip('xyz',('forward','left','up'),('backward','right','down')):
        questions[axis]=Choice(instructions=f'Which direction along the {axis.upper()} axis moves the gripper toward the current target? Read ONLY target_relative_to_gripper.{axis}. If aligned, stay. Do not choose a different target or intent.',criteria={
            'positive':f'The target is {pos}; move {pos} along +{axis}.',
            'negative':f'The target is {neg}; move {neg} along -{axis}.',
            'stay':f'The target is aligned along {axis}; no movement along this axis.'})
    questions['fingers']=Choice(instructions='Choose fingers for the selected intent: approach=open; grasp=open while descending and close only when at grasp height; lift/carry/lower=close; release/withdraw=open. '+('finish=close (hold lifted cube).' if lift_only else 'finish=open.')+' Use facts.gripper_at_grasp_height for grasp.',criteria={'open':'Open or keep fingers open.','close':'Close or keep fingers closed.','stay':'Keep current finger opening.'})
    motors=system_one(model=MODEL,state=motor_state,questions=questions)
    return {'model':MODEL,'intent':chosen,'motor':{k:v.choice for k,v in motors.choices.items()},
            'intent_confidence':intent.choices['intent'].confidence,
            'latency_s':time.perf_counter()-started,'intent_latency_s':intent_done-started,
            'motor_latency_s':time.perf_counter()-intent_done,
            'intent_request_state':intent_state,'motor_request_state':motor_state,
            'motor_observation':motor_observation,
            'reference_target_xyz':target.tolist(),'api_calls':2,'policy_version':'streaming_text_geometry_v3'}


# ============================================================================
# 第二段：数据来源 —— LIBERO obs/sim  →  上面那段要的 state
#   对照 Jev-as-Policy/app.py 的 Lab.observation()，只换字段来源
# ============================================================================
def body_geom_ids(model, body_id):
    """app.py 用单个 self.cube_geom；LIBERO 的物体是一个 body 带多个 geom。"""
    adr = int(model.body_geomadr[body_id]); num = int(model.body_geomnum[body_id])
    return set(range(adr, adr + num))


def object_center_offset(env, name):
    """物体**几何中心**相对其 body 原点的偏移。

    为什么需要：Jev 场景里 cube_xyz 是立方体的**中心**（app.py 自己的 observation 写着
    `cube_bottom_height = cube[2]-.025`，5cm 立方体）。而 LIBERO 的 `{obj}_pos` 是
    **body 原点**，物体物理落定后它与桌面只差几毫米 —— 直接当中心用，`grasp`
    就会把夹爪一路压到桌面上，指垫夹在物体中上部，一闭合就滑脱（已实测复现）。

    robosuite 的 `obj.bottom_offset/top_offset` 在这里全是同一个占位值
    （实测碗/盘/饼干/小碟四个物体都是 -0.06/+0.04），不能用。所以直接从
    sim 里量几何体的真实包围盒：box 用八个角点精确算，mesh 用顶点算。
    """
    cache = env.__dict__.setdefault('_obj_center_off', {})
    if name in cache:
        return cache[name]
    import itertools
    import mujoco
    m = env.env.sim.model; d = env.env.sim.data
    b = m.body_name2id(f'{name}_main')
    origin = np.asarray(d.body_xpos[b], float)
    adr, num = int(m.body_geomadr[b]), int(m.body_geomnum[b])
    corners = np.array(list(itertools.product((-1., 1.), repeat=3)))     # (8,3)
    lo = np.full(3, np.inf); hi = np.full(3, -np.inf)
    for g in range(adr, adr + num):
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
    off = (lo + hi) / 2.0 - origin
    cache[name] = off
    return off


def object_aabb(env, name):
    """调试用：物体的世界空间包围盒 (lo, hi)。"""
    import itertools
    import mujoco
    m = env.env.sim.model; d = env.env.sim.data
    b = m.body_name2id(f'{name}_main')
    adr, num = int(m.body_geomadr[b]), int(m.body_geomnum[b])
    corners = np.array(list(itertools.product((-1., 1.), repeat=3)))
    lo = np.full(3, np.inf); hi = np.full(3, -np.inf)
    for g in range(adr, adr + num):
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
    return lo, hi


def table_top_z(env):
    """桌面高度，作为 z 原点。

    为什么需要：geometry() 里的 .165 / .15 和 motor_context() 里的 .14 / .18 / .20
    都是**绝对高度常量**，它们是在 Jev 那个"桌面 = z 0"的场景里标定的。
    LIBERO 的桌面在 z≈0.87，直接套会把这些事实全判成 True。
    所以：z 在进入被照搬的代码前减掉桌面高度，出来后再加回去。
    常量一个字不改。x/y 不需要换 —— 被照搬的代码里它们只以差值出现。

    取的是**静止物体的底面**：libero_spatial 有桌子（0.9），libero_object 的场地
    只有地板 —— 写死 geom 名会挂。用源/目标物体静止时的底面作为支撑面，与场地无关、自标定。
    （不用"所有物体取最小"：basket 这类网格的碰撞体会伸到地板以下，会把 z0 拉偏 4cm。）
    调用前场景必须已经静止（rollout 里会先跑 SETTLE_STEPS 步），且物体尚未被抬起。
    """
    # 不缓存：调用时机不同（物体有没有落定）会得到不同的值，缓存过一次之后就再也改不回来了。
    bots = []
    for n in (env.__dict__.get('_z0_names') or ()):
        try:
            bots.append(float(object_aabb(env, n)[0][2]))
        except Exception:
            pass
    if not bots:
        for n in list(getattr(env.env, 'obj_body_id', {}) or {}):
            try:
                bots.append(float(object_aabb(env, n)[0][2]))
            except Exception:
                pass
    if not bots:
        raise ValueError('量不到任何物体的底面，无法确定支撑面高度')
    return min(bots)


FINGER_LEFT = ('leftfinger', 'finger_joint1')
FINGER_RIGHT = ('rightfinger', 'finger_joint2')

# --- 抓碗沿用到的两个实测量（都不是猜的）---
def grip_open_m(env):
    """夹爪张到最大时两指垫的间距。臂复位时就是全开的，直接量。"""
    cache = env.__dict__.setdefault('_grip_open', {})
    m = env.env.sim.model; d = env.env.sim.data
    names = [m.body_id2name(i) or '' for i in range(m.nbody)]
    tips = [n for n in names if 'finger' in n and 'tip' in n]
    if len(tips) < 2:
        raise ValueError('找不到指垫 body，量不了夹爪开口')
    p = [np.asarray(d.body_xpos[m.body_name2id(n)], float) for n in sorted(tips)[:2]]
    # 取见过的最大值：夹爪开着的时候量才是"开口"，闭合时量到的是小值
    cache['v'] = max(cache.get('v', 0.0), float(np.linalg.norm(p[0] - p[1])))
    return cache['v']


def pad_debug(env, src):
    """诊断用：两个指垫各自离物体轴心的半径，看它们到底落在哪。"""
    m = env.env.sim.model; d = env.env.sim.data
    tips = sorted(n for n in ((m.body_id2name(i) or '') for i in range(m.nbody))
                  if 'finger' in n and 'tip' in n)[:2]
    if len(tips) < 2:
        return '?'
    p = [np.asarray(d.body_xpos[m.body_name2id(n)], float) for n in tips]
    c = np.asarray(env.env._get_observations()[f'{src}_pos'], float) + object_center_offset(env, src)
    r = [round(float(np.hypot(*(q[:2] - c[:2]))) * 100, 2) for q in p]
    return (f"垫z={[round(float(q[2]), 4) for q in p]} 垫半径={r}cm 垫距="
            f"{np.linalg.norm(p[0] - p[1]) * 100:.2f}cm 物体心z={c[2]:.4f}")


def object_width_xy(env, name):
    """物体在水平面上的最大外廓（取 x/y 两个方向里大的那个）。"""
    lo, hi = object_aabb(env, name)
    return float(max(hi[0] - lo[0], hi[1] - lo[1]))


# 「抓碗沿」的横向偏移量。实测 LIBERO 那个碗在 12–25 mm 都能夹住、提起 13 cm，
# 取中间值。方向暂时固定沿世界 +y（碗是近似轴对称的，取哪个方向都行）。
LATERAL_OFFSET_M = 0.018
LATERAL_OFFSET_DIR_XY = (0.0, 1.0)


def _touch(contacts, keys):
    return any(any(k in c for k in keys) for c in contacts)


def _per_obj_z0():
    """实验开关（环境变量 PER_OBJ_Z0=1）：每个物体用自己的支撑面当 z 原点。

    背景（2026-10-08）：table_top_z() 取 min(src 底面, tgt 底面)。物体在柜顶
    （底面 1.1264）、目标在桌面（0.9）时 z0 被取成 0.9，照搬来的高度判据
    （geometry 的 .165/.15，按"桌面=0"标定）开局就为真 —— 模型拿到自相矛盾的
    事实，空转到超时（抽屉/柜顶任务系统性失败的疑因）。
    开启后：cube 减 src 自己的底面、goal 减 tgt 自己的底面、tcp 跟 cube 同一原点。
    仅实验用开关；不设时行为与实验前完全一致。
    """
    return os.environ.get('PER_OBJ_Z0') == '1'


def _bottom_z(env, name, default):
    """实验开关用：量物体当前底面；量不到（名字没有 _main body 等）就退回 default。"""
    try:
        return float(object_aabb(env, name)[0][2])
    except Exception:
        return float(default)


def observation(env, src, tgt, task, previous_intent=None, z0=None):
    u = env.env; sim = u.sim; m = sim.model
    obs = u._get_observations()
    if z0 is None: z0 = table_top_z(env)
    tcp = np.asarray(obs['robot0_eef_pos'], float).copy()
    # body 原点 → 几何中心（Jev 的 cube_xyz 是中心）
    cube = np.asarray(obs[f'{src}_pos'], float) + object_center_offset(env, src)
    goal = np.asarray(obs[f'{tgt}_pos'], float) + object_center_offset(env, tgt)
    if _per_obj_z0():
        # ==== 实验开关（PER_OBJ_Z0=1）：每个物体用自己的支撑面当 z 原点 ====
        # 支撑面是 rollout() 落定后量**一次**存下的（env._z0_per_obj）——不能每次
        # 现量：物体被抬起后它自己的底面跟着涨，抬升高度就永远看不见了。
        z_src, z_tgt = (env.__dict__.get('_z0_per_obj')
                        or (_bottom_z(env, src, z0), _bottom_z(env, tgt, z0)))
        tcp[2] -= z_src; cube[2] -= z_src; goal[2] -= z_tgt
    else:
        tcp[2] -= z0; cube[2] -= z0; goal[2] -= z0      # 换到 Jev 的坐标原
    q = np.asarray(obs['robot0_gripper_qpos'], float)

    src_geoms = body_geom_ids(m, m.body_name2id(f'{src}_main'))
    contacts = []; contact_geoms = []
    for c in sim.data.contact:
        g1, g2 = int(c.geom1), int(c.geom2)
        if g1 in src_geoms or g2 in src_geoms:
            other = g2 if g1 in src_geoms else g1
            body = int(m.geom_bodyid[other])
            nm = m.body_id2name(body) or m.geom_id2name(other) or str(other)
            contacts.append(nm)
            contact_geoms.append(m.geom_id2name(other))

    # app.py: 'left_finger'/'right_finger' 两个子串。
    # robosuite 里手指有**两套 body 名**，实测都会出现：
    #   夹爪整体接触  -> gripper0_leftfinger / gripper0_rightfinger
    #   指垫接触      -> gripper0_finger_joint1_tip / gripper0_finger_joint2_tip
    # 只匹配前者会让"已经夹住了"永远判成 False —— 模型因此卡在 grasp 空转，从不 lift。
    both = (_touch(contacts, FINGER_LEFT) and _touch(contacts, FINGER_RIGHT))
    # app.py: 'goal' in contact_geoms  → LIBERO 的目标物体 geom 前缀
    on_goal = bool(any(g and g.startswith(tgt) for g in contact_geoms)
                   and np.linalg.norm(cube[:2] - goal[:2]) < .045)

    # 抓碗沿：物体外廓 vs 夹爪开口，两个都是实测的
    ow = object_width_xy(env, src)
    gop = grip_open_m(env)
    wide = bool(ow > gop)
    lat = np.array([LATERAL_OFFSET_DIR_XY[0] * LATERAL_OFFSET_M,
                    LATERAL_OFFSET_DIR_XY[1] * LATERAL_OFFSET_M, 0.0]) if wide \
        else np.zeros(3)

    return {'task': task, 'task_mode': 'place',
            'source': 'MuJoCo ground-truth numeric geometry and contact, not image perception',
            'units': 'metres', 'axes': {'x': 'forward', 'y': 'left', 'z': 'up'},
            'tcp_xyz': tcp.round(4).tolist(), 'cube_xyz': cube.round(4).tolist(),
            'goal_cube_center_xyz': goal.round(4).tolist(),
            'cube_minus_tcp': (cube - tcp).round(4).tolist(),
            'goal_minus_cube': (goal - cube).round(4).tolist(),
            'cube_contacts': sorted(set(contacts)),
            'cube_contact_geoms': contact_geoms,
            'fingers_opening_m': round(float(q[0] - q[1]), 4),
            'raw_gripper_qpos': q.round(5).tolist(),
            'both_fingers_contact': bool(both),
            'cube_on_goal': on_goal,
            # 抓碗沿：物体比夹爪开口宽时，approach/grasp 的目标点横向偏一点。
            # 这是**实测**的两个量（夹爪开口、物体外廓），不是阈值猜的。
            'object_wider_than_gripper': bool(wide),
            'lateral_offset_xyz': lat.tolist(),
            'object_width_m': round(float(ow), 4),
            'gripper_open_m': round(float(gop), 4),
            'previous_intent': previous_intent, 'sim_time_s': float(sim.data.time)}


# --- 照搬 app.py physics_loop 的伺服；只换执行器（IK+力矩 → LIBERO OSC_POSE）---
SPEED_M_S = .14
SERVO_INTERVAL_S = .020
MAX_SERVO_SUBSTEP_M = .020
INTENT_EXPIRY_S = 3.0
SLOW_SPEED_M_S = .06
GRIP_ACTION_OPEN = -1.0     # robosuite: -1 张开，+1 闭合（自检里实证）
GRIP_ACTION_CLOSE = 1.0
GRIP_MOVING_EPS_M = 5e-4    # 一步内开合量变化超过它，就算"手指还在动"


def command(result, state, control_dt, prev_fingers_m=None):
    """出 7 维 OSC_POSE。位移由限速伺服给出，模型只决定方向符号。

    state['tcp_xyz'] 已经在 Jev 坐标系里（z 以桌面为 0），所以下面 .065 这个
    判断与 app.py 完全一致，不需要再改。delta 是差值，本就与原点无关。
    """
    intent = result['intent']; motor = result['motor']
    tcp = np.array(state['tcp_xyz'])

    sign = np.array([{'positive': 1, 'negative': -1, 'stay': 0}[motor[a]] for a in 'xyz'], float)
    reference = np.array(result['reference_target_xyz'], float)
    err = reference - tcp

    speed = SPEED_M_S
    if intent in ('grasp', 'lower') and tcp[2] < .065:      # app.py 原文
        speed = SLOW_SPEED_M_S
    advance = speed * control_dt                       # .14*.05 = 7mm / 步
    delta = np.where(err * sign > 0, sign * np.minimum(np.abs(err), advance), 0.)

    # ==== 本组加的：先合拢、再动 ====
    # 抓碗沿时，手指必须在**合拢的那个高度**把碗壁夹住；手臂一边合一边升，
    # 垫中点会抬到碗口最宽的地方，合拢就把碗挤出去。
    # 实测对照：停稳再合 → 提起 13.7cm；边合边升 → 滑脱。
    # 规则本身是自终止的：手指停住了（开合量不再变化）就恢复正常伺服，
    # 所以夹住碗（开合量卡在 6cm 不再变小）也能正常上升。
    if (motor['fingers'] == 'close' and prev_fingers_m is not None
            and abs(state['fingers_opening_m'] - prev_fingers_m) > GRIP_MOVING_EPS_M):
        delta = np.zeros(3)

    a = np.zeros(7)
    a[:3] = delta / np.array([.05, .05, .05])
    a[3:6] = 0.0                                       # 保持姿态（app.py 如此）
    a[6] = {'open': GRIP_ACTION_OPEN, 'close': GRIP_ACTION_CLOSE, 'stay': 0.0}[motor['fingers']]
    return a, delta


# ============================================================================
# 第三段：滚动
# ============================================================================
def parse_objects(obs, task):
    """从任务文本解析 source/target（沿用已验证 5/5 的那套正则）。"""
    import re
    names = [k[:-4] for k in obs if k.endswith('_pos') and not k.startswith('robot0') and '_to_' not in k]
    t = task.lower()
    def desc_of(n): return n.rsplit('_', 1)[0].replace('_', ' ')
    def match(desc):
        dw = set(desc.split()); best, bs = None, 0
        for n in names:
            s = len(dw & set(desc_of(n).split()))
            if s > bs: best, bs = n, s
        return best if bs > 0 else None
    m_src = re.search(r'pick up (?:the )?(.+?)(?: between| in | on | from | and |$)', t)
    m_tgt = re.search(r'(?:place|put) (?:it )?(?:on|in|into) (?:the )?(.+?)$', t)
    src = match(m_src.group(1).strip()) if m_src else None
    tgt = match(m_tgt.group(1).strip()) if m_tgt else None
    eef = np.asarray(obs['robot0_eef_pos'], float)
    if src is None:
        d = {n: np.linalg.norm(eef - np.asarray(obs[n + '_pos'], float)) for n in names}
        src = min(d, key=d.get)
    if tgt is None or tgt == src:
        s = np.asarray(obs[f'{src}_pos'], float)
        d = {n: np.linalg.norm(s - np.asarray(obs[n + '_pos'], float)) for n in names if n != src}
        tgt = min(d, key=d.get) if d else None
    return src, tgt, names


# ----------------------------------------------------------------------------
# 官方数据源：src/tgt 和指令文本都从 bddl 读，不从文件名/描述词猜。
#
# 为什么必须这样（2026-10-08 实测，LIBERO-Pro `_task` 轴 0/10 的真因）：
#   1) `_task` 轴的 bddl 把 goal 换成了**另一个黑碗** —— 官方
#      goal_state = [['on','akita_black_bowl_2','plate_1']]、obj_of_interest = ['akita_black_bowl_2']，
#      而 parse_objects 按"描述词重叠"匹配，两个碗描述**完全相同**（"akita black bowl"），
#      并列时取列表靠前的一个 → 系统性选中 bowl_1。
#      结果：模型搬对了动作、搬错了碗；我们自己的 cube_on_goal 判 True，
#      官方 check_success() 判 False。
#   2) `_task` 轴的官方 :language 是 "Pick the akita black bowl **not** between ..."，
#      和文件名拼出来的文本不一样 —— 用文件名当指令等于喂错题面。
#   LIBERO 的 check_success() 按的就是 parsed_problem['goal_state']，
#   所以它才是"该动哪个物体"的权威来源，不是我们的文本匹配。
# 其余轴（原版/spatial/swap/object/lan）两者一致，改成读官方**不改变**已有结论。
# ----------------------------------------------------------------------------

def _parsed_problem(env):
    return getattr(getattr(env, "env", env), "parsed_problem", None) or {}


def official_goal_objects(env):
    """从 bddl 的 :goal 里解出 (src, tgt)。解不出来返回 (None, None)，由调用方兜底。"""
    goal = _parsed_problem(env).get("goal_state") or []
    flat = []

    def walk(x):
        if isinstance(x, (list, tuple)):
            if x and not isinstance(x[0], (list, tuple)):
                flat.append([str(v) for v in x])
            for y in x:
                walk(y)

    walk(goal)
    for p in flat:
        if len(p) >= 3 and p[0].lower() in ("on", "in", "into") and p[1] != p[2]:
            return p[1], p[2]
    return None, None


def official_language(env):
    """bddl 的官方指令文本（:language）。取不到返回 None。

    ⚠️ LIBERO 把它解析成 **token 列表**存在 `parsed_problem['language_instruction']`
    （不是 `['language']`）—— 2026-10-08 实测：后者根本不存在，会静默退回文件名文本，
    于是 `_task` 轴上喂给模型的指令是 "…between…"，而官方是 "…**not** between…"。
    """
    plan = _parsed_problem(env)
    lang = plan.get("language_instruction") or plan.get("language")
    if isinstance(lang, (list, tuple)):
        lang = " ".join(str(w) for w in lang)
    if not lang:
        return None
    lang = str(lang).strip()
    return lang[:1].upper() + lang[1:] if lang else None


def resolve_task(env, obs, task_file):
    """统一的解析入口：官方优先，文本匹配兜底。

    返回 (task_text, src, tgt, how)；`how` 分开写清**指令**和**物体**各自来自哪里 ——
    合成一个 "official" 会掩盖"指令其实退回了文件名"这种情况（踩过）。
    """
    task = official_language(env)
    lang_how = "官方指令" if task else "文件名文本(兜底)"
    if not task:
        task = task_file
    if os.environ.get("FORCE_TASK_TEXT") == "file":     # A/B 用：强制退回文件名文本
        task, lang_how = task_file, "文件名文本(强制)"
    src, tgt = official_goal_objects(env)
    goal_how = "官方goal"
    if not (src and tgt):
        src, tgt, _ = parse_objects(obs, task)
        goal_how = "文本匹配(兜底)"
    return task, src, tgt, f"{lang_how} / {goal_how}"


SETTLE_STEPS = 30          # env.reset() 后物体悬在半空，要先落定才好量支撑面


def rollout(env, task, src, tgt, control_dt, max_decisions=100, log=None, on_step=None):
    history = []
    previous_intent = None
    for _ in range(SETTLE_STEPS):                      # 落定（合上夹爪会碰坏场景，所以保持张开）
        a = np.zeros(7); a[6] = -1.0
        env.step(a)
    env.__dict__['_z0_names'] = (src, tgt)
    z0 = table_top_z(env)
    if _per_obj_z0():   # 实验开关：src/tgt 各自的支撑面，落定时量一次（见 observation()）
        env.__dict__['_z0_per_obj'] = (_bottom_z(env, src, z0), _bottom_z(env, tgt, z0))
    if log:
        det = {}
        for n in (src, tgt):
            try:
                det[n] = round(float(object_aabb(env, n)[0][2]), 4)
            except Exception as e:
                det[n] = f'ERR {e}'
        log(f"z0={z0:.4f}  各物体底面={det}  "
            f"cube_world_z={np.asarray(env.env._get_observations()[f'{src}_pos'], float)[2]:.4f}")
    prev_fingers_m = None          # 跨决策保留，用来判断"手指还在不在动"
    for k in range(max_decisions):
        state = observation(env, src, tgt, task, previous_intent, z0=z0)
        if log:
            g = geometry(state)
            log(f"[{k:03d}] eef={np.round(state['tcp_xyz'],3).tolist()} "
                f"cube={np.round(state['cube_xyz'],3).tolist()} "
                f"open={state['fingers_opening_m']} held={g['cube_held_by_both_fingers']} "
                f"on_goal={g['cube_resting_on_goal']} contacts={state['cube_contacts']}"
                + (f"  [垫: {pad_debug(env, src)}]" if g['cube_held_by_both_fingers'] or
                   state['fingers_opening_m'] < .075 else ""))

        result = evaluate(state, observe=lambda: observation(env, src, tgt, task, previous_intent, z0=z0))
        previous_intent = result['intent']
        history.append(result)

        if result['intent'] == 'finish':
            if log: log(f"[{k:03d}] -> finish")
            break

        # app.py: 命令在下一次模型返回前一直有效；按本次决策的实际耗时决定执行几步
        n_steps = int(round(result['latency_s'] / control_dt))
        n_steps = max(1, min(n_steps, int(INTENT_EXPIRY_S / control_dt)))
        for _ in range(n_steps):
            st = observation(env, src, tgt, task, previous_intent, z0=z0)
            a, delta = command(result, st, control_dt, prev_fingers_m=prev_fingers_m)
            prev_fingers_m = st['fingers_opening_m']
            env.step(a)
            if on_step is not None:
                on_step(k, result['intent'])

        if log:
            log(f"[{k:03d}] intent={result['intent']:9s} motor={result['motor']} "
                f"target={np.round(result['reference_target_xyz'],3).tolist()} "
                f"delta={np.round(delta,4).tolist()} steps={n_steps} {result['latency_s']:.2f}s")

    success = bool(env.check_success())
    return {'success': success, 'decisions': len(history), 'history': history}


# ============================================================================
# 自检：定标 + 验证数据来源（不跑模型，先看事实对不对）
# ============================================================================
def selftest(bddl, task, env):
    out = []
    def W(*a):
        s = ' '.join(str(x) for x in a); print(s, flush=True); out.append(s)
    u = env.env; sim = u.sim; m = sim.model
    obs = u._get_observations()
    src, tgt, names = parse_objects(obs, task)
    W('TASK   :', task)
    W('候选   :', names)
    W('source :', src, '-> body', f'{src}_main')
    W('target :', tgt, '-> body', f'{tgt}_main')
    W('time   :', task)

    def grip(tag, n, a6):
        for _ in range(n):
            a = np.zeros(7); a[6] = a6; env.step(a)
        o = u._get_observations(); q = np.asarray(o['robot0_gripper_qpos'], float)
        W(f'  {tag:8s} qpos={q.round(5).tolist()}  sum={q.sum():.5f}  diff(q0-q1)={q[0]-q[1]:.5f}  abs2={2*abs(q[0]):.5f}')
    W('--- 夹爪定标（robosuite action[6]: -1 张开 / +1 闭合）---')
    grip('a6=-1.0', 25, -1.0)
    grip('a6=+1.0', 25, +1.0)
    grip('a6=-1.0', 25, -1.0)

    W('--- 桌面高度 z0 =', round(table_top_z(env), 4), '（z 换算成 Jev 原点后的基准）---')
    W('--- 各物体真实包围盒（校验 body 原点→几何中心 的换算）---')
    for nm in names:
        lo, hi = object_aabb(env, nm)
        off = object_center_offset(env, nm)
        W(f'  {nm:32s} z∈[{lo[2]:.4f}, {hi[2]:.4f}] 半高={(hi[2]-lo[2])/2:.4f} '
          f'中心={((lo[2]+hi[2])/2):.4f} 原点={u.sim.data.body_xpos[m.body_name2id(nm+"_main")][2]:.4f} '
          f'偏移={np.round(off,4).tolist()}')
    W('--- reset 后的 observation()（已是 Jev 坐标）---')
    st = observation(env, src, tgt, task)
    W('  ', {k: st[k] for k in ('tcp_xyz', 'cube_xyz', 'goal_cube_center_xyz',
                                'fingers_opening_m', 'both_fingers_contact',
                                'cube_on_goal', 'cube_contacts')})
    W('  facts =', geometry(st))

    # --- 用真值路点脚本化抓放一次，验证整条数据来源链（不花模型调用）---
    # 伺服限速与 command() 同一条规则（7mm/步 @20Hz = 14cm/s），否则会把物体撞飞
    W('--- 脚本化抓放：验证 both_fingers_contact / cube_on_goal ---')
    def servo(target, n, grip, rate=.007):
        for _ in range(n):
            o = u._get_observations()
            eef = np.asarray(o['robot0_eef_pos'], float)
            a = np.zeros(7)
            a[:3] = np.clip(np.asarray(target, float) - eef, -rate, rate) / .05
            a[6] = grip
            env.step(a)
    c = np.asarray(u._get_observations()[f'{src}_pos'], float)
    gpt = np.asarray(u._get_observations()[f'{tgt}_pos'], float)
    for tag, wp, n, grip in (('above cube', np.r_[c[:2], c[2] + .10], 80, -1.0),
                             ('settle',    np.r_[c[:2], c[2] + .10], 20, -1.0),
                             ('at cube',   np.r_[c[:2], c[2] + .005], 80, -1.0),
                             ('settle2',   np.r_[c[:2], c[2] + .005], 20, -1.0),
                             ('close',     np.r_[c[:2], c[2] + .005], 40, +1.0),
                             ('lift',      np.r_[c[:2], c[2] + .16], 70, +1.0),
                             ('over goal', np.r_[gpt[:2], gpt[2] + .16], 90, +1.0),
                             ('lower',     np.r_[gpt[:2], gpt[2] + .06], 70, +1.0),
                             ('open',      np.r_[gpt[:2], gpt[2] + .06], 40, -1.0)):
        servo(wp, n, grip)
        s = observation(env, src, tgt, task)
        facts = geometry(s)
        W(f'  [{tag:10s}] open={s["fingers_opening_m"]:.4f} '
          f'held={facts["cube_held_by_both_fingers"]} on_goal={facts["cube_resting_on_goal"]} '
          f'carry_h={facts["cube_at_carrying_height"]} withdrawn={facts["gripper_withdrawn"]} '
          f'contacts={s["cube_contacts"]}')
    servo(np.r_[gpt[:2], gpt[2] + .20], 40, -1.0)
    s = observation(env, src, tgt, task)
    W('  [retreat   ] facts =', geometry(s))
    W('  env.check_success() =', bool(env.check_success()))
    return out, src, tgt


if __name__ == '__main__':
    import os, sys, io
    os.environ.setdefault('MUJOCO_GL', 'egl')
    sys.path.insert(0, '/root/autodl-tmp/LIBERO')
    from libero.libero.envs import OffScreenRenderEnv

    idx = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    B = '/root/autodl-tmp/LIBERO/libero/libero/bddl_files/libero_spatial'
    f = sorted(x for x in os.listdir(B) if x.endswith('.bddl'))[idx]
    task = f[:-len('.bddl')].replace('_', ' ')
    env = OffScreenRenderEnv(bddl_file_name=os.path.join(B, f),
                             camera_heights=128, camera_widths=128)
    env.reset()
    lines, src, tgt = selftest(f, task, env)
    io.open('/root/autodl-tmp/bridge_selftest.txt', 'w', encoding='utf-8').write('\n'.join(lines))
    env.close()
    print('SELFTEST DONE', flush=True)
