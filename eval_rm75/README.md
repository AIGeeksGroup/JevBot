# RM75 评测代码（eval_rm75）

LIBERO-Pro 评测用的 RM75 仿真推理代码。抓取已修通（2026-10-10 验证 50ep 100% 成功率，完整 episode：approach→grasp→lift→carry→lower→release→withdraw→finish）。

## 文件

| 文件 | 作用 |
|---|---|
| `libero_rm75_policy.py` | 评测主程序（策略闭环 + 6-DOF 侧面抓 IK + 重力补偿） |
| `libero_bridge.py` | 意图状态机 + 几何判断 + motor 输出（INTENTS/geometry/motor_context） |
| `libero_rm75.xml` | RM75 场景（MuJoCo MJCF） |
| `libero_rm75_render.py` | 场景生成/渲染 |
| `swap_robot.py` | 把 LIBERO 场景里的 Panda 换成本 RM75 |
| `rm75.xml` | RM75 本体的 MJCF 定义 |
| `model_server.py` | fp4 模型推理服务（FastAPI，8899 端口） |
| `pilot_1x50.sh` | 50ep 批量跑脚本 |
| `env_dump.npz` | 初始位形 |
| `rm_models/RM75/.../meshes/*.obj` | RM75 的 8 个碰撞/视觉网格 |

## 依赖

1. **LIBERO 环境**：robosuite + mujoco + bddl + libero 源码。装好 LIBERO 后，它的 assets 在 `<LIBERO>/libero/libero/assets/`。
2. **model_server 依赖**：torch + transformers + flash-linear-attention + safetensors（fp4 推理）。
3. **fp4 模型**：`Maincode/matilda-jev-fp4`（17GB）。

## 路径适配（必须做）

`libero_rm75.xml` 里的 mesh/asset 路径是硬编码的绝对路径（`/root/autodl-tmp/...`），你机器上要改：

- RM75 mesh：`/root/autodl-tmp/rm_models/RM75/urdf/RM75-6F/meshes/*.obj` → 改成你放 mesh 的实际路径（mesh 在本目录 `rm_models/` 下）
- LIBERO assets：`/root/autodl-tmp/LIBERO/libero/libero/assets/...` → 改成你 LIBERO 源码的实际路径

一行 sed 就能替换，例如：
```bash
sed -i 's|/root/autodl-tmp/rm_models|./rm_models|g; s|/root/autodl-tmp/LIBERO/libero/libero|/your/path/to/LIBERO/libero/libero|g' libero_rm75.xml
```

## 跑法

```bash
# 1. 启动 model_server（fp4 推理）
cd /path/to/eval_rm75
nohup python model_server.py > server.log 2>&1 &
curl http://127.0.0.1:8899/health   # 确认 ok

# 2. 跑单集（验证环境）
MUJOCO_GL=egl /path/to/libero_env/bin/python libero_rm75_policy.py

# 3. 跑 50ep
MUJOCO_GL=egl bash pilot_1x50.sh
```

## 注意

- 目前只适配了"夹起黑色碗放到盘子"这一个任务（`akita_black_bowl` → `plate`）。完整 LIBERO-Pro 有 40 个任务，policy 需要泛化（目标物体、目标位置都不同）。
- fp4 推理在 AMD MI325X（ROCm）上有兼容问题（flash-linear-attention 是 CUDA Triton），需重配。
