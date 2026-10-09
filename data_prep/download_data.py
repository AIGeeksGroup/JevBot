"""
下载 LIBERO 官方示范数据（HDF5）。

直接走 Hugging Face，【不需要安装 LIBERO】—— 不用 robosuite / mujoco / 仿真器。

数据源：hf dataset `yifengzhu-hf/LIBERO-datasets`（LIBERO 官方下载脚本里写死的 HF 镜像）

大小（实测，2026-10-06）：
    libero_spatial   6.24 GB   10 文件
    libero_object    7.44 GB   10 文件
    libero_goal      6.37 GB   10 文件
    libero_10       13.73 GB   10 文件
    ────────────────────────────────
    四套件合计       33.78 GB   40 文件
    libero_90       66.66 GB   90 文件   ← 不是评测目标，永远别下

用法：
    python download_data.py                      # 默认只下 libero_spatial（6.2 GB，最快出结果）
    python download_data.py --suites all         # 四套件全下（33.8 GB）
    python download_data.py --suites libero_spatial libero_object
    python download_data.py --list                # 只列大小，不下载

下完跑：python run_audit.py --data ./data/libero --out ./out
"""

import argparse
import sys
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

HF_REPO = "yifengzhu-hf/LIBERO-datasets"
# 标准四套件，顺序 = 从小到大（先下完先能跑）
SUITES = ["libero_spatial", "libero_goal", "libero_object", "libero_10"]
SKIP = ["libero_90"]


def list_sizes() -> dict[str, tuple[int, int]]:
    """返回 {suite: (文件数, 字节数)}。"""
    from huggingface_hub import HfApi
    info = HfApi().dataset_info(HF_REPO, files_metadata=True)
    out: dict[str, tuple[int, int]] = {}
    for s in info.siblings:
        if "/" not in s.rfilename:
            continue
        suite = s.rfilename.split("/")[0]
        n, b = out.get(suite, (0, 0))
        out[suite] = (n + 1, b + (s.size or 0))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="./data/libero", help="数据存放目录")
    ap.add_argument("--suites", nargs="*", default=["libero_spatial"],
                    help='要下的套件。可用 "all" 表示标准四套件（不含 libero_90）')
    ap.add_argument("--list", action="store_true", help="只列大小")
    ap.add_argument("--yes", action="store_true", help="不问，直接下")
    args = ap.parse_args()

    sizes = list_sizes()
    print("=== HF 仓库里的套件 ===")
    for k in sorted(sizes):
        n, b = sizes[k]
        tag = "  ← 不是评测目标，跳过" if k in SKIP else ""
        print(f"  {k:16s} {n:3d} 文件  {b/1e9:6.2f} GB{tag}")
    print()

    if args.list:
        return

    suites = SUITES if args.suites == ["all"] else args.suites
    bad = [s for s in suites if s not in sizes]
    if bad:
        print(f"!! 未知套件：{bad}。可用：{sorted(sizes)}")
        sys.exit(1)
    if any(s in SKIP for s in suites):
        print("!! libero_90 不是评测目标，已从列表里去掉")
        suites = [s for s in suites if s not in SKIP]

    total = sum(sizes[s][1] for s in suites)
    print(f"=== 将要下载：{', '.join(suites)} ===")
    print(f"    合计 {total/1e9:.2f} GB")
    if not args.yes:
        ans = input("继续？(y/n) ").strip().lower()
        if ans != "y":
            print("已取消。")
            return

    from huggingface_hub import snapshot_download
    dest = Path(args.dir).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    print(f"\n下到：{dest}\n")

    for s in suites:
        print(f"--- {s} ---")
        snapshot_download(
            repo_id=HF_REPO,
            repo_type="dataset",
            local_dir=str(dest),
            allow_patterns=[f"{s}/*"],          # 只下这个套件，别的目录不碰
            max_workers=8,
        )

    files = sorted(dest.rglob("*_demo.hdf5"))
    print(f"\n=== 完成：找到 {len(files)} 个 *_demo.hdf5 ===")
    expect = 10 * len(suites)
    if len(files) < expect:
        print(f"!! 预期 {expect} 个（每套件 10 个任务），实际 {len(files)} 个")
    print(f"\n下一步：python run_audit.py --data {dest} --out ./out")

    # 顺带报一下实际占了多少盘
    got = sum(f.stat().st_size for f in files)
    print(f"实际占用：{got/1e9:.2f} GB")


if __name__ == "__main__":
    main()
