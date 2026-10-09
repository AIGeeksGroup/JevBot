"""
离散化方案（discretization schemes）。

每个方案把一段连续动作（一个 chunk）编码成"若干道 ≤255 选项的选择题"的答案，
再解码回动作。审计就是量：这个来回一趟，损失了多少。

单位约定（LIBERO / robosuite OSC_POSE）：
    动作值域 [-1, 1]
    位置：1.0 = output_max 0.05 m = 50 mm      -> Δaction * 50 = 毫米
    旋转：1.0 = output_max 0.5 rad = 28.6479°  -> Δaction * 28.6479 = 度
    夹爪：±1（LIBERO 原始约定 +1 = 闭合）

输入 chunks 形状：[N, H, 7]，7 = 3 位置 + 3 旋转(rotvec) + 1 夹爪
H = 一次决策覆盖的步数。
"""

import numpy as np

POS_DIM = 6          # 前 6 维是位姿
GRIP_DIM = 6         # 第 7 维（index 6）是夹爪
MM_PER_UNIT = 50.0   # 位置：1.0 -> 50 mm
DEG_PER_UNIT = 28.6479  # 旋转：1.0 -> 28.6479°
EPS = 1e-8


# --------------------------------------------------------------------------
# 工具
# --------------------------------------------------------------------------

def quantile_edges(x, n_bins):
    """按分位数切 n_bins 格，返回 n_bins+1 个边界。"""
    qs = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.quantile(x, qs).astype(np.float64)
    # 处理退化（某维几乎全是同一个值）
    if edges[-1] - edges[0] < EPS:
        edges = np.linspace(edges[0] - 0.5, edges[0] + 0.5, n_bins + 1)
    # 去重（分位数可能撞在一起）
    edges = np.maximum.accumulate(edges)
    dup = np.diff(edges) < 1e-12
    if dup.any():
        edges[1:][dup] = edges[:-1][dup] + 1e-9
    return edges


def uniform_edges(lo, hi, n_bins):
    return np.linspace(lo, hi, n_bins + 1)


def bin_centroids(x, edges):
    """每个格子里样本的质心，作为该格的代表值。空格子用格中点。"""
    n_bins = len(edges) - 1
    idx = np.clip(np.digitize(x, edges) - 1, 0, n_bins - 1)
    reps = np.empty(n_bins, dtype=np.float64)
    for i in range(n_bins):
        sel = idx == i
        reps[i] = x[sel].mean() if sel.any() else 0.5 * (edges[i] + edges[i + 1])
    return reps, idx


# --------------------------------------------------------------------------
# 方案基类
# --------------------------------------------------------------------------

class Scheme:
    name = "base"
    horizon = 1
    description = ""

    def fit(self, chunks):
        """chunks: [N, H, 7]。用训练集拟合码本/格子。"""
        raise NotImplementedError

    def decode(self, chunks):
        """返回重建的 [N, H, 7]。"""
        raise NotImplementedError

    @property
    def n_questions(self):
        return 7

    @property
    def bits_per_decision(self):
        raise NotImplementedError

    @property
    def bits_per_step(self):
        return self.bits_per_decision / self.horizon

    def fit_stats(self):
        """可选的额外统计（格子边界等）。"""
        return {}


# --------------------------------------------------------------------------
# 逐轴方案：一题一轴
# --------------------------------------------------------------------------

class PerAxisScheme(Scheme):
    """
    每个位姿轴一道题，夹爪单独一道题。

    mode: 'uniform'  -> 在 [-1,1] 上均匀切（RT-1 / RT-2 的做法）
          'quantile' -> 按训练数据分位数切，每格样本量相近（推荐）
    n_neg / n_pos: 负格、正格的数量。0 附近的样本独立成 "停" 格。
                   设为 None 则不用 "停" 格，直接切 n_bins 格。
    horizon: 一次决策覆盖的步数（问题问的是这 H 步的累积位移）
    """

    def __init__(self, mode, n_neg, n_pos, horizon=1, use_stop=True):
        assert mode in ("uniform", "quantile")
        self.mode = mode
        self.n_neg = n_neg
        self.n_pos = n_pos
        self.use_stop = use_stop
        self.horizon = horizon
        self.n_bins = (n_neg + n_pos + (1 if use_stop else 0)) if use_stop else (n_neg + n_pos)
        self.name = f"{mode}-{self.n_bins}bin-H{horizon}"
        self.description = (
            f"逐轴 {mode} 切 {self.n_bins} 格"
            + ("（含独立 '停' 格）" if use_stop else "")
            + f"，一次决策管 {horizon} 步"
        )
        self._reps = None       # [6, n_bins]

    def _side_reps(self, x_side, n_bins_side, lo, hi):
        """给半轴产生 n_bins_side 个代表值。

        uniform  -> 在【该半轴的实际取值范围】上等距切。
                    注意不是硬编码 [-1,1]：H=8 的累积位移范围远大于单步，
                    写死 [-1,1] 会把所有样本夹到边缘格（实测过，结果全废）。
                    RT-2 的原话也是"在变量自身的边界内均匀"。
        quantile -> 按 x_side 的分位数切，每格样本量相近。
                    注意分位数天然用到了数据范围，所以不受上面那个问题影响。
        """
        if n_bins_side <= 0:
            return np.zeros(0)
        if x_side.size == 0:
            return np.linspace(lo, hi, n_bins_side)

        if self.mode == "uniform":
            a, b = float(x_side.min()), float(x_side.max())
            if b - a < EPS:
                a, b = lo, hi
            e = uniform_edges(a, b, n_bins_side)
            return bin_centroids(x_side, e)[0]

        # quantile：样本太少就退化成均匀
        if x_side.size < n_bins_side * 2:
            e = uniform_edges(x_side.min(), x_side.max(), n_bins_side)
            return bin_centroids(x_side, e)[0]
        e = quantile_edges(x_side, n_bins_side)
        return bin_centroids(x_side, e)[0]

    def fit(self, chunks):
        # 目标是 horizon 步的累积位移
        targets = chunks[:, :, :POS_DIM].sum(axis=1)   # [N, 6]
        n_bins = self.n_bins
        reps = np.zeros((POS_DIM, n_bins), dtype=np.float64)

        for d in range(POS_DIM):
            x = targets[:, d]
            if self.use_stop:
                neg = x < -EPS
                pos = x > EPS
                reps_neg = self._side_reps(x[neg], self.n_neg, -1.0, 0.0)
                reps_pos = self._side_reps(x[pos], self.n_pos, 0.0, 1.0)
                r = np.concatenate([reps_neg, [0.0], reps_pos])
                # 万一长度对不上（理论上不会），补齐/截断
                if r.size != n_bins:
                    r = np.resize(r, n_bins)
            else:
                r = self._side_reps(x, n_bins, -1.0, 1.0)
            reps[d] = r
        self._reps = reps

    def encode(self, chunks):
        """返回每题的选项下标 [N, 6]（不含夹爪）。"""
        targets = chunks[:, :, :POS_DIM].sum(axis=1)   # [N, 6]
        codes = np.empty((targets.shape[0], POS_DIM), dtype=np.int32)
        for d in range(POS_DIM):
            reps = self._reps[d]
            codes[:, d] = np.abs(targets[:, [d]] - reps[None, :]).argmin(axis=1)
        return codes

    def decode(self, chunks):
        targets = chunks[:, :, :POS_DIM].sum(axis=1)
        codes = self.encode(chunks)
        recon_sum = np.stack([self._reps[d][codes[:, d]] for d in range(POS_DIM)], axis=1)
        # 累积位移摊回每步
        per_step = recon_sum / self.horizon
        out = np.repeat(per_step[:, None, :], self.horizon, axis=1)
        out = np.concatenate([out, chunks[:, :, GRIP_DIM:GRIP_DIM + 1]], axis=2)
        return out

    @property
    def n_questions(self):
        return 7  # 6 轴 + 夹爪

    @property
    def bits_per_decision(self):
        return POS_DIM * np.log2(self.n_bins) + np.log2(3)  # 夹爪 3 选项

    def fit_stats(self):
        return {"n_bins_per_axis": self.n_bins, "reps": self._reps.tolist()}


# --------------------------------------------------------------------------
# 整动作码本（k-means）
# --------------------------------------------------------------------------

class CodebookScheme(Scheme):
    """把整个 6 维动作向量压成 1 个 ≤255 的码（一道题）。"""

    def __init__(self, n_codes=255, horizon=1, iters=15, seed=0,
                 max_fit_samples=20000, chunk=4096):
        self.n_codes = n_codes
        self.horizon = horizon
        self.iters = iters
        self.seed = seed
        self.max_fit_samples = max_fit_samples
        self.chunk = chunk
        self.name = f"codebook-{n_codes}-H{horizon}"
        self.description = f"整动作 k-means 码本 {n_codes} 码，一次决策管 {horizon} 步"
        self._centroids = None

    def _assign(self, pts, c):
        """分块算最近质心，避免 [N, k, 6] 的大中间数组。"""
        lab = np.empty(pts.shape[0], dtype=np.int64)
        for i in range(0, pts.shape[0], self.chunk):
            p = pts[i:i + self.chunk]
            d2 = ((p[:, None, :] - c[None, :, :]) ** 2).sum(-1)   # [chunk, k]
            lab[i:i + self.chunk] = d2.argmin(axis=1)
        return lab

    def fit(self, chunks):
        targets = chunks[:, :, :POS_DIM].sum(axis=1).astype(np.float64)
        rng = np.random.default_rng(self.seed)
        n = targets.shape[0]

        # 大样本时下采样拟合（质心位置不会因此变多少，但快很多）
        if n > self.max_fit_samples:
            fit_pts = targets[rng.choice(n, self.max_fit_samples, replace=False)]
        else:
            fit_pts = targets
        nf = fit_pts.shape[0]
        k = min(self.n_codes, nf)

        # k-means++ 增量版：每加一个质心只更新一次距离，O(nf*k) 而不是 O(nf*k^2)
        c = np.empty((k, POS_DIM), dtype=np.float64)
        c[0] = fit_pts[rng.integers(nf)]
        closest = ((fit_pts - c[0]) ** 2).sum(axis=1)
        for j in range(1, k):
            tot = closest.sum()
            if tot <= 0:
                c[j] = fit_pts[rng.integers(nf)]
            else:
                c[j] = fit_pts[rng.choice(nf, p=closest / tot)]
            closest = np.minimum(closest, ((fit_pts - c[j]) ** 2).sum(axis=1))

        # Lloyd 迭代
        for _ in range(self.iters):
            lab = self._assign(fit_pts, c)
            for j in range(k):
                sel = lab == j
                if sel.any():
                    c[j] = fit_pts[sel].mean(axis=0)
        self._centroids = c

    def decode(self, chunks):
        targets = chunks[:, :, :POS_DIM].sum(axis=1)
        d2 = ((targets[:, None, :] - self._centroids[None, :, :]) ** 2).sum(-1)
        lab = d2.argmin(axis=1)
        recon_sum = self._centroids[lab]
        per_step = recon_sum / self.horizon
        out = np.repeat(per_step[:, None, :], self.horizon, axis=1)
        out = np.concatenate([out, chunks[:, :, GRIP_DIM:GRIP_DIM + 1]], axis=2)
        return out

    @property
    def n_questions(self):
        return 2  # 1 道动作题 + 1 道夹爪题

    @property
    def bits_per_decision(self):
        return np.log2(self.n_codes) + np.log2(3)

    def fit_stats(self):
        return {"n_codes": int(self._centroids.shape[0])}


# --------------------------------------------------------------------------
# 方案清单
# --------------------------------------------------------------------------

def make_schemes(full=True):
    """返回本次审计要跑的全部方案。

    H 扫描（2/4/8）是为了让"匀速地板"随 H 增长的曲线看得见 ——
    地板只跟 H 有关，跟格子粗细无关，所以这一列单看没意义。
    """
    base = [
        # 传统用法：每轴 255 均匀格（RT-1/RT-2/OpenVLA 那一脉）
        PerAxisScheme("uniform", 127, 127, horizon=1, use_stop=True),

        # 推荐设计（逐步版）：每轴 33 格（16 负 + 停 + 16 正），分位数
        PerAxisScheme("quantile", 16, 16, horizon=1, use_stop=True),

        # 社区 Jev-as-Policy 用法：每轴 3 档（负/停/正）
        PerAxisScheme("quantile", 1, 1, horizon=1, use_stop=True),
    ]
    if not full:
        return base
    return base + [
        # H 扫描：同样 33 格分位数，块长 2 / 4 / 8
        PerAxisScheme("quantile", 16, 16, horizon=2, use_stop=True),
        PerAxisScheme("quantile", 16, 16, horizon=4, use_stop=True),
        PerAxisScheme("quantile", 16, 16, horizon=8, use_stop=True),

        # 均匀格的分块版（对照）
        PerAxisScheme("uniform", 127, 127, horizon=8, use_stop=True),

        # 整动作码本路线
        CodebookScheme(255, horizon=1),
    ]
