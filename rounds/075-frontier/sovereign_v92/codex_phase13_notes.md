# v95 技术注记：同式条件后验与深池插入

两个扩展可以独立消融。**IsoBayes** 固定每个分子式已有的质量 \(M_G=P_GF_G\)，用原始分差重新分配同式异构体的条件概率。**CondDP** 让同式深池候选从 \(M_G\) 中取得份额，新分子式沿用 v94 的深池基线。两者都只在 `library_max < 0.80 and not apex_hit` 时运行。

固定 \(\rho=1.5\) 后，D3c 的 \(\beta_{\rm iso}\) 从 0.8 升到 1.0，E217 从 **0.720880** 升到 **0.728944**，MB110 从 **0.360754** 降到 **0.351696**，PK64 也从 **0.881778** 降到 **0.874089**。因此应把“组内分差的尺度有问题”作为待验假设。已有深池对照更直接：在同一个 D3c 底座上，\(\tau=1.5\) 使 MRR@25 从 **0.668525** 升到 **0.669601**，命中净增 **8** 个。以下没有 v95 实测分数。[v94 五面板结果](/Users/zhaohuaxiang/ccjjllt/enveda/data/references/075-v94-joint-stack-cpu-2026-12-03.json)

## A · v95-IsoBayes

### 1. 保留原始分差的组内对比

记 \(B(z)=2\tanh(z/2)\)。对同式候选 \(i,j\)，由中值定理，v94 单个 scorer 对两者对数赔率的贡献为

\[
\beta\,[B(z_i)-B(z_j)]
=\beta\,\operatorname{sech}^{2}(\xi/2)\frac{s_i-s_j}{\sigma_{25}},
\qquad \xi\in[\min z,\max z].
\]

同样的原始分差，落在 \(z=0\) 附近时斜率为 1，落在 \(z=3\) 附近时约为 0.181。同式候选一起进入高分尾部或低分尾部，异构体证据就被压缩。反方向的问题也存在：弱信号查询若 \(\sigma_{25}\) 很小，微小噪声也能产生显著赔率。提高全局 \(\beta\) 会同时放大这两类查询。

直接改用组内 z-score 仍有一个精确的两候选退化。任意非零分差在 `ddof=0` 下都变成 \(\{-1,1\}\)，在 `ddof=1` 下都变成 \(\{-1/\sqrt2,1/\sqrt2\}\)。乘上 \(\sqrt{n/(n-1)}\) 只能转换尺度，无法区分近乎平局与明显胜出。

对每个 scorer \(m\)，在外折训练部分冻结一个**合并组内标准差**。令 \(H\) 遍历训练查询内有至少两个有效观测的同式组，

\[
\sigma_m^2=
\frac{\sum_H\sum_{i\in H}(s_{im}-\bar s_{Hm})^2}
     {\sum_H(|H|-1)}.
\]

在待排组中令 \(a=\min s_m,\ b=\max s_m,\ R=b-a\)。采用全组共享斜率的有界对比

\[
C_{im}=
4\tanh\!\left(\frac{R}{4\sigma_m}\right)
\left(\frac{s_{im}-a}{R}-\frac12\right).
\]

单例、\(R=0\)、尺度不可用或该 scorer 未覆盖全组时，其贡献为零。这个定义给出三条可核验的性质。

- **平移不变。** 给 \(G\) 中全部 \(s_{im}\) 加任意常数，\(R\) 和 \(s_{im}-a\) 均不变。
- **两候选保留分差强度。** 若 \(\delta=s_{im}-s_{jm}\)，则 \(C_{im}-C_{jm}=4\tanh(\delta/(4\sigma_m))\)。平局贡献为零，小分差的一阶项恰为 \(\delta/\sigma_m\)。
- **三个以上候选保留分差比例。** 全组每个成对分差乘同一斜率。加入已有极值之间的第三个候选，原有两者的对数赔率贡献完全不变。加入新极值会改变公共斜率。若“零失真”要求加入**任意**第三个候选都不改变任一既有分差，则应取线性对比 \((s_i-\bar s_G)/\sigma_m\)。平移不变、可加的成对对数赔率要求 \(f(x+y)=f(x)+f(y)\)，连续解只能是线性的，无法同时对任意输入保持有界。

令 \(N_i=\sum_m w_m C_{im}\)。固定一半权重给 legacy scorer，另一半保留原 D3c 或 D4b 的模型配比。权重只用于组内更新，原有 \(D_G,q_i,P_G,F_G\) 继续按 v94 计算。

| 组内版本 | v1 | v80 | v90 benchmark | v91 |
|---|---:|---:|---:|---:|
| D3c | 1/4 | 1/4 | 1/8 | 3/8 |
| D4b | 1/4 | 1/4 | 1/2 | 0 |

赔率取决于模型对**同一对异构体**的加权分差，因此模型意见相反时自然抵消。D4b 的严格口径要求 v1、v80 也满足对应面板的结构留出条件，并在所有回退路径禁用 v91。D3c 的 v91 严格结论按项目口径限于 E217。

### 2. 文献先验、物理似然与守恒

从旧 \(\beta_{\rm iso}=0\) 的候选分数开始：

\[
S_i^0=t_i+\log F_G,\qquad
\ell_G=\operatorname{LSE}_{i\in G}S_i^0=\log(P_GF_G).
\]

对 PubMed、LOTUS、PubChem SID 三个来源取 \(x_{ic}=\log(1+\mathrm{count}_{ic})\)，组内按该来源有观测的候选求均值，定义

\[
h_i=\frac13\sum_{c\ {\rm observed}}
\tanh\!\left(\frac{x_{ic}-\bar x_{Gc}}{2}\right).
\]

真实零计数取 0，未知计数对该项贡献为零。接 H1N1 时，`logcounts` 输入统一为上述对数尺度；已编码为 `log1p` 的 `lpmid`、`lsid` 直接传入，原始 `lotus_refs` 取一次 `log1p`。若目录查询把缺失行回填成零，应在回填前保留 lookup mask。[H1N1 字段与目录合并](/Users/zhaohuaxiang/ccjjllt/enveda/rounds/075-frontier/sovereign_v92/h1n1_shortlist.py:115)

用训练折估计文献先验强度 \(\kappa\)。一个离散、可精确计算的经验贝叶斯估计是

\[
\widehat\kappa=
\min\arg\max_{k\in\{0,\,1/2,\,1\}}
\sum_{(G,i^\star)\in{\cal T}}
\left[S^0_{i^\star}+k h_{i^\star}
-\operatorname{LSE}_{j\in G}(S_j^0+k h_j)\right].
\]

\({\cal T}\) 仅含训练折中真结构在列的多异构体真式组。这样估计的是**给定已有 H1N1 排序后**，文献计数还能支持多少额外先验。计数进入分数的映射连续，外折标签不参与先验估计。[经验贝叶斯先验估计的统计背景](https://pmc.ncbi.nlm.nih.gov/articles/PMC4196219/)

先算神经证据和文献先验更新后的条件分布，再在同覆盖块内引入物理证据：

\[
b_i=\operatorname{softmax}_{G}(S_i^0+\beta N_i+\widehat\kappa h_i).
\]

令 \(A=G\cap C\)，其中 \(C\) 为 `ICE_ONLY`、`GL_ONLY`、`BOTH` 或 `NEITHER`。对块内每个可用物理通道用上面的 \(C_{im}\) 计算对比，取通道均值得 \(f_i\)；物理尺度在训练折的同式同覆盖块中合并估计。无覆盖或块内只有一个候选时取 \(f_i=0\)。最终条件对数概率与输出为

\[
\boxed{
u_i=\log b_i+\rho_{\rm iso}f_i
-\log\frac{\sum_{j\in A}b_j e^{\rho_{\rm iso}f_j}}
                {\sum_{j\in A}b_j},
\qquad S_i=\ell_G+u_i .
}
\]

**守恒证明。** 直接对块求和得 \(\sum_{i\in A}e^{u_i}=\sum_{i\in A}b_i\)。再对 \(G\) 的覆盖块求和得 \(\sum_{i\in G}e^{S_i}=e^{\ell_G}=P_GF_G\)。因此无覆盖候选保留其物理更新前的概率，单例分子式保留原分数。神经原始分数的组平移不影响条件赔率；若重新运行上游 \(D_G\)，上游仍可改变分子式本身的质量。取 \(\beta=\kappa=\rho_{\rm iso}=0\) 精确返回 \(S^0\)。

## B · v95-CondDP

令 \(I\) 为当前内部 25 个候选，\(S_i\) 可以来自 v94 或 A。所有行按官方结构 digest 去重。对每个 scorer，**只用内部 25 个原始分数**计算 \(\mu_{mI},\sigma_{mI}\)，同一变换用于内部和深池：

\[
d_x=\sum_m w_m\,2\tanh\!\left(\frac{s_{xm}-\mu_{mI}}{2\sigma_{mI}}\right),
\qquad
u_i=S_i-\operatorname{LSE}_{I}S,\quad
m_G=\sum_{i\in I_G}e^{u_i},\quad c_i=e^{u_i}/m_G .
\]

B 的主对照固定 D3c 为 \(0.75\,B_I(v91)+0.25\,B_I(v90)\)，D4b 为 \(B_I(v90)\)。四模型实验可直接传 A 表中的权重。v94 的深池缓存只有 `v90_real/v90_wrong`；要测 D3c，必须给实际深池结构补算 v91。复现已报的 D=50 结果应筛 `stock_rank is None` 且 **`26 <= deep_rank <= 50`**，原始 `e004_rank` 是另一个字段。[深池构建](/Users/zhaohuaxiang/ccjjllt/enveda/rounds/075-frontier/phase6_breakthrough/build_b2_deep_v90.py:377) · [v94 深池实现](/Users/zhaohuaxiang/ccjjllt/enveda/rounds/075-frontier/sovereign_v92/run_v94_joint_stack_cpu.py:827)

**已见分子式。** 在 \(G\) 内，将“真结构属于内部候选”视作一个权重为 1 的分支。每个同式深池候选 \(y\) 相对该分支的赔率为

\[
a_y=e^{-\eta_{\rm same}}\frac{e^{d_y}}{\sum_{i\in I_G}e^{d_i}},
\qquad H_G=1+\sum_{y\in D_G^{\rm deep}}a_y .
\]

这相当于给每个外部候选 \(e^{-\eta_{\rm same}}/|I_G|\) 的分支先验赔率，再乘以它相对本组内部**平均似然**的比值。公式天然补偿组大小。对已有候选沿用条件分布 \(c_i\)，分配联合权重

\[
W_i=m_Gc_i/H_G,\qquad W_y=m_Ga_y/H_G .
\]

因此 \(y\) 继承 \(\log m_G\)，同式新旧候选合计恰为 \(m_G\)，内部候选彼此的赔率保持不变。例如 \(m_G=0.60\)、两个内部候选、一个同分深池候选且 \(e^{-\eta_{\rm same}}=1/2\)，深池候选取得 \(0.12\)，两个内部候选合计 \(0.48\)。

**新分子式。** 对每个新式候选使用指定基线

\[
v_y=\bar u_I+(d_y-\bar d_I)-\tau_{\rm new},\qquad W_y=e^{v_y}.
\]

同一个新式 \(H\) 的权重为 \(\sum_{y\in H}W_y\)，其式内条件概率按 \(W_y\) 归一。未知分子式各自作为单例。统一后验为

\[
\boxed{
p_x=P(X=x\mid q,X\in I\cup D)=W_x/Z,\qquad
Z=1+\sum_{y:\,{\rm novel}}e^{v_y}.
}
\]

仅加入同式候选时 \(Z=1\)。加入新式后，每个旧分子式的总后验变为 \(m_G/Z\)。若所有深池候选都是新式，精确还原相同 scorer 下的 v94 平坦基线。池外命中概率若未知，只给单查询所有期望 MRR 增量乘一个共同因子，不影响插入决策。

### 精确的单次插入增量

固定整个并集上的后验。令 \(x_1,\ldots,x_K\) 为当前顺序，\(K=25\)，\(v_r=1/r,\ v_{K+1}=0\)。将 \(y\) 插入位置 \(k\)、挤出 \(x_K\) 的增量为

\[
\boxed{\Delta_k(y)=\sum_{r=k}^{K}(p_y-p_{x_r})(v_r-v_{r+1}).}
\]

这是插入前后 \(\sum_{r=1}^{K}p_{x_r}/r\) 的直接差，末项包含淘汰损失 \(p_{x_K}/K\)。深池按 \(p_y\) 降序处理，每次取允许位置中 \(\Delta_k\) 最大且严格为正者。插入后只更新名单，后验始终冻结。

`r1_lock_deep=True` 只允许 \(k\ge2\)。否则 \(k=1\) 还要求 \(\log p_y-\log p_{x_1}>\texttt{r1_margin}\)，默认赔率须严格超过 2。若首位是同组内部候选，赔率简化为 \(a_y/c_{x_1}\)，高 \(m_G\) 不会帮助它击败本组首位；若挑战者是新式，则赔率为 \(e^{v_y}H_G/(m_Gc_{x_1})\)。这个输出门槛叠加于上游已计入 \(t_1\) 的首位先验。每步的 \(\Delta_k\) 是精确的；只有在允许自由按后验排列等条件下，取后验最高的 25 个才同时给出全局最优。保留原名单次序时，贪心只保证最佳单步。

## 纯 NumPy 参考实现

`isobayes` 接在 `S_codex1 = t + log_FG` 处。`conddp` 接收**按当前输出顺序对齐**的内部 `S`，随后是已筛选去重的深池行；`insert_mrr` 返回并集行号。输入分数均约定越大越好，数值缺失用 `NaN`，未知式用 `None` 或空串。

```python
import numpy as np

def lse(x):
    return np.logaddexp.reduce(x)

def groups(formula):
    bins = {}
    for i, f in enumerate(formula):
        bins.setdefault(f or (None, i), []).append(i)
    return [np.asarray(ix) for ix in bins.values()]

def contrast(x, sigma):
    if not np.isfinite(x).all() or not (0 < sigma < np.inf):
        return np.zeros(len(x))
    lo, hi = x.min(), x.max()
    if hi == lo:
        return np.zeros(len(x))
    return 4*np.tanh((hi-lo)/(4*sigma)) * ((x-lo)/(hi-lo) - 0.5)

def isobayes(S0, formula, raw, weights, sd, phys, phys_sd, logcounts,
             rho_iso, kappa, beta=0.8):
    # raw: n × models; phys: n × 2 (ICE, GL); logcounts: n × 3
    S0, raw, phys, logcounts = [
        np.asarray(v, dtype=float) for v in (S0, raw, phys, logcounts)
    ]
    out = np.empty(len(S0))
    for g in groups(formula):
        neural = sum(w * contrast(col, s)
                     for w, col, s in zip(weights, raw[g].T, sd) if w > 0)
        doc = np.zeros(len(g))
        for col in logcounts[g].T:
            ok = np.isfinite(col)
            if ok.any():
                doc[ok] += np.tanh((col[ok] - col[ok].mean()) / 2) / 3

        a = S0[g] + beta*neural + kappa*doc
        logb = a - lse(a)
        u = logb.copy()
        x = phys[g]
        mask = np.isfinite(x)
        for pat in np.unique(mask, axis=0):
            idx = np.flatnonzero((mask == pat).all(axis=1))
            if pat.any() and len(idx) > 1:
                f = np.mean([contrast(x[idx, k], phys_sd[k])
                             for k in np.flatnonzero(pat)], axis=0)
                h = logb[idx] + rho_iso*f
                u[idx] = h - lse(h) + lse(logb[idx])
        out[g] = lse(S0[g]) + u
    return out
```

```python
def conddp(S, formula, raw, weights, eta_same, tau_new):
    S, X, w = [np.asarray(v, dtype=float) for v in (S, raw, weights)]
    K = len(S)
    u = S - lse(S)
    X, w = X[:, w > 0], w[w > 0]
    if not np.isfinite(X[:K]).all():
        raise ValueError("Incomplete internal scorer cache")

    mu, sd = X[:K].mean(axis=0), X[:K].std(axis=0)
    valid = np.isfinite(X).all(axis=1)
    use = sd > 1e-8
    z = np.full(len(X), -np.inf)
    z[:K] = u
    if not use.any():
        return z

    # Constant channels contribute zero. Incomplete deep rows stay ineligible.
    d = np.zeros(len(X))
    d[valid] = (2*np.tanh((X[valid][:, use] - mu[use]) / (2*sd[use]))
                @ (w[use] / w.sum()))
    for g in groups(formula):
        i = g[g < K]
        y = g[(g >= K) & valid[g]]
        if not len(y):
            continue
        if len(i):
            b = d[y] - lse(d[i]) - eta_same
            h = lse(np.r_[0., b])
            z[i] = u[i] - h
            z[y] = lse(u[i]) + b - h
        else:
            z[y] = u.mean() + d[y] - d[:K].mean() - tau_new
    return z - lse(z)

def insert_mrr(logp, K=25, r1_margin=np.log(2.), r1_lock_deep=False):
    logp = np.asarray(logp)
    p = np.exp(logp)
    work = list(range(K))
    v = 1. / np.arange(1, K+1)
    dv = v - np.r_[v[1:], 0.]

    for y in K + np.argsort(-logp[K:], kind="stable"):
        if not np.isfinite(logp[y]):
            continue
        delta = np.cumsum(((p[y] - p[work])*dv)[::-1])[::-1]
        if r1_lock_deep or logp[y] - logp[work[0]] <= r1_margin:
            delta[0] = -np.inf
        k = int(np.argmax(delta))
        if delta[k] > 0:
            work.insert(k, int(y))
            work.pop()
    return work
```

## 参数预算与验证口径

| 扩展 | 自由超参数 | 固定选择 |
|---|---|---|
| A · IsoBayes | **2**：\(\rho_{\rm iso},\kappa\) | \(\beta=0.8\)，模型权重见表。各通道 pooled SD 是训练折的尺度统计量 |
| B · CondDP | **1–2**：\(\eta_{\rm same}\)，可选 \(\tau_{\rm new}\) | 首轮冻结已测的 \(\tau_{\rm new}=1.5\)，沿用既有 rank-1 策略 |

最有辨识力的 B 对照是在**同一深池、同一 scorer、同一 \(\tau_{\rm new}\)** 下只切换平坦与同式分配，再固定分配方式比较 v90 与 D3c ensemble。五面板 LOPO 中，尺度与先验只取训练折，按规范化结构或骨架整组留出；分别报告同式与新式的救回数、挤出数和配对 \(\Delta\mathrm{MRR@25}\)。

已用 100 组内存合成输入手动核对组质量、覆盖块质量、联合归一化、全新式退化及逐位插入增量。组质量的最大对数误差低于 \(9\times10^{-16}\)，插入增量与直接重算期望 MRR 的最大误差低于 \(1.2\times10^{-16}\)。未修改仓库文件，未运行 v95 五面板实验。