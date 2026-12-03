# Phase-8 Mathematical Derivations (`codex-cli` `gpt-6.2-astra` `ultra`)

Date: `2026-12-03` | Scope: Problem 1 (Full-Top-25 Singleton `ICE+GL` + Group-Mass-Preserving `beta_iso`) and Problem 2 (Expected-MRR@25 Optimal Deep-Pool Promotion).

---

## 1. Full-Top-25 Singleton-Included `ICE+GL` & Within-Formula `beta_iso`

### 1a. No Double-Counting Bias Between Singletons (`|G|=1`) and Multi-Isomers (`|G|>=2`)

Conditioned on the true structure lying in the Top-25 slate, let:
- $H_G = \sum_{j \in G} h_j^+ \exp(m_{r1} \mathbf{1}[j=1])$
- $P_G = H_G e^{D_G}$, $Z = \sum_G P_G$, $v_j = e^{t_j} / P_G$.

Key theorem:
- **When Cell 29 `ICE+GL` reorders isomers purely within formula $G$, it only permutes members among the fixed global slot set already occupied by $G$.** Therefore $H_G = \sum_{j \in G} h_j^+ e^{m_{r1}\mathbf{1}[j=1]}$ is **strictly invariant** under within-formula reordering (`m_{r1}` binds to global slot `1`, not candidate identity).
- Moreover $a_j = P_G q_j = H_G w_j e^{d_j}$ and $P_G F_G = H_G \sum_{j \in G} w_j e^{d_j} L_j$, which depends on $w_j$ from pre-Cell-29 `h^-` and NOT on post-`ICE+GL` within-group reordering.
- **Implication**: Singletons (`|G|=1`, $q_j = 1$, $F_G = L_j$) do **NOT** need a group-size compensation offset. Once all 25 candidates are scored by `ICE` and `GL`, singletons should enter the exact same pattern pools $C \in \{\text{ICE\_ONLY}, \text{GL\_ONLY}, \text{BOTH}\}$ alongside multi-isomers, with pattern normalization recomputed over all candidates in $C$:
  $$L_j = \frac{e^{\rho f_j}}{\sum_{u \in C} a_u e^{\rho f_u} / a(C)}, \qquad \sum_{j \in C} a_j L_j = a(C) \implies \sum_G P_G F_G = Z.$$

Statistical caveats to remember during offline audit:
1. Check candidate slot invariance whenever `H1N1` or `SDR` ran between `pre_29b` and `post_29b`.
2. Pattern-wise normalization assumes missingness $C$ does not carry significant differential group shift (satisfied cleanly once coverage approaches full 25/25 `BOTH`).
3. Individual posteriors under anchor-times-$L$ vs Codex #1 differ by $q_j L_j / F_G$ vs $v_j$; Codex #1 deliberately preserves post-ICE within-formula order when $\beta_{\rm iso}=0$.

### 1b. Group-Mass-Preserving Within-Formula Discriminative Calibration ($\beta_{\rm iso}$)

To introduce neural isomer discrimination inside multi-isomer groups while keeping exact cross-formula group mass $P_G F_G / Z$ untouched and reducing **bit-for-bit** to Codex Formula #1 at $\beta_{\rm iso} = 0$:

$$u_j = (t_j - \log P_{G(j)}) + \beta_G d_j, \qquad \log r_j = u_j - \operatorname{logsumexp}_{k \in G(j)}(u_k),$$
$$S_j^{\rm iso} = \log P_{G(j)} + \log F_{G(j)} + \log r_j.$$

Properties:
- $\sum_{j \in G} \exp(S_j^{\rm iso}) = P_G F_G$ for **every** $\beta_G \ge 0$ (exact mass conservation $\sum_j \exp(S_j^{\rm iso}) = Z$).
- When $\beta_G = 0$, $\operatorname{logsumexp}_{k \in G}(t_k - \log P_G) = 0$, so $S_j^{\rm iso} \equiv t_j + \log F_{G(j)}$ identically.
- Fit $\beta_G$ by conditional log-loss within true multi-isomer groups ONLY on out-of-fold / zero-leak validation data. Apply Rank-1 protection at output decision time (hard lock or log-odds margin $m_{r1}$ over posterior probabilities).
- Using raw `lambda_fw / rank_in_G` drops global slot spacing and cancels any multiplicative scaling upon softmax normalization; use $\log v_j = t_j - \log P_G$ instead.

---

## 2. Expected-MRR@25 Optimal Deep-Pool Promotion (`Top-26..100 -> Top-25`)

Let $K=25$, $v_r = 1/r$ ($v_{K+1}=0$), and $p_j = P(X=j \mid D)$ be calibrated joint posteriors over the union candidate set (allowing $\sum_j p_j \le 1$ when out-of-pool mass exists).

### 2a. Exact Insertion Marginal Utility & Joint Optimal Sorting
Inserting external candidate $y$ into slot $k \in \{1,\dots,K\}$ (evicting $x_K$ and shifting ranks $k \dots K-1$ down by 1):

$$\Delta_k = \frac{p_y}{k} - \sum_{r=k}^{K-1} \frac{p_r}{r(r+1)} - \frac{p_K}{K} = \sum_{r=k}^{K} (p_y - p_r)(v_r - v_{r+1}) \text{ (after telescopic equivalence } p_y > T_k\text{)},$$
where $T_k = k \sum_{r=k}^K p_r (v_r - v_{r+1})$ is a convex weighted average of $p_k, \dots, p_K$ (with $\Delta_K = (p_y - p_K)/K$).

- If both internal and external pools are ordered by calibrated joint posterior $p$, selecting the top $K$ candidates sorted descending by $p$ strictly maximizes $U(\pi) = \sum_{r=1}^K v_r p_{\pi_r}$ (equivalent to exact DP $V(i,j)$ and greedy merge).
- If internal order $x_1,\dots,x_K$ is NOT sorted strictly by $p$ and must keep its relative order, fixed-slot insertion uses $\Delta_k$ explicitly instead of top-$K$ sorting.

### 2b. Stratified Finite-Pool Prior Log-Odds Offset ($\tau_{\rm pool}$) & Calibration
Let $b \in \{I, O, U\}$ denote Top-25 internal pool ($n_I$), external deep pool ($n_O$), and out-of-pool ($U$). With uniform within-pool prior over deduplicated candidates and aligned evidence log-Bayes-factors $\ell_j$:

$$\tau_{\rm pool} = \log\frac{\pi_I / n_I}{\pi_O / n_O} = \log\frac{n_O}{n_I} + \log\frac{c_I + \alpha_I}{c_O + \alpha_O}.$$

Empirical example on `fast_b1_v2.json` (`stock_plus_e004`, `N=471`: $c_I=377$, $c_O=24$, $c_U=70$):
- Unstratified ranks `26..100` ($n_O/n_I = 75/25 = 3$): $\tau \approx \log(3 \cdot 377 / 24) = 3.8528\text{ nats}$.
- **Stratified rank bands reveal huge prior gradient**:
  - Ranks `26..50` (+19 hits): $\tau_{26..50} \approx \log(377 / 19) = 2.9878\text{ nats}$.
  - Ranks `51..100` (+5 hits): $\tau_{51..100} \approx \log(2 \cdot 377 / 5) = 5.0160\text{ nats}$.
- **Note on Gumbel extreme-value shift ($\sigma \log 3$)**: Gumbel explains why naively thresholding uncalibrated max-of-75 logits fails, NOT an extra ad-hoc deduction once joint calibrated posteriors over the full candidate set are computed. Must estimate $\pi_b$ strictly **out-of-fold (LOPO)** using deduplicated candidate counts $n_I, n_O$.
- **Clean Integration into Formula #1**: Map within-pool conditional logits $s^{(b)}$ to joint probabilities via pool probability $\gamma_b(D) = P(X \in b \mid D)$:
  $$\log p_j = \log \gamma_b(D) + s_j^{(b)} - \operatorname{logsumexp}_{u \in b}(s_u^{(b)}),$$
  preventing arbitrary constant shifts in Formula #1 logits from distorting promotion thresholds. For robustness against calibration uncertainty $\mathcal{P}$, require $\inf_{p \in \mathcal{P}} \Delta_k(p) \ge 0$ (plus Rank-1 guard).
