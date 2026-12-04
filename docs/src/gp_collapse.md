# 模块零：gp_collapse.jl（纯 Julia GP 坍缩）

`BSAHelper.GPCollapse` 是 BSA 高斯过程数据坍缩的纯 Julia 实现：纯内存（不写临时文件、不启外部进程）、线程安全、确定性可复现，只依赖标准库 `LinearAlgebra`/`Printf`。
它既可单独使用（多观测量联合坍塌（joint collapse）、各类标度修正），也是 `BSAConfig(backend = :julia)` 的求解后端。

## 模型与参数布局

对第 `d` 个观测量 $Y_d(x, L) = L^{c_{2,d}} F_d\big((x - T_c) L^{c_1}[, L^{-c_3}]\big)$，数据归一化（最大尺寸的 `rx`、`ry`、`y0` 与 `lmin`、`lmax`）与 `new_bfss-rs` 完全一致，因此共享核函数下的对数边缘似然与 Rust 二进制逐位等价（测试中差异 ~1e-13）。

| `correction` | 标度形式 | 核函数附加项（$X_2 = (L_{\min}/L)^{c_3}$） | 对应 |
|---|---|---|---|
| `:none` | Form-0 | — | `new_bfss-rs -f 0` |
| `:dual_gp` | Form-1 | $\theta_3^2 e^{-\Delta X_1^2/2\theta_4^2} X_2 X_2'$ | `new_bfss-rs -f 1` |
| `:corr0` | Form-1 | $\theta_3^2 X_2 X_2'$（常数修正 $b_0 L^{-\omega}$） | 仅 Julia |
| `:corr1` | Form-1 | $(\theta_3^2 + \theta_4^2 X_1 X_1') X_2 X_2'$ | 仅 Julia |
| `:corr1u` | Form-1 | $(\theta_3^2 + \theta_4^2 u u') X_2 X_2'$，$u = (x - T_c)/r_x$ | 仅 Julia |

全局参数向量沿用 `new_bfss-rs` 约定：Form-0 为 `[Tc, c1, (c2, θ0, θ1, θ2) × K]`，Form-1 为 `[Tc, c1, c3, (c2, θ0, …, θ4) × K]`；`(Tc, c1[, c3])` 由所有观测量共享。

## 基本用法

```julia
using BSAHelper

R  = CollapseDataset(L, U, R_vals, R_err)     # 无量纲交叉量
m2 = CollapseDataset(L, U, m2_vals, m2_err)

start = collapse_start([(c2_init = 0.0, c2_fixed = true),   # R: c2 ≡ 0
                        (c2_init = -1.7,)];                 # m²: c2 自由
                       correction = :none, Tc_init = 3.72, c1_init = 0.9)
fit = fit_collapse([R, m2], start; bounds = (Tc = (2.5, 4.5), c1 = (0.1, 4.0)))

collapse_parameters(fit)   # Dict("Tc" => …, "c1" => …, "c2_1" => …, …)
collapse_chi2(fit)         # 原始 χ²、χ²_red = χ²/(N - n_free)、各观测量 χ²/N_d
point_predictions(fit, 2)  # 逐点 μ、潜变量标准差、dμ/dX1（列名同 new_bfss-rs）
scaling_curve(fit, 2)      # 主导标度函数在输出网格上的均值与带状误差
```

- 两步法 $Y(R)$：令 `Tc_init = 0, Tc_fixed = true, c1_init = 0, c1_fixed = true`，`x` 传入 $R$。
- 默认无边界；`bounds` 只可约束共享参数 `Tc`/`c1`/`c3`（双边 logistic 重参数化；允许一侧为 `Inf`，如 `c3 = (0.0, Inf)`，此时用指数映射 `c3 = lo + exp(z)`）。Form-1 的 Y 空间似然在 `c3 → −∞`（同时 `c2` 变负）方向无上界，建议 Form-1 至少给 `c3 = (0.0, Inf)`。单个无交叉单调观测量存在 $(T_c, c_2)$ 共线简并、似然沿脊线多峰，此时应给出物理边界。
- 未使用的超参数自动固定（`:none` 的 θ3/θ4，`:corr0` 的 θ4），`n_free(fit)` 即模型的有效自由度。
- 重构 / 剖面扫描：`evaluate_collapse(datasets, CollapseStart(correction, p, mask))` 不做优化、保留原拟合的 `mask` 以计算自由度。

## 与 `BSAConfig` / Bootstrap 的衔接

```julia
cfg = BSAConfig(backend = :julia, scaling_form = 0, use_mc = false,
                bounds = (Tc = (2.5, 4.5),))

run_bsa_fit(cfg, params, L, x, y, dy)            # → (metadata, data_sections)，与 parse_bsa_output 同构
fit_bsa_collapse(cfg, datasets, start)           # 多观测量；backend = :cli 时调用 new_bfss-rs -n K
bootstrap_bsa_analysis(problem, bcfg, cfg, centers)                  # 单观测量（无临时文件）
prepare_bootstrap_plot_data(problem, result, cfg; base_params)      # 直接用于 plot_bsa_data_collapse
```

- `backend = :cli`（默认）保持原有行为；`use_mc = true`（HMC 参数误差）只能走 `:cli`，`:julia` 下会报错提示。
- `run_bsa_analysis` 文件接口同样遵从 `backend`：`:julia` 读取输入文件、内存求解并写出可被 `parse_bsa_output` 读回的 `.op` 文件。
- `collapse_bsa_output(fit; dataset, xscale)` 把任意 `CollapseFit` 转为 `(metadata, data_sections)`，`effective_chi2`、`effective_chi2red`、`chi2red_m2R` 与绘图扩展可直接使用。

## 优化器

精确解析梯度 + BFGS（Armijo 回溯、步长上限、最速下降兜底），`max_iter = 180`、`g_tol = 1e-4` 为默认值（可通过 `BSAConfig` 或关键字修改）。
与 `new_bfss-rs` 的 FR-CG 相比，对良态问题收敛到同一极值点，且所得对数似然不低于二进制结果（见 `test/test_gp_collapse.jl` 的对等性测试）。
