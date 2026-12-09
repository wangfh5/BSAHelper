# 模块：window_joint.jl（window-joint bootstrap）

`BSAHelper.WindowJoint` 实现滑动窗口数据坍塌的 window-joint bootstrap：每个 replicate 对整张数据表抽一次重采样，再用这同一份重采样拟合所有窗口、所有拟合。窗口估计因此可以按 replicate 合并，并保留窗口之间的协方差（例如对 $1/L_{\max}$ 做 GLS 外推）。

它和单观测量的 `bootstrap_bsa_analysis` 不同：后者每次只拟合一个窗口，各点独立加 $y \pm \sigma_y$ 扰动。

## 部件

各部件之间只通过下列数据结构交互，可以单独使用和测试。

| 部件 | 作用 |
|---|---|
| `FitWindow`、`sliding_windows(L; width)` | 窗口：尺寸范围和它在数据表中选中的行 |
| `replicate_rng(master_seed, k; stream)` | 第 `k` 个 replicate 的随机流，只取决于 `(master_seed, k, stream)` |
| `CollapseFitSpec`、`fit_windows` | 一个拟合（`y` 对 `x`、误差、初值、初值抖动）在一份数据上对所有窗口的结果 |
| `WindowJointRun`、`window_samples` | replicate × 窗口 × 参数 的结果数组，以及名义值拟合 |
| `save_run`、`load_run`、`merge_runs` | JLD2 存取（原子写入）、按 replicate 分片合并 |
| `window_joint_bootstrap` | replicate 循环：多线程、续算、定期 checkpoint |

重采样怎么抽取取决于模型（例如按 primitive 的协方差抽样再推导观测量），由调用方以 `resample(rng)` 提供。

## 用法

```julia
using BSAHelper

cfg = BSAConfig(backend = :julia, scaling_form = 0, use_mc = false)
windows = sliding_windows(L; width = 6)
specs = Dict(
    :R_U  => CollapseFitSpec(x = :U, y = :R, yerr = dR,
                             start = BSAParameters(Tc_init = 3.8, c1_init = 0.9, c2_init = 0.0, c2_fixed = true)),
    :m2_R => CollapseFitSpec(x = :R, y = :m2, yerr = dm2,
                             start = BSAParameters(Tc_init = 0.0, Tc_fixed = true, c1_init = 0.0, c1_fixed = true,
                                                   c2_init = -1.0)),
)
resample(rng) = Dict(:U => U, :R => draw_R(rng), :m2 => draw_m2(rng))   # 模型相关

run = window_joint_bootstrap(resample, specs, L, windows, cfg;
                             n = 1000, master_seed = 12345,
                             fingerprint = input_fingerprint,          # 标识输入数据与拟合设置
                             nominal = Dict(:U => U, :R => R, :m2 => m2),
                             checkpoint = r -> save_run("run.jld2", r))

window_samples(run, :R_U, "Tc")    # 1000 × 窗口数，每行一个 replicate
```

- 分片运行：`reps = 1:500` 和 `reps = 501:1000` 分别运行，再 `merge_runs(load_run(a), load_run(b))`；结果与一次跑完相同。
- 续算：`resume = load_run(path)` 跳过已完成的 replicate；`n` 可以大于原来的 replicate 数（例如 1000 → 2000），已完成的结果保留原编号。
- 指纹：`fingerprint` 由调用方给出，标识输入数据与拟合设置（例如 primitive 文件的 SHA 加拟合配置）。续算和 `merge_runs` 都要求指纹一致，否则报错。
- checkpoint 用同目录临时文件加 rename 原子替换，写入中断不会丢失旧文件。
- 误差 `yerr` 可以是固定向量（如由名义值协方差传播得到的 BSA 误差），也可以是重采样表中的键。
- 初值抖动：`CollapseFitSpec(...; jitter = Dict(:Tc_init => 0.05))`，使用独立的随机流 `stream = 1`，不影响重采样。
- 窗口相关的初值：`start` 可以是函数 `window::FitWindow -> start`（例如小窗口换一个 `Tc_init`），拟合与重建都按窗口调用。

### 联合拟合（多个观测量）

一个拟合项可以是多个观测量对同一 `x` 的联合坍缩：共享 `Tc`、`c1`（Form-1 还有 `c3`），每个观测量各有 `c2` 和独立的 GP。

```julia
:joint_R_m2 => CollapseFitSpec(x = :U, y = [:R, :m2], yerr = [dR, dm2],
                               start = [BSAParameters(Tc_init = 3.8, c1_init = 0.9, c2_init = 0.0, c2_fixed = true),
                                        BSAParameters(c2_init = -1.75)])
```

- `start` 每个观测量一项，给出该观测量的 `c2` 与 θ；共享参数取第一项。
- 参数名：共享参数一份，其余带 0 起的观测量后缀：`Tc, c1, c2_0, theta0_0, …, c2_1, …`（`run_param_names(cfg, 2)`，或对已有结果 `run_param_names(run, fit)`）。`window_samples(run, :joint_R_m2, "c2_1")`、`window_estimates`、`window_gls` 照常使用。
- 抖动：每个字段抽一次，作用于该字段未固定（对应 `_fixed` 或 `theta_fixed` 为假）的各项。
- 存档：只有含联合拟合的 run 才额外写 `fit_param_names/<fit>`（version 2）；纯单观测量 run 的文件与以前完全相同。
- 重建：`points` 每个观测量一个 NamedTuple（耦合轴省略 `sigma_x`/`sigma_xy`）；GP 在 replicate 均值处用 `evaluate_collapse` 冻结。返回的 `metadata`、`sections`、`phys_fmt` 为每个观测量一项的向量，`dataset_chi2` 为各观测量的 effective χ²；`chi2red = Σ χ²_eff / (N_data 总数 − N_free)`，也写入每项 metadata 的 `"chi2red_eff"`。`save_reconstruction`/`load_reconstruction` 相应地存取向量。

## 窗口统计与 GLS 外推

```julia
window_estimates(run, :m2_R, "c2"; transform = c -> -1 - c)   # 各窗口 η 的均值、标准差、有限 replicate 数
window_covariance(run, :R_U, "Tc")                             # 窗口间协方差（只用在所有选中窗口都有限的 replicate）
window_gls(run, :R_U, "Tc"; windows = 3:12)                    # 对 1/Lmax 的冻结精度 GLS 外推（gls_line_bootstrap）
```

`transform` 逐个 replicate 作用（例如 ν 用 `c -> 1 / c`）。采用哪些窗口、用 GLS 还是包络平均，属于论文规则，由调用方决定。

## 坍缩重建与 χ²_red

`reconstruct_collapse(run, fit, w, spec, cfg, L, points)` 在窗口 `w` 的 replicate 均值处重建坍缩，并按论文规范计算

$$\chi^2_{\rm red} = \frac{1}{N_{\rm data} - N_{\rm free}} \sum_i \frac{(Y_i - F(X_i))^2}{\sigma_Y^2 + F'^2 \sigma_X^2 - 2 F' \sigma_{XY}},$$

用模型的逐点预测与导数，在缩放坐标中计算。

- `points` 给出整张数据表（与 `L` 对齐）的 `x`、`y`、`sigma_y`；当 x 轴本身是观测量时再给 `sigma_x` 和同点协方差 `sigma_xy`（例如由 `delta_covariance` 从 primitive 的 jackknife 协方差传播）。耦合轴拟合省略这两项。也可以传一个函数 `rows -> NamedTuple`。
- 重建时 BSA 点误差用 `sigma_y`（图中误差棒）。Form-1 默认对各参数先做 k = 10 的 IQR 栅栏，Form-0 不筛；ν 标注用各 replicate `1/c1` 的均值与标准差。
- 返回的 `metadata` 中，`"chi2red_eff"` / `"chi2_eff"` 是上式的 χ²_red / χ²，`"sigma_xy"` 是缩放后的 σ_XY；模型自身的 y-only χ² 只以 `"chi2_y_only"` 保存（不再叫 `"chi2"`）。标准图（`plot_bsa_data_collapse`）的 χ²_red 文本框和残差面板都用这一套 σ_eff。
- `save_reconstruction(path, rec; provenance)` 按绘图脚本读取的键（`bootstrap_result`、`plot_metadata`、`plot_data_sections`、`phys_fmt`、`fss_provenance`）写 JLD2，`fss_provenance` 同时记录 `chi2red` 与 `chi2red_y_only`。文件里只存普通容器（Dict、向量、字符串、数值），不序列化 BSAHelper 类型；`load_reconstruction(path)` 读回并还原 `BootstrapResult` 与 `phys_fmt`。

与旧接口的区别：`prepare_bootstrap_plot_data` 不写 `chi2_eff`，其 metadata 只带模型的 y-only `"chi2"`；单观测量 `bootstrap_bsa_analysis` 已弃用。
