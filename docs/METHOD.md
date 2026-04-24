# 方法说明：面向 Toy GTEP 的决策导向学习

本项目尝试将 probabilistic combinatorial optimization layer 的思想应用到一个简化版的发电-输电扩展规划问题，即 GTEP。

本项目的目标不是构建一个生产级电力系统规划工具，而是在一个可控的 toy case 中实验一个想法：

> 不只训练模型去准确预测规划参数，而是训练模型产生能够带来更好扩展规划决策的参数。

## 问题设定

我们使用一个两阶段随机 GTEP 模型。

第一阶段是投资决策：

- 是否建设候选发电机
- 是否建设候选输电线路
- 选择候选发电机容量
- 选择候选线路容量

第二阶段是在每个场景下进行运行调度：

- 发电机出力
- DC 潮流
- 节点相角
- 切负荷

优化目标为：

```text
投资成本
+ 期望运行成本
+ 期望切负荷惩罚
```

baseline 优化模型使用 Pyomo 建模为 MILP。基础电网来自 `pandapower.networks` 中的 IEEE 测试系统，并在此基础上合成候选资产和不确定性场景。

## 学习视角

每个合成样本都有一个特征向量：

```text
x = [bias, load_growth, peak_stress, renewable_quality,
     gen_cost_pressure, line_cost_pressure]
```

这些特征会影响该样本中的负荷场景、可再生能源可用率，以及候选资产投资成本。

学习模型输出一个 surrogate investment-cost vector：

```text
theta_pred = model(x)
```

然后用 `theta_pred` 求解 GTEP：

```text
y_pred = GTEP_oracle(theta_pred)
```

其中 `y_pred` 是第一阶段投资决策。随后，我们在样本的真实数据下评估这个规划决策的真实成本。

本项目关心的核心问题是：

> 通过决策质量训练模型，是否比单纯预测 `theta` 更适合 GTEP 规划问题？

## 与参考论文的关系

参考论文研究的是带组合优化层的学习问题。其核心困难是优化 oracle 的输出通常是离散且不光滑的：

```text
theta -> argmin_y <theta, y>
```

当 `theta` 发生微小变化时，最优解可能完全不变；但某些变化又可能导致最优解突然跳变。这使得普通梯度下降很难直接穿过优化层进行训练。

论文的核心思路是引入 probabilistic 或 perturbed optimization layer：

```text
theta + noise -> optimization oracle -> sampled decision
```

通过对扰动后的决策取平均，原本硬的优化层被软化为：

```text
E[oracle(theta + noise)]
```

本项目将这一思想迁移到 GTEP。

## 如何迁移到 GTEP

参考论文中常见的问题形式是线性目标下的组合优化问题。而本项目中的 GTEP oracle 更复杂：

- 它是两阶段随机 MILP
- 包含二进制投资变量和连续容量变量
- 包含运行调度 recourse decision
- 包含网络潮流约束

因此，作为课程项目，我们做如下适配：

```text
theta = 候选资产的线性投资成本向量
oracle(theta) = 使用 theta 作为候选资产成本求解 GTEP MILP
y = 第一阶段投资决策
```

第一阶段决策向量包括：

```text
[发电机建设变量,
 发电机容量,
 线路建设变量,
 线路容量]
```

这样，我们可以把 GTEP 看作一个黑箱组合优化层，同时保持问题足够简单，能够在课程项目实验中运行。

## 已实现方法

### 1. 真实 Oracle 参考

`oracle_true_theta`

该方法对每个样本使用真实投资成本向量求解 GTEP。它不是一个可学习方法，而是每个样本的最优参考。

它的 regret 按定义始终为 0。

### 2. 固定参数 Baseline

`nominal_theta`

该方法忽略样本特征，始终使用原始 base case 中的投资成本。

它回答的问题是：

```text
如果完全不学习，规划效果如何？
```

### 3. 训练集均值 Baseline

`train_mean_theta`

该方法仍然忽略样本特征，但使用训练集中真实投资成本的平均值。

它回答的问题是：

```text
性能提升是否仅仅来自训练集统计，而不是来自 x -> theta 的学习？
```

### 4. 传统预测预训练

`feature_theta_regression`

这是传统的 predict-then-optimize 训练方式：

```text
x -> theta_pred
loss = theta_pred 和 theta_true 的预测误差
```

在当前主实验中，它不再作为最终表格中的对比方法，而是作为 `feature_probabilistic_layer` 的初始化阶段。

这样做的原因是：我们的 toy 数据中 `theta_true` 与 feature 的关系较直接，纯 regression 作为外部 baseline 过强；但把它作为 warm start 可以让概率化组合优化层从一个合理的参数区域开始，再通过论文式的扰动优化层进行 fine-tuning。

### 5. 概率化组合优化层主方法

`feature_probabilistic_layer`

这是本课程项目现在的主方法，最直接对应参考论文中的 probabilistic combinatorial optimization layer 思路。

模型先预测投资成本参数：

```text
theta_pred = model(x)
```

该模型先用 regression loss 预训练：

```text
loss_pretrain = distance(theta_pred, theta_true)
```

随后再进入概率化组合优化层训练。

然后不直接使用硬的 GTEP oracle，而是使用加性扰动后的概率化优化层：

```text
theta + epsilon * noise -> GTEP oracle -> y
```

对多次扰动后的第一阶段决策取平均：

```text
E[y(theta + epsilon * noise)]
```

这样原本离散、分段常数的 MILP oracle 被近似成一个更平滑的层。该层使用 antithetic perturbation 估计期望第一阶段决策对 `theta` 的 Jacobian：

```text
theta + epsilon * z
theta - epsilon * z
```

训练目标是让概率化层输出的期望决策接近真实参数下的 oracle 决策：

```text
loss = distance(E[y_pred], y_star)
```

其中 `y_star` 是使用样本真实 `theta_true` 求解 GTEP 得到的第一阶段决策。

这个方法的关键点是：

```text
梯度来自 theta 扰动后的 GTEP oracle 解的变化，
而不是来自普通的 theta 预测误差。
```

因此它比 `feature_experience_es` 更符合论文中的概率化组合优化层形式。

训练过程中，每个 epoch 后会在 validation split 上用 hard GTEP oracle 评估真实成本，并保留验证成本最低的 checkpoint。为了避免小样本扰动训练把 regression warm start 推到更差的区域，只有当验证成本改善超过 `prob_layer_min_improvement` 时，才会接受 fine-tuned checkpoint；否则保留 warm start。

### 6. Experience-Based ES 参考方法

`feature_experience_es`

该方法不再作为主实验方法，而是作为可选参考。

它训练一个共享模型：

```text
theta_pred = model(x)
```

但它不优化 `theta_pred` 和 `theta_true` 之间的预测误差。相反，它直接评估由 GTEP 产生的决策真实成本：

```text
y_pred = GTEP_oracle(theta_pred)
loss signal = true_cost(y_pred)
```

由于 MILP oracle 不可微，该方法使用 evolution-strategy 风格的梯度估计。具体来说，它扰动模型参数，求解 GTEP oracle，观察真实决策成本，然后沿着降低成本的方向更新共享模型。

该方法使用“扰动 + oracle 采样”的思想，但扰动对象是模型参数，而不是论文中更标准的 `theta + noise` 优化层。因此它可以作为附加实验，但不再作为本文档中的主方法。

## 评价指标

实验报告以下指标：

```text
mean_true_cost
mean_regret
max_regret
mean_decision_mse
```

其中 regret 定义为：

```text
regret = cost(y_pred under true data) - cost(y_star under true data)
```

`y_star` 是使用样本真实投资成本求解得到的参考最优决策。

`decision_mse` 比较的是第一阶段决策。对于容量变量，我们会按照其自然最大容量进行缩放，避免容量变量尺度过大而主导误差。

## 简化假设

本项目有意做了以下简化：

- 使用 DC 潮流，而不是 AC 潮流
- 使用合成场景，而不是历史负荷或天气数据
- 使用合成候选发电机和候选线路
- 将候选资产投资成本作为学习参数 `theta`
- 主要使用较小 IEEE case，例如 `ieee14` 和 `ieee30`
- 将 MILP 求解器作为黑箱 oracle，而不是推导完整解析梯度
- 训练预算较小，因为扰动方法需要反复调用 MILP 求解器

这些简化符合课程项目定位：我们主要想验证 decision-focused learning 能否和 GTEP 风格的优化问题连接起来。

## 推荐实验

对于课程项目展示，推荐使用 `ieee14` 或 `ieee30`。

示例命令：

```bash
python -m delta_gtep.compare_experiments \
  --case ieee14 \
  --train-size 4 \
  --validation-size 1 \
  --test-size 3 \
  --epochs 2 \
  --regression-epochs 80 \
  --layer-samples 2 \
  --epsilon 0.08 \
  --learning-rate 0.03 \
  --prob-layer-learning-rate 0.005 \
  --prob-layer-patience 2 \
  --prob-layer-min-improvement 0.01 \
  --seed 7 \
  --seed-count 3 \
  --seed-workers 0
```

也可以从配置文件读取参数：

```bash
python -m delta_gtep.compare_experiments --config configs/compare_ieee14.json
```

如果命令行中同时给出参数，则命令行会覆盖配置文件中的值。例如：

```bash
python -m delta_gtep.compare_experiments \
  --config configs/compare_ieee30.json \
  --seed 3 \
  --json
```

如果想把最终 payload 自动保存为 JSON 文件，可以使用：

```bash
python -m delta_gtep.compare_experiments \
  --config configs/compare_ieee14.json \
  --json-out outputs/ieee14_summary.json
```

如果同时指定 `--json` 和 `--json-out`，程序会既打印到终端，也写入文件。

如果想把终端中的表格报告保存为文本文件，可以使用：

```bash
python -m delta_gtep.compare_experiments \
  --config configs/compare_ieee14.json \
  --table-out outputs/ieee14_report.txt
```

该文本文件会保存与终端输出同风格的结果表；当 `seed_count > 1` 时，也会包含每个 seed 的结果和最终汇总表。

如果想降低单个随机种子的偶然性，可以指定连续运行多个 seed：

```bash
python -m delta_gtep.compare_experiments \
  --config configs/compare_ieee14.json \
  --seed-count 5
```

此时程序会从配置中的 `seed` 开始，连续运行 `seed, seed+1, ...`，并输出各方法指标的均值和标准差。

当 `seed_count > 1` 时，多个 seed 会并行运行；每个 seed 完成后会立刻打印自己的结果表，最后再打印整体均值和标准差。`seed_workers` 控制并行进程数，设为 `0` 表示自动选择。

最重要的默认比较对象是：

```text
nominal_theta
feature_probabilistic_layer
oracle_true_theta
```

`feature_experience_es` 是 experience-based ES 参考方法，不再作为默认主实验方法。需要查看时可以显式打开：

```bash
--no-skip-feature-es
```

预期的定性解释是：

```text
oracle_true_theta 给出理论参考最优。
nominal_theta 是不学习的 baseline。
train_mean_theta 是训练集统计 baseline。
feature_probabilistic_layer 是论文思路对应的概率化组合优化层方法。
```

`feature_probabilistic_layer` 由 `regression_epochs`、`epochs`、`layer_samples`、`epsilon`、`prob_layer_learning_rate`、`prob_layer_patience` 和 `prob_layer_min_improvement` 控制。`regression_epochs` 控制 warm start 训练预算；`layer_samples` 越大，期望决策和 Jacobian 估计越稳定，但需要更多 GTEP oracle 调用。

## 如何解读结果

如果 `feature_probabilistic_layer` 的 regret 低于 `nominal_theta` 和 `train_mean_theta`，则支持本项目的核心假设：

> 对于 GTEP 风格的规划问题，围绕最终决策质量进行训练，可能比只围绕参数预测误差进行训练更有意义。

即使 `feature_probabilistic_layer` 并不是在每个 seed 上都获胜，实验仍然有价值。它展示了如何将组合优化层思想连接到 GTEP，并体现了实际权衡：

```text
概率化优化层更贴近论文方法，
但训练需要反复求解 MILP，计算成本明显高于普通 regression。
```

对于课程项目而言，这已经足以说明：

```text
参考论文中的组合优化层思想可以被简化迁移到 GTEP toy case，
并用于比较传统预测导向方法和决策导向方法的差异。
```
