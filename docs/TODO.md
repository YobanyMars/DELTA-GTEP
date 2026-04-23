# 后续待办

本文档记录 DICE-GTEP 课程项目还需要完成的工作。项目定位是 toy case 实验：目标是证明参考论文中的组合优化层思想可以被简化迁移到 GTEP，而不是构建生产级 GTEP 求解器或发表级算法。

## 必须完成

### 1. 固定最终实验设置

选择课程展示的主实验 case 和参数预算。

建议主实验：

```bash
python -m delta_gtep.compare_experiments --config configs/compare_ieee14.json
python -m delta_gtep.compare_experiments --config configs/compare_ieee30.json
```

建议将 `ieee14` 作为主要展示结果，`ieee30` 作为稍大规模补充结果。`ieee57` 及以上可以作为可运行性说明，不作为主要性能结论。

### 2. 增加多 seed 实验汇总

当前单次实验受随机种子影响较大，尤其是概率化组合优化层需要用有限扰动样本估计期望解和 Jacobian。

已在 `compare_experiments` 中加入：

- 对同一个 config 跑多个 seed
- 汇总 mean 和 std
- 多个 seed 并行运行
- 单个 seed 完成后立刻打印结果

示例：

```bash
python -m delta_gtep.compare_experiments \
  --config configs/compare_ieee14.json \
  --seed-count 5
```

仍待补充：

- 保存每次实验结果
- 输出 CSV，便于放入报告或画图

建议输出目录：

```text
outputs/
```

建议汇总指标：

```text
method, mean_cost_mean, mean_cost_std,
mean_regret_mean, mean_regret_std,
max_regret_mean, decision_mse_mean
```

### 3. 保存实验结果

目前命令行表格便于阅读，但不利于写报告。

需要让实验结果可以稳定保存为：

- 单次实验 JSON 或 CSV
- 多 seed 汇总 CSV
- 关键参数配置备份

这样报告中的每个表格都可以追溯到具体 config 和 seed。

### 4. 明确最终对比方法

最终报告建议只保留以下方法：

```text
oracle_true_theta
nominal_theta
train_mean_theta
feature_probabilistic_layer
```

其中：

- `oracle_true_theta` 是理论参考最优
- `nominal_theta` 是不学习 baseline
- `train_mean_theta` 是训练集统计 baseline
- `feature_probabilistic_layer` 是本项目主方法，先用 regression warm start，再直接对应论文中的 `theta + noise -> oracle -> expected decision` 思路

`feature_experience_es` 只作为可选参考，不放入主结果表，除非需要说明另一种黑箱扰动训练路线。

### 5. 写实验结果解读模板

需要准备一段可复用的结果解读，重点说明：

- 为什么 `oracle_true_theta` 的 regret 为 0
- 为什么 `feature_probabilistic_layer` 不一定每个 seed 都赢
- 为什么 regression warm start 有助于稳定概率化层训练
- 为什么 decision-focused 方法即使更噪声，也更贴近规划目标
- 本项目结论应是“可迁移、可实验、有竞争力”，而不是声称全面优于传统方法

## 建议完成

### 6. 增加运行时间统计

记录每个方法的运行时间，可以帮助解释：

```text
决策导向训练更贴近目标，但需要更多 MILP oracle 调用。
```

建议输出：

```text
method, runtime_seconds
```

### 7. 增加 oracle 调用次数统计

`feature_probabilistic_layer`、`feature_experience_es` 和 `per_sample_experience_es` 的成本主要来自重复求解 GTEP。

建议记录每个方法大致调用了多少次 MILP oracle，作为复杂度比较。

### 8. 画结果图

课程展示中可以准备两类图：

- 各方法 mean regret 条形图
- 多 seed 下 mean regret 的误差棒图

如果时间有限，优先画 `ieee14` 的多 seed 汇总图。

### 9. 整理最终报告结构

建议报告结构：

```text
1. Introduction
2. Background: GTEP and combinatorial optimization layers
3. Toy GTEP formulation
4. Learning methods
5. Experiment setup
6. Results and discussion
7. Limitations
8. Conclusion
```

其中 Method 部分可以直接基于 `docs/METHOD.md` 改写。

## 可选扩展

### 10. 大 case 可运行性实验

可以运行 `ieee57`、`ieee118` 或 `ieee300`，但建议只用于说明规模扩展时的计算开销。

不建议把大 case 作为主实验，因为扰动方法会显著增加 MILP 求解次数，容易让训练时间压过课程项目重点。

### 11. 运行 ES 参考方法作为附录

如果报告需要展示 experience-based ES 路线，可以用：

```bash
python -m delta_gtep.compare_experiments \
  --config configs/compare_ieee14.json \
  --no-skip-feature-es
```

但主实验仍建议以 `feature_probabilistic_layer` 为核心。

### 12. 参数敏感性分析

可以选择少量参数做敏感性测试：

- `feature_es_iterations`
- `feature_es_perturbations`
- `feature_es_noise_scale`
- `train_size`

该部分不是必须完成。只有在主实验结果已经稳定保存后再做。

## 当前优先级

下一步最推荐做：

```text
实现 multi-seed runner + CSV 保存
```

这是目前最能提升项目完整度的一步，因为它可以把“单次结果偶然性”转化为“多次实验统计结论”。
