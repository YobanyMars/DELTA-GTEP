# PROJECT_CONTEXT.md

## 项目名称
DICE-GTEP（Decision-Integrated Cost-aware Expansion for GTEP）

---

## 1. 项目目标

本项目旨在将**机器学习（ML）与发电-输电扩展规划（GTEP）结合**。

核心思想：

> 不再优化“预测精度”，而是直接优化**最终规划决策质量**。

整体流程：

输入特征 x  
→ 机器学习模型输出参数 θ  
→ 优化模型（GTEP）  
→ 得到规划决策 y  
→ 在真实场景下评估成本  
→ 反向传播更新模型  

---

## 2. 问题设定（简化版 GTEP）

采用一个**两阶段随机规划模型（toy case）**：

### 第一阶段：投资决策
- 是否建设发电机（0/1）
- 是否建设线路（0/1）
- 建设容量（连续变量）

### 第二阶段：运行调度（多场景）
- 发电调度
- 潮流计算（DC模型）
- 切负荷

---

## 3. 数学结构

### 优化目标

最小化：

投资成本  
+ 期望运行成本  
+ 切负荷惩罚  

---

### 决策变量

#### 投资变量
- z_g ∈ {0,1}：是否建设机组
- z_l ∈ {0,1}：是否建设线路
- x_g ≥ 0：机组容量
- x_l ≥ 0：线路容量

#### 运行变量（每个场景 s）
- p_g^s：发电出力
- f_l^s：线路潮流
- θ_n^s：节点相角
- shed_n^s：切负荷

---

### 约束条件

- 电力平衡约束
- DC 潮流约束
- 线路容量约束
- 发电容量约束
- 投资-运行耦合约束

---

## 4. 数据来源策略

采用：

### MATPOWER + 自建场景

#### 基础网络
- 使用 IEEE 14-bus（通过 pandapower 加载）

#### 提取数据：
- 节点（bus）
- 线路（line）
- 发电机（gen）
- 负荷（load）

---

## 5. 数据集构建

### 输入特征 x
- 基础负荷统计（均值、方差）
- 区域增长率
- 天气指标
- 可再生能源强度

---

### 场景生成

对于每个样本：

#### 负荷
D_n = base_load × (1 + 随机扰动)

#### 可再生
availability ∈ [0,1]

#### 场景概率
随机归一化向量

---

## 6. 候选资产

### 候选线路
- 从未连接节点对中随机选择
- 定义容量与建设成本

### 候选机组
- 在部分节点布置
- 类型：
  - 常规机组
  - 可再生机组

---

## 7. 学习目标

不优化预测误差，而优化决策质量：

### 方法1（推荐）
Loss = 真实场景下系统总成本

### 方法2
Regret = 预测方案成本 - 最优方案成本

---

## 8. 技术栈

数据层：
- pandapower（读取 MATPOWER）

优化层：
- Pyomo
- 求解器：GLPK / CBC / Gurobi

学习层（后续）：
- PyTorch

---

## 9. 当前进展

已完成：
- MATPOWER → pandapower 数据读取
- 合成数据生成
- Pyomo GTEP 模型
- IEEE 14/30/39/57/118/300 case 接入
- baseline GTEP 求解
- probabilistic/perturbed optimization layer 原型
- feature-conditioned synthetic dataset
- 传统 predict-then-optimize 预训练
- `feature_probabilistic_layer` 概率化组合优化层主实验方法
- `feature_experience_es` 可选 ES 参考方法
- JSON 配置文件与实验对比入口
- 中文方法文档 `docs/METHOD.md`

---

## 10. 下一步计划

更详细的待办已整理在：

```text
docs/TODO.md
```

当前优先级：

Step 1：将单次和汇总实验结果保存为 CSV/JSON  
Step 2：固定课程展示用的主实验配置  
Step 3：整理最终实验表格和结果解读  

---

## 11. 核心洞察

本项目不是为了更快求解 GTEP，而是：

让机器学习真正优化“决策结果”。

---

## 12. 推荐目录结构

project/
├── data/
├── models/
├── optimization/
├── training/
├── utils/
├── PROJECT_CONTEXT.md

---

## 13. 开发建议

- 先用 14-bus
- 先用 DC 模型
- 不要一开始做 AC / 多阶段
- 优先保证 pipeline 跑通

---

## 14. 总结

本项目构建一个：

基于 MATPOWER + 自建场景 + 优化学习一体化的  
GTEP 决策优化框架

目标：

在不确定性环境下，得到更优的电网规划决策
