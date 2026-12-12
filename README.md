# RMUC 2027 Sentry RL Tactical Decision System (`sentry-rl-decision`)

面向 **RoboMaster RMUC 2027** 赛制的轻量化 2D 战术级多智能体强化学习仿真环境、自博弈训练框架与预训练决策模型。

采用 **「赛前硬性任务队列（Mission Queue）→ 无缝移交纯胜负导向 RL 自主接管」** 的双粒度架构：赛前可通过 YAML 灵活指定开局战术指令（如开小符、推前哨站、偷堡垒），执行完毕或满足中断条件后无缝交由神经网络自主接管全局决策，无需重新训练。

---

## 目录结构

```text
sentry-rl-decision/
├── configs/                          # 纯 RMUC 2027 规则、26 节点地图、战术库、赛前指令与训练超参
│   ├── map_rmuc2027.yaml             # 28m×15m 纯 2027 对称地图（无飞坡，4 条半场隧道，二级台阶，13 遮挡）
│   ├── rules_rmuc2027.yaml           # RMUC 2027 官方规则（姿态 CD/衰减、科技核心自然经济、脱战回血、4 倍复活等）
│   ├── playbooks.yaml                # 11 套协同战术剧本 + 程序化随机战术配置
│   ├── missions.yaml                 # 赛前硬性任务队列模板（开符、拆前哨、偷堡垒、纯 RL）
│   └── train_ppo.yaml                # Recurrent Masked PPO + 胜率门控自博弈训练预设
├── src/sentry_sim/                   # 核心仿真引擎、Gymnasium 环境、任务队列与 RL 训练器
│   ├── map_graph.py                  # 能力标记有向图（构型差异化 Dijkstra 最短路）+ 高度感知 2D LOS
│   ├── state.py                      # 机器人、战队经济、前哨阵地与 POMDP 敌情信念状态定义
│   ├── engine.py                     # 5Hz 物理战斗/经济/规则内核（1Hz 战术宏步）
│   ├── playbooks.py                  # 队友响应哨兵协同 + 敌方动态变阵/反蹲集火导演
│   ├── gym_env.py                    # 164D POMDP 观测 + 210D 非对称 Critic 状态 + 4-Head 动作空间
│   ├── mission.py                    # 赛前硬指令状态机（含 GRU 隐状态热启动平滑移交）
│   ├── visualizer.py                 # 2D 拓扑图、分镜图与 GIF 战局回放渲染器
│   └── rl/
│       ├── network.py                # 4-Head Recurrent Masked Actor-Critic + Deploy Actor (ONNX)
│       ├── vec_env.py                # 16 进程 spawn 并行向量环境（含自博弈对手池热更新）
│       ├── self_play.py              # 历史最强 RL 哨兵对手推理封装
│       └── ppo.py                    # CleanRL 风格截断 BPTT Recurrent Masked PPO 训练器
├── scripts/                          # 一键训练、画图、多模式评测、8 场景诊断、ONNX 导出与回放脚本
├── tests/                            # 12 项完整单元测试与官方规则回归测试
├── pretrained/                       # 已训练好的代表模型权重（PyTorch + 部署用 ONNX）与训练日志
│   ├── v5_3_pure_rmuc2027/           # 最新推荐（修复防御姿态冷却叠加 & 能量机关重试，Eval 84%）
│   │   ├── latest_2m.pt              # 2.0M 步 7 代自博弈最优模型（Pure RL 84% / 破堡开局 80%）
│   │   ├── sentry_actor_v5_3_pure_rmuc2027.onnx  # 704 KB 纯 Actor ONNX（实车部署）
│   │   └── train_metrics.jsonl       # 完整训练曲线原始指标
│   └── v5_2_pure_rmuc2027/           # 历史归档对照版本
└── docs/images/                      # 2027 地图拓扑图、训练曲线与 8 场景战术大脑诊断图
```

---

## 第一部分：纯 RMUC 2027 强化学习仿真环境

### 1. 28m × 15m 纯 2027 场地拓扑与构型差异（无飞坡）

![RMUC 2027 26-Node Arena Map](docs/images/rmuc2027_map_overview.png)

- **26 节点、102 条能力标记有向边、13 处严格中心对称 LOS 遮挡**：
  - 包含中央高地正中大能量机关下方 `2.2m` 遮挡（`central_rune_blocker`）与中线两侧科技核心木质掩体。
  - **4 条半场隧道（每半场 2 条）**：公路隧道 + 环高/前哨侧隧道，完整穿隧道触发 RMUC 2027 官方 **`50%` 防御（10s）+ `1.5 倍` 冷却（120s）**；轮腿跨隧道顶触发 **`50%` 防御（10s）**。
  - **严格单斜坡 + 二级台阶断崖**：梯形高地、环形高地、中央高地各自仅留唯一轮式斜坡（低→高 **`25%` 防御 30s**），断崖侧严格为单向 `DROP_STEP2` / `JUMP_HIGHLAND`。
- **4v4 地面编组与多构型最短路**：`heavy`（重装）+ 2 × `infantry`（随机 `standard / tunnel / leg / hybrid`）+ `sentry`（默认 `tunnel` 狗洞构型）；不同构型自动按自身能力集合跑独立最短路（轮腿/狗洞比普通轮式快 2–7m 抢占中央高地）。
- **近距高低差双向云台俯仰受限**：水平距离 `< 3.8m` 且高度差 `> 0.3m` 时，高打低与低打高均受 `0.76×` 有效输出惩罚。

### 2. 官方 RMUC 2027 核心机制与严格裁判系统感知

- **哨兵三姿态官方限制**：开局默认移动姿态，免费切换、强制 **`5s` CD**；进攻/防御累计超过 **`180s`（3 分钟）** 自动衰减（进攻 `3× → 2×` 冷却 + 底盘功率减半 + **`+25%` 易伤**；防御 `50% → 25%` 防御 + 底盘功率减半 + **`1/3` 冷却惩罚**）。
- **前哨阵地与 2027 前哨站重建**：`前哨站增益点 + 中央高地增益点` 5s 占领与双方争抢暂停；击毁前哨站并夺取对应前哨阵地后，自动为占领方重建 **`500` 血前哨站**（可反复重建）。
- **堡垒增益点**：己方前哨站首次被击毁后激活，提供 **`50%` 防御** + 随基地掉血提升的冷却增益 + **`300` 发堡垒储备允许发弹量**（优先消耗储备弹，节省哨兵自身 500 发弹仓）；敌方占领 4s 强制展开基地护甲 25s。
- **重装科技核心与共享经济（`0x0208` / `0x0120`）**：
  - 开局 `200~400` 金币 + 官方定时 `[50×5, 150]`；步兵/重装开局允许发弹量为 `0` 需花金币买弹（17mm `1g/发`、42mm `10g/发`）；哨兵自带 `500` 发物理弹仓（训练 `[350, 650]` 随机）不花金币。
  - 科技核心按真实战队技术分布随机上限（`Lv.0~1: 15% / Lv.2: 35% / Lv.3: 38% / Lv.4: 12%`）与逐级递增耗时（`14 / 24 / 36 / 50s` × 熟练度），完成后永久叠加自然经济（`+5 / +10 / +15 / +50 金币/10s`，四级失败触发 `-25/10s` 惩罚）。
- **官方脱战（6s）、回血与复活**：
  - 补给区常驻 `10%/s` 回血，4 分钟后且脱战升至 `25%/s`；远程回血需脱战 + 6s 延迟（期间受击/阵亡失效不退钱）。
  - 常规复活读条 $\text{round}(10 + t/10 + 20 \times \text{买活次数})$，**补给区或基地 `< 2000` 血时 4 倍速读条**；常规复活为原地 `10%` 血量 + `30s` 无敌 + **虚弱状态**（需返回补给区解除）；`0x0120` 买活立即满血无虚弱 + 3s 无敌 + 4s 双倍功率。
- **严格 POMDP 观测与随机辅助系统**：友方位置（`0x020B`）、全图血量（`0x0003`）、金币（`0x0208`）精确可读；敌方位置**仅来自随机强弱雷达 + 哨兵自身 LOS**（含估计速度与基地逼近预警）；飞镖每方全场硬上限 **4 发**；大小能量机关支持失误后 4s 复位重试。

---

## 第二部分：强化学习方法与已训练模型

### 1. 算法架构：4-Head Asymmetric Recurrent Masked PPO + 胜率门控自博弈

- **Actor（`164D` POMDP 输入 → 实车可部署 ONNX）**：`LayerNorm → MLP(256→128) → GRU(128)` → 4 个因子化动作头：
  1. `target_node (26)`：带硬性安全掩码（含虚弱期自动锁回 `OWN_SUPPLY`、赛前禁区/过中线时间窗掩码）
  2. `stance (3)`：`mobile / attack / defense`
  3. `fire_intent (3)`：`combat / siege / interact`
  4. `econ_cmd (3)`：带合法性掩码的 `0x0120` 经济指令（`hold_gold / buyback / remote_heal`）
- **Asymmetric Critic（`210D` 上帝视角状态）**：训练期引入敌方真实坐标/意图/剧本信息大幅降低策略梯度方差，部署导出 ONNX 时完全剥离。
- **胜率门控历史自博弈联赛（Self-Play League）**：训练 60 万步且 Eval 胜率突破门槛（`50%`）后解锁历史强敌池（最多保留 8 代，60% 对局对抗历史最强 RL 哨兵 + 40% 保留战术导演对手防过拟合）。
- **赛前硬性任务队列（[mission.py](src/sentry_sim/mission.py)）**：支持开局按确定性规则执行指定任务链，同时每步持续前向刷新 GRU 隐状态（Warm-up），移交瞬间无缝衔接自主 RL。

### 2. 已训练模型实测效果（最新推荐：`pretrained/v5_3_pure_rmuc2027`）

训练 200 万步（16 并行进程 + RTX 4060 CUDA，自博弈池迭代 7 代 `sp=7`，峰值 Eval `90%`），25 局独立多流派评测结果：

| 模式（25 局独立评测，`v5.3 2.0M`） | 胜率 | 控制度差 | 己方基地掉血 | 哨兵 K / D | 能量机关 / 破堡 / 拆前哨 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 规则基线哨兵（Baseline） | `68.0%` | `+43.8` | `1252` | `4.48 / 2.80` | — |
| **Pure RL 自主（`v5.3 latest_2m.pt`）** | **`84.0%`** | **`+136.5`** | `1370` | **`9.12 / 3.72`** | `0.00 / 0.00 / 0.68` |
| 赛前指令：`fortress_breach_opening` | **`80.0%`** | **`+103.6`** | `1358` | **`8.08 / 3.76`** | `0.00 / 0.36 / 0.84` |
| 赛前指令：`small_rune_then_outpost` | `68.0%` | **`+130.5`** | **`1295`** | `7.72 / 3.76` | `0.36 / 0.00 / 0.84` |
| 赛前指令：`opening_outpost_blitz` | `48.0%` | `+27.0` | `1600` | `6.40 / 3.76` | `0.00 / 0.00 / 1.12` |

- **动态姿态切换与狗洞增益**：修复防御姿态 `1/3` 冷却叠加漏洞后，哨兵学会了**跑图转场切移动姿态（全功率免 25% 易伤）→ 进团/拆前哨切进攻姿态**，并主动借隧道拿 120 秒 `1.5×` 冷却 + `50%` 防御增益。
- **雷达偷家拦截压测（20 次）**：45 秒强攻基地存活率 **`100.0%`**（20/20 全守住，平均剩余血量 `2684 / 3000`）。

![v5.3 Training Curve](docs/images/v5_3_pure_rmuc2027_training_curve.png)

![v5.3 8-Scenario Tactical Brain Showcase](docs/images/v5_3_tactical_scenarios_showcase.png)

---

## 快速开始

### 1. 安装依赖

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
pip install torch numpy pyyaml gymnasium matplotlib pytest onnx
```

### 2. 运行测试与地图检查

```bash
# 运行全部 12 项单元测试与 RMUC 2027 官方规则回归测试
pytest -v

# 生成 26 节点纯 2027 地图拓扑与多构型最短路对比
python scripts/inspect_arena.py
```

### 3. 直接评测预训练模型 / 导出 ONNX

```bash
# 使用仓库自带的最新 v5.3 预训练模型跑 25 局全套评测 + 偷家压测 + 买活探针
python scripts/eval_v2.py --checkpoint pretrained/v5_3_pure_rmuc2027/latest_2m.pt --episodes 25 --device cpu

# 生成 8 场景战术大脑诊断海报
python scripts/scenario_showcase.py --checkpoint pretrained/v5_3_pure_rmuc2027/latest_2m.pt --out artifacts/showcase.png --device cpu

# 导出实车部署用 Actor-only ONNX
python scripts/export_onnx.py --checkpoint pretrained/v5_3_pure_rmuc2027/latest_2m.pt --out artifacts/sentry_actor.onnx
```

### 4. 从零启动自博弈训练

```bash
# 200 万步 16 进程 + GPU 胜率门控自博弈训练
python scripts/train_ppo.py --preset v4_economy_selfplay --num-envs 16 --device auto

# 绘制训练曲线
python scripts/plot_training.py --metrics checkpoints/v5_3_pure_rmuc2027/train_metrics.jsonl --out artifacts/training_curve.png
```
