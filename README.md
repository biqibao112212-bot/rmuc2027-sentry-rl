# RMUC 2027 Sentry RL Tactical Decision System (`sentry-rl-decision`)

面向 **RoboMaster RMUC 2027 官方 V1.0.0（2026.10.15）** 赛制的轻量化 2D 战术级多智能体强化学习仿真环境、自博弈训练框架与预训练决策模型。

采用 **「赛前硬性任务队列（Mission Queue）→ 无缝移交纯胜负导向 RL 自主接管」** 的双粒度架构：赛前可通过 YAML 灵活指定开局战术指令（如开小符、推前哨站、偷堡垒），执行完毕或满足中断条件后无缝交由神经网络自主接管全局决策，无需重新训练。

---

## 目录结构

```text
sentry-rl-decision/
├── configs/                          # RMUC 2027 V1.0.0 规则、32 节点 6 隧道地图、战术库、赛前指令与训练超参
│   ├── map_rmuc2027.yaml             # 28m×15m 官方 V1.0.0 精确地图（图 4-5 / 图 5-23 标定：6 隧道、制高点、六边形中央高地+装配岛）
│   ├── rules_rmuc2027.yaml           # RMUC 2027 V1.0.0 规则（10k 基地与后勤衰减λ、6 姿态含 15s 强化、4 阵地、50% 叠甲 Combo 等）
│   ├── playbooks.yaml                # 11 套协同战术剧本 + 程序化随机战术配置
│   ├── missions.yaml                 # 赛前硬性任务队列模板（开符、拆前哨、偷堡垒、纯 RL）
│   └── train_ppo.yaml                # Recurrent Masked PPO + 胜率门控自博弈训练预设（含 v6_rmuc2027_v1）
├── src/sentry_sim/                   # 核心仿真引擎、Gymnasium 环境、任务队列与 RL 训练器
│   ├── map_graph.py                  # 能力标记有向图（构型差异化 Dijkstra 最短路）+ 高度感知 2D LOS
│   ├── state.py                      # 机器人、战队经济、4 阵地与 POMDP 敌情信念状态定义
│   ├── engine.py                     # 5Hz 物理战斗/经济/规则内核（1Hz 战术宏步）
│   ├── playbooks.py                  # 队友响应哨兵协同 + 敌方动态变阵/反蹲集火导演
│   ├── gym_env.py                    # 175D POMDP 观测 + 221D 非对称 Critic 状态 + 4-Head 动作空间
│   ├── mission.py                    # 赛前硬指令状态机（含 GRU 隐状态热启动平滑移交）
│   ├── visualizer.py                 # 官方 V1.0.0 建筑轮廓 + 2D 拓扑图、分镜图与 GIF 战局回放渲染器
│   └── rl/
│       ├── network.py                # 4-Head Recurrent Masked Actor-Critic + Deploy Actor (ONNX)
│       ├── vec_env.py                # 16 进程 spawn 并行向量环境（含自博弈对手池热更新）
│       ├── self_play.py              # 历史最强 RL 哨兵对手推理封装
│       └── ppo.py                    # CleanRL 风格截断 BPTT Recurrent Masked PPO 训练器
├── scripts/                          # 一键训练、画图、多模式评测、8 场景诊断、ONNX 导出与回放脚本
├── tests/                            # 12 项完整单元测试与 RMUC 2027 V1.0.0 规则回归测试
├── pretrained/                       # 已训练好的代表模型权重（PyTorch + 部署用 ONNX）与训练日志
│   ├── v6_0_rmuc2027_v1/             # 最新推荐（严格对齐官方 V1.0.0 图纸与规则，32 节点 6 隧道 + 6 姿态含 15s 强化）
│   │   ├── latest_2m.pt              # 2.0M 步 7 代自博弈最优模型（Pure RL 76% / CtrlDiff +548.7 / K/D 10.76/5.48）
│   │   ├── sentry_actor_v6_0_rmuc2027_v1.onnx  # 719 KB 纯 Actor ONNX（实车部署）
│   │   └── train_metrics.jsonl       # 完整训练曲线原始指标
│   ├── v5_3_pure_rmuc2027/           # 历史归档版本（旧 26 节点拓扑）
│   └── v5_2_pure_rmuc2027/           # 历史归档对照版本
└── docs/images/                      # V1.0.0 精确地图拓扑图、训练曲线与 8 场景战术大脑诊断图
```

---

## 第一部分：RMUC 2027 官方 V1.0.0 强化学习仿真环境

### 1. 28m × 15m 官方 V1.0.0 场地拓扑（直接标定自图 4-4 / 4-5 / 5-23）

![RMUC 2027 Official V1.0.0 32-Node Arena Map](docs/images/rmuc2027_map_overview.png)

- **32 节点、150 条能力标记有向边、13 处严格中心对称 LOS 遮挡**：
  - **6 条官方隧道（每半场 3 条，精确位置与朝向标定自图 5-23）**：
    - **`[3]` 公路隧道（南北竖向，红 `x=9.30m` / 蓝 `x=18.70m`）**：紧邻起伏路段东侧，直接打通下层公路与前哨/堡垒层，旁边为同向 `[2]` 公路跨越 15° 坡；
    - **`[5]` 远高地隧道（东西水平贴墙，居中 `x=14.0m`，原 2026 飞坡改建）**：沿底/顶边水平直通对方梯形高地窄桥；
    - **`[6]` 近高地隧道（东西水平内道，相对 `[5]` 错位约 `1m`）**：水平通往对方梯形高地外侧平地；
    - **官方表 5-27 隧道与跨地形 Combo**：钻洞（穿越隧道）获 **`1.5×` 冷却 120s**；跨洞（跨越隧道）获 **`25%` 防御 30s**；**连续触发两种不同地形跨越增益立即升级为 `50%` 防御增益**；机器人战亡清除地形跨越增益。
  - **2027 新增「制高点」（`R_VANTAGE / B_VANTAGE`）**：位于飞镖站旁 `2.4m×2.4m`（高 `800mm`），与梯形高地通过**三级台阶**连接（仅轮腿/全能构型可攀爬，狗洞哨兵在动作掩码中自动屏蔽），提供 **`50%` 防御 + 非远程买弹**。
  - **正中轴线基地与独立堡垒**：基地（`x=2.41m / 25.59m, y=7.50m`）与堡垒（`x=6.57m / 21.43m, y=7.50m`）共线分布。
  - **六边形中央高地 + 中心能量机关/科技核心装配岛**：南北 12° 轮式斜坡 + 东西中央高地增益条（`25%` 防御，轮腿可从坡脚直跳）+ 正中央 `(14.0, 7.5)` 的能量机关与红/蓝装配区（含高 `2.2m` 中心遮挡立柱）。
- **4v4 地面编组与多构型最短路**：`heavy`（重装）+ 2 × `infantry`（随机 `standard / tunnel / leg / hybrid`）+ `sentry`（默认 `tunnel` 狗洞构型）；近距高低差 `< 3.8m` 双向云台俯仰受限（`0.76×` 输出）。

### 2. 官方 RMUC 2027 V1.0.0 核心规则对齐

- **自动哨兵 6 姿态动作空间（表 5-28）**：
  - 普通 3 姿态（免费切换、`5s` CD、累计 `180s` 衰减）：`mobile`（`1.5×` 功率 + **`25%` 易伤** + `1/3` 冷却）、`attack`（`3×→2×` 冷却 + `1/2` 功率 + `25%` 易伤）、`defense`（`50%→25%` 防御 + `1/2` 功率 + `1/3` 冷却后置乘算）；
  - **强化 3 姿态（各自独立累计上限 `15s`，耗尽自动回落）**：`enh_mobile`（200W 功率）、`enh_attack`（**0 热量无限连射**）、`enh_defense`（**99% 防御减伤**）。
- **基地/前哨与后勤衰减系数 $\lambda$（5.6.1 & 表 5-19）**：基地 `10,000` 血、前哨 `1,000` 血（翻盘重建 `500` 血）；$\lambda = 1 - \Delta/20000$ 动态影响复活读条（$/\lambda$）、补给/前哨回血与远程回血比例（$\times\lambda$）；己方前哨阵地完全控制时基地获 `100%` 防御。
- **4 阵地控制体系（5.6.2 & 表 5-20/21）**：2 个前哨阵地 + 2 个基地阵地，连续激活 `5s` 翻盘（离场同速倒退，双方同占暂停）；同时控双前哨阵地 **`+1 控制度/s`**，同时控双基地阵地 **`+3 控制度/s`**。
- **独立堡垒机制（5.6.4.9）**：己方前哨阵地不被己方控制时生效，提供 `50%` 防御、冷却 $w=\min(75,\lfloor\Delta/80\rfloor)$、储备弹量 $N=\min(500,100+\lfloor\Delta/15\rfloor)$；敌方 $\ge 3\text{min}$ 且控对方前哨后踩堡垒 `10s`（受 `100%` 易伤，离场保留进度 `3s`）永久展开基地护甲。
- **官方经济、科技核心、回血与复活（5.3 / 5.4 / 5.6.3）**：
  - 初始金币 **`800`** + 定期 `[100×5, 300]`；买活费 `ceil(t/60)*80 + level*20`，远程回血费 `50 + ceil(t/60)*20`（脱战 6s 延迟回血 `60%*λ`）；
  - 复活 `4×` 加速条件为补给区或**基地 `< 4000` 血**；虚弱状态可在**补给区 / 基地 / 己方前哨站**三处解除；前哨站回血 = 当前补给区速率的 **50%**；
  - 科技核心 Lv.1~4（0/1/2/3 min 解锁）：永久自然经济 `+40/+20/+20/+40 金币/10s`，Lv.3 解锁 42mm + **全队/前哨/基地永久 `25%` 防御**，Lv.4 **永久 `50%` 防御**，重装装配中享 `45s` 累计无敌。
  - 小符 `0:00 / 1:30`（`25%` 全队+建筑防御 45s），大符 `3:00 / 4:15 / 5:30`（按环数 `150%~300%` 攻击、`25%~50%` 防御、`2×~5×` 冷却）；飞镖每方硬上限 **4 发**；严格 POMDP（敌方坐标仅来自随机强弱雷达 + 哨兵自身 LOS）。

---

## 第二部分：强化学习方法与已训练模型

### 1. 算法架构：4-Head Asymmetric Recurrent Masked PPO + 胜率门控自博弈

- **Actor（`175D` POMDP 输入 → 实车可部署 ONNX）**：`LayerNorm → MLP(256→128) → GRU(128)` → 4 个因子化动作头：
  1. `target_node (32)`：带硬性安全掩码（自动屏蔽不可达节点如 3 级台阶制高点、虚弱期锁定至三处解虚弱点、赛前禁区/过中线时间窗掩码）
  2. `stance (6)`：`mobile / attack / defense / enh_mobile / enh_attack / enh_defense`
  3. `fire_intent (3)`：`combat / siege / interact`
  4. `econ_cmd (3)`：带合法性掩码的 `0x0120` 经济指令（`hold_gold / buyback / remote_heal`）
- **Asymmetric Critic（`221D` 上帝视角状态）**：训练期引入敌方真实坐标/意图/剧本信息大幅降低策略梯度方差，部署导出 ONNX 时完全剥离。
- **胜率门控历史自博弈联赛（Self-Play League）**：训练 60 万步且 Eval 胜率突破门槛（`50%`）后解锁历史强敌池（最多保留 8 代，60% 对局对抗历史最强 RL 哨兵 + 40% 保留战术导演对手防过拟合）。

### 2. 已训练模型实测效果（最新推荐：`pretrained/v6_0_rmuc2027_v1`）

训练 200 万步（16 并行进程 + RTX 4060 CUDA，自博弈池迭代 7 代 `sp=7`，训练期 Eval 峰值 `75%`、`ctrl_d=+473.6`），25 局独立多流派评测结果：

| 模式（25 局独立评测，`v6.0 latest_2m.pt`） | 胜率 | 控制度差 | 哨兵 K / D | 能量机关 / 破堡 / 拆前哨 |
| :--- | :---: | :---: | :---: | :---: |
| 规则基线哨兵（Baseline） | `64.0%` | `+100.0` | `2.72 / 4.56` | — |
| **Pure RL 自主（`v6.0 latest_2m.pt`）** | **`76.0%`** | **`+548.7`** | **`10.76 / 5.48`** | `0.00 / 0.00 / 0.68` |
| 赛前指令：`fortress_breach_opening` | **`72.0%`** | **`+311.7`** | `9.92 / 6.20` | `0.00 / 0.00 / 0.60` |
| 赛前指令：`opening_outpost_blitz` | `64.0%` | **`+490.6`** | **`10.96 / 6.40`** | `0.00 / 0.00 / 0.76` |
| 赛前指令：`small_rune_then_outpost` | `64.0%` | **`+321.3`** | `9.76 / 5.64` | **`0.80`** / `0.04 / 0.52` |

- **15 局完整行为遥测亮眼表现**：胜率 **`80.0%`**（12/15）、控制度差 **`+521.3`**、主动打满 **`enh_attack`（`15.0s` 0 热量爆发）** 并在冲点/抗伤瞬间切 **`enh_defense`（平均 `6.5s` 99% 减伤）**，同时自主掌握基地解虚弱接脱战远程回血（`1.87 次/局`）与 50% 跨地形叠甲 Combo。
- **雷达偷家拦截压测（20 次）**：45 秒强攻基地存活率 **`100.0%`**（20/20 全守住，平均剩余血量 `2983 / 3000`）。

![v6.0 Training Curve](docs/images/v6_0_rmuc2027_v1_training_curve.png)

![v6.0 8-Scenario Tactical Brain Showcase](docs/images/v6_0_tactical_scenarios_showcase.png)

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
# 运行全部 12 项单元测试与 RMUC 2027 V1.0.0 官方规则回归测试
pytest -v

# 生成 32 节点官方 V1.0.0 地图拓扑与多构型最短路对比
python scripts/inspect_arena.py
```

### 3. 直接评测预训练模型 / 导出 ONNX

```bash
# 使用仓库自带的最新 v6.0 预训练模型跑 25 局全套评测 + 偷家压测 + 买活探针
python scripts/eval_v2.py --checkpoint pretrained/v6_0_rmuc2027_v1/latest_2m.pt --episodes 25 --device cpu

# 生成 8 场景战术大脑诊断海报
python scripts/scenario_showcase.py --checkpoint pretrained/v6_0_rmuc2027_v1/latest_2m.pt --out artifacts/showcase.png --device cpu

# 导出实车部署用 Actor-only ONNX
python scripts/export_onnx.py --checkpoint pretrained/v6_0_rmuc2027_v1/latest_2m.pt --out artifacts/sentry_actor.onnx
```

### 4. 从零启动自博弈训练

```bash
# 200 万步 16 进程 + GPU 胜率门控自博弈训练（官方 RMUC 2027 V1.0.0）
python scripts/train_ppo.py --preset v6_rmuc2027_v1 --num-envs 16 --device auto

# 绘制训练曲线
python scripts/plot_training.py --metrics checkpoints/v6_0_rmuc2027_v1/train_metrics.jsonl --out artifacts/training_curve.png
```
