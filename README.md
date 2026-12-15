# RMUC 2027 Sentry RL Tactical Decision System (`sentry-rl-decision`)

面向 **RoboMaster RMUC 2027 官方 V1.0.0（2026.10.15）** 赛制的轻量化 2D 战术级多智能体强化学习仿真环境、自博弈训练框架与预训练决策模型（含 **v8.0 哨兵决策模型** + **v8.1 冻结哨兵·双步兵协同 MAPPO 与人类操作手宏观参谋**，56 节点坐标已与 Godot 3D 精确建模逐毫米对齐）。

采用 **「赛前硬性任务队列（Mission Queue）→ 无缝移交纯胜负导向 RL 自主接管」** 的双粒度架构：赛前可通过 YAML 灵活指定开局战术指令（如开小符、推前哨站、偷堡垒、金币保底/前期禁过半场），执行完毕或满足中断条件后无缝交由神经网络自主接管全局决策，无需重新训练。

---

## 目录结构

```text
sentry-rl-decision/
├── configs/                          # RMUC 2027 V1.0.0 规则、56 节点精确物理地形、战术库、赛前指令与训练超参
│   ├── map_rmuc2027.yaml             # 28m×15m 官方 V1.0.0 400-DPI 标定精确地图（56 节点、3 层标高、严格封闭中央高地、6 隧道、R57 单向禁区）
│   ├── map_rmuc2027_32n_legacy.yaml  # 历史 32 节点备份（供 v6.0~v7.2 权重回溯评测）
│   ├── rules_rmuc2027.yaml           # RMUC 2027 V1.0.0 规则（10k 基地、6 姿态含 15s 强化、17mm 热量池、5.5 节经验等级、5.7.4 节信息/干扰波、5.1.5 节故障）
│   ├── playbooks.yaml                # 11 套协同战术剧本 + 70% 程序化随机战术与动态反哨兵配置
│   ├── missions.yaml                 # 赛前硬性任务队列模板（开符、拆前哨、偷堡垒、纯 RL）
│   └── train_ppo.yaml                # Recurrent Masked PPO + PFSP 真自博弈训练预设（含最新 v8_0_rmuc2027_pointer_heat）
├── src/sentry_sim/                   # 核心仿真引擎、Gymnasium 环境、任务队列与 RL 训练器
│   ├── map_graph.py                  # 能力标记有向图（构型差异化 Dijkstra 最短路）+ 高度感知 2D LOS + R57 禁区排除 + 56 节点对称语义别名
│   ├── state.py                      # 机器人（含 17mm 热量池/经验等级/故障/多时间尺度合法遥测 EMA）、战队经济、信息/干扰波与双侧对称 POMDP 信念
│   ├── engine.py                     # 5Hz 物理战斗/热量/经济/经验/故障/窄口堵车/刹车转向延迟/50W-200W功率爬坡内核（1Hz 战术宏步 + 残局课程）
│   ├── playbooks.py                  # 队友响应哨兵协同 + 70% 程序化多风格战术与动态反哨兵 AI（严格遵守 R57 禁区）
│   ├── gym_env.py                    # 201D 100% 合法 POMDP 观测 + 56×24D 节点语义特征 + 272D 非对称 Critic + 4-Head 动作空间
│   ├── infantry_env.py               # v8.1 冻结 v8.0 哨兵 + 双步兵协同 CTDE 环境（229D 合法观测含 0x0301 哨兵意图 + 操作手宏观参谋）
│   ├── mission.py                    # 赛前硬指令状态机（含 GRU 隐状态热启动平滑移交）
│   ├── visualizer.py                 # 官方 V1.0.0 精确建筑/三层标高/56 节点 2D 拓扑图与 8 场景诊断图渲染器
│   └── rl/
│       ├── network.py                # 混合残差节点指针头（Base MLP + Cross-Attention Pointer）+ 4-Head GRU Actor-Critic + Deploy Actor (ONNX 剥离零开销)
│       ├── vec_env.py                # 16 进程 spawn 并行向量环境（含 PFSP 优先历史对手采样热更新）
│       ├── self_play.py              # 蓝方中心对称 Ego 镜像映射 + 历史 RL 哨兵对手推理封装（共享严格信息波 POMDP 与 R57 掩码）
│       ├── ppo.py                    # CleanRL 风格截断 BPTT Recurrent Masked PPO + 辅助监督损失 + PFSP 自博弈训练器
│       └── infantry_ppo.py           # v8.1 参数共享双步兵 MAPPO + PFSP 自博弈训练器（12 进程 × 2 步兵 = 24 并发流）
├── scripts/                          # 一键训练（哨兵 / 步兵）、画图、多模式评测、8 场景诊断、ONNX 导出与单文件 HTML 整局复盘播放器
├── tests/                            # 24 项完整单元测试（官方规则 / 严格封闭中央高地 / 17mm 热量 / 零信息越权 / R57 禁区 / 双步兵协同 & ONNX 对齐）
├── pretrained/                       # 已训练好的代表模型权重（PyTorch + 部署用 ONNX + 接口规范）与训练日志
│   ├── v8_1_infantry_coop/           # ★ 最新步兵协同模型（冻结 v8.0 哨兵 + 3.0M 步双步兵 MAPPO + 人类操作手参谋）
│   │   ├── latest_3m.pt              # ★ 推荐步兵最优权重（3.00M 步：对称哨兵下团队胜率 50%→66.7%、+608.2 CtrlDiff、步兵 K/D 15.2:6.6）
│   │   ├── best.pt                   # 2.46M 步训练期峰值快照（60.0% / +336.9）
│   │   ├── infantry_actor_v8_1_coop.onnx # 1.58 MB 纯 Actor ONNX（opset 17，229D+56×24D 输入 → 56 节点，兼容狗洞/轮腿/全能/常规步兵）
│   │   ├── model_card.json           # 步兵 ONNX 接口规范 + Godot 3D 毫米对齐 56 节点坐标表
│   │   └── train_metrics.jsonl       # 完整 3.0M 步训练曲线原始指标
│   ├── v8_0_rmuc2027_pointer_heat/   # ★ 最新哨兵交付推荐（5.0M 步精确物理 56 节点地图 + 混合指针网络 + 17mm 热量 + 残局绝杀课程）
│   │   ├── best.pt                   # ★ 推荐最优权重（4.76M 步：指针头解锁 36/52 节点 & 柱子卡视角 12.9%；自瞄分离度 +0.387；R57 0 违规）
│   │   ├── latest_5m.pt              # 5.0M 步终点快照（12.1:3.1 K/D，开局偷堡垒模式 65.0% / +195.4 CtrlDiff）
│   │   ├── sentry_actor_v8_0_rmuc2027_pointer_heat.onnx # 1.55 MB 纯 Actor ONNX（opset 17，201D+56×24D 输入 → 56 节点 4-Head，比特级对齐）
│   │   ├── model_card.json           # 实车对接接口规范（精确 ONNX 输入/输出张量形状、动作枚举、56 节点 ID 与 (x,y,z) 坐标映射表）
│   │   └── train_metrics.jsonl       # 完整 5.0M 步训练曲线原始指标
│   ├── v7_3_rmuc2027_56nodes/        # 历史归档版本（4.5M 步旧 56 节点扁平选点头基线）
│   ├── v7_2_rmuc2027_legal_aux_counter/ # 历史归档版本（32 节点 4.0M 步）
│   ├── v7_1_rmuc2027_strict_info_faults/ # 历史归档版本（4.0M 步严格信息波边界）
│   ├── v7_0_rmuc2027_xp_pfsp/        # 历史归档版本（4.0M 步步兵经验 + PFSP 自博弈）
│   ├── v6_0_rmuc2027_v1/             # 历史归档版本（2.0M 步 32 节点 6 隧道 + 6 姿态）
│   ├── v5_3_pure_rmuc2027/           # 历史归档版本（旧 26 节点拓扑）
│   └── v5_2_pure_rmuc2027/           # 历史归档对照版本
└── docs/images/                      # V1.0.0 精确地图拓扑图、训练曲线与 8 场景战术大脑诊断图
```

---

## 第一部分：RMUC 2027 官方 V1.0.0 强化学习仿真环境

### 1. 28m × 15m 官方 V1.0.0 精确物理地形拓扑（v8.0 400-DPI 标定版）

直接对照官方 V1.0.0 PDF **图 4-2 / 4-3 / 4-27（中央高地）/ 4-35（公路区）/ 4-38 / 5-23（增益点）** 完成物理级重构，并通过自动拓扑审计测试：

![RMUC 2027 Official V1.0.0 Physically-Exact 56-Node Map](docs/images/rmuc2027_map_overview.png)

- **三层清晰标高 + 中央高地严格封闭（12 个高台节点含双侧前哨站 `R/B_OUTPOST`）**：
  - **基地/堡垒地面（`z = 0.00m`）** → **抬升公路区与梯形高地（`z = 0.20m`，图中浅青/灰阴影标示）** → **中央高地（`z = 0.35~0.40m`，琥珀金粗框六边形）**；
  - **四周悬崖 0 条穿崖平路**：上下中央高地的合法通道严格仅有 **西南/东北角 `12°` 轮式斜坡**（`R/B_OUTPOST ↔ R/B_CENTRAL_RAMP`）与 **正西/正东侧二级台阶**（`R/B_CENTRAL_BUFF ↔ R/B_CENTRAL_FOOT`，仅轮腿/全能构型可跃上/跳下）。
- **6 条官方隧道精确布局（每半场 3 条，无任何跨半场平路绕道）**：
  - **`[3]` 公路隧道（严格南北向，顶梁 `0.80m 宽 × 0.35m 厚`，内含 `15°` 坡、洞高 `260mm`）**：连接本方地面 `z=0.0m` 与抬升公路 `z=0.20m`（仅狗洞/全能钻行，获 `1.5×` 冷却 120s）；紧邻其西侧为 **`[2]` 200mm 公路台阶**（仅轮腿/全能跨越，获 5s `25%` 防御）；
  - **南北 4 条平行东西向跨半场隧道（顶梁 `0.36m 厚 × 0.80m 宽`）**：
    - **外侧贴场边 `[5]` 远高地隧道（`y = 0.65m / 14.35m`）**：连接抬升公路外道与对方梯形高地（`z=0.20m ↔ 0.20m`）；
    - **内侧贴中央高地 `[6]` 近高地隧道（`y = 1.75m / 13.25m`）**：紧贴中央高地边缘，出口正对 `12°` 斜坡脚（敌方钻过 `[6]` 后可直接经 `12°` 坡冲上中央高地）；
  - **起伏路段慢速绕行**：仅作为既无钻洞又无跳台阶能力的重装（及常规步兵）上中央高地兑换科技核心的极低速高代价保底路径；**狗洞哨兵、狗洞步兵与轮腿车 100% 不走起伏路段**。
- **官方 R57 单向禁区（表 7-4）**：敌方补给区（`ENEMY_SUPPLY`）与敌方中央装配区（`ENEMY_ASSEMBLY`）设为度 1 末端节点 + 永久动作硬掩码 + `nearest_node_idx` 阵营排除，全图实测 **0 穿行泄漏、0 违规进入**。
- **Sim-to-Real 机动与物理真实度（v8.0 新增）**：
  - 切换目标点/折返时注入 `[0.08, 0.25]s` 刹车重规划耗时；
  - 隧道口/窄口遭遇多车同挤触发动态 **Body-Blocking 减速**（1 车 `0.70×`、2+ 车 `0.50×`）；
  - **4v4 地面编组**：`heavy`（重装）+ 2 × `infantry`（随机 `standard / tunnel / leg / hybrid`）+ `sentry`（`tunnel` 狗洞构型）；近距高低差 `< 3.8m` 双向云台俯仰受限（`0.76×` 输出）。

### 2. 官方 RMUC 2027 V1.0.0 核心规则对齐

- **显式 17mm 枪口热量池（v8.0 新增，裁判系统 `0x0202` 合法可见）**：上限 `260`，常规连射 `10 热量/发`、冷却 `30 × 姿态冷却倍率`（防御姿态受 `1/3` 冷却约束），**强化进攻 `enh_attack` 实现 `0` 热量 `1.80×` 无限爆发**，迫使策略学会用 `HOLD_FIRE`（停火控热）与强化进攻打爆发窗口。
- **自动哨兵 6 姿态动作空间（表 5-28）**：普通 3 姿态（`mobile / attack / defense`，免费切换 `5s` CD、`180s` 衰减）+ **强化 3 姿态（各自独立累计上限 `15s`）**：`enh_mobile`（200W）、`enh_attack`（0 热量爆发）、`enh_defense`（99% 减伤）。
- **基地/前哨、4 阵地控制、独立堡垒、经济与科技核心（5.3 / 5.4 / 5.6）**：基地 `10,000` 血、前哨 `1,000` 血、后勤衰减系数 $\lambda = 1 - \Delta/20000$；双前哨 `+1 控制度/s`、双基地 `+3 控制度/s`；初始金币 `800` + 定期经济 + 科技核心 Lv.1~4 永久自然经济/全队防御；哨兵初始 300 发免费弹 + 每分钟补给区 `+100` 发免费领取；飞镖硬上限 **4 发**；严格信息波门控（5.7.4 节）与 5.1.5 节随机硬件故障。

---

## 第二部分：强化学习方法、预训练模型与实车对接规范

### 1. 算法架构（v8.0）：混合残差节点指针网络 + 4-Head GRU PPO + PFSP 真自博弈

- **Actor（`201D` 100% 实车合法 POMDP 观测 + `56×24D` 节点语义特征 → `1.55 MB` 纯 Actor ONNX）**：
  - 主干：`LayerNorm → MLP(256→192) → GRU(192)`（总参数 `738,316`）；
  - **混合残差节点指针选点头（Hybrid Residual Pointer Head）**：`node_logits = base_mlp(h) + CrossAttention(query=h, keys=node_feats[56, 24]) + node_bias(keys)`；
  - **24D 节点特征（100% 实车合法、中心对称 Ego 镜像）**：相对/绝对坐标、高程差、最短路通行耗时、当前/上次目标标记 + **11 维功能角色显式位**（己方半场/补给/基地/堡垒/前哨/中央增益/符区/虐泉卡口/前哨掩体/掩体/高地）+ **5 维实时动态战术态势**（阵地翻盘机会、邻近友军数、邻近已知敌军数、当前节点对敌 LOS、合法掩码）；
  - **显式赛前硬约束观测**：将剩余禁过半场时间、自定义禁区比例与金币保留底线（`gold_reserve_floor`）显式写入观测与经济掩码，无需重训即可泛化赛前约束；
  - **训练期辅助监督头（部署 ONNX 自动剥离，零推理开销）**：监督 GRU 隐状态推断 `[敌我自瞄差值, 己方故障, 敌方故障, 雷达异常]`；
  - **Asymmetric Critic（`272D` 上帝视角）+ PFSP 10 代历史自博弈池 + ~16% 残局绝杀课程（`t=315~365s` 焦灼局面）**。

### 2. v8.0 实测性能（推荐权重：`pretrained/v8_0_rmuc2027_pointer_heat/best.pt`，`4.76M` 步）

在严格封闭中央高地 + 17mm 热量池 + 窄口堵车 + 刹车延迟 + 10 代 PFSP 真自博弈池下的全量盲测与逆风压测结果：

| 对抗 / 逆风压测场景（全 7 分钟完整局，`v8.0 best.pt`） | 局数 | 胜率 | 控制度差 | 哨兵 K / D | 强化姿态 / 辅助头预测 (`aux_aim`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Pure RL (`best.pt`, 4.76M) vs 70% 动态反哨兵基线** | `40` | **`57.5%`** | **`+84.4`** | **`9.4 / 2.5`** | 规则基线哨兵仅 `40.0% / -183.1 / 3.1:4.4` |
| **赛前硬指令队列移交（开符 / 抢前哨 / 偷堡垒三模式）** | `40×3` | **`57.5%`** | **`+90.2`** | **`10.5 / 4.2`** | `latest_5m.pt` 偷堡垒模式达 **`65.0% / +195.4`** |
| **自博弈进化验证（`4.76M best` vs `1.00M` 早期池）** | `30` | **`70.0%`** | **`+180.4`** | **`11.1 / 3.2`** | 代际胜率稳定 `70%` |
| **盲打极限：雷达完全离线 + 无信息波（纯常规链路+LOS）** | `25` | **`60.0%`** | **`+153.3`** | **`11.9 / 3.5`** | `enh A/D 15.2s / 14.0s` |
| **零泄密自瞄劣势：`我方 30% vs 敌方 65%`（无信息波）** | `25` | `4.0%` | `-399.2` | `4.9 / 6.2` | **`aux_aim = -0.139`**（零泄密精准识破大劣势） |
| **零泄密自瞄优势：`我方 65% vs 敌方 30%`（无信息波）** | `25` | **`100.0%`** | **`+901.3`** | **`23.7 / 0.2`** | **`aux_aim = +0.248`**（净分离度 **`+0.387`**，创新高！） |
| **双重硬件重创：`t=50s` 步兵永久掉线（3v4）+ 重装损坏** | `25` | **`32.0%`** | `-191.3` | **`7.9 / 2.6`** | 较 v7.3（`28.0%`）进一步提升，少打多仍保持 3:1 K/D |
| **基地防偷家紧急拦截压测（20 次专项探针）** | `20` | **`100.0%`** | — | — | **100% 拦截成功，基地存活 `2947 / 3000`** |

- **v8.0 指针头 vs v7.3 扁平选点头 56 节点审计对比（30 局 / 9,432 决策步）**：
  - 指针分支输出方差 **`1.791`** 超越静态 MLP 基座 **`1.243`**，彻底打破旧版 ID 死记硬背上限；
  - 活跃合法点位从 `28/52` 跃升至 **`36/52`**，新增 56 节点战术位使用率从 `15.9%` 提升至 **`22.3%`**——成功解锁 **`B_PILLAR_SOUTH` 中央柱子卡视角（`12.9%`，v7.3 为 `0%`）**、**`B_OUTPOST_COVER_E` 前哨掩体（`3.5%`）**、**`R_OUTPOST_SNIPE_E` `[6]` 隧道前哨狙击位（`2.0%`）** 与 **`R_CENTRAL_PEEK_N` 高地探头位（`1.6%`）**；
  - **机动与热量纪律**：`mobile` 姿态启用率提升 4 倍（`5.2% → 21.1%`），主动运用 `HOLD_FIRE`（`6.0%`）控热，**`99.44%` 决策步远离过热**，**R57 禁区违规 `0 / 9,432`（`0.00%`）**。

![v8.0 Training Curve](docs/images/v8_0_rmuc2027_pointer_heat_training_curve.png)

![v8.0 8-Scenario Tactical Brain Showcase](docs/images/v8_0_tactical_scenarios_showcase.png)

### 3. 纯 Actor ONNX 实车部署对接规范（交接速查）

交付文件位于 [`pretrained/v8_0_rmuc2027_pointer_heat/`](pretrained/v8_0_rmuc2027_pointer_heat/)（ONNX opset 17，已通过 `onnx.checker` 校验，与 PyTorch `ActorCritic` 数值误差 **`0.00e+00`**）：

- **模型文件**：`pretrained/v8_0_rmuc2027_pointer_heat/sentry_actor_v8_0_rmuc2027_pointer_heat.onnx`（`1.55 MB`）
- **完整机器可读接口与 56 节点坐标表**：[`pretrained/v8_0_rmuc2027_pointer_heat/model_card.json`](pretrained/v8_0_rmuc2027_pointer_heat/model_card.json)
- **推理频率**：`1 Hz`（每步传入上一步输出的 `h_out` 作为下一步 `h_in`，开局全零初始化）

| 张量方向 | 名称 | Shape | Dtype | 说明 |
| :--- | :--- | :--- | :---: | :--- |
| **Input** | `obs` | `[1, 201]` | `float32` | 100% 合法裁判系统 + 雷达 + 自身 LOS 特征（参考 `build_sentry_obs`） |
| **Input** | `node_feats` | `[1, 56, 24]` | `float32` | 56 节点 Ego 镜像语义与实时态势特征（参考 `build_sentry_node_feats`） |
| **Input** | `action_mask` | `[1, 56]` | `float32` | `1.0`=合法节点，`0.0`=屏蔽（R57 禁区、虚弱解毒过滤、赛前禁区等） |
| **Input** | `econ_mask` | `[1, 3]` | `float32` | `1.0`=合法经济指令，`0.0`=屏蔽（`[hold, buyback, remote_heal]`） |
| **Input** | `h_in` | `[1, 1, 192]` | `float32` | GRU 循环隐状态 |
| **Output** | `node_logits` | `[1, 56]` | `float32` | 已掩码目标节点 logits（`argmax` 对应 `model_card.json` 中 56 个 `(x,y,z)` 点位） |
| **Output** | `stance_logits` | `[1, 6]` | `float32` | `0:mobile, 1:attack, 2:defense, 3:enh_mobile, 4:enh_attack, 5:enh_defense` |
| **Output** | `intent_logits` | `[1, 3]` | `float32` | `0:combat, 1:interact(hold_fire), 2:siege` |
| **Output** | `econ_logits` | `[1, 3]` | `float32` | `0:hold, 1:buyback, 2:remote_heal` |
| **Output** | `h_out` | `[1, 1, 192]` | `float32` | 下一步 GRU 循环隐状态 |

### 4. v8.1 冻结哨兵 · 双步兵协同 MAPPO 与人类操作手参谋（推荐权重：`pretrained/v8_1_infantry_coop/latest_3m.pt`）

在将 **56 节点地标、隧道顶梁与挡墙与 Godot 3D 精确建模（`rmuc2027-arena-sim` 第 4 章尺寸）毫米级对齐** 并移除 4 面历史幽灵堡垒墙后，冻结双方哨兵为 **`v8.0 best.pt`**，采用**参数共享 CTDE MAPPO（1 套权重同时兼容狗洞 / 轮腿 / 全能 / 常规步兵）**训练红方双步兵（300 万步，8 代 PFSP 步兵自博弈池，内置 `8%` 人类操作手偏离噪声）：

| 严控变量 A/B 对比（红蓝哨兵均冻结为 `v8.0 best.pt`，1 狗洞 + 1 轮腿阵容） | 局数 | 胜率 | 控制度差 | **步兵总 K / D** | **我方哨兵 K / D** | 特殊地形跨越 / 局 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **对称基线：规则双步兵 + v8.0 哨兵 vs 规则双步兵 + v8.0 哨兵** | `30` | `50.0%` | `+33.7` | `4.9 / 9.0` | — | — |
| **RL 双步兵 (`best.pt`, 2.46M) + v8.0 哨兵** | `30` | `60.0%` | `+336.9` | `10.7 / 8.4` | `6.7 / 4.5` | 狗洞 `14.6` / 轮腿 `19.1` |
| **★ RL 双步兵 (`latest_3m.pt`, 3.00M) + v8.0 哨兵** | `30` | **`66.7%` (+16.7%)** | **`+608.2`** | **`15.2 / 6.6` (4.2× 提升)** | **`7.7 / 3.8`** | **狗洞 `20.4` / 轮腿 `37.7`** |
| **步兵自博弈进化（`3.00M` vs `1.51M` 早期池）** | `25` | **`72.0%`** | **`+653.1`** | `12.4 / 8.1` | **`9.1 / 3.0`** | — |

- **构型自发分工 + 0 违规 + 静音操作手参谋**：
  - 同一套权重自动按构型分化：轮腿步兵活跃点位达 **`31/52`**、局均跨越台阶/隧道 **`37.7` 次**并主动上 800mm 制高点（`VANTAGE_OVERWATCH`）；狗洞步兵活跃 **`27/52`**、高频钻 `[3]/[5]/[6]` 隧道侧翼拆前哨；**R57 禁区违规 `0` 次**；
  - 配套 **`classify_macro_directive`**（[infantry_env.py](src/sentry_sim/infantry_env.py)）将步兵输出转为面向人类操作手/雷达手的极简宏观提醒，**默认静默告警率仅 `5.9%`**（94% 时间闭嘴不干扰微操，仅在高紧迫度时机触发提示）；
  - 纯 Actor 部署 ONNX：[infantry_actor_v8_1_coop.onnx](pretrained/v8_1_infantry_coop/infantry_actor_v8_1_coop.onnx)（`1.58 MB`，opset 17，误差 `0.00e+00`，输入 `obs[1,229] + node_feats[1,56,24]`，规范见 [model_card.json](pretrained/v8_1_infantry_coop/model_card.json)）。

![v8.1 Infantry Coop Training Curve](docs/images/v8_1_infantry_coop_training_curve.png)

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
# 运行全部 24 项单元测试与 RMUC 2027 V1.0.0 精确地形 / 17mm 热量 / 零信息越权 / R57 禁区 / 双步兵协同 & ONNX 对齐测试
pytest -v

# 生成 56 节点官方 V1.0.0 精确物理地形拓扑图与多构型最短路对比
python scripts/inspect_arena.py
```

### 3. 直接评测预训练模型 / 导出交互式整局复盘 HTML & ONNX

```bash
# 使用最新 v8.0 预训练模型导出单文件浏览器交互式整局 2D 复盘录像
python scripts/export_replay_html.py --checkpoint pretrained/v8_0_rmuc2027_pointer_heat/best.pt --scenario normal --out artifacts/replay_v80.html

# 导出“冻结 v8.0 哨兵 + v8.1 双步兵协同 RL”整局 2D 交互式复盘（含操作手宏观参谋提示）
python scripts/export_replay_html.py --checkpoint pretrained/v8_0_rmuc2027_pointer_heat/best.pt --infantry-checkpoint pretrained/v8_1_infantry_coop/latest_3m.pt --enemy-checkpoint pretrained/v8_0_rmuc2027_pointer_heat/best.pt --out artifacts/replay_v81_coop.html

# 导出 RL vs RL 镜像自博弈整局复盘 / 无雷达盲打复盘
python scripts/export_replay_html.py --checkpoint pretrained/v8_0_rmuc2027_pointer_heat/best.pt --enemy-checkpoint pretrained/v8_0_rmuc2027_pointer_heat/best.pt --out artifacts/replay_v80_selfplay.html

# 生成 8 场景战术大脑诊断海报
python scripts/scenario_showcase.py --checkpoint pretrained/v8_0_rmuc2027_pointer_heat/best.pt --out artifacts/showcase_v80.png --device cpu

# 重新导出实车部署用纯 Actor ONNX（201D + 56×24D 输入 → 56 节点 4-Head）
python scripts/export_onnx.py --checkpoint pretrained/v8_0_rmuc2027_pointer_heat/best.pt --out artifacts/sentry_actor_v80.onnx
```

### 4. 从零启动自博弈训练

```bash
# 500 万步 16 进程 + GPU PFSP 真自博弈训练（精确 56 节点物理地形 + 混合指针头 + 17mm 热量 + 残局课程）
python scripts/train_ppo.py --preset v8_0_rmuc2027_pointer_heat --num-envs 16 --device auto

# 冻结 v8.0 哨兵，从零训练 300 万步双步兵协同 MAPPO（12 进程 × 2 步兵 + PFSP 自博弈）
python scripts/train_infantry_ppo.py --total-steps 3000000 --num-envs 12 --device auto

# 绘制训练曲线
python scripts/plot_training.py --metrics checkpoints/v8_0_rmuc2027_pointer_heat/train_metrics.jsonl --out artifacts/training_curve_v80.png
```
