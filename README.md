# 迷宫游戏 - Q-learning & DQN 强化学习项目

这是一个使用强化学习算法训练智能体玩迷宫游戏的项目，包含 Q-learning 和 DQN（Deep Q-Network）两种算法实现。

## 项目结构

```
├── game.py          # 迷宫游戏环境
├── q_learning_agent.py  # Q-learning 智能体
├── train.py         # Q-learning 训练脚本
├── play.py          # Q-learning 演示脚本
├── view_q_table.py  # 查看 Q-table
├── dqn_agent.py     # DQN 智能体
├── train_dqn.py     # DQN 训练脚本
├── play_dqn.py      # DQN 演示脚本
└── README.md        # 项目说明文档
```

## 游戏说明

### 迷宫布局（4x4 网格）

```
A . . .
. . X .
. X G .
. . . .
```

- `A` - 智能体（红色方块），起点位置 (0,0)
- `G` - 目标点（黄色圆），终点位置 (2,2)
- `X` - 障碍物（黑色方块），位置 (1,2) 和 (2,1)
- `.` - 可通行区域

### 动作空间

| 动作 | 方向 |
|------|------|
| 0 | 向上 (up) |
| 1 | 向下 (down) |
| 2 | 向左 (left) |
| 3 | 向右 (right) |

### 奖励机制

| 事件 | 奖励值 |
|------|--------|
| 到达终点 | +1.0 |
| 碰到障碍物 | -1.0 |
| 每步移动 | -0.01 |

## 安装依赖

```bash
pip install torch numpy
```

## 使用方法

### Q-learning 训练与演示

```bash
# 训练 Q-learning 智能体
python train.py

# 查看训练好的 Q-table
python view_q_table.py

# 演示 Q-learning 智能体玩游戏
python play.py
```

### DQN 训练与演示

```bash
# 训练 DQN 智能体
python train_dqn.py

# 演示 DQN 智能体玩游戏
python play_dqn.py
```

## 算法对比

| 特性 | Q-learning | DQN |
|------|-----------|-----|
| Q值存储 | Q-table（表格型） | 神经网络（函数近似） |
| 适用场景 | 状态空间小 | 状态空间大/连续 |
| 关键技术 | 无 | 经验回放 + 目标网络 |
| 泛化能力 | 差 | 强 |

## Q-learning 实现要点

- 使用 ε-贪心策略平衡探索与利用
- Q-table 直接存储每个状态-动作对的价值
- 学习率 α 控制更新步长
- 折扣因子 γ 控制未来奖励的权重

## DQN 实现要点

### 核心组件

1. **经验回放（Experience Replay）**
   - 使用 deque 存储经验
   - 随机采样打破时间相关性
   - 最大容量限制防止内存溢出

2. **目标网络（Target Network）**
   - 分离策略网络和目标网络
   - 策略网络实时更新
   - 目标网络定期同步，保证训练稳定

3. **ε-贪心策略**
   - 初始 ε=1.0（全探索）
   - 指数衰减至 ε=0.01
   - 平衡探索与利用

### 训练流程

1. 智能体与环境交互，收集经验
2. 经验存入回放缓冲区
3. 随机采样批量经验
4. 计算当前 Q 值（策略网络）
5. 计算目标 Q 值（目标网络）
6. MSE 损失反向传播更新策略网络
7. 定期同步目标网络

## 训练结果

两种算法均能在约 2000 个训练回合内达到 100% 的成功率。

### 最优路径

```
(0,0) → (1,0) → (2,0) → (3,0) → (3,1) → (3,2) → (2,2)
   ↓      ↓      ↓      ↓       ↓       ↓       ↓
  down   down   down   right   right   right    up
```

## 文件说明

| 文件 | 说明 |
|------|------|
| `game.py` | 迷宫游戏环境，包含状态转换和奖励计算 |
| `q_learning_agent.py` | Q-learning 智能体实现 |
| `dqn_agent.py` | DQN 智能体实现，包含经验回放和目标网络 |
| `train.py` | Q-learning 训练脚本 |
| `train_dqn.py` | DQN 训练脚本 |
| `play.py` | Q-learning 演示脚本 |
| `play_dqn.py` | DQN 演示脚本 |
| `view_q_table.py` | 查看 Q-table 值的工具脚本 |

## 参数配置

### Q-learning 参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| learning_rate | 0.1 | 学习率 |
| discount_factor | 0.99 | 折扣因子 |
| epsilon | 1.0 | 初始探索率 |
| epsilon_decay | 0.995 | 探索率衰减系数 |
| epsilon_min | 0.01 | 最小探索率 |

### DQN 参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| learning_rate | 0.001 | 学习率 |
| discount_factor | 0.99 | 折扣因子 |
| epsilon | 1.0 | 初始探索率 |
| epsilon_decay | 0.995 | 探索率衰减系数 |
| epsilon_min | 0.01 | 最小探索率 |
| replay_buffer_size | 10000 | 经验回放缓冲区大小 |
| batch_size | 64 | 批量采样大小 |
| target_update_freq | 10 | 目标网络更新频率 |

## 技术栈

- Python 3.x
- PyTorch（深度学习框架）
- NumPy（数值计算）

## 扩展建议

1. **环境扩展**：增加更大的迷宫或动态障碍物
2. **算法扩展**：实现 Double DQN、Dueling DQN、DQN with Prioritized Experience Replay
3. **可视化**：使用 matplotlib 绘制训练曲线
4. **超参数调优**：使用网格搜索优化参数

## 许可证

MIT License