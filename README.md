# Robot RL

基于 mjlab 1.6.2，提供 MicroDuck 平地速度跟踪任务。

在已有的 mjlab 环境中安装或重新关联项目

```bash
conda activate mjlab
cd ~/robot_rl
python -m pip install -e . --no-deps --no-build-isolation
list-envs
```

## 平地速度跟踪

任务名为 `Mjlab-Velocity-Flat-MicroDuck`，训练默认使用 16 个环境，回放使用 1 个。仿真频率为 500 Hz，控制频率为 50 Hz，每回合最多 20 秒。机身高度低于 0.065 m 或倾角超过 1 rad 时重置。

```bash
# CPU 小规模训练验证
train Mjlab-Velocity-Flat-MicroDuck --gpu-ids None --env.scene.num-envs 2 --agent.max-iterations 1

# GPU 训练，按显存调整并行数量
train Mjlab-Velocity-Flat-MicroDuck --env.scene.num-envs 1024
tensorboard --logdir logs/rsl_rl/microduck_velocity_phase

# 零动作预览和策略回放，替换为实际检查点路径
play Mjlab-Velocity-Flat-MicroDuck --agent zero
play Mjlab-Velocity-Flat-MicroDuck --checkpoint-file /path/to/model_50.pt
```

- `src/robot_rl/tasks/velocity/velocity_env_cfg.py` 定义速度指令、观测、奖励和终止条件。Actor 输入依次为机身角速度、重力投影、速度指令、腿部相对关节位置、腿部关节速度、上一步动作和步态相位，共 41 维。Critic 额外使用机身线速度，共 44 维。
- 在 `config/microduck/env_cfgs.py` 设置步态周期，默认 0.6 秒。部署时在原观测末尾追加 `[sin(2πφ), cos(2πφ)]`，其中 `φ = (当前回合控制步数 % 30) / 30`（50 Hz）。回合重置时从 `[0, 1]` 开始，站立和切换指令时继续计时。相位由时钟生成，不反映实际足底接触。
- 新任务需要从头训练。回放旧的 39 维模型请使用 `play Mjlab-Velocity-Flat-MicroDuck-Legacy --checkpoint-file /path/to/old_model.pt`。
- `mdp/actions.py` 按模型顺序控制左右腿共 10 个关节，目标为 STAND 关节角加上动作乘以 0.25 rad。头、颈和嘴的 5 个关节持续使用 STAND 目标。
- `config/microduck/` 包含任务注册、模型配置和 PPO 参数。训练和回放均采用预览脚本的仿真增益 kp=6、kv=0.08。原始 XML 增益不同，迁移策略之前需重新验证。
- 当前奖励覆盖速度跟踪、直立、动作平滑、关节限位和摔倒。尚未加入足底接触奖励、课程学习和域随机化。

运行 CPU 环境测试可使用 `python -m unittest discover -s tests -p test_velocity.py`。

## MicroDuck

在项目根目录启动站立预览。脚本加载 STAND 关键帧，使用与训练相同的增强刚度和阻尼。直接打开原始 XML 时机器人会倒下。

```bash
~/miniconda3/envs/mjlab/bin/python scripts/check_model.py
```

在 mjlab 场景中使用原生 MJCF 位置执行器。

```python
from robot_rl.assets.microduck import get_microduck_cfg

scene.entities["robot"] = get_microduck_cfg()
```

模型来自 [Pollen Robotics 的 microduck_rl](https://github.com/pollen-robotics/microduck_rl/tree/5cb94acc14fdaeca0e0e2b20e076b18761db0aaf/src/mjlab_microduck/robot/microduck)。
原样保留步行版 XML（Apache 2.0）和对应的 STL（[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)），许可文件随模型存放。
