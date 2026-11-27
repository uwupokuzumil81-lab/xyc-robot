# Linux 电脑使用

Ubuntu 24.04 已验证。本机项目位于 `~/Projects/xyc-robot`，旧的中文目录保留符号链接。
ROS 接口生成工具会错误解析中文构建路径，因此使用英文项目路径构建。
树莓派上的项目仍位于 `~/pi05_from_zero`。

## 环境

电脑端统一使用 `xyc`，包含 ROS 2 Jazzy、Gazebo Harmonic、遥操、采集、回放以及 ACT 和 π0.5 的训练与推理。OpenCV 从 Conda 安装，供 ROS 的 `cv_bridge` 和模型共享。下面的 PyTorch 命令适用于本机 RTX 5060，其版本与两个模型适配器的依赖一致。

新电脑从项目根目录安装：

```bash
cd ~/Projects/xyc-robot
conda env create -f environment.yml
conda activate xyc
conda install --freeze-installed --override-channels -c https://prefix.dev/robostack-jazzy -c conda-forge \
  ros-jazzy-gz-ros2-control ros-jazzy-ros-gz-sim ros-jazzy-ros-gz-bridge \
  ros-jazzy-forward-command-controller ros-jazzy-joint-trajectory-controller ros-jazzy-ros2controlcli
python -m pip install --index-url https://download.pytorch.org/whl/cu128 \
  torch==2.7.1+cu128 torchvision==0.22.1+cu128
python -m pip install --no-build-isolation -e '.[act,pi05,recording]'
cd ros_ws
colcon build --base-paths src --symlink-install
source install/local_setup.bash
```

`environment.yml` 限制 `setuptools<80`，保证 colcon 的符号链接构建可用。
串口用户需加入 `dialout` 组，执行后重新登录桌面生效：

```bash
sudo usermod -aG dialout "$USER"
```

本次已配置串口权限，无需重复标定。左右主臂按 USB 序列号识别，不依赖 `/dev/ttyACM0` 的编号。

## 本机连接

有线连接配置 `xyc-robot-wired`：电脑 `192.168.77.1/24`，树莓派 `192.168.77.2/24`。
该连接不接管互联网默认路由。SSH 配置 `~/.ssh/config` 中的 `xyc-robot` 指向这台树莓派，
并已配置密钥登录。本局域网有重名的 `raspberrypi.local`，日常使用已核对硬件身份的别名：

```bash
ssh xyc-robot
```

`xyc` 环境已设置 `XYC_ROBOT_HOST=xyc-robot`，电脑端独立数据 SSH 通道也使用这个别名。
换机器人时修改 SSH 主机配置，并核对串口身份与标定文件。

## 遥操与采集：两个终端

终端一在电脑运行，启动树莓派后端并转发控制端口；保持窗口开启：

```bash
ssh -tt -o ExitOnForwardFailure=yes -L 17882:127.0.0.1:17882 xyc-robot "bash -lc 'source ~/miniconda3/etc/profile.d/conda.sh && conda activate xyc && source ~/pi05_from_zero/ros_ws/install/local_setup.bash && ros2 launch xyc_hardware teleop.launch.py side:=both live:=true with_motors:=true with_cameras:=true follow_mode:=absolute chassis_mode:=true recording:=true'"
```

终端二在电脑运行。不录数据时：

```bash
conda activate xyc
cd ~/Projects/xyc-robot
python tools/teleop_stream.py leader --side both --keyboard
```

录一条 900 帧数据时，改用下面的客户端命令。数据集名称需使用未存在的名称：

```bash
python tools/teleop_stream.py leader --side both --keyboard --record --record-scope mobile --dataset xyc/pick_toys_linux_01 --task "Pick up the toy and put it in the box" --fps 30 --episode-frames 900 --episodes 1
```

客户端自动建立独立的 17883 数据连接并打开四路相机网页，无需手动再转发 17883。
H 完成升降回零后按 R 开录；B 保存，N 丢弃，Q 停车并退出客户端。
Linux 终端用按键重复维持方向，停止重复后约 0.25 秒停车。
录制中树莓派缓存，结束后传到电脑 `data/datasets/`，完成校验后清理缓存。
退出客户端后双臂可能继续保持；退出终端一的电机后端会尝试脱力，应先支撑双臂。

## 回放：先退出遥操后端

终端一：

```bash
ssh -tt -o ExitOnForwardFailure=yes -L 17886:127.0.0.1:17886 xyc-robot "bash -lc 'source ~/miniconda3/etc/profile.d/conda.sh && conda activate xyc && source ~/pi05_from_zero/ros_ws/install/local_setup.bash && ros2 launch xyc_hardware replay.launch.py'"
```

终端二：

```bash
conda activate xyc
cd ~/Projects/xyc-robot
python tools/learning.py replay --dataset data/datasets/xyc/pick_toys_linux_01 --episode 0 --speed 1 --execute --home-lift
```

不加 `--execute` 只检查数据，不连接机器人。`--frames 30` 可只回放前 30 帧。

## ACT

ACT 在 `xyc` 中运行。通过命令指定实际存在的数据集：

```bash
conda activate xyc
cd ~/Projects/xyc-robot
python tools/learning.py train --config config/train/act.yaml --dataset data/datasets/xyc/pick_toys_linux_01
```

当前 ACT 已验证训练、续训、权重恢复、离线推理和运行时接口。
环境短训产生的权重只用于验证程序，实机任务推理需要正式训练的 checkpoint。

## Gazebo

```bash
conda activate xyc
source ~/Projects/xyc-robot/ros_ws/install/local_setup.bash
ros2 launch xyc_gazebo simulation.launch.py
```

两个仿真后端都在 `src/xyc_sim/` 下。`common/` 放共用的场景、坐标换算、推理循环、单回合保存和批量采集。`common/tasks/` 放自动抓放动作和成功判定。`gazebo/` 和 `mujoco/` 各自负责读取物体和机器人状态、执行控制命令。ROS 工作空间里的 `xyc_gazebo` 功能包负责安装 Gazebo 的 ROS 命令和配置。

`common/assets/worlds/` 定义默认布局，`common/assets/models/` 存放桌子、蓝块和碗等可复用资产。`common/assets/scenes/` 里的默认场景 `blue_block_brown_bowl` 选择世界文件和蓝块的随机摆放规则。用 `scene:=场景名称` 选择场景。需要固定摆位时，场景配置只写 `world` 即可。

`backend/` 负责机器人描述、相机和关节反馈、动作下发及回执。`tasks/pick_place.py` 负责生成抓放动作和判断方块是否在碗里落稳。`record_episode` 负责对齐与保存一回合，`collect` 负责重启场景并重试失败回合。

### 自动采集

蓝色长方块放入棕碗可以自动采集。每回合启动一个新场景，按方块位置选择左臂或右臂，方块落稳后保存。失败时换一个摆放位置重试。`--seed 0` 从固定的场景序列开始，省略则随机开始。`--resume` 可以追加成功回合。

```bash
conda activate xyc
cd ~/Projects/xyc-robot
python tools/learning.py collect --backend gazebo --scene blue_block_brown_bowl \
  --expert pick_place --dataset xyc/gazebo_pick_place_train --episodes 2 --seed 0
```

Gazebo 后端会为采集进程加载已编译的 ROS 工作空间，在后台启动仿真、控制器和单回合录制节点，结束后关闭。两个后端都会保存四路图像、18 维状态和动作，`meta/quality/episode-*.json` 记录抓放结果和物体位置。

### 手动向仿真录制端发送动作

参与手动录制的各个终端都加载同一个 ROS 工作空间，并使用本机发现范围。

```bash
conda activate xyc
source ~/Projects/xyc-robot/ros_ws/install/local_setup.bash
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
```

终端一启动场景和四路相机。加 `headless:=true` 可在后台渲染图像：

```bash
ros2 launch xyc_gazebo simulation.launch.py cameras:=true camera_fps:=30
```

终端二录制一回合，数据直接写到电脑端的 `data/datasets`。追加回合时加 `--resume`：

```bash
ros2 run xyc_gazebo record_episode --dataset xyc/gazebo_demo --fps 30 --episode-frames 900 \
  --task "Move the simulated robot."
```

从仿真控制脚本连续发布 `/sim/capture/action`（`std_msgs/msg/Float64MultiArray`）。前 14 个值是左臂、右臂的目标位置，每条臂为肩水平、肩抬、肘、腕俯仰、腕偏航、腕旋转、夹爪。最后 4 个值依次是升降、前后、横移和旋转，每项使用 `-1`、`0` 或 `1`。下面是终端三可用的固定目标测试，正式演示时由脚本随时间发布不同目标：

```bash
ros2 topic pub -r 30 /sim/capture/action std_msgs/msg/Float64MultiArray \
  '{data: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 15.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 15.0, 0.0, 0.0, 0.0, 0.0]}'
```

录制使用仿真时钟，四路图像必须使用同一个时间戳。保存时 `fresh_fps` 是仿真时间内的采样率，`wall_capture_fps` 是实际每秒写入的帧数。双臂和夹爪的位置按仿真关节行程换算。升降高度从仿真行程底部计，底盘状态是相对车身的实测速度。达到帧数自动保存。按 `Ctrl+C` 可提前保存已对齐的前段，至少需要两帧。仿真数据可直接用现有 ACT 和 π0.5 训练命令读取，数据的 `meta/robot.json` 标记来源为 `gazebo`。

### ACT 仿真闭环推理

先按上面的指令启动 Gazebo 和四路相机。在另一个已加载同一 ROS 工作空间的终端里，使用由 Gazebo 数据训练的 ACT 权重。模型预热后自动开始控制。可以用 `--steps` 限制执行条数，或按 `Ctrl+C` 结束。

```bash
cd ~/Projects/xyc-robot
python tools/learning.py deploy --backend gazebo --checkpoint /path/to/gazebo_act_run \
  --device cuda --action-steps 5 --steps 300
```

推理和录制共用四路图像和 18 维状态的时间对齐规则，以及关节换算、动作下发和回执。收到回执后，下一次推理使用更新的图像和关节反馈。推理记录默认放在 `outputs/inference`，可加 `--record-video` 保存模型输入画面。

## MuJoCo

在现有 `xyc` 环境中安装 MuJoCo，然后打开桌面场景：

```bash
conda activate xyc
cd ~/Projects/xyc-robot
python -m pip install mujoco==4.0.1
python tools/learning.py simulate --scene blue_block_brown_bowl --seed 0 --viewer
```

MuJoCo 从项目的 URDF 和场景资产生成模型。两种仿真共用相机安装位置、关节坐标和蓝块的随机摆位规则。MuJoCo 采用平面底盘驱动，轮子同步转动，桌面物体与夹爪之间保留物理接触。关闭窗口结束预览。

自动采集使用同一个 `collect` 命令，在 `--backend` 里选 MuJoCo。

```bash
python tools/learning.py collect --backend mujoco --scene blue_block_brown_bowl \
  --expert pick_place --dataset xyc/mujoco_pick_place --episodes 1 --seed 0
```

用 `simulate --viewer --expert pick_place` 可以观看自动抓放。

`blue_block_stack` 场景将 [robosuite 的 Stack 任务](https://robosuite.ai/docs/modules/environments.html#block-stacking)扩展为三层叠放。三块立方体的边长都是 30 mm。左臂夹爪相对水平面向下倾 68°，从上方沿竖直路径下探，右臂保持起始姿势。每种颜色在固定的区域内随机摆放。用 `--stack-order` 指定从下到上的颜色顺序，默认绿、蓝、橙。顺序同时决定抓放动作和写入数据集的英文任务指令。两层接合都稳定后才保存。

```bash
python tools/learning.py collect --backend mujoco --scene blue_block_stack \
  --expert stack --stack-order orange,blue,green \
  --dataset xyc/mujoco_three_cube_stack --episodes 1 --seed 0
```

用 `--backend gazebo` 可采同一个任务。想先在 MuJoCo 看动作时，运行 `python tools/learning.py simulate --scene blue_block_stack --expert stack --viewer`。

可以把原位保持或指定一个控制目标时的仿真帧采成 LeRobot v3 测试数据，继续用原有的 `inspect` 和 `train` 入口。
下面命令录制 60 帧原位保持，可用 `--action` 传入 18 个动作值。这个入口适用于传感器、控制和数据格式检查。

```bash
python tools/learning.py simulate --dataset xyc/mujoco_check --task "Hold the simulated arms." --steps 60
```

部署 ACT 用同一个学习入口。有窗口时可加 `--viewer`：

```bash
python tools/learning.py deploy --backend mujoco --checkpoint /path/to/sim_act_run \
  --device cuda --steps 300
```

π0.5 用它的权重，并传入 `--task "Pick up the blue rectangular block and place it into the brown bowl."`。可用 `--strategy rtc`。两个仿真后端都接受关节坐标和速度契约一致的 MuJoCo 或 Gazebo 权重。跨仿真运行的任务效果取决于训练数据、图像和接触行为。

## 公共配置与安装包

机器人配置统一在 `src/xyc/robot/profile.yaml`；使用其他配置时设置 `XYC_ROBOT_CONFIG`。主臂采样、键盘、协议和保存器已收进 `xyc` 公共包，电脑端无需添加 ROS 源码目录。模型适配器统一处理训练与实时输入的原始 RGB 图像。

更新公共包时，在新终端中激活 `xyc`，从项目根目录运行 `python -m pip install --no-deps --no-build-isolation -e .`。有 ROS 源码改动时，在 `ros_ws` 重新构建并加载 `install/local_setup.bash`。
