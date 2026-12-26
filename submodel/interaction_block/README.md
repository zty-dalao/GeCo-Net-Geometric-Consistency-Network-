# InteractionBlock 与标准 Decoder 位置调度

## 在原始模型中使用

主模型在 Ada 融合之前，按点块保存原始观测 Y 和几何 E，并按射线源方位同步排序。Ada 仍然通过均值、方差和学习权重初始化本位体积。每次交互用同一份 Y、E 和当前位置的本位特征重新计算方向残差。普通 3D CNN 只处理本位体积。原始输入卷积、长残差和上采样保留。

选择 `--decoder_arch standard --fusion ada`。槽位从 1 开始，按原始 ResBlock 编号，默认 1 到 6。第 1 个位置在 in_blk 之后。插入不改变后面的位置编号。列表内和两个列表之间均不能重复位置。未指定任何位置时不建立交互分支，也不缓存观测。

| 选项 | 实际顺序，I 为交互，R 为原残差块 |
|---|---|
| 不指定位置 | R1 R2 R3 R4 R5 R6 |
| `--interaction_insert 1 2` | I1 R1 I2 R2 R3 R4 R5 R6 |
| `--interaction_insert 3 5` | R1 R2 I3 R3 R4 I5 R5 R6 |
| `--interaction_replace 1 5` | I1 R2 R3 R4 I5 R6 |
| `--interaction_insert 1 2 --interaction_replace 5` | I1 R1 I2 R2 R3 R4 I5 R6 |

替换位置不创建原卷积参数，直接采用交互模块的残差输出。若启用 VQ，原有 after_block 按原始槽位执行。整套 `--decoder_arch interaction` 与位置调度互斥。

| 参数 | 默认值 | 作用 |
|---|---|---|
| `--interaction_share` / `--no-interaction_share` | 开启 | 共享预测、方向、射线和吸收参数。每个位置始终保留独立的 256 维缩放和归一化 |
| `--interaction_init_scale` | 0.001 | 各位置可学习缩放的初值。纯插入设 0 可验证基线等价性，但首步核心梯度为零 |
| `--interaction_norm` | none | none、batch 或 group，只归一化新增量，不改变主干 |
| `--message_channels`、`--ray_channels` | 256、256 | 消息宽度和射线读写宽度 |
| `--direction_mode`、`--ray_side` | graph、64 | 方向模式可选 graph、attention、none。射线平面边长至少为 2 |

位置列表决定交互次数。完整交互 Decoder 的 interaction_blocks、spatial_hidden_channels 和 block_bn 不控制这里的原始 SRGAN。

### 五视角训练和评估

在仓库根目录运行 PowerShell，按需选择一条训练命令，评估复用对应的参数和实验名。

```powershell
conda activate deeplearning
$env:POINT_CHUNK_SIZE = "8192"
$common = @(
  "--datadir", "./dataset/dental/syn_data", "--datatype", "dental",
  "--encoder_arch", "standard", "--wavelet_transform_module_name", "none",
  "--decoder_arch", "standard", "--fusion", "ada", "--train_scale", "4",
  "--start", "0", "--end", "360", "--nviews", "5", "--angle_sampling", "uniform",
  "--message_channels", "256", "--ray_channels", "256", "--ray_side", "64",
  "--direction_mode", "graph", "--interaction_share",
  "--interaction_norm", "none", "--interaction_init_scale", "0.001"
)
python -u train.py @common --name ada_base --epochs 200 --is_train
python -u train.py @common --name ada_i35 --interaction_insert 3 5 --epochs 200 --is_train
python -u train.py @common --name ada_r15 --interaction_replace 1 5 --epochs 200 --is_train
python -u train.py @common --name ada_i12_r5 --interaction_insert 1 2 --interaction_replace 5 --epochs 200 --is_train
python -u evaluate.py @common --name ada_i35 --interaction_insert 3 5 --eval_scale 4
```

评估和恢复训练必须匹配原布局、共享方式、归一化、通道数与方向模式。普通 Ada 权重用于初始化时可通过训练入口的 `--init_checkpoint` 加载匹配层。新增分支会独立初始化。

## 单独调用模块

```python
from submodel.interaction_block import InteractionBlock

# 在模型 __init__ 中构造
self.interaction = InteractionBlock(
    message_channels=256, ray_channels=256, ray_side=64,
    direction_mode="graph", norm="none", init_scale=1e-3, chunk_size=8192,
)

# 在 forward 中调用。复用相同的 Y、E，每次传入当前的本位特征
V = self.interaction(center_feature=V, directional_features=Y, geometry=E)
```

| 输入 | 形状 | 含义 |
|---|---|---|
| V | [1,256,X,Y,Z] | 当前三维本位体，单病例。输出与输入同形状 |
| Y | [视角数,N,256] | 原始多尺度观测。queryfeature 输出需 transpose(1,2) |
| E | [视角数,N,8] | u、v、sinθ、cosθ、归一化深度、dx、dy、dz。前五维来自带深度的 queryfeature，后三维为 normalize(体素世界坐标 − 源坐标) |

N=X×Y×Z，点顺序须与 V.flatten(2) 一致。u、v 在 [-1,1] 内有效。Y、E 的视角顺序一致即可，模块按源角排序。

1. 用 E 调制已有本位特征，预测各方向观测，计算有符号残差。与完整 Decoder 的零初值首轮不同，第一次调用就使用传入的 V。
2. graph 根据几何边权交换方向消息。attention 使用带几何偏置的单头注意力。none 关闭直接方向交互，保留射线读写和本位吸收。
3. 所有点块向共享的每视角二维消息平面双线性写入，再经过 2D CNN 读回。该操作近似交换相邻射线的信息，不保证物理衰减守恒。
4. 用 V 查询各方向消息得到增量 ΔV。输出为 V + λ ⊙ Norm(ΔV)。λ 是 256 个独立可学习系数，默认 0.001。norm 可选 none、batch、group，仅作用于增量。全部视角越界的点保留原值。

不含 Conv3d 和上采样。core.py 与完整交互式 Decoder 共享计算定义，各实例拥有各自的参数。复用同一实例会共享包含 λ 在内的所有参数。

在仓库根目录执行五视角合成测试和原 Decoder 回归测试。

```powershell
conda activate deeplearning
python -m unittest submodel.interaction_block.test_schedule submodel.interaction_block.test_block submodel.interaction_decoder.test_decoder
python -m submodel.interaction_decoder.smoke --fusion identity
```
