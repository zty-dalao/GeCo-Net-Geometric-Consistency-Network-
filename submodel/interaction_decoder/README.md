# 可配置交互式 Decoder（默认 2+2）

`--decoder_arch interaction` 把视角融合放到低分辨率三维解码阶段。默认前两个 Block 每轮都交换方向信息和射线信息，再更新本位特征。后两个 Block 将本位特征恢复成高分辨率衰减体。默认的 `standard` 和 `spade` 路径保持原样。

## 1. 运行命令

在仓库根目录使用 PowerShell。先激活环境。以下冒烟测试只需要合成数据。

```powershell
conda activate deeplearning
python -m unittest submodel.interaction_decoder.test_decoder submodel.global_geometry.test_fusion
$env:POINT_CHUNK_SIZE = "137"
python -m submodel.interaction_decoder.smoke --fusion gg_film
python -m submodel.interaction_decoder.smoke --fusion identity
python -m submodel.interaction_decoder.smoke --fusion identity --interaction_blocks 1 --direction_mode none --message_channels 64 --ray_channels 32 --spatial_hidden_channels 48 --no-block_bn
python -m submodel.interaction_decoder.smoke --fusion gg_film --interaction_blocks 3 --direction_mode attention --message_channels 96 --ray_channels 24 --spatial_hidden_channels 64
python -m submodel.interaction_decoder.smoke --fusion gg_channel
python -m submodel.interaction_decoder.smoke --fusion gg_dynamic

$env:POINT_CHUNK_SIZE = "8192"
python -m submodel.interaction_decoder.smoke --fusion identity --size 64
python -m submodel.interaction_decoder.smoke --fusion gg_film --size 64 --inference
python -m submodel.interaction_decoder.smoke --fusion gg_film --size 64
```

### 5 视角牙科数据训练

先定义共用参数，再选择一条训练命令。默认以灰度图输入标准 Encoder。

```powershell
conda activate deeplearning
$env:POINT_CHUNK_SIZE = "8192"
$common = @(
  "--datadir", "./dataset/dental/syn_data", "--datatype", "dental",
  "--encoder_arch", "standard", "--wavelet_transform_module_name", "none",
  "--decoder_arch", "interaction", "--ray_side", "64", "--train_scale", "4",
  "--interaction_blocks", "2", "--spatial_hidden_channels", "128",
  "--message_channels", "256", "--ray_channels", "256", "--direction_mode", "graph",
  "--nviews", "5", "--start", "0", "--end", "360", "--angle_sampling", "uniform"
)
python -u train.py @common --fusion identity --name dental_5v_interaction_identity --epochs 100 --is_train
python -u train.py @common --fusion gg_film --name dental_5v_interaction_film --epochs 100 --is_train
python -u train.py @common --fusion gg_channel --name dental_5v_interaction_channel --epochs 100 --is_train
python -u train.py @common --fusion gg_dynamic --name dental_5v_interaction_dynamic --epochs 100 --is_train
```

### 评估

复用上面的 `$common`。选择与训练对应的一条命令。FiLM 示例读取 `train/checkpoints/dental_5v_interaction_film/ckpt_latest`。也可用 `--checkpoint` 指定实际文件。训练和评估应使用相同的预处理、融合方式、Decoder 和射线平面大小。

```powershell
python -u evaluate.py @common --eval_scale 4 --fusion identity --name dental_5v_interaction_identity
python -u evaluate.py @common --eval_scale 4 --fusion gg_film --name dental_5v_interaction_film
```

| 参数 | 作用 |
|---|---|
| `--decoder_arch interaction` | 启用可调轮数的交互、两级上采样。原配置中的六层 res_blk_num 不参与此路径 |
| `--fusion` | 必须显式选 identity、gg_film、gg_channel 或 gg_dynamic。默认 ada 会丢失逐视角信息，不能配合此 Decoder |
| `--ray_side` | 每视角射线消息平面边长 S，默认 64，至少 2。较小的平面会混合更多相邻射线，较大时占用更高且写入可能稀疏 |
| `--train_scale 4` | 输入必须是 256 通道，空间放大倍率固定为 4。评估也应选 4 |
| `--dropout 0.05 --dropout_where decoder` | 可选，用于各个空间瓶颈块的残差分支。latent 作用于逐视角观测，volume 作用于最终低分辨率本位体 |
| `POINT_CHUNK_SIZE` | 控制查询和逐点消息分块。显存紧张时先试 4096。不会消除全体积、方向状态及上采样的显存开销 |

当前每次处理一个病例。新路径不支持原六层残差块的 VQ 插入点。旧 Decoder 的完整 checkpoint 不能严格加载到该结构。

### 交互配置

训练、评估、冒烟测试共用以下参数。评估必须复用训练时的模式、轮数、通道数及 BN 开关。旧版两轮、无块后 BN 的权重用相应宽度和 `--no-block_bn` 加载。

| 参数 | 默认值 | 改变的计算 |
|---|---:|---|
| `--interaction_blocks` | 2 | 正整数 L。每轮都读写射线平面和更新本位。L=1 时不创建后续轮次才需要的预测层 |
| `--spatial_hidden_channels` | 128 | 正整数 W，每轮独立的 3D 残差瓶颈为 256→W→W→256。内部 GroupNorm 组数为 gcd(8,W) |
| `--message_channels` | 256 | 正整数 M，控制方向消息、角度调制以及 Query/Key 宽度。本位与观测始终为 256 通道 |
| `--ray_channels` | 256 | 正整数 R，写入 2M→R，平面为 [V,R,S,S]，额外累加一通道权重，读回 R→M |
| `--direction_mode` | graph | none 跳过方向间直接交互，graph 使用几何边权，attention 使用带几何偏置的单头全连接自注意力 |
| `--block_bn` / `--no-block_bn` | 开启 | 每个空间残差相加后独立 BatchNorm3d(256)，第一级上采样细化后 BatchNorm3d(128)。末级 128→8→1 不加 BN |

BN 位于 activation checkpoint 外，反向重算不会重复更新统计量。在单病例训练时统计来自同一通道的空间网格，评估使用累计统计量。保留空间瓶颈内部原有的 GroupNorm。可关闭新增 BN 对比验证集表现。

`identity` 直接取 Encoder 的逐视角 grid_sample 特征，不构造 GlobalGeometryFusion，不做 GAP、全局调制、前置几何门控或 Ada 聚合。解码器仍收到坐标、深度及方向，执行几何消息传递。若显式开启 latent dropout，采样后仍会应用它。五个方向观测和零本位分别维护，最终输出单通道衰减体。

`attention` 对每个点生成 [V,V] 矩阵。分数为 QKᵀ/√M 加上射线内积及其绝对值生成的偏置，屏蔽无效来源，按行 softmax 后对 Value 加权，残差加回 H。允许关注自身，块内分数显存随视角数平方增长。`none` 仍保留射线交互和本位吸收。下文以默认 graph、两轮和默认通道数说明。

## 2. 数据流和形状

记 V 为视角数，X、Y、Z 为低分辨率网格边长，N=XYZ，n 为当前块的点数，S 为射线平面边长。以下示例取 V=5、X=Y=Z=64、N=262144、S=64。投影特征采用视角优先布局，3D CNN 采用单病例、通道优先布局。

| 步骤 | 张量形状 | 作用 |
|---|---|---|
| 输入图像与位姿 | [5,1,H,W]、[5,12] | 每张投影对应一个射线源、探测器中心和两个探测器基向量 |
| 多尺度特征图 | 5 组 [5,Ck,Hk,Wk] | 标准 Encoder 的 Ck 为 16、16、32、64、128 |
| 各尺度空间 GAP 后拼接 | [5,256] | 仅 `gg_*` 使用，每个视角独立汇总，所有点块共享 |
| queryfeature | [5,256,n]、[5,5,n] | 插值采样并获取 u、v、sinθ、cosθ、深度 |
| 逐视角观测 Y | [5,n,256] | `identity` 直接使用采样特征，`gg_*` 使用调制结果。各块共同表示 [5,64,64,64,256] |
| 几何条件 E | [5,n,8] | 追加指向探测器的三维单位射线方向 |
| 方向预测与残差 | [5,n,256] | 第一轮直接使用 Y，第二轮重新用 Y 减去预测 |
| 方向图消息 H | [5,n,256] | 全宽消息交换，Y 始终保留 |
| 射线写入 | [5,n,256] → [5,257,64,64] | 前 256 通道为消息和，最后 1 通道为双线性权重和 |
| 射线平面与读回 | [5,256,64,64] → [5,n,256] → [5,n,256] | 全部点块写完，再按原坐标读回并更新方向消息 |
| 本位吸收 | [5,n,1] 权重 × [5,n,256] 消息 → [n,256] | 跨视角注意力产生本位增量 |
| 三维空间瓶颈 | [1,256,64³] → [1,128,64³] → [1,256,64³] | 每轮一次，在完整三维体上更新 |
| 重建块 1 | [1,256,64³] → [1,128,64³] → [1,128,128³] | 通道压缩、三线性上采样和分组卷积 |
| 重建块 2 | [1,128,128³] → [1,8,128³] → [1,1,256³] | 学习八个子体素，再做 3D PixelShuffle |
| 主模型输出 | [4Z,4Y,4X] | 去除单例维度，XYZ 转 ZYX，沿用末层激活，返回 FP32 |

## 3. 模块设计

### 3.1 保留各视角的特征

[主模型](../../models/model.py) 在 `identity` 路径跳过选择器，在 `gg_*` 路径让 [GlobalGeometryFusion](../global_geometry/fusion.py) 使用 `keep_views=True`。两条路径都保留视角维度，不计算跨视角均值、方差或提前的视角加权和。

仅 gg_* 模式下，每张图在各尺度分别池化后得到全局向量 g。给定局部特征 x，三种方式任选一种。

- gg_channel 使用 sigmoid(MLP(g)) 对 x 逐通道缩放。
- gg_film 使用 (1+γ(g))⊙x+β(g)，以恒等映射初始化。
- gg_dynamic 使用 x+B(s(g)⊙Ax)，中间秩为 32，允许跨通道组合。

将调制结果和五维几何的 32 维编码联合输入门控层，乘以 1+tanh(gate) 得到 Y。归一化探测器坐标越界的视角不参与写入或吸收。源位置为 Sᵢ 时，dᵢ=(M−Sᵢ)/‖M−Sᵢ‖。dᵢ 与图像特征分别保存，避免把 256 个普通通道误作三维向量。方向特征沿源角度排序，几何与内容同步重排。

### 3.2 逐轮预测与方向交互

本位特征记为 C。第一轮从零本位开始，方向残差直接取 Y。从第二轮起，第 t 轮用上一轮的本位特征重新预测各方向的观测。角度网络将八维 E 映射为两组 M 维参数 γ 和 β，M 由 `--message_channels` 决定。

```text
state = (1 + γ) ⊙ Linear(C[t-1]) + β
residual[t] = Y − Linear(state)
H = Linear(residual[t]) + β
```

预测超过观测时，残差可以为负，后续轮次因此可以纠正之前的吸收。每轮都保留原始 Y，不强制所有残差清零。这里的预测是特征空间的局部近似，没有要求每个体素独自重建整条射线。

graph 模式下，五视角时每个方向与其他四个方向交互。视角较多时采用源角排序的循环偏移 ±1、floor(V/2)、round(V/4)，去重并排除自身。均匀采样时近似覆盖相邻、对向和正交方向。非均匀采样时这些偏移不保证精确角距。边网络使用实际射线方向的内积及其绝对值生成正权重，跳过无效邻居。归一化邻居消息以残差形式加入 H。方向交互和本位体均保持 256 维。邻居消息的残差系数固定为 1。

### 3.3 每轮都执行射线交互

将 H 和 state 拼接，第一轮 state 取零。线性层将 512 维映射到 256 维。每个体素按归一化探测器坐标向相邻四格写入消息与双线性权重。所有查询块共用同一组平面，FP32 汇总后除以权重和。平面经过带残差的 3×3 和 1×1 二维卷积，再用 grid_sample 双线性读回，映射到 256 维加回 H。

该路径允许同一射线及其邻近射线上的远距离体素交换上下文。射线网格是离散的，权重归一化用于减少采样密度影响，没有使用物理路径长度。不能将这个结果视为真实 DRR，也没有保证衰减贡献守恒。

### 3.4 本位吸收和三维组织结构

本位 C 生成 Query，更新后的 H 生成 Key。第一轮零输入通过线性层偏置得到共享可学习 Query。对点积除以 √256 后在有效视角上做 softmax。用权重汇总 H，再由 256→256 的线性层生成本位增量。所有视角无效时该点的直接吸收增量为零，邻域仍可通过三维卷积补充信息。

每轮先完成射线交互，再吸收，最后执行独立的 3D 残差瓶颈。1×1×1 降至 W 通道，3×3×3 交换邻域信息，1×1×1 恢复 256 通道。中间使用 GroupNorm 和 SiLU。各轮共用方向交互、射线读写、角度编码和吸收参数。各自的空间卷积和残差相加后的 BatchNorm3d(256) 独立。最后一轮完成后只保留最终本位特征进入上采样。

### 3.5 高分辨率恢复

第一级先用 1×1×1 降至 128 通道，三线性插值放大两倍，再用 16 组的 3×3×3 卷积细化。第二级用 3×3×3 卷积预测每个位置的八个子体素。通道 4a+2b+c 对应位置 (2x+a,2y+b,2z+c)，a、b、c 取 0 或 1。这样不需要在 256³ 网格上保留 128 通道。

## 4. 验证范围与显存

测试脚本使用 5 张 64×64 随机图、标准 Encoder、圆轨迹位姿和合成目标。默认小网格为 8³→32³，训练模式检查输出、反向传播和一次 Adam 更新，并在 FP32 下检查点分块及视角重排一致性。为减少分块对比的数值误差，测试关闭 cuDNN TF32。单测另外检查子体素顺序、双线性同射线消息和越界屏蔽。

本机 RTX 4060 Laptop GPU 使用 CUDA AMP。默认开启块后 BN，5 视角 identity + graph 的 Decoder 参数量为 2,553,897。64³→256³ 合成训练一步峰值约 5620 MiB，采用 torch.cuda.max_memory_allocated。小网格另验证了 identity + none（1 轮，关闭 BN）和 gg_film + attention（3 轮）。完整数据训练还有真实投影、渲染损失等开销。未评估 PSNR、SSIM 或泛化效果。

训练通过 activation checkpoint 重算部分中间结果。编码器保持当前病例的特征缓存，按项目原训练流程在下一次 encoder 调用之前完成反传。每份 FP16 的五视角 256 通道 64³ 观测约 640 MiB，增加视角数将增加显存需求。
