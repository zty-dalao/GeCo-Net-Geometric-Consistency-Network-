# QEncoder variants

这个目录提供五种可控的投影域 Encoder。它保留原项目
`models.ResEncoder.ResEncoder` 的 `queryfeature()`、几何投影、grid-sample 和
多尺度输出接口，因此可以直接替换主模型中的 Encoder。

## 五种参数值

参数名是 `--encoder_qvariant`，取值为 1--5：

| 值 | QConv 位置 | 用途 |
|---|---|---|
| `1` | 无，原始全实值 Encoder | 严格基线 |
| `2` | 仅 `conv1` | 测试四个小波子带在第一层进行 Hamilton 耦合 |
| `3` | `conv1` + `layer1` | 增加浅层残差块约束 |
| `4` | `conv1` + `layer1` + `layer2` | 浅层和中层 QConv，建议重点测试 |
| `5` | `conv1` + `layer1` + `layer2` + `layer3` + `layer4` | 全网络 QConv，结构约束最强 |

默认每个被选中的 BasicBlock 都将两个 3×3 卷积替换成 QConv。可用
`--encoder_qblocktype=1/2/3` 改为只替换第一个、只替换第二个或同时替换两个
3×3 卷积；shortcut 的 1×1 投影卷积保持实值，尤其是 stride=2 的下采样块。

## 小波四通道归一化

方案 2--5 默认都执行一次 `wavelet_input_norm=True`：对输入的
`[LL, LH, HL, HH]` 进行逐分量 BatchNorm，然后再进入 `conv1`。这不是再次做
小波变换；小波变换仍由 `trainer.py` 根据
`--wavelet_transform_module_name` 完成。这样四组消融共享相同的输入尺度，比较
结果时不会把高频子带量纲差异误认为 QConv 的收益。方案 1 是严格的原始
Encoder，因此不插入该归一化层。

如需关闭，可使用 `--no-wavelet-input-norm`。真实投影实验通常建议保留，因为
`LH/HL/HH` 对探测器噪声更敏感。该归一化是 component-wise quaternion BN，
不是昂贵的 4×4 协方差白化。

## 使用示例

```bash
python train.py -n=qenc_v1 --fusion=ada --encoder_qvariant=1 --is_train
python train.py -n=qenc_v2 --fusion=ada --encoder_qvariant=2 --is_train
python train.py -n=qenc_v3 --fusion=ada --encoder_qvariant=3 --is_train
python train.py -n=qenc_v4 --fusion=ada --encoder_qvariant=4 --is_train
python train.py -n=qenc_v5 --fusion=ada --encoder_qvariant=5 --is_train
```

当前 `conf/train.conf` 的 `model.encoder.dim_in=4`、`inplanes=16`，均满足
QConv 的通道数必须是 4 的倍数这一要求。

## 3×3 卷积如何变成 QConv

这里的 `4×4` 指的是**通道维度的 Hamilton 结构矩阵**，不是把空间卷积核
从 3×3 改成 4×4。对于 3×3 卷积核的每一个空间偏移 `(a,b)`，都放置一个
4×4 的 Hamilton 通道块：

```text
real kernel:      [Cout, Cin, 3, 3]
QConv parameters: [Cout/4, Cin/4, 4, 3, 3]
expanded kernel:  [Cout, Cin, 3, 3]
```

当前 `HamiltonConv2d` 将四个参数张量按 Hamilton 符号拼成一次普通
`F.conv2d`。因此输出激活的形状和普通 3×3 Conv 完全相同，不会额外产生四份
空间特征图；训练时只会暂时创建一个 expanded kernel 和拼接中间张量。参数量约
为对应实值卷积的四分之一，但当前 Python 参考实现的峰值显存不一定严格降低。
真正要消除 expanded kernel 的临时量，需要后续使用 CUDA fused kernel。

## 文件、类和函数

本 Encoder 位于：

```text
submodel/qencoder_variants/
├── __init__.py
├── res_encoder.py
└── README.md
```

核心类和函数如下。

### `QEncoderVariant(conf, q_variant, wavelet_input_norm, q_blocktype)`

该类先构造原项目的 `models.ResEncoder.ResEncoder`，再根据参数替换
`conv1` 和指定残差阶段的 3×3 卷积，因此保留原有的几何投影和多尺度特征接口。

参数意义：

```text
conf                  原始 model.encoder 配置
q_variant             1--5，决定哪些阶段使用 QConv
wavelet_input_norm    是否对 [LL,LH,HL,HH] 做输入归一化
q_blocktype           1=BasicBlock 第一个卷积
                      2=BasicBlock 第二个卷积
                      3=两个卷积都替换
```

### `forward(x, poses)`

输入为：

```text
x      [Nview, 4, H, W]，通常是小波四通道图像
poses  [Nview, 12]，每个视角的源点、探测器和方向向量
```

该函数执行 Encoder 前向，并将各尺度特征保存到 `self.latent_list`，同时保存
`self.poses`。和原 Encoder 一样，它主要为后续三维点查询准备特征，不直接返回
最终体素值。

### `queryfeature(xyz, return_geometry=False, include_depth=False)`

这是继承自原 Encoder 的查询函数：将三维坐标投影到每个探测器平面，用
`grid_sample` 采样各尺度特征并拼接，默认输出：

```text
xyz [N,3] → 多视角几何投影 → 多尺度 grid_sample
                  → latent [Nview, 256, N]
```

设置 `return_geometry=True` 时还会返回几何编码，可供原 aggregator 或新聚合器使用。

### `WaveletQuaternionInputNorm`

对 `[LL,LH,HL,HH]` 四个小波子带做 component-wise BatchNorm。它只负责输入
尺度稳定化，不做小波变换，也不做完整的四元数协方差白化。

### `HamiltonConv2d` 和 `QuaternionBasicBlock`

这两个底层模块位于：

```text
submodel/quaternion_encoder/qresblock.py
```

`HamiltonConv2d` 用 4×4 实值通道结构表达 Hamilton 乘积；
`QuaternionBasicBlock` 根据 `q_blocktype` 替换 BasicBlock 内的一个或两个
3×3 卷积。stride=2 时 shortcut 的 1×1 投影仍保持实值。

## 主模型接入和命令参数

`models/model.py` 根据 `model.encoder.q_variant` 自动选择该 Encoder；训练参数
由 `util/train_args.py` 写入配置：

```text
--encoder_qvariant=1/2/3/4/5
--encoder_qblocktype=1/2/3
--no-wavelet-input-norm       # 可选，关闭方案2--5的输入归一化
```

例如：

```bash
python train.py \
  --name=qencoder_variant4_type2 \
  --datadir=./dataset/dental/syn_data \
  --nviews=20 \
  --fusion=ada \
  --encoder_qvariant=4 \
  --encoder_qblocktype=2 \
  --is_train
```

这里的两个主要参数是消融实验开关：`encoder_qvariant` 控制 QConv 插入到哪些
Encoder 阶段，`encoder_qblocktype` 控制每个被选中 BasicBlock 内替换哪一个
3×3 卷积。

## 冒烟测试记录

在 `deeplearning` 环境、RTX 4060 8GB、`AMP` 开启、
`POINT_CHUNK_SIZE=20000`、`train_scale=4` 下，完整训练入口启动、数据加载、
Encoder 构造和 GPU 计算均正常。方案 5 观察到的总显存约为：

```text
5 view  ≈ 7915 MiB / 8188 MiB
10 view ≈ 7876 MiB / 8188 MiB
```

这是 Windows WDDM 下的整卡显存读数，包含其他进程，且测试在一分钟左右达到
峰值后停止，并不代表完整 epoch 已结束。显存主要由体素解码和点分块占用，当前
Python 展开式 QConv 的额外 expanded kernel 相对较小；若要进一步减少这部分临时
量，需要 CUDA fused kernel。


# 其它说明
|encoder_qvariant|	结构|
|--|--|
|1|	原始全实值 Encoder|
|2	|仅 conv1 使用 QConv|
|3|	conv1 + layer1 使用 QConv|
|4	|conv1 + layer1 + layer2 使用 QConv|
|5	|conv1 + layer1 + layer2 + layer3 + layer4 使用 QConv|

* encoder_qblocktype=1：只替换 BasicBlock 的第一个 3×3 卷积；
* encoder_qblocktype=2：只替换第二个；
* encoder_qblocktype=3：两个都替换。


这 11 种有效组合可以按 encoder_qvariant 分成 5 组。

记号：
```bash
R：实值卷积
Q：四元数结构卷积
Q1：BasicBlock 的第一个 3×3 卷积使用 QConv
Q2：BasicBlock 的第二个 3×3 卷积使用 QConv
Q12：两个 3×3 卷积都使用 QConv
```
11 种模式:

| 编号 | qvariant |	qblocktype |	Encoder流程 |
|---|---|---|---|
|1	|1	|任意	|Real conv1 → R layer1 → R layer2 → R layer3 → R layer4|
|2	|2	|任意	|Q conv1 → R layer1 → R layer2 → R layer3 → R layer4|
|3	|3	|1	|Q conv1 → Q1 layer1 → R layer2 → R layer3 → R layer4|
|4	|3	|2	|Q conv1 → Q2 layer1 → R layer2 → R layer3 → R layer4|
|5	|3	|3	|Q conv1 → Q12 layer1 → R layer2 → R layer3 → R layer4|
|6	|4	|1	|Q conv1 → Q1 layer1/2 → R layer3/4|
|7	|4	|2	|Q conv1 → Q2 layer1/2 → R layer3/4|
|8	|4	|3	|Q conv1 → Q12 layer1/2 → R layer3/4|
|9	|5	|1	|Q conv1 → Q1 layer1/2/3/4|
|10	|5	|2	|Q conv1 → Q2 layer1/2/3/4|
|11	|5	|3	|Q conv1 → Q12 layer1/2/3/4|


其中方案 2–11 默认都有：
小波四通道 → component-wise 归一化 → Encoder
方案 1 是严格的原始实值 Encoder。
我认为最有价值的模式
必须保留
方案 1：原始基线

用于判断 QConv 是否真的带来收益。

方案 2：仅替换 conv1

它最直接回答：
小波四个子带在输入层进行 Hamilton 耦合是否有效？

这是最重要的单点消融。
最值得重点训练
方案 4：QConv conv1 + layer1，且只替换第二个卷积
Q conv1 → layer1 的第二个 Conv 使用 QConv
相对保守。BasicBlock 的第一个卷积保持实值，第二个卷积负责进行结构化通道融合，通常比两个卷积都 QConv 更稳定。

方案 7：conv1 + layer1/layer2，且只替换第二个卷积

这是我认为当前 11 种中最可能取得较好平衡的方案：
- 有小波通道耦合；
- 有浅层和中层结构正则化；
- 保留部分实值卷积表达能力；
- 比全 QConv 更不容易过拟合或欠拟合。
方案 8：conv1 + layer1/layer2，两个卷积都替换

这是中等强度的结构约束，适合验证“完整 QResBlock”是否有效。
用于压力测试
方案 11：所有层、两个卷积全部 QConv

它可以测试最强结构正则化，但我不建议作为真实投影的首选，因为：
- 真实投影中高频噪声较多；
- 所有层都强制 Hamilton 关系，可能限制表达能力；
- 容易出现欠拟合；
- 当前 Python 展开式 QConv 不一定真正降低峰值显存。
推荐实验顺序
不建议一开始训练全部 11 种，可以先做：
方案 1 → 方案 2 → 方案 4 → 方案 7 → 方案 8 → 方案 11
对应命令示例：
```bash
# 方案 1：原始基线
--encoder_qvariant=1 --encoder_qblocktype=3

# 方案 2：仅 conv1
--encoder_qvariant=2 --encoder_qblocktype=3

# 方案 4：conv1 + layer1，仅第二个卷积
--encoder_qvariant=3 --encoder_qblocktype=2

# 方案 7：conv1 + layer1 + layer2，仅第二个卷积
--encoder_qvariant=4 --encoder_qblocktype=2

# 方案 8：conv1 + layer1 + layer2，两个卷积
--encoder_qvariant=4 --encoder_qblocktype=3

# 方案 11：全网络 QConv
--encoder_qvariant=5 --encoder_qblocktype=3
```
不过需要注意：当前这 11 种方案中，方案 2–11 都把 conv1 改成了 QConv。对于真实投影，更稳妥的结构其实是：
Real conv1 → Real layer1 → Q layer2/layer3 → Real layer4
这个结构不在当前 11 种模式中，后续可以单独增加一个“实值前端 + 中层 QConv”的方案。