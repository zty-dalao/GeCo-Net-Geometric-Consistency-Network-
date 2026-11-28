# Tail-only full quaternion Encoder

本目录实现“先用实值 CNN 完成特征提取，再在 stage 尾部做四元数通道交互”的
Encoder。它继承原项目 `models.ResEncoder.ResEncoder`，保留
`forward()`、`queryfeature()`、几何投影和多尺度特征接口。

## 目录和核心类

```text
submodel/qtail_encoder/
├── __init__.py
├── res_encoder.py
└── README.md
```

- `FullQuaternionBasicBlock`：两个 3×3 卷积都替换为 `HamiltonConv2d`；
- `QTailResEncoder`：按列表替换指定 stage 的最后一个 block；
- `HamiltonConv2d`：来自 `submodel/quaternion_encoder/qresblock.py`，用 4×4
  实值 Hamilton 通道矩阵实现四元数卷积。

## `qtail_layers` 参数

参数是一个列表，元素只能是 `1、2、3`：

```text
qtail_layers=[]       不替换，完全实值 Encoder
qtail_layers=[1]      替换 layer1[-1]
qtail_layers=[1,2]     替换 layer1[-1]、layer2[-1]
qtail_layers=[1,2,3]   替换前三层的最后一个 block
```

当前网络的 block 数量为 `[3,4,6,3]`，因此：

```text
layer1[-1] = layer1 的第 3 个 BasicBlock
layer2[-1] = layer2 的第 4 个 BasicBlock
layer3[-1] = layer3 的第 6 个 BasicBlock
```

这些尾部 block 都是 `stride=1`，不会承担 stage 下采样，因此适合用于“先提取
特征、再进行四元数交互”的实验。`layer4` 默认不替换；如需扩展，代码目前会
拒绝 4，以避免误把高层重建特征与尾部实验混在一起。

## 完整 QBlock 结构

被选中的 block 结构为：

```text
x ───────────────────────────────┐
│                                │
QConv 3×3                        │
↓                                │
QuaternionBatchNorm              │
↓                                │
GELU/ReLU                        │
↓                                │
QConv 3×3                        │
↓                                │
QuaternionBatchNorm              │
↓                                │
与 shortcut 相加                 │
↓                                │
GELU/ReLU                        │
                                 │
                                 └── 输出
```

这里的 `4×4` 是通道维度的 Hamilton 结构，不是把空间核改成 4×4。对于每个
3×3 空间偏移，都放置一个 4×4 通道矩阵。输出激活尺寸与普通 3×3 卷积相同，
不会额外产生四份空间特征图。shortcut 保持实值，当前尾部 block 实际为恒等
shortcut。

## 参数和训练命令

新增参数：

```text
--encoder_arch=qtail
--encoder_qtail_layers 1 2 3
```

例如只替换前三层的最后一个 block：

```bash
python train.py \
  --name=qtail_123 \
  --datadir=./dataset/dental/syn_data \
  --datatype=dental \
  --train_scale=4 \
  --fusion=ada \
  --nviews=20 \
  --encoder_arch=qtail \
  --encoder_qtail_layers 1 2 3 \
  --is_train
```

如果不指定 `--encoder_arch=qtail`，仍使用原来的 `q_variant` Encoder。两种
Encoder 不是同时启用的。
