# encoder1：可配置的四元数残差 Encoder

`encoder1` 保留原始 `models.ResEncoder.ResEncoder` 的数据流、输入输出形状和多尺度特征采样逻辑，只在初始化阶段按参数把指定 stage 中的 `BasicBlock` 的 3×3 卷积替换成 Hamilton 结构的 `HamiltonConv2d`。

实现文件：

- `submodel/encoder1/ResEncoder.py`
- `submodel/quaternion_encoder/qresblock.py`

## 参数含义

### `layer`

`layer` 指定哪些 ResNet stage 使用四元数残差块：

```text
layer=1  -> self.model.layer1
layer=2  -> self.model.layer2
layer=3  -> self.model.layer3
layer=4  -> self.model.layer4
```

可用写法：

```python
layer=1             # 只替换 layer1 的全部 BasicBlock
layer=[1, 2]        # 替换 layer1 和 layer2 的全部 BasicBlock
layer="1,2,3"       # 与上面等价
layer=0             # 不替换，保持原始实值 Encoder
```

这里的 `layer=1` 不是只替换第一个 residual block，而是替换 `layer1` 这一组中的全部 block。当前配置中各组 block 数量为：

```text
layer1: 3
layer2: 4
layer3: 6
layer4: 3
```

### `blocktype`

`blocktype` 决定一个 BasicBlock 中哪一个 3×3 CNN 被替换：

```text
blocktype=1  -> 只替换第一个 3×3 CNN
blocktype=2  -> 只替换第二个 3×3 CNN
blocktype=3  -> 两个 3×3 CNN 都替换
blocktype=0  -> 不替换
```

例如：

```python
# layer1 和 layer2 中，每个 BasicBlock 的第一个卷积使用 QConv
encoder = ResEncoder(conf, layer=[1, 2], blocktype=1)

# layer3 和 layer4 中，每个 BasicBlock 的两个卷积都使用 QConv
encoder = ResEncoder(conf, layer=[3, 4], blocktype=3)
```

## stride=2 和 shortcut

原始 Encoder 中，`layer2`、`layer3`、`layer4` 的第一个 block 使用 `stride=2` 完成下采样。`encoder1` 保留这一逻辑：

```text
主分支：第一个 3×3 Conv/QConv 使用 stride=2
shortcut：原始 1×1 Conv + BatchNorm，使用 stride=2
```

因此本版本只替换两个 3×3 卷积，不替换 shortcut projection。这样三组 `blocktype` 消融实验只比较 QConv 的位置，不混入 shortcut 四元数化因素。

## BatchNorm 和激活函数

当前 `QuaternionBatchNorm2d` 是 component-wise 实现：对打包后的 `[r,i,j,k]` 实值通道使用 `BatchNorm2d`，保持张量形状不变。它适合第一轮结构正则化实验，但不是完整的 4×4 协方差白化型 quaternion BN。

激活函数默认读取原始 Encoder 的配置（当前是 GELU），因此不会因为切换 Encoder 而额外改变激活函数。`qresblock.py` 也提供 `QuaternionReLU` 和可选的 `QuaternionModReLU`。

## 接入主模型训练需要改动的位置

### 1. 主模型导入和 Encoder 实例化

当前主模型在：

```text
models/model.py
```

原代码是：

```python
from models.ResEncoder import ResEncoder
...
self.encoder = ResEncoder(self.encoder_conf).to(device)
```

改为：

```python
from submodel.encoder1 import ResEncoder
...
self.encoder = ResEncoder(
    self.encoder_conf,
    layer=self.encoder_layer,
    blocktype=self.encoder_blocktype,
).to(device)
```

为了避免影响原有实验，建议把参数从 `model` 构造函数传入：

```python
class model(nn.Module):
    def __init__(self, model_conf=None, device=None,
                 encoder_layer=0, encoder_blocktype=0):
        ...
        self.encoder = ResEncoder(
            self.encoder_conf,
            layer=encoder_layer,
            blocktype=encoder_blocktype,
        ).to(device)
```

### 2. 训练入口 `train.py`

当前代码在：

```text
train.py
```

原代码：

```python
G_render = model(model_conf=conf['model'], device=device)
```

改为：

```python
G_render = model(
    model_conf=conf['model'],
    device=device,
    encoder_layer=args.encoder_layer,
    encoder_blocktype=args.encoder_blocktype,
)
```

### 3. 命令行参数 `util/train_args.py`

增加：

```python
parser.add_argument(
    "--encoder_layer",
    type=str,
    default="0",
    help="Quaternion stages, e.g. 0, 1, 1,2, or 1,2,3,4",
)
parser.add_argument(
    "--encoder_blocktype",
    type=int,
    choices=[0, 1, 2, 3],
    default=0,
    help="0=real, 1=first conv, 2=second conv, 3=both convs",
)
```

`encoder_layer` 建议使用字符串，因为命令行中 `--encoder_layer=1,2` 可以直接传入，`ResEncoder` 会负责解析。

### 4. 验证/评估参数 `util/evaluate_args.py` 和入口 `evaluate.py`

如果训练后的 checkpoint 需要用相同结构评估，首先在 `util/evaluate_args.py` 增加同样的两个参数：

```text
encoder_layer
encoder_blocktype
```

然后在 `evaluate.py` 构造模型时传入：

```python
G_render = model(
    model_conf=conf['model'],
    device=device,
    encoder_layer=args.encoder_layer,
    encoder_blocktype=args.encoder_blocktype,
)
```

否则评估时会构造原始实值 Encoder，导致 checkpoint 的参数结构不匹配。

评估参数应与训练保持一致：

```text
训练：encoder_layer=1,2，encoder_blocktype=3
评估：encoder_layer=1,2，encoder_blocktype=3
```

训练参数写入 `exp_state.txt` 的位置也建议同步记录这两个值，避免之后无法确认 checkpoint 对应的 Encoder 结构。

### 5. checkpoint 和日志命名

建议实验名显式包含两个参数，例如：

```text
dental_qres_layer1_type1
dental_qres_layer12_type2
dental_qres_layer1234_type3
```

这样可以避免不同 Encoder 结构误用同一个 checkpoint 或日志目录。

## 推荐命令示例

```bash
python train.py \
  -n=dental_qres_layer12_type3 \
  -D=./dataset/dental/syn_data \
  --datatype=dental \
  --train_scale=4 \
  --fusion=ada \
  --start=0 \
  --end=360 \
  --nviews=10 \
  --angle_sampling=uniform \
  --wavelet_transform_module_name=QWT \
  --encoder_layer=1,2 \
  --encoder_blocktype=3 \
  --is_train
```

## 推荐实验顺序

```text
Baseline：encoder_layer=0，encoder_blocktype=0
实验 A：  encoder_layer=1,2,3,4，encoder_blocktype=1
实验 B：  encoder_layer=1,2,3,4，encoder_blocktype=2
实验 C：  encoder_layer=1,2,3,4，encoder_blocktype=3
```

为了定位过拟合正则化来自哪一层，也可以先做：

```text
layer=4，分别测试 blocktype=1/2/3
```

所有实验应保持相同的损失权重、view 数量、数据划分、随机种子和训练 epoch。评估时应使用验证集选择 checkpoint，再报告该 checkpoint 的测试集指标。

