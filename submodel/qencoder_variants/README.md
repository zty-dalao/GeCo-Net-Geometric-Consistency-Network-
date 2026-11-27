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
