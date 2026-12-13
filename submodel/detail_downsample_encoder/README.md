# 浅层细节与提前下采样 Encoder

这是原 ResNet Encoder 的一个独立变体，使用相同的 `conv1`、四组 BasicBlock、
BatchNorm 和五级输出通道（16、16、32、64、128）。它在 `conv1` 后缓存一张
全分辨率细节图，再使用原模型已有的 3×3、stride=2 MaxPool，随后执行
`layer1`–`layer4`。`layer4` 的第一个 Block 只扩展通道、不再下采样，
以保持最终输出与原 Encoder 相同的分辨率。没有使用膨胀卷积，
也没有改变 Block 数量或 Decoder。

| 输入 512×512 时 | 输出尺寸 | 相对输入的累计步长 |
| --- | --- | --- |
| `conv1` | 16×512×512 | 1 |
| `layer1` | 16×256×256 | 2 |
| `layer2` | 32×128×128 | 4 |
| `layer3` | 64×64×64 | 8 |
| `layer4` | 128×64×64 | 8 |

对每个三维查询点，先根据 source/detector/探测器方向求原探测器的实数像素坐标
`(u,v)`，然后按照各特征图的网格起点、预处理网格间距及上表累计步长，
分别求五级采样坐标。`grid_sample(align_corners=True)`使用各级实际的
`width-1`与`height-1`归一化。探测器范围外的查询点会被掩蔽。
小波的起点来自现有 `ProjectionPreprocessor` 的滤波支撑中心约定；db4
并非线性相位，因此这只是现有小波几何约定，并非精确的各子带相位校正。

选择该变体：`--encoder_arch detail_downsample`。小波开关和恢复尺寸仍独立：
`--wavelet_transform_module_name none|sample|QWT` 与
`--wavelet_restore_resolution` / `--no-wavelet_restore_resolution`。
`none`输入1通道；`sample`和`QWT`输入4通道。`--encoder_qvariant`须为1；
这个变体不替换四元数卷积。`POINT_CHUNK_SIZE`是环境变量，实验名中写
`chunk20000`不会更改分块。保留旧模型可用`--encoder_arch standard`。

Linux服务器示例：

```bash
POINT_CHUNK_SIZE=20000 python train.py \
  -n=dental_detail_downsample_5view \
  -D=./dataset/dental/syn_data --datatype=dental \
  --train_scale=4 --fusion=ada --start=0 --end=360 \
  --nviews=5 --angle_sampling=uniform --is_train \
  --wavelet_transform_module_name=sample \
  --wavelet_restore_resolution \
  --encoder_arch=detail_downsample
```

新旧模型卷积参数名相同，旧权重可作为初始化，但采样坐标和 `layer1` 空间
分辨率已经变化，不能把旧权重的指标当成新结构的验证结果。`layer4`
仍输出128×64×64；它的卷积和shortcut投影均使用stride=1。池化减少
`layer1`的高分辨率计算；它也可能损失细节，需比较边缘误差、PSNR/SSIM、
训练显存和完整重建耗时。测试：
`python -m unittest submodel.detail_downsample_encoder.test_encoder`。

本地 `deeplearning` 环境的检查结果：3项坐标、512²输出尺寸及反向单测通过；
`python -m submodel.detail_downsample_encoder.smoke --wavelet none` 与
`--wavelet sample` 均完成主模型的 Encoder→ada Aggregate→3D Decoder→反向传播，
输出为64³。这个缩小体积的测试只验证接口与梯度，不能替代实际256³训练的
显存、吞吐量和效果评估。本机真实5视角256³训练在约2分钟内尚未完成一个样本，
故未声明完整训练通过。
