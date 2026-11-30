# Configurable 3-D SPADE decoder

该目录实现一个与原 `models.SRGAN.generator` 输入输出兼容的 3-D decoder。
输入为 `[B, 256, D, H, W]`，输出为 `[B, 1, 4D, 4H, 4W]`（`scale=4`）。

## SPADE 插入位置

SPADE 严格放在 Residual Block 的第二个 BN 后、shortcut 相加前：

```text
Conv3d -> BN -> GELU -> Conv3d -> BN -> SPADE -> 加 shortcut -> GELU
```

输入层 BN、UpBlock、输出卷积不加入 SPADE。`res_blk_last` 默认不加入，
可用 `spade_last=true` 单独打开。

## 参数

配置位于 `model.SRGAN.generator`：

| 参数 | 可选值 | 含义 |
|---|---|---|
| `arch` | `standard`/`spade` | 选择原 decoder 或本 decoder |
| `spade_pattern` | `odd`/`even`/`all`/`none` | 从 1 开始编号的 Residual Block：奇数块、偶数块、全部或关闭 |
| `spade_last` | `true/false` | 是否调制 `res_blk_last` 的 BN |
| `spade_hidden` | 整数 | 共享条件 trunk 的隐藏通道，默认 16 |
| `spade_group_size` | 整数 | 每组共享一组 gamma/beta，默认 4；设为 1 是逐通道 SPADE |

trunk 只计算一次并由所有 site 共享；每个启用的 block 拥有独立的 gamma/beta head。
默认使用输入的 64³特征体作为 condition，因此无需修改主模型 forward；将来可传入
几何/置信度条件体覆盖该默认值。

## 命令示例

```bash
# 第 1、3、5 个 Residual Block 使用 SPADE
python train.py -n=spade_odd --decoder_arch spade --spade_pattern odd --train_scale 4 --is_train

# 第 2、4、6 个使用 SPADE
python train.py -n=spade_even --decoder_arch spade --spade_pattern even --train_scale 4 --is_train

# 6 个全部使用 SPADE，并调制 res_blk_last
python train.py -n=spade_all --decoder_arch spade --spade_pattern all --spade_last --train_scale 4 --is_train
```

建议在 8GB 显存上先使用 `spade_hidden=16, spade_group_size=4`；需要逐通道调制时
再将 `spade_group_size` 改为 1，并配合 AMP、`POINT_CHUNK_SIZE` 和 checkpoint。
