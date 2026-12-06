# 冻结 VQ-AE 码本接入主模型

独立预训练仍在 `submodel/vqae`；本目录只实现主模型接入，不重新训练或修改已训练码本。

## 结构

```mermaid
flowchart TD
    P[稀疏投影] --> E[2D Encoder 和 Aggregate]
    E --> I[原 Decoder Input Block]
    I --> R[原 Residual Block 1 和 2]
    R --> H[H: 256 通道、64³]
    H --> A[可训练 1×1×1 Conv: 256→vq_dim]
    A --> Z[查询特征 z]
    Z --> Q[冻结码本查询 Q]
    Q --> B[可训练 1×1×1 Conv: vq_dim→256]
    B --> ADD[H + residual_scale × 修正]
    H --> ADD
    ADD --> D[原 Block 3–6、res_blk_last、全局残差和两级上采样]
    D --> O[输出 256³]
    GT[训练 GT: 1 通道、256³] --> TE[冻结 VQ-AE Encoder]
    TE --> TQ[查询同一个冻结码本]
    TQ -. GT 对齐监督，可关闭 .-> Z
```

默认沿用原六个残差块，在第 **2 个块完成残差相加和激活后**插入；不增加额外的 256 通道块。
原长跳跃连接保持不变；standard 和 SPADE Decoder 均支持。维度由选中码本 `[K,vq_dim]` 推断，通常为 `[1024,64]`。

两个新增卷积参与训练。码本始终 `eval()`，不更新 EMA、不重启死码字；GT Encoder 始终冻结。
查询采用现有 STE，保留主模型反向传播，不能把主查询路径包在 `no_grad()` 中。
返回卷积零初始化，使新分支第一次前向与旧模型一致；无 GT 对齐时，第一个更新主要训练返回卷积，随后查询卷积得到梯度。
`residual_scale=0` 会完全禁用码本对重建的影响，仅适合消融。

## 参数

| 参数 | 默认值 | 含义 |
|---|---|---|
| `--vq_fusion` | 关闭 | 开启 Decoder 内冻结码本残差支路 |
| `--vq_checkpoint PATH` | 无 | 完整 VQ-AE checkpoint，例如 `ckpt_best.pt`、`best.pth` 或 `xx.pth`；后缀/文件名不限 |
| `--vq_codebook_path PATH` | 无 | 独立码本 `.pt/.pth/.npy`，覆盖完整 checkpoint 中的码本选择 |
| `--vq_encoder_checkpoint PATH` | 无 | 独立 GT Encoder 权重或完整 VQ-AE checkpoint；覆盖 teacher 权重来源 |
| `--vq_gt_align` | 关闭 | 开启训练期间冻结 GT Encoder 的参考监督；不传则完全不构建 teacher |
| `--vq_align_weight` | `0.1` | GT 对齐 L1 损失系数；0 时不运行 teacher |
| `--vq_after_block` | `2` | 在原第几个残差块后插入，编号从 1 开始，不能超过原块数 |
| `--vq_residual_scale` | `0.1` | 码本残差修正强度，表示 `H + scale * restore(Q(query(H)))` |
| `--vq_chunk_size` | `4096` | 最近码字搜索每块的查询数，限制距离矩阵临时显存 |
| `--init_checkpoint PATH` | 无 | 从旧主模型迁移同名且形状相同的原层；不载入旧优化器/epoch，也不覆盖本次选定码本 |
| `--init_lr` | 配置中的 `0.0001` | 主模型初始学习率；微调建议从 `0.00001` 开始实验 |
| `--resume` | 关闭 | 严格恢复**相同结构**新实验的完整断点，与 `--init_checkpoint` 互斥 |

路径依次尝试：给出的路径（绝对路径或相对当前工作目录）、相对 `submodel/vqae`、相对 `submodel/vqae/runs`。
因此 `runs/dental_vq_fixed/ckpt_best.pt` 和 `dental_vq_fixed/ckpt_best.pt` 都可用（文件实际存在时）。
独立 Encoder 文件可以是其原始 `state_dict`；完整文件支持 `model`/`state_dict` 包装；码本也支持独立 `[K,D]` 张量。
teacher 架构的 widths、DWT 开关、瓶颈维度和残差块数按权重推断并严格加载，不随机补缺失 Encoder 层。
独立选择的码本与 Encoder 应来自同一训练实验的兼容 checkpoint；仅有维度相同不保证语义匹配。

目前要求 `train_scale=4`，与 GT Encoder 的总下采样倍数一致。GT Encoder 接收原始 GT **256³**，没有先缩到 64³。
teacher 使用预训练 checkpoint 中的 `clamp_max` 归一化；独立裸 Encoder 权重没有元数据时使用当前数据集配置。
主分支保持原物理 mu 输出，不对主干特征做强度归一化。
SimpleITK GT 是 ZYX，Decoder 特征体是 XYZ；teacher 码字目标会显式交换第一、第三空间轴后对齐，非立方尺寸也检查形状。
shape/stride 对齐并不等于跨网络的物理采样核完全一致；训练查询映射承担两种表示间的适配。

## 从你已有的 5 view 主模型继续微调（推荐）

不用从零训练。先保留旧实验，另起新名称。旧权重的实际文件通常是目录里的 `ckpt_latest`（没有扩展名），不是目录名。
若旧实验用了其他 Encoder/fusion/SPADE 配置，下面也要保持相同，才能尽可能加载全部原层。

```bash
python train.py \
  -n=dental_5view_vq_align \
  -D=./dataset/dental/syn_data --datatype=dental \
  --train_scale=4 --fusion=ada \
  --start=0 --end=360 --nviews=5 --angle_sampling=uniform \
  --dropout=0.1 --dropout_where=all \
  --vq_fusion \
  --vq_checkpoint=runs/dental_vq_fixed/ckpt_best.pt \
  --vq_gt_align --vq_align_weight=0.1 \
  --vq_after_block=2 --vq_residual_scale=0.1 \
  --init_checkpoint=./train/checkpoints/dental_wavelet_db4_chunk20000_5view_dropout_0_1_dropout_where_all/ckpt_latest \
  --init_lr=0.00001 --is_train
```

Linux 设置点查询分块：`POINT_CHUNK_SIZE=20000 python train.py ...`。
PowerShell 先执行 `$env:POINT_CHUNK_SIZE="20000"`，再执行 `conda run --no-capture-output -n deeplearning python -u train.py ...`。
上述多行示例使用 Bash 续行；PowerShell 续行需要反引号，或将命令合成一行。

加载报告写入新实验 `train/logs/<name>/init_weights_report.json`，列出 loaded/missing/skipped。
正常相同主干的旧模型应只缺少 `vq_fusion.*`。若其他原层也缺失，先核对结构参数。
微调从新实验 epoch 0 开始，Adam 和学习率调度重新初始化；旧模型和日志不覆盖。

## 不使用 GT Encoder 的消融

去掉 `--vq_gt_align` 即可。也可以只提供导出的码本：

```bash
python train.py -n=dental_5view_vq_no_teacher \
  -D=./dataset/dental/syn_data --datatype=dental --train_scale=4 \
  --fusion=ada --nviews=5 --start=0 --end=360 --angle_sampling=uniform \
  --vq_fusion --vq_codebook_path=runs/dental_vq_fixed/codebook_best.npy \
  --dropout=0.1 --dropout_where=all \
  --init_checkpoint=./train/checkpoints/dental_wavelet_db4_chunk20000_5view_dropout_0_1_dropout_where_all/ckpt_latest \
  --init_lr=0.00001 --is_train
```

独立选择 teacher 和码本时，用
`--vq_codebook_path=runs/dental_vq_fixed/codebook_best.pt --vq_encoder_checkpoint=runs/dental_vq_fixed/ckpt_best.pt --vq_gt_align`。

## 新结构的断点恢复与推理

新实验保存原主干、新映射、冻结码本、可选冻结 Encoder、实际 teacher 强度尺度、Adam、scheduler 和 AMP scaler。
继续同一新实验：保持所有结构/融合参数相同，去掉 `--init_checkpoint`，加 `--resume`，`-n` 使用新实验名称。
不能用旧实验的优化器断点直接 `--resume` 到新增参数的结构。
`--vq_checkpoint` 也可指向新实验自身的完整 `ckpt_latest`，从内嵌 `vq_fusion.*` 权重构建分支，无需保留原 VQ-AE 文件的服务器绝对路径。

验证/测试/可视化不读取 GT 作为网络输入；即使训练启用了 GT 对齐，也只运行主分支查询。
`util/evaluate_args.py` 支持相同 VQ 参数。若严格加载包含 teacher 参数的主模型 checkpoint，保留 `--vq_gt_align` 以构建相同 state_dict；eval 状态下 teacher 仍不运行。

例如：

```bash
python evaluate.py -n=dental_5view_vq_align --nviews=5 --fusion=ada \
  --checkpoint=./train/checkpoints/dental_5view_vq_align/ckpt_latest \
  --vq_fusion --vq_gt_align \
  --vq_checkpoint=./train/checkpoints/dental_5view_vq_align/ckpt_latest
```

`evaluate.py` 的投影小波预处理与训练一致，默认 `sample`，QWT 训练请传 `--wavelet_transform_module_name=QWT`。

训练 `train_ls.txt` 和 TensorBoard `train/vq_*` 记录加权 `vq_align_loss`、码字 perplexity、当前活跃码字数和量化误差。
teacher 默认全程辅助，不会自动过几个 epoch 注销；`--vq_align_weight=0` 保留结构但跳过 teacher 计算。

### TensorBoard 中的训练 PSNR / SSIM

无需另加开启 TensorBoard 的参数，安装依赖后自动写入 `train/logs/<name>/tensorboard`。
启动时会打印绝对日志路径，依赖缺失会明确警告；事件文件默认最多约 10 秒刷新，每个训练 epoch 结束主动 flush。

| 曲线 | 写入时机 | 横轴 |
|---|---|---|
| `train_batch/psnr_3d_clamp` | 每个训练 batch 后 | 全局 batch step |
| `train_batch/ssim_3d_clamp` | 计算训练 SSIM 的 epoch 内，每个 batch 后 | 全局 batch step |
| `train/psnr_3d_clamp` | 完整训练 epoch 结束，取该 epoch 样本均值 | epoch |
| `train/ssim_3d_clamp` | 计算训练 SSIM 的 epoch 结束，取均值 | epoch |

SSIM 默认在 epoch `0,10,20,...` 计算。传 `--train_ssim_interval=1` 可改为每个 epoch；
三维 SSIM 会增加计算耗时。PSNR 每个 epoch 都计算，不受此参数限制。
这些指标沿用原实现：训练样本在本次优化更新后切换 eval 重新预测，预测 clamp 后分别归一化计算。

```bash
tensorboard --logdir ./train/logs --port 6006
```

按实验名筛选 run，再查看 Scalars 中的上述标签。epoch 平均曲线在首个 epoch 完成前不会出现。

## 检查

```bash
conda run --no-capture-output -n deeplearning python -m unittest submodel.vqae_fusion.test_fusion -v
conda run --no-capture-output -n deeplearning python -m submodel.vqae_fusion.smoke --vq_checkpoint runs/server_ready_b2/ckpt_best.pt
```

smoke 使用真实 dental 样本，但可缩小体积/探测器尺寸以检查加载、前后向、冻结、teacher 开关和 checkpoint。
缩小尺寸的 smoke 不能代表完整 256³ 训练的显存、速度或收敛效果。

本地 `deeplearning` 验证：21 项新旧单元/回归检查通过；真实 dental 的 teacher 开/关、两次优化更新、
验证推理、冻结状态不变、主模型保存/严格恢复均通过。覆盖体积 64³/128³、投影 128²/256²/512²，
独立 evaluate 路径也由 smoke 检查。原主干同名同形状权重迁移另行通过。
用户指定的 `dental_wavelet_db4_chunk20000_5view_dropout_0_1_dropout_where_all` 权重在本地不存在，
因此没有声称已经验证过该文件本身；服务器请检查 `init_weights_report.json`。
另修复原指标归一化对常数预测除零的问题：常数映射为零，非恒定输入的原有计算保持不变。
