# 3D VQ-AE：从 dental GT 学习结构码本

本目录是独立的 GT 自编码预训练阶段。读取 `gt_volume.nii.gz`，从原始分辨率裁剪 patch，
不会先把整幅 256³ 图像插值到 64³。默认仅使用 dental 的 train 病例训练，val 病例用于验证，
不使用 test 病例训练或选模型。它尚未实现稀疏投影桥接、角度条件和患者摆位校正。
GT 本身已有的伪影仍可能进入码本；“GT 预训练”不等于无伪影或不会生成错误结构。

## 结构

Encoder 和 Decoder 不需要对称，也不共享权重。目前 Encoder 参数约 0.811M，Decoder 约
25.371M；选择现有 SRGAN Decoder 是为了复用重建架构。必须一致的是接口：Encoder 输出
`[B,64,D/4,H/4,W/4]`，VQ 码字维度为 64，适配层映射至 Decoder 的 256 通道，Decoder
上采样 4 倍恢复输入空间大小。不能因为两者名称都是 Encoder/Decoder 就要求层数、通道和归一化相同。

```text
GT patch [B,1,128,128,128]，clip(μ,0,clamp_max)/clamp_max
  ↓
可选 3D db4 滤波分解，保留全部 8 子带 [B,8,64,64,64]
  ↓
固定子带仿射变换（默认 mean=0、scale=1，不删除 patch 均值/标准差）
  ↓
3D Encoder（GroupNorm + residual blocks，无跨瓶颈 skip）
  ↓
32³ latent + intensity_proj(原始体的局部平均强度)
  ↓                       ↑ 强度分支仍须经过下面的 VQ，不直连 decoder
VQ：C=64，K=1024，硬最近邻 + straight-through + EMA
  ↓
Conv1×1：64→256 + GroupNorm + SiLU
  ↓
原 SRGAN generator（内部残差连接、BatchNorm、两级上采样）
  ↓
重建 [B,1,128,128,128]
```

关闭 DWT 时使用两次学习式下采样，总下采样倍率同样为 4。输入空间尺寸须能被 4 整除，
decoder scale 固定为 4。3D 小波具有 8 个子带；该 replicate 边界实现不宣称精确正交或完美可逆。
保留子带不保证经过 CNN 和量化后仍能恢复所有细节，需通过验证集边界和误差图检验。

## 本次修复

1. K-means 和正式量化统一使用 `[B,C,D,H,W] → [N,C]` 的通道末尾排列。
2. K-means、最近邻查询和 EMA 显式关闭 autocast，在 FP32 中计算；SSIM 也独立保持 FP32。
3. 距离查询按 `--vq-chunk-size` 分块；EMA 使用 bincount/index_add，取消完整 `[N,K]` one-hot。
4. NaN/Inf 输入在更新前报错；EMA 候选统计先检查再提交。训练中 AMP 跳步会回滚 VQ buffer，
   不增加成功 step、不推进 LR 和 commitment warmup；不再屏蔽 scheduler 警告。
5. 初始化使用真实簇计数而不是统一 eps；N<K 时允许重复采样初始化。未初始化的 eval 明确报错。
6. 死码阈值统一为平均 EMA 计数的比例；重启计数设为平均质量，并用年龄保护期防止立即再次回收。
   同时记录累计重启数；这些机制缓解塌缩，但不能证明永不塌缩。
7. 子带改为固定仿射，另加进入 VQ 前的强度分支。避免逐 patch 子带标准化永久移除绝对强度。
8. val 使用固定病例、固定随机种子/patch、不增广、eval/no_grad，禁止与训练病例重合。
9. 保存 best/last、固定切片与原始数组，plateau 监控 val 重建损失。
10. checkpoint 保存模型、EMA、optimizer、scheduler、GradScaler、epoch/batch 游标及随机状态。
    数据采样由 seed/epoch/index 确定，支持 epoch 中途恢复；CPU 确定性测试可逐张量一致，CUDA
    index_add 等算子可能有微小浮点差异。恢复时核对结构、训练配置和病例列表。
11. 修复 GELU 构造参数。相同 run-name 已有 last checkpoint 时，要求恢复或改用新名字。

**兼容性：新强度分支和 VQ buffer 改变了权重结构。旧 checkpoint 不支持直接完整续训，需新建训练。**
当前 format_version=2 仅保证本版本的 checkpoint 恢复。不要只读取旧 `.npy` 码本来替代完整状态。

## 训练

在项目根目录执行。下面命令跨平台，PowerShell/CMD/Linux 都可用：

```bash
conda run --no-capture-output -n deeplearning python -m submodel.vqae.train --run-name dental_vq_fixed --batch-size 1 --epochs 50 --commitment-warmup 2000 --lr-scheduler cosine
```

使用 `--batch-size 1` 起步，再按实际显存逐步增加；不再根据旧版本 batch=1/2 的峰值外推 batch=8。
CUDA 默认开启 FP16 AMP；`--no-amp` 关闭。量化与 SSIM 始终 FP32。

```bash
# 两步真实病例冒烟，默认模型/128³ patch，限制验证集规模
conda run --no-capture-output -n deeplearning python -m submodel.vqae.train --run-name dental_vq_smoke --batch-size 1 --limit-volumes 1 --samples-per-volume 2 --val-limit-volumes 1 --val-samples-per-volume 1 --epochs 2 --max-steps 2 --log-interval 1 --save-interval 1 --val-ablation

# 连续 AE 对照（独立训练，不量化；是参考基线，不是保证最优的数学上界）
conda run --no-capture-output -n deeplearning python -m submodel.vqae.train --run-name dental_ae --batch-size 1 --epochs 50 --no-vq

# 恢复：保持原训练的结构、调度、病例和数据参数，再追加 checkpoint 路径
conda run --no-capture-output -n deeplearning python -m submodel.vqae.train --run-name dental_vq_fixed --batch-size 1 --epochs 50 --commitment-warmup 2000 --lr-scheduler cosine --resume submodel/vqae/runs/dental_vq_fixed/ckpt_last.pt
```

`--max-steps` 是成功 optimizer 更新的累计上限，恢复后不是额外步数。对于 cosine，恢复时保持
原 `--epochs`，避免改变总调度周期。对于 step，`--lr-step-size` 以 epoch 为单位换算成功 step 数；
若 AMP 跳步，衰减会按实际成功更新次数延后。plateau 每个完整 epoch 用 val/loss 更新。

## 参数

| 参数 | 默认 | 含义 |
|---|---:|---|
| `--datadir` | dataset/dental/syn_data | 每个病例包含 gt_volume.nii.gz |
| `--split-json` | data/dataset_split/dental_split.json | 病例划分 |
| `--split` / `--val-split` | train / val | 训练/验证病例，必须不相交 |
| `--patch` | 128 | 原始分辨率裁剪边长，≥8 且能被 4 整除 |
| `--samples-per-volume` | 8 | 每个训练病例每 epoch 的 patch 数 |
| `--val-samples-per-volume` | 2 | 每个验证病例固定的 patch 数 |
| `--limit-volumes` / `--val-limit-volumes` | 全部 | 冒烟时限制病例数 |
| `--clamp-max` | 0.09009 | μ 的截断/归一化上限，不可直接用于未转换的 HU 数据 |
| `--cache-dir` | 病例目录 | 可选的可写 npy 缓存目录；沿用 float16 磁盘缓存 |
| `--widths` | 16 32 64 | 3D Encoder 通道 |
| `--vq-dim` | 64 | 每个码字的维度 |
| `--codebook-size` | 1024 | K，须通过独立患者验证选择 |
| `--vq-chunk-size` | 4096 | 每次查最近邻的体素数，减小可降低距离矩阵峰值 |
| `--commitment` | 0.25 | commitment loss 权重 |
| `--commitment-warmup` | 0 | 用成功 step 将权重从 0 升至目标；0 直接启用 |
| `--reset-interval` | 500 | 每 N 次有效训练前向尝试重启死码，0 禁用 |
| `--max-reset-fraction` | 0.01 | 单次最多重启比例，0 禁用 |
| `--restart-grace` | 100 | 初始化/重启后，多少次 EMA 更新内不再次回收 |
| `--ssim-weight` | 0.5 | L1 + w·(1−SSIM)，另加 commitment loss |
| `--val-interval` | 1 | 每 N 个完整 epoch 验证；plateau 每 epoch 验证，结束前也验证 |
| `--val-ablation` | 关闭 | 额外计算打乱 latent 空间顺序后的 L1；检验空间码字依赖 |
| `--save-interval` | 500 | 每 N 个成功 step 保存；0 关闭历史 step 保存 |
| `--save-every-epochs` | 0 | 每 N 个完整 epoch 另存；0 关闭 |
| `--resume` | 无 | format_version=2 完整 checkpoint 路径 |
| `--no-vq` / `--no-dwt` | 关闭 | 不量化/不使用小波消融 |

其他参数见 `python -m submodel.vqae.train --help`。

## 验证、指标与产物

```text
runs/<run-name>/
  args.json、train_log.txt
  tensorboard/
  ckpt_best.pt                 val 重建损失最小
  ckpt_last.pt                 训练停止位置，可中途恢复
  ckpt_000500.pt               step 历史快照
  codebook_best.pt / .npy      [K,C] 导出，仅供检索，不包含完整续训状态
  ema_count_best.npy
  validation/epoch_0001.png    行：轴向/冠状/矢状；列：GT/重建/绝对误差
  validation/epoch_0001.npz    第一份固定验证 patch 的 GT 与未截断预测
  validation/last.png / .npz
```

TensorBoard：`tensorboard --logdir submodel/vqae/runs`。
val 的指标在固定 patch 上计算，不宣称为整幅体数据评估。PSNR 使用固定 data_range=1、预测不截断，
与主模型可能采用的其他归一化指标不能直接混比。val/loss 是重建损失，不包含 commitment，
使不同 β 下 best 模型选择更易解释；vq_loss 单独记录。

观察 train/val 的 L1、SSIM、PSNR，以及 perplexity、active_codes、quant_error、max_code_share、
dead_codes、total_restarts。验证 perplexity 汇总整个验证集索引，训练 perplexity 是当前 batch。
没有通用的“超过 5% 就塌缩”或“perplexity 必须超过 K/10”标准；空气/常见组织可能自然占大比例。
应结合验证误差、切片细节、使用分布和连续 AE 对照判断。码字编号也不天然等同牙齿/器官类别。

`--val-ablation` 输出 `shuffled_l1`：若破坏码字排列后重建仍几乎不变，应进一步检查 decoder
是否仅输出粗略平均结构。短冒烟未训练收敛时差异很小是正常现象，不能据此判断先验有效性。
GT 码本之后仍需训练稀疏聚合特征→GT latent 的桥接；不能直接把 256 通道聚合特征塞进 64 维码本。

## 检查命令与范围

```bash
conda run --no-capture-output -n deeplearning python -m unittest submodel.vqae.test_repairs -v
```

包含通道排列、分块查询、STE 梯度、EMA 统计、NaN 原子保护、小样本初始化、eval 只读、
死码保护期、强度保留、DWT/no-DWT/VQ/no-VQ 前后向、CUDA AMP/SSIM，以及合成病例
中途恢复与不中断训练的 CPU 逐张量一致性。真实 dental 的短冒烟用于验证工程链路，不能证明
长期不塌缩、解剖细节充分保留或泛化改善。

## 上传服务器前后

独立训练至少需要本目录全部文件、`models/SRGAN.py`（含其 `conf.get` 支持）、对应的包
`__init__.py`、`data/dataset_split/dental_split.json` 和 `dataset/dental/syn_data`。
建议上传整个项目源码，排除旧 runs、缓存和无关大文件。默认路径相对于项目根目录。

先在服务器安装适配显卡的 CUDA 版 PyTorch（>=2.1），其余依赖见本目录 requirements.txt。
PyTorch 2.1 与 NumPy 2 的组合可能不兼容，故依赖文件保守限定 NumPy<2；较新环境可先运行
下面的检查再决定是否调整，不应直接套用根目录中旧的 CUDA 版本。

```bash
# 只读检查所有 train/val/test 的划分、文件、NIfTI 头和 patch 尺寸
python -m submodel.vqae.preflight --datadir dataset/dental/syn_data --patch 128

# 包含 CPU、CUDA（可用时）、原子 checkpoint 写入失败模拟和恢复一致性
python -m unittest submodel.vqae.test_repairs -v

# 真正走本机服务器 GPU：默认模型，完整两步更新、验证与保存
python -u -m submodel.vqae.train --run-name server_smoke --batch-size 1 --limit-volumes 1 --samples-per-volume 2 --val-limit-volumes 1 --val-samples-per-volume 1 --max-steps 2 --epochs 2 --log-interval 1 --save-interval 1
```

主模型冻结码本接入已独立实现于 [`../vqae_fusion/README.md`](../vqae_fusion/README.md)。
该方案复用本目录的码本与可选 GT Encoder，在原 Decoder 第 2 个残差块后加入
`256→vq_dim→冻结码本→256` 残差修正；本目录的独立预训练流程不变。

本地预检查覆盖 111 个 train、10 个 val、8 个 test 病例；没有交叉或缺失，体积均为256³。
真实数据测试另覆盖 batch=2、num_workers=2、cosine、commitment warmup 和死码重启；6 次
成功更新跨两个完整 epoch，包含固定验证、码字空间打乱消融和 TensorBoard。128³ patch
的 GPU allocated 峰值约3.91 GB（十进制），不是 GPU 总占用，也不保证服务器峰值完全一致。
本地检查不替代服务器上实际环境的检查，更不代表已经验证长期收敛。

checkpoint 使用同目录临时文件+原子替换，避免中断写入破坏之前的有效文件。验证消融直接
复用同一次前向得到的 quantized latent，不再把重新 FP32 编码引入的差异混入打乱实验。
