# Dental 高斯结构码本

仅用完整 GT 预训练，保持主模型不变。输入沿用 data/dataset_split/dental_split.json 和每例的 gt_volume.nii.gz、transforms.json。依赖 PyTorch、SimpleITK、NumPy、SciPy、scikit-image 及仓库 submodel.vqae。所有命令在仓库根目录执行，Windows 可先执行 conda activate deeplearning。

## 冒烟测试

每个划分只取第一个患者。prepare 默认生成 train 和 val，训练只从 train 学习，以 val 平均 PSNR 选择最佳权重。每个实验使用独立目录，以免混入不同的拟合配置。

```bash
python -m submodel.gaussian_codebook.test_gaussian
python -m submodel.gaussian_codebook.prepare --out submodel/gaussian_codebook/runs/demo --limit 1 --count 65536 --steps 4 10 --levels 3 --shape bounded --merge attribute --baselines random --device cuda
python -m submodel.gaussian_codebook.train --data submodel/gaussian_codebook/runs/demo --out submodel/gaussian_codebook/runs/demo_vq --warmup 3 --epochs 4 --codes 1024 --dim 64 --k 16 --batch 128 --device cuda
python -m submodel.gaussian_codebook.train --data submodel/gaussian_codebook/runs/demo --out submodel/gaussian_codebook/runs/demo_eval --eval submodel/gaussian_codebook/runs/demo_vq/ckpt_best.pt --split val --device cuda
```

prepare 遇到已生成的同名病例会停止，显式指定 --overwrite 才会覆盖。train 和冻结评估要求 --out 是新目录。完整试验去掉 --limit，先用验证集确定训练轮数与拟合预算。以下命令会逐例拟合，耗时显著长于冒烟测试。

```bash
python -m submodel.gaussian_codebook.prepare --out submodel/gaussian_codebook/runs/full --splits train val --steps 100 300 --count 65536 --shape bounded --levels 3 --merge attribute
python -m submodel.gaussian_codebook.train --data submodel/gaussian_codebook/runs/full --out submodel/gaussian_codebook/runs/full_vq --epochs 30
python -m submodel.gaussian_codebook.train --data submodel/gaussian_codebook/runs/full --out submodel/gaussian_codebook/runs/full_ae --mode ae --epochs 33
```

锁定超参数后再生成测试集，务必保持拟合设置相同。这里测试的是 GT 压缩与恢复，无法据此推断稀疏投影的重建效果。

```bash
python -m submodel.gaussian_codebook.prepare --out submodel/gaussian_codebook/runs/full --splits test --steps 100 300 --count 65536 --shape bounded --levels 3 --merge attribute
python -m submodel.gaussian_codebook.train --data submodel/gaussian_codebook/runs/full --out submodel/gaussian_codebook/runs/full_test --eval submodel/gaussian_codebook/runs/full_vq/ckpt_best.pt --split test
```

## 生成教师高斯与配对数据

1. 读取 256³ GT，负值截到 0，除以固定 --data-range（默认 0.09009，不裁剪上界）。直接平均池化到 32³ 和 64³。体积数组按 ZYX 排列，坐标按 XYZ 排列，原点在包围盒中心，单位 mm。当前只支持立方 Dental 体积。
2. --count 控制基元数量，和体素化网格独立。每轴 ceil(N^(1/3)) 个中心，非完全立方数用固定种子随机去掉多余中心。单个基元为 [x,y,z,sx,sy,sz,qw,qx,qy,qz,peak]。peak 表示归一化衰减幅值。初始 --sigma 是中心间距的倍数。按重叠密度近似修正初值。拟合中心最多移动一个初始格距。
3. --steps 100 300 分别控制 32³ 和 64³ 的 Adam 步数。设为 100 0 时最终目标为 32³。先统一尺度，再释放三个尺度，后段允许旋转。--shape 支持 iso 球形、axis 固定轴、axial 轴对称、free 自由椭球、bounded 椭球加尺度比软惩罚。--ratio 默认 5，--shape-weight 默认 0.01，非硬上限。--grad 为梯度损失权重。体素化使用加性高斯场，局部立方窗口半径取最大主轴标准差的 3 倍向上取整。--chunk 限制每批高斯数。固定数量，无自适应增密。
4. --levels 3 进行三轮两两合并，数量必须能整除 8。--levels 0 仅拟合。每轮按 --neighbors 16 构建候选边，贪心无重复配对，未匹配点重新搜索。末尾可能出现远距离强制配对。--merge nearest 按距离，attribute 还考虑密度比和协方差，field 再加局部 5³ 数值积分误差，耗时较高。--baselines random fps 可选同数量、等总质量的采样对照，精确 FPS 在大规模下较慢。每轮检查全空间解析质量及最终子索引的唯一性。局部截断和有限网格会造成离散积分误差。
5. 每例 NPZ 保存 fine、level1…、pairs1…、children、gt、side、data_range。pairs 指向上一级，children 指向原始 fine。JSON 记录参数、质量、时间及 PyTorch 峰值分配。直接少量拟合对照可用同样 --steps 和更小 --count 独立运行。

## 单级结构码本

父高斯 + KNN → 共享 MLP → 中心特征、最大池化和均值池化拼接 → 连续编码 → EMA 量化 → MLP → 每个父高斯解码 2^levels 个子高斯。仅中心负责自己的子节点，邻居提供上下文。

- --k 16 控制邻居数，0 仅保留父高斯。输入坐标相对父中心，坐标与尺度除以父尺度几何平均，密度相对父峰值。使用世界坐标轴，未做旋转对齐。恢复时仍需父中心、尺度和峰值，码字文件不能单独恢复患者。
- --mode vq 使用现有 EMA 量化器，--codes 1024、--dim 64。--warmup 3 为额外的连续训练轮数，之后跨训练患者抽样初始化 K-Means。量化阶段编码器 LR 为 --lr 乘 --encoder-lr-scale（0.02）。--mode ae 可训练独立连续对照，匹配总轮数时应计入预热。
- --grid 16 是局部场每轴采样数，局部范围为父尺度的正负 3 倍。损失包含局部场 L1、--grad 梯度 L1、--cd 双向平方 Chamfer 和 VQ commitment。对子质量份额使用 softmax，再反算峰值，确保解析总质量等于父高斯质量。
- --eval 冻结模型，--intervention normal、shuffle、zero、mean、continuous 可分别测试正常码字、病例内打乱、置零、平均、跳过量化。干预实验的 usage、perplexity 和量化误差仍统计干预前的检索。跳过量化与独立训练 AE 是不同对照。
- metrics.csv 为逐轮验证均值，patients.csv 为逐病例结果，PSNR 和三维 SSIM 以归一化范围 1 计算。high_mae 对应归一化 GT ≥ 0.5。parent、fine 为直接体素化基线。eval_ms 包含局部损失和体素化，不能当作端到端重建延迟。peak_mib 仅统计 PyTorch 分配。
- ckpt_best.pt 保存完整模型及数据规格，ckpt_latest.pt 保存末轮。另存 encoder_best.pt、decoder_best.pt、codebook_best.pt/.npy、ema_count_best.npy 和 normalization.json。若迁移服务器，请一起复制 runs 下需要的文件，仓库默认忽略这些产物。
- 随机基线只做采样比较。该模型训练的是聚合父高斯到细高斯的固定倍率解码，任意缺失区域恢复、稀疏投影和 256³ CNN 接入均未包含。


## 本地冒烟结果

使用上述 demo 参数，训练病例 X2316453、验证病例 X2334847。实际产物位于 runs/dental65、runs/vq65、runs/eval65_normal 和 runs/eval65_shuffle。RTX 4060 Laptop，PyTorch 2.4.0，FP32。下表均以 64³ 验证 GT 为参照。

| 方法 | PSNR (dB) | SSIM |
|---|---:|---:|
| 65536 个拟合高斯 | 33.032 | 0.9643 |
| 8192 个随机保留并重新归一化质量的高斯 | 13.517 | 0.2740 |
| 8192 个合并父高斯 | 27.395 | 0.8119 |
| 冻结 VQ 恢复到 65536 个 | 27.602 | 0.8205 |
| 同病例内打乱码字 | 23.159 | 0.6294 |

使用 990/1024 个码字，perplexity 816.14。只验证了短程可运行性和对码字的依赖，尚无完整训练集泛化结论。
