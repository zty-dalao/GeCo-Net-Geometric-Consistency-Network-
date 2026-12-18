# Phase 1 · Dental CT 全体积高斯拟合

目标是把单个患者的 256³ 非负衰减系数 GT 拟合成连续加性高斯场。无投影输入、无 Mask、无主模型训练。每个配置独立优化，不跨患者共享权重。

## 运行

从项目根目录执行。Windows 脚本优先使用用户目录下的 r2_gaussian_cuda126 环境，也可以用 VGS_PYTHON 指定解释器。输出目录必须是新路径。

```powershell
.\submodel\ct_gaussian\run_all.cmd --smoke --out runs/phase1_demo
.\submodel\ct_gaussian\run_all.cmd --steps 300 --out runs/phase1_formal --save
.\submodel\ct_gaussian\run_all.cmd --groups 4 --growth --only G3 A3 --steps 300 --case X2316453 --out runs/phase1_g3 --save
```

在 Linux 或已配好环境的终端可使用相同参数。

```bash
python -m submodel.ct_gaussian.run --smoke --out runs/phase1_demo
```

- 依赖 PyTorch CUDA、SimpleITK、NumPy、SciPy、scikit-image。需要本项目的 submodel/vgs 及 submodel/gaussian_codebook。
- 实验 1、2–5 均用到 [R²-Gaussian](https://github.com/Ruyi-Zha/r2_gaussian) 的 xray_gaussian_rasterization_voxelization 扩展。须针对运行环境编译。本机环境 Python 3.9、PyTorch 2.6.0+cu126，源码在 E:/workspace/r2_gaussian。不要把 Windows 的 pyd 直接复制到 Linux。
- 实验 1 还需要 [3DGR-CT](https://github.com/SadVoxel/3DGR-CT) 源码。默认查找本项目同级的 3DGR-CT，或设置 GR_ROOT 指向仓库。需要 Ninja、nvcc 和宿主 C++ 编译器。gr.py 从 gs_utils/discretize_grid.cu 生成 JIT 缓存副本，去掉不定长工作队列中不必要的块同步，每线程只访问自己的一行。原仓库保持不变。跳过实验 1 可只传 --groups 2 3 4 5。
- --case 默认 X2334847，Dental 验证集首例。--data 默认 dataset/dental/syn_data。--seed 42。正式选参建议先使用训练集病例，验证选型后再测试独立病例。
- --groups 默认 1 2 3 4 5，按数字顺序执行。--only 过滤拟合变体，不过滤第一组。--steps 默认 300，为每个拟合配置的总更新次数。--smoke 固定 4 步，若同时启用 --growth 则为 6 步。--count 默认 65536，仅影响组 2、3、5。--lr 0.02。--grad 默认 0，启用后在归一化 MSE 上增加三轴平均梯度 L1。--data-range 默认 0.09009，用于归一化、PSNR 及 SSIM。
- --save 额外导出每个拟合变体的高斯与完整体数据。默认仅输出统计信息、参数和损失记录，避免重复存储。每个变体均保存最后一步结果，未按最优迭代筛选。

## 五组实验

1. 用 Dental GT 平均池化后的 32³ 测试，统一一批随机方向、三轴尺度不同的高斯，不训练。冒烟 256 个高斯、预热一次后测 3 次，正式为 1024 个、测 10 次。四个后端分别为项目内 VGS 的加性 PyTorch 路径、R² 原生 CUDA、3DGR-CT CUDA 适配、按 [DGR](https://github.com/wskingdom/DGR) 离散局部核和 scatter 思路写的各向异性实现。DGR 变体校正了采样间距，支持旋转，分块处理，不代表原论文端到端速度。
2. S1 单尺度球体、S2 轴对齐椭球、S3 自由旋转椭球、S4/S5 可旋转且最大轴比限制 5/10。各组统一球形初始化。对数尺度按最大和最小对数尺度的中点投影，所有方案尺度限 0.5–16 个原生体素。
3. I1 均匀格点，若数量不为立方数则随机删多余点。I2 连续均匀随机。I3 衰减系数加权、I4 梯度模长加权、I5 均匀/衰减/梯度概率以 0.2/0.4/0.4 混合，I3–I5 在体素中心无放回抽样。统一初始尺度为 0.6 倍平均间距，峰值按平均重叠度修正，未对局部采样概率单独补偿，因此集中采样可能局部过密。
4. G1–G6 固定粒子数 32768、65536、131072、262144、524288、1048576。加 --growth 后追加 A2–A6，从 32768 开始按正残差分布采样新中心、逐阶段翻倍，根据有符号残差以非负最小二乘校正新增高斯的整体峰值，保留已有参数并重置 Adam。A3 与 G3 最终数量相同。各阶段均分步数，余数优先后期。此为残差增密，不含剪枝或克隆。
5. M1 直接 256³，M2 从 128³ 开始，M3 从 64³ 开始，M4 从 32³ 开始，每级边长翻倍。每级 GT 独立做平均池化。高斯在低分辨率下采用与盒滤波方差相同的高斯近似并校正峰值以守恒连续积分，最终均在 256³ 直接评价。

组 2–5 使用 R² CUDA。基准为 S4、I1、固定数量和 M1，单因素变更。组 1 校验中所有后端共用 XYZ 整数体素中心、ZYX 输出、WXYZ 旋转与峰值叠加。VGS 和 DGR 采用 5σ 椭球截断，3DGR 使用覆盖 5 倍最大尺度的立方包围盒，R² 扩展原生按 3 倍最大尺度扩到 8³ 线程块且跳过贡献小于 1e-6 的项。计时包含张量转换与 CUDA 同步，不含预热、首次编译和参考场计算。原生截断不同，不能把速度差全部归因于实现。小网格基准不能外推为整幅 256³ 的训练速度。

## 如何读结果

- report.md 和 metrics.csv 逐行更新。args.json 包含配置与 GPU。各变体的 loss.json 行依次为网格边长、粒子数、阶段内步数、更新前损失，记录首末步及每 25 步。
- 实验 1 的 output_rel 和 xyz/scale/rotation/density_rel 是对无截断密集参考场的相对 L2 误差。使用参考场与 GT 的 MSE 梯度作为相同上游向量，分别计算四类参数的向量雅可比积。matched_* 采用相应后端截断重新计算密集参考。matched_output_rel 超过 1e-4 或四类 matched 梯度最大误差超过 1e-3 标为 check，脚本最终返回非零。阈值用于调试。extra_mib 为预热后相对基线新增的 PyTorch allocated 峰值，未计入扩展直接 cudaMalloc、系统共享显存及驱动。
- 组 2–5 的 psnr 单位 dB，ssim 为三维 SSIM。mae_mu 为原始衰减单位，mae、high_mae、gradient 为归一化域平均绝对误差、高衰减区误差（GT ≥ 0.5）、三轴梯度误差。mass_error 是全体素求和相对偏差。init_sec、train_sec、voxel_ms 分别为初始化、优化和最终一次体素化耗时。peak_mib 为初始化到优化结束的 PyTorch allocated 峰值。训练耗时不含完整 SSIM 和文件保存。
- --save 时写入 <输出>/<变体>/<病例>/gaussians_<数量>.npz 及 recon.nii.gz。NPZ 的 xyz_vox、sigma_vox、quat_wxyz、peak_mu 可供 submodel.vgs.prepare_codebook 使用，--source 指向变体目录。记录 backend=r2，后续转码本时截断与采样网格仍有差异。



## 按 Dental 划分批量拟合

```bash
python -m submodel.ct_gaussian.run --split train --limit 2 --groups 4 --only G3 --smoke --out runs/train_preview
python -m submodel.ct_gaussian.run --split train --groups 4 --only G3 --steps 300 --save --out runs/train_g3
```

--case 与 --split 二选一。--split 支持 train、val、test，按 data/dataset_split/dental_split.json 顺序逐例独立拟合。--limit N 取前 N 例，省略时使用整个划分。批量模式每完成一个病例更新 metrics.csv 和 report.md，按 case 列区分病例。--save 保留 <输出>/<变体>/<病例>/ 目录布局。省略 --groups 时每个病例都执行实验 1–5，包含四个后端基准和 20 次独立拟合。
