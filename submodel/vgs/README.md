# Dental 全体积 VGS 与局部高斯码本

从项目根目录运行。移植自本机 VGS 的 train_dental.py、splat_to_volume.py 和 orientation_field.py 中的网格间距函数，许可证见 LICENSE.md。无需外部 VGS 目录。依赖 PyTorch、NumPy、SciPy、SimpleITK 和 scikit-image。训练入口独立于 CBCT 的 train.py。

## 快速验证

```powershell
conda activate deeplearning
python -m submodel.vgs.train_dental --split train --limit 1 --out runs/vgs_demo --init_n_points 65536 --iterations 2 --tile 64 --radius 6
python -m submodel.vgs.train_dental --split val --limit 1 --out runs/vgs_demo --init_n_points 32768 --final_n_points 65536 --iterations 3 --tile 64 --radius 6
python -m submodel.vgs.prepare_codebook --source runs/vgs_demo --out runs/vgs_demo/pairs --limit 1 --count 65536 --levels 3
python -m submodel.gaussian_codebook.train --data runs/vgs_demo/pairs --out runs/vgs_demo/vq --epochs 1 --warmup 0 --grid 6 --batch 128 --dim 64 --codes 1024
python -m submodel.gaussian_codebook.train --data runs/vgs_demo/pairs --out runs/vgs_demo/eval --eval runs/vgs_demo/vq/ckpt_best.pt
```

快速验证刻意缩小了核支持半径和训练步数，仅检查流程。重复运行请更换输出路径。正式比较时训练与验证使用相同配置。

## 第一组正式实验建议

```powershell
foreach ($split in 'train','val') {
    python -m submodel.vgs.train_dental --split $split --limit 5 --out runs/vgs_a --mode additive --init_n_points 65536 --final_n_points 131072 --iterations 300 --tile 32 --radius 14
}
python -m submodel.vgs.prepare_codebook --source runs/vgs_a --out runs/vgs_a/pairs --limit 5 --count 131072 --levels 3 --neighbors 16 --merge attribute --resolution 64
python -m submodel.gaussian_codebook.train --data runs/vgs_a/pairs --out runs/vgs_a/vq --dim 64 --codes 1024 --k 16 --warmup 3 --epochs 30
```

- 拟合从 dataset/dental/syn_data 读取完整 256³ GT，无 ROI 或空气剔除。--root 默认项目根目录。--case 指定单例，或 --split 按 dental_split.json 遍历，--limit 取前几例。每例独立优化。仅用训练集更新码本。
- --init_n_points 是初始粒子数。--final_n_points 缺省等于初始数，只支持保持或增加，每阶段最多翻倍，按残差平方加少量均匀概率增密。加性模式优先补低估区域。每阶段重建 Adam。--iterations 是所有阶段合计的全体积更新次数，--lr 默认 0.02。位置、三个尺度、四元数方向及峰值可优化。
- --tile 控制输出分块，每步遍历全部块后更新。--radius 限制每轴最大核支持范围，单位为体素。半径过小会截断宽高斯，过大增加显存和时间，可先缩小 tile。无覆盖处预测为零并计入误差。--data_range 默认 0.09009，固定归一化范围。每阶段输出原单位 NIfTI、NPZ、全体积 PSNR 与三维 SSIM，保存到 --out/病例名。
- 默认 additive 叠加峰值乘核。intensity 为归一化强度混合，只做拟合对照。配对入口只接收 additive。--count 选择导出的 gaussians_<数量>.npz。坐标按 (XYZ索引 - 127.5) × volume_phy[0]/256 转成以体积中心为原点的毫米坐标，尺度同比缩放，峰值除以 data_range，四元数顺序 wxyz。
- --levels 3 表示三轮不重复两两矩匹配，每个父高斯对应 8 个子高斯，数量须可被 8 整除。--neighbors 是合并候选数，--merge 支持 nearest、attribute、field。解析积分质量核验基于无限域高斯。VGS 的软截断、码本的 3σ 范围和体积边界会改变离散积分。
- --resolution 32 或 64 指配对数据评估网格，GT 由平均池化得到。细高斯和父高斯由码本体素化器在网格中心采样。请分别比较 fine、parent、解码后指标，不要将 64³ 结果与 VGS 256³ 直接比较。
- 每个加性高斯存 11 个物理参数。--k 16 表示输入父高斯自身和 16 个邻居。共享 MLP 逐点映射 11→32→64→128，拼接中心、最大值和均值后得到 384 维，再映射到 --dim 64。--codes 1024 指码字数。解码时结合父高斯的位置、尺度和峰值恢复子高斯。保留 ckpt_best.pt 和 normalization.json，单独的 codebook_best.npy 不含解码器。
