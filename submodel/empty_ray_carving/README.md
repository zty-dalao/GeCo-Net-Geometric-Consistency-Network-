# Dental 空射线空间雕刻

## 复现完整对照

在项目根目录依次执行，输出目录应尚未创建。

```bash
python submodel/empty_ray_carving/sweep.py --output submodel/empty_ray_carving/runs/full_val
python submodel/empty_ray_carving/report.py submodel/empty_ray_carving/runs/full_val
```

打开输出目录的 index.html 可筛选指标。完整对照使用 val 的 10 人，5、10、20 个均匀视角，线积分阈值 0、1e-6、1e-5、1e-4、1e-3。64、128、256 各跑 max、mean、min、sample。512 没有降采样，标作 native，共 195 种配置。主指标以 GT > 0 统计，fn_strict 和 error_strict 另按 GT > 1e-6 统计漏掉的体素数与比例。两个 GT 阈值仅改变评价口径。

candidates 为命中盒子的非空射线数量。carve_ms 包括选好视角后构造射线、池化和计算体素最小积分场。depth_ms 为额外遍历统计深度缩减的耗时。五个阈值共享同一次计时，不能相加。计时不含读盘、阈值比较、GT 评价或模型推理。当前实现对所有射线计算交段，专门用于实验，不代表单阈值优化实现的耗时。

独立 CPU 实验，从原始投影提取近空射线，通过 DDA 遍历体素。GT 只用于评价。无需模型权重或 CUDA。

## 运行

在项目根目录运行。需要 Python、NumPy、SimpleITK。首次运行自动编译 dda.cpp，Windows 使用 VS Build Tools 的 x64 MSVC 和 Windows SDK，Linux 使用支持 OpenMP 的 g++。编译结果缓存在本目录 __pycache__。

```bash
conda activate deeplearning
python submodel/empty_ray_carving/analyze.py --split val --views 5 10 20 --resolution 256 --pool max --thresholds 0 0.0001 0.001 0.005 0.01
python submodel/empty_ray_carving/analyze.py --split test --limit 1 --views 5 --resolution 128 256 --pool sample --threshold 0.0001 --save-masks
python submodel/empty_ray_carving/analyze.py --split train --views 5 --resolution 512 --gt-threshold 1e-6
python submodel/empty_ray_carving/test_carving.py
```

| 参数 | 默认 | 含义 |
|---|---|---|
| --split | val | train、val 或 test，读取 data/dataset_split/dental_split.json |
| --datadir | dataset/dental/syn_data | 每个病例包含 transforms.json、proj.nii.gz、gt_volume.nii.gz |
| --views | 5 10 20 | 从 0° 开始均匀采样，360° 不重复，可给多个整数 |
| --resolution | 256 | 方形投影边长，可给多个原始边长的约数，不改变 GT 尺寸 |
| --thresholds 或 --threshold | 0 0.0001 0.001 0.005 0.01 | 指数变换前非负线积分 p ≤ ε 判为空，可给多个数 |
| --gt-threshold | 0 | 仅评价时以 μ > 此值构建 GT Mask |
| --pool | max | max、min、mean、sample |
| --limit | 全部 | 按 split 顺序取前 N 例 |
| --save-masks | 关闭 | 保存压缩 NIfTI，复制 GT 的图像空间信息 |
| --output | runs/划分名_时间戳 | 指定新的输出目录，已有目录不会被覆盖 |

## 下采样和几何

512 到 256 时每个不重叠的 2×2 块生成一条代表射线。max 要求块内全部满足空射线阈值，min 只要求一条满足，mean 使用线积分均值。三种池化均采用块中心射线，保持 FOV，像素间距随缩小因子增大。max 的判空更保守，但块中心未必是真实采样点。sample 直接选取块内索引 [s//2,s//2] 的原始测量及其原始射线，s 为缩小倍数。512 原始分辨率下四者一致。

射线从源点到探测器中心加上行列偏移，按 transforms.json 的 vec 计算。与 volume_origin 到 volume_origin + volume_phy 的包围盒求交，按物理尺寸 / 分辨率划分等宽体素。只有正穿过长度计入，棱角同时跨轴。坐标为 xyz，数组为 zyx。项目的三线性采样投影与分段常数 DDA 有离散差异。阈值大于零时可能删掉低衰减组织。

对每个体素保留穿过它的最小线积分，未访问为正无穷。保留 Mask 等于最小值 > ε，与初始全 1 后对空射线路径置 0 等价。1 也包含未被观测的未知区域。第二次遍历统计非空射线经过已排除区域的长度。

## 结果

控制台及 cases.csv 逐病例输出。summary.csv 按分辨率、视角和阈值分别给出病例等权均值和总体方差（ddof=0）。比例用 0 到 1 的小数表示，diff 可大于 1。分母为零输出 NaN，汇总忽略无定义值。args.json 记录参数和病例列表。

| 列 | 定义 |
|---|---|
| rays / hits | 全部代表射线数 / 穿过包围盒的射线数 |
| empty / empty_in_box | 全部射线中空射线占比 / 命中包围盒射线中空射线占比 |
| tp / fn / fp / tn | 保留组织 / 误删组织 / 保留背景 / 排除背景的体素数 |
| excluded | (TN+FN) / 总体素数 |
| tissue_error / recall | FN / (TP+FN) 和 TP / (TP+FN) |
| air_removed | TN / (TN+FP) |
| diff | (FP+FN) / (TP+FN)，即 Mask 绝对差占 GT 正体素数比例 |
| iou | TP / (TP+FP+FN) |
| attenuation_loss | 排除区域原始非负 μ 之和 / 全体 μ 之和，独立于 GT 阈值 |
| depth_reduction | 非空射线穿过被删除体素的总长度 / 非空射线在包围盒内的总长度，按毫米累计 |

可选输出 gt_mask.nii.gz、ray_mask.nii.gz、false_negative.nii.gz 和 false_positive.nii.gz。体素排除率与深度缩减率都不直接等于运行加速比。
