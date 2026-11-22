# Ray-shared backprojection fusion

这个模块实现三种低自由度的射线权重聚合：

```text
ray_shared：一条探测器射线共享一个学习权重
ray_fdk：   射线共享权重 × FDK 风格几何权重
ray_depth： 射线共享权重 × FDK 风格几何权重 × 轻量深度修正
```

## 为什么按射线共享权重？

当前 point-driven 流程对每个三维点计算其投影位置和 aggregator 权重。若 A、B、C 位于同一条射线上，它们会落到同一个探测器像素，但仍可能重复执行权重网络。

本模块把归一化探测器坐标量化成 ray id：同一视角、同一探测器射线的点共享同一个权重。权重头只对当前 point chunk 中的 unique ray 计算一次，然后广播给该射线上的所有点。

这不是完整的 Siddon/DDA 稀疏 scatter 反投影；它是与当前模型兼容的 ray-shared point-query 版本。后续可以把相同权重定义接到预计算的射线-体素路径表上。

## 输入与输出

```text
latent:   [V, C, N]
geometry: [V, G, N]
output:   [C, N]
```

几何通道至少为：

```text
geometry[0] = normalized u in [-1, 1]
geometry[1] = normalized v in [-1, 1]
geometry[2] = sin(theta)
geometry[3] = cos(theta)
```

`ray_depth` 需要第五个通道：

```text
geometry[4] = source-to-point normalized depth
```

## 三种模式的参数

### `ray_shared`

下面的公式使用 GitHub/Markdown 可直接显示的 `$...$` 语法。

对第 $i$ 个视角、量化后的射线 $r$，令 $P_{i,r}$ 是当前 point chunk 中属于该射线的点集合：

$$
\bar h_{i,r}=\frac{1}{|P_{i,r}|}\sum_{p\in P_{i,r}}h_{i,p},\qquad
\bar g_{i,r}=\frac{1}{|P_{i,r}|}\sum_{p\in P_{i,r}}g_{i,p}
$$

$$
w_{i,r}=\operatorname{softplus}
\left(\operatorname{MLP}([\bar h_{i,r},\bar g_{i,r}])\right)+\epsilon
$$

该权重广播给同一条射线上的所有点，即 $w_{i,p}=w_{i,r(i,p)}$。最终对同一个空间点 $p$ 的多视角特征进行归一化融合：

$$
F_p=\frac{\sum_{i=1}^{V}w_{i,p}h_{i,p}}
{\sum_{i=1}^{V}w_{i,p}+\epsilon}
$$

这里没有把 $A_{r,p}$ 写成已经存在的路径长度矩阵；当前实现是 point-query 兼容版本，射线分组只保证权重共享。完整 Siddon/DDA 版本才需要显式加入射线穿过体素的长度 $A_{r,p}$：

$$
F_p=\frac{\sum_r A_{r,p}w_rV_r}
{\sum_r A_{r,p}w_r+\epsilon}.
$$

### `ray_fdk`

在学习权重外乘一个无量纲锥束几何因子：

$$
w_r^{total}=w_r^{learned}w_r^{FDK}
$$

当前 pose 张量没有把 SOD/SDD 和探测器物理间距传入模型，因此代码使用归一化探测器坐标的 FDK 风格因子。若要做严格物理 FDK，应将真实标定参数加入 geometry/config。

### `ray_depth`

这是实验 3：射线共享权重 + FDK 几何权重 + 轻量深度修正：

$$
w_{i,p}=w_{i,r(i,p)}\,f_{FDK}(u_{i,p},v_{i,p})
\left[1+\lambda_d\tanh\left(a_d(t_{i,p}-0.5)\right)\right]
$$

其中 $a_d$ 是一个可学习标量，$t$ 是归一化源点到体素深度。这样同一条射线仍共享主要权重，只允许小幅深度变化，不会退化为每个体素独立 attention。

当前代码中的归一化 FDK 风格因子为：

$$
f_{FDK}(u,v)=\frac{s}{\sqrt{s^2+(u/2)^2+(v/2)^2}},
$$

其中 $s=\texttt{fdk\_sod}$。严格物理 FDK 仍应使用数据集真实的 SOD、SDD 和探测器间距。

## 配置参数

```ini
ray_fusion{
    ray_bins = 4096
    hidden_channels = 32
    depth_lambda = 0.1
    fdk_sod = 1.0
}
```

- `ray_bins`：归一化探测器坐标量化分辨率，越大越少发生不同射线碰撞，但 unique ray 数更多；
- `hidden_channels`：每条 unique ray 的权重头宽度；
- `depth_lambda`：深度修正最大幅度；
- `fdk_sod`：FDK 几何因子尺度接口，严格物理值应来自数据集标定。

## 消融实验 0–3

四组实验必须保持数据集、随机种子、`train_scale`、`POINT_CHUNK_SIZE`、epoch 数和学习率完全一致，只改变 `--fusion`：

| 实验 | `--fusion` | 包含内容 |
|---|---|---|
| 实验 0 | `ada` | 原始逐体素自适应 aggregator，作为基线 |
| 实验 1 | `ray_shared` | 每条射线一个学习权重 |
| 实验 2 | `ray_fdk` | 射线共享权重 × FDK 风格几何权重 |
| 实验 3 | `ray_depth` | 实验 2 + 小幅深度修正 |

## 训练命令

```powershell
$env:POINT_CHUNK_SIZE="20000"
$common = @(
  "--datadir", "./dataset/dental/syn_data",
  "--datatype", "dental",
  "--train_scale", "4",
  "--start", "0", "--end", "360",
  "--nviews", "20",
  "--angle_sampling", "uniform",
  "--epochs", "100",
  "--is_train",
  "--ray_bins", "4096",
  "--ray_hidden_channels", "32",
  "--ray_depth_lambda", "0.1",
  "--ray_fdk_sod", "1.0"
)

conda run --no-capture-output -n deeplearning python -u train.py --name dental_exp0_ada        --fusion ada        @common
conda run --no-capture-output -n deeplearning python -u train.py --name dental_exp1_ray_shared --fusion ray_shared @common
conda run --no-capture-output -n deeplearning python -u train.py --name dental_exp2_ray_fdk    --fusion ray_fdk    @common
conda run --no-capture-output -n deeplearning python -u train.py --name dental_exp3_ray_depth  --fusion ray_depth  @common
```

PowerShell 的 `@common` 是参数数组展开语法；如果希望逐条复制执行，也可以将数组中的参数直接写在每条命令后面。

快速冒烟测试可将 `--epochs 100` 改为 `--epochs 1`，并使用 `--nviews 5`。

`POINT_CHUNK_SIZE` 越小，显存越低，但速度越慢。
