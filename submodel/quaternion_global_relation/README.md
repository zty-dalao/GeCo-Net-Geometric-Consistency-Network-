# Quaternion Global Relation Mixer

本目录还包含 `QuaternionWeightFusor`：它是原始 `adafusor` 权重 MLP 的四元数结构化版本，使用 `--fusion qweight` 启用。

这个目录实现一个面向 CBCT 多视角体素特征的快速四元数聚合器。它对应的核心思想是：不计算 20 个视角的 190 个两两组合，而是先对所有视角做共享编码和置换不变汇聚，再通过多通道 Hamilton 乘积构造一个全局高阶关系。

## 1. 输入和输出

模块的输入约定为：

```text
latent:   [V, C, N]
geometry: [V, G, N]
```

其中：

- `V`：视角数量，例如 20；
- `C`：每个视角的实值特征通道数，默认 256；
- `N`：当前 point chunk 中的三维体素数量；
- `G`：每个视角的几何通道数，默认 4。

推荐的 4 个几何通道为：

```text
u / image_width
v / image_height
sin(theta)
cos(theta)
```

也可以扩展为：

```text
u, v, sin(theta), cos(theta), ray_dir_x, ray_dir_y, ray_dir_z, visibility
```

输出为：

```text
fused: [C_out, N]
```

默认 `C_out=256`，可直接作为当前 3D decoder 的体素特征输入。

## 2. 数据流

```mermaid
flowchart TD
    A[20个视角的 latent: V×C×N] --> B[转为 V×N×C]
    G[投影坐标/角度/射线几何: V×G×N] --> C[几何转为 V×N×G]
    B --> D[共享 View Encoder]
    C --> D
    D --> E[每视角四元数特征 qi]
    E --> F[沿视角维度平均: summary A]
    E --> H[第二个共享摘要编码器]
    H --> I[沿视角维度平均: summary B]
    F --> J[逐通道 Hamilton Product]
    I --> J
    J --> K[全局关系 R=A⊗B]
    E --> L[qi⊗A 与 A⊗qi]
    K --> M[共享 Update Head]
    L --> M
    E --> M
    C --> M
    M --> N[每视角更新特征]
    N --> O[Sigmoid Confidence]
    O --> P[非Softmax置信度加权平均]
    P --> Q[最终体素特征 C_out×N]
```

## 3. 每个模块的作用

### 3.1 View Encoder

对每个视角单独编码，但所有视角共享参数：

\[
z_i=\phi(Q_i,G_i)
\]

它把图像特征和投影几何放到同一个可学习表示中。该过程是 `O(V)`，没有视角两两组合。

### 3.2 两个全局摘要

第一路：

\[
A=\frac{1}{V}\sum_i q_i
\]

第二路：

\[
B=\frac{1}{V}\sum_i \psi(q_i)
\]

两路使用不同的共享编码器，避免 `A` 和 `B` 退化为完全相同的统计量。

### 3.3 全局 Hamilton 关系

\[
R=A\otimes_{channel}B
\]

`A` 和 `B` 都是多通道四元数特征。代码对对应的四元数通道逐个进行 Hamilton 乘积，不枚举视角对：

```text
A: [N, Q, 4]
B: [N, Q, 4]
R: [N, Q, 4]
```

如果 `C=256`，当前默认使用 `Q=32` 个内部四元数通道，以降低大体积 point chunk 的激活显存；最终输出仍恢复为 256 个实值通道。需要更强表达能力时可以显式传入 `hidden_quaternions=64`，但显存会明显增加。

### 3.4 View Update Head

对每个视角输入：

```text
qi
qi ⊗ A
A ⊗ qi
R
geometry_i
```

然后通过共享的更新头得到更新后的视角特征。这样每个视角都能看到“所有视角形成的整体关系”，但不需要分别与其余 19 个视角计算。

### 3.5 Confidence Fusion

置信度使用 sigmoid，而不是 softmax：

\[
c_i=\sigma(C(y_i,G_i))
\]

最终：

\[
F_M=\frac{\sum_i c_i y_i}{\sum_i c_i+\epsilon}
\]

因此每个视角的置信度可以独立变小，不会被迫在 20 个视角之间竞争分配总和为 1 的权重。

## 4. 为什么不是 190 次视角对计算？

20 个视角的两两无序组合为：

\[
\binom{20}{2}=190
\]

本模块只计算：

```text
20次共享 View Encoder
2次视角维度汇聚
少量逐通道 Hamilton Product
20次共享 Update Head
```

所以关系建模部分是 `O(V)`，不是 `O(V²)`。对于 256³ 体积，应配合主项目的 `POINT_CHUNK_SIZE` 分块调用。

## 5. 使用示例

```python
import torch

from submodel.quaternion_global_relation import QuaternionGlobalSetMixer

V, C, G, N = 20, 256, 4, 100000
latent = torch.randn(V, C, N, device="cuda")
geometry = torch.randn(V, G, N, device="cuda")

mixer = QuaternionGlobalSetMixer(
    feature_channels=C,
    geometry_channels=G,
    mix_channels=False,  # 大体积实验建议先关闭，速度更快
).cuda()

fused = mixer(latent, geometry)
assert fused.shape == (C, N)
```

## 6. 与当前项目接入位置

当前主模型大致是：

```python
latent = self.encoder.queryfeature(pnts)  # [V, 256, N]
h.append(self.aggregator(latent))         # [256, N]
```

接入时需要让 `queryfeature()` 额外返回与这些点对应的几何编码：

```python
latent, geometry = self.encoder.queryfeature(pnts)
h.append(self.quaternion_mixer(latent, geometry))
```

然后在 `models/model.py` 的初始化中实例化：

```python
from submodel.quaternion_global_relation import QuaternionGlobalSetMixer

self.aggregator = QuaternionGlobalSetMixer(
    feature_channels=256,
    geometry_channels=4,
    mix_channels=False,
).to(device)
```

第一版建议保留原来的 `queryfeature()` 几何计算，只扩展其返回值；不要让新模块重新计算射线投影。

## 7. 可选的跨四元数通道混合

默认 `mix_channels=False`，只做对应四元数通道之间的 Hamilton 乘积，速度和显存开销最低。

如果需要跨通道混合，可以设置：

```python
mix_channels=True
```

这会启用：

\[
y_o=\sum_c W_{o,c}\otimes x_c+b_o
\]

它表达能力更强，但计算量显著增加。建议先使用默认的逐通道版本完成基线和消融实验。

训练命令：
```bash
$env:POINT_CHUNK_SIZE="20000"
conda run --no-capture-output -n deeplearning python -u train.py `
  --name smoke_qglobal `
  --datadir ./dataset/dental/syn_data `
  --datatype dental `
  --train_scale 4 `
  --fusion qglobal `
  --start 0 `
  --end 360 `
  --nviews 20 `
  --angle_sampling uniform `
  --epochs 1 `
  --is_train
  ```

## 8. QuaternionWeightFusor：四元数权重 MLP

该模块位于 `quaternion_weight_fusor.py`，用于替换原始 `adafusor` 的视角权重计算。

每个体素、每个视角的输入为：

```text
当前视角特征 f_i          256维
跨视角均值 mean           256维
跨视角方差 variance       256维
几何信息 [u,v,sinθ,cosθ]    4维
总计                      772维
```

网络结构：

```text
772 real channels
      ↓
Hamilton QConv 1×1: 772 → 256
      ↓
QuaternionReLU
      ↓
Hamilton QConv 1×1: 256 → 256
      ↓
QuaternionReLU
      ↓
Real 1×1 Conv: 256 → 1
      ↓
每个视角的 weight logit
      ↓
沿视角维度 softmax
      ↓
加权融合 256维特征
```

通道换算为：

```text
772 real = 193 quaternion channels
256 real = 64 quaternion channels
```

四元数卷积允许 `193 → 64` 的四元数通道降维；但最终权重输出为 1 个实值，因此最后一层使用普通实值 1×1 卷积。这里使用 1×1 卷积，因为 aggregate 的输入是逐体素/逐视角特征，不应在任意 point 顺序之间做 3×3 空间混合。

### 使用参数

命令行只需要设置：

```powershell
--fusion qweight
```

完整示例：

```powershell
$env:POINT_CHUNK_SIZE="20000"
conda run --no-capture-output -n deeplearning python -u train.py `
  --name dental_qweight `
  --datadir ./dataset/dental/syn_data `
  --datatype dental `
  --train_scale 4 `
  --fusion qweight `
  --start 0 `
  --end 360 `
  --nviews 20 `
  --angle_sampling uniform `
  --epochs 1 `
  --is_train
```

该模式自动使用 `queryfeature()` 返回的 4 个几何通道：

```text
u, v, sin(theta), cos(theta)
```

可用模式对比：

```text
--fusion ada       原始实值 adaptive fusion
--fusion qglobal   四元数全局关系 fusion
--fusion qweight   四元数结构化权重 MLP
--fusion parallel  原始 ada + qglobal 并行
```

并行模式：
```bash
$env:POINT_CHUNK_SIZE="20000"
conda run --no-capture-output -n deeplearning python -u train.py `
  --name smoke_parallel `
  --datadir ./dataset/dental/syn_data `
  --datatype dental `
  --train_scale 4 `
  --fusion parallel `
  --start 0 `
  --end 360 `
  --nviews 20 `
  --angle_sampling uniform `
  --epochs 1 `
  --is_train
  ```
