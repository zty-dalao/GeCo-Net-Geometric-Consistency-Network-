# 原生小波 Encoder：保留 259²，不上采样

本目录独立实现原生分辨率方案，原 `wavelet_preprocess` 和默认 Encoder 不变。
通过 `-c conf/train_wavelet_native.conf` 选择；该配置继承 `train.conf`，保留其他训练默认值。

## 思路与结构

512² 投影经单层 db4、symmetric DWT 后得到四个 259² 子带，直接送入 Encoder。
没有插值恢复512²、没有裁到256²、没有额外的259→256卷积。取消原 layer2 首块的两倍下采样，
其16→32通道投影 shortcut 保留，但主分支与 shortcut 的 stride 都改成1。

```mermaid
flowchart TD
    A[原始探测器投影 V×1×512×512] --> B[单层 db4 symmetric DWT]
    B --> C[LL LH HL HH: V×4×259×259]
    C --> D[原 stem: 16通道 259²]
    D --> E[layer1: 3块 16通道 259²]
    E --> F[layer2: 4块 stride=1 32通道 259²]
    F --> G[layer3: 6块 首块stride=2 64通道 130²]
    G --> H[layer4: 3块 首块stride=2 128通道 65²]
    D --> Q[按原探测器几何逐尺度查询]
    E --> Q
    F --> Q
    G --> Q
    H --> Q
    Q --> I[拼接得到每视角每体素256维特征]
    I --> J[现有 Aggregate]
    J --> K[现有3D Decoder和可选冻结码本支路]
```

259²来自 `floor((512+8-1)/2)`。网络支持奇数、非方形输入，不硬编码259；上表为当前512²数据。
二维65²与三维64³查询网格相互独立，不需要尺寸相等。

## 专属配置与参数

`conf/train_wavelet_native.conf`：

```hocon
include required("train.conf")
model.encoder.arch = native_wavelet
model.native_wavelet {
    wavelet = db4
    level = 1
    mode = symmetric
    stage_strides = [1, 1, 2, 2]
}
```

| 项目 | 意义 |
|---|---|
| `-c conf/train_wavelet_native.conf` | 读取本方案配置；默认 `train.conf` 仍用原流程 |
| `model.encoder.arch=native_wavelet` | 选择本目录的 Encoder；命令行不指定 arch 时保留配置值 |
| `wavelet=db4` | 小波基；长度和偏移从实际滤波器推导，不能只改一个硬编码偏移 |
| `level=1` | 当前实现只支持单层，得到4通道 |
| `mode=symmetric` | 当前只支持这一边界模式的显式网格映射 |
| `stage_strides=[1,1,2,2]` | layer1–4首块stride；默认只取消layer2下采样 |
| `--wavelet_transform_module_name=sample` | 原生 DWT 路线；此配置不支持QWT/QUAVE模式 |
| `--encoder_qvariant=1` | 默认原实值卷积；也支持现有2–5四元数实验变体 |
| `--encoder_qblocktype=1/2/3` | 沿用既有QConv替换规则，variant=1时不做四元数替换 |
| `--encoder_arch=standard` | 显式覆盖配置，回到原先恢复图像尺寸的路径 |

要求 `dim_in=4`、`num_layers=4`、`BasicBlock`、`use_first_pool=false`。
本版不叠加 qtail Encoder；qvariant可独立使用。其他 fusion、SPADE、冻结VQ分支保留现有接口。
同一实验恢复时必须保持小波、stage_strides和Encoder选项一致。

## 几何坐标处理

真实扫描参数一律保留：原图H/W、源和探测器位置、像素u/v基向量、SAD/SID、角度、3D物理空间。
`preprocess_projections()` 在DWT前记住原始H/W；不允许用259²假冒原512²探测器。

用原始几何将空间点投影为原始像素坐标 `(u,v)`。每轴DWT网格按滤波支持中心定义：

```text
total_pad = 2*(coefficient_length - 1) - input_length + filter_length
pad_left  = total_pad // 2
origin    = (filter_length - 1)/2 - pad_left
原始像素位置 = origin + 2 * 小波系数索引
```

512、db4、259的 `pad_left=6`，`origin=-2.5`。对每张特征图分别合成坐标转换：

```text
u_feature = (u - origin_x) / (2 * cumulative_stride)
v_feature = (v - origin_y) / (2 * cumulative_stride)
grid_x = 2*u_feature/(feature_width-1) - 1
grid_y = 2*v_feature/(feature_height-1) - 1
```

五张特征图相对小波输入的累计stride为 `[1,1,1,2,4]`，各自使用实际H/W和 `align_corners=True`。
不再把原先一个归一化grid原样复用到所有尺度。
这些是合成的一次坐标变换，不执行图像平移或重新插值恢复；查询本身仍采用双线性 `grid_sample`。
db4不是线性相位滤波器，支持中心约定不是对所有频率的精确相位补偿。

几何聚合器收到的u/v依然是**原探测器**的归一化坐标（端点分母W-1、H-1），不会把259²的padding当成额外视野。
落在原始探测器范围外的点，其查询特征被置零，即便小波padding在该处仍有数值。
原投影损失仍然比较512²测量，不能拿四通道小波系数替代实际投影测量。

## 训练命令

在项目根目录运行，Bash示例：

```bash
POINT_CHUNK_SIZE=20000 python train.py \
  -c conf/train_wavelet_native.conf \
  -n dental_native_wavelet_5view \
  -D ./dataset/dental/syn_data --datatype dental \
  --train_scale 4 --fusion ada --start 0 --end 360 \
  --nviews 5 --angle_sampling uniform --wavelet_transform_module_name sample \
  --dropout 0.1 --dropout_where all --epochs 200 --is_train
```

PowerShell中先 `$env:POINT_CHUNK_SIZE="20000"`，再用
`conda run --no-capture-output -n deeplearning python -u train.py ...`；多行续行用反引号。

从已训练的原主模型微调，在上述命令追加：

```bash
--init_checkpoint ./train/checkpoints/dental_wavelet_db4_chunk20000_5view_dropout_0_1_dropout_where_all/ckpt_latest \
--init_lr 0.00001
```

原卷积和BN权重尺寸不变，可以迁移；额外缺失的 `encoder.native_dwt.*` 是固定滤波器buffer。
stride、采样坐标和特征分布改变，所以迁移后需要微调，不保证原指标原样保持。
权重迁移不会覆盖本次配置选择的固定 `native_dwt` 滤波器。
新实验用新名称，不覆盖旧实验；不要将旧结构用 `--resume` 强行恢复到新结构。
新结构自身断点恢复使用相同 `-c`、结构参数与 `--resume`，恢复时检查native配置，防止stride静默改变。

若继续使用 `.npy` 冻结码本和GT teacher，可再追加：

```bash
--vq_fusion --vq_gt_align \
--vq_codebook_path runs/dental_vq_fixed/codebook_best.npy \
--vq_encoder_checkpoint runs/dental_vq_fixed/ckpt_best.pt
```

码本/GT Encoder保持冻结，3D特征维数和teacher对齐尺寸不受259²影响。
TensorBoard仍写入 `train/logs/<实验名>/tensorboard`，原训练指标记录方式保持不变。

## 验证与测试

```bash
python evaluate.py -c conf/train_wavelet_native.conf -n dental_native_wavelet_5view \
  --nviews 5 --fusion ada \
  --checkpoint ./train/checkpoints/dental_native_wavelet_5view/ckpt_latest
```

如果训练时使用了QConv、SPADE或VQ分支，评估时同时传入相同结构参数；teacher在eval不运行。
训练、验证、测试和可视化均调用相同原生小波预处理；独立evaluate入口也已接入。

```bash
conda run --no-capture-output -n deeplearning python -m unittest submodel.native_wavelet_encoder.test_native -v
conda run --no-capture-output -n deeplearning python -u -m submodel.native_wavelet_encoder.smoke
conda run --no-capture-output -n deeplearning python -u -m submodel.native_wavelet_encoder.smoke --vq_checkpoint runs/server_ready_b2/ckpt_best.pt
```

单元检查覆盖原生DWT系数未插值、实际五尺度尺寸、主支/shortcut同步stride、原探测器投影往返、
五尺度坐标坡度图采样、边界延拓视野掩码、奇数非方形输入、QConv反向、旧权重名称兼容和配置选择。
smoke 使用真实dental的原始512²投影，默认5view，做两次训练更新、SSIM、测试推理及checkpoint保存恢复。
默认只把3D GT/输出缩到128³以适应本地8GB卡；传 `--volume_size 256` 可检查完整尺寸，但需要足够显存。
缩小3D尺寸的测试不能代表完整256³训练的显存或长期收敛效果。
结果JSON、日志和checkpoint位于 `tmp/native_wavelet_smoke`。

### 本地验证记录

在 `deeplearning` 环境、RTX 4060 Laptop 8GB、AMP开启、`POINT_CHUNK_SIZE=20000` 下：

| 真实dental检查 | 2D投影 | 3D输出 | 训练更新 | 结果 | PyTorch峰值allocated |
|---|---|---|---|---|---|
| 原生小波，无码本 | 5×512² | 128³ | 2 | 通过 | 约3.46 GiB |
| 原生小波＋冻结码本＋GT对齐 | 5×512² | 128³ | 2 | 通过 | 约3.49 GiB |

两组均验证了259/259/259/130/65实际特征尺寸、有限损失、SSIM、独立evaluate入口、
checkpoint保存及恢复。带码本组还逐项确认冻结码本和teacher状态完全不变。
上述allocated不包含完整的桌面占用/驱动占用，也不代表完整256³训练占用。
新模块、原VQ-AE及冻结码本接入的29项单元/回归检查通过；包括原主干权重匹配及固定滤波器不被迁移权重覆盖。
