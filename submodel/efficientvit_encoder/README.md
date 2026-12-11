# EfficientViT-B0：恢复512与原生259两种 Encoder

本目录实现两种可直接用于主模型训练/验证/测试的多尺度 B0 Encoder：

| `--encoder_arch` | 专属配置 | 当前dental输入流程 |
|---|---|---|
| `efficientvit_b0_resize` | `conf/train_efficientvit_b0_resize.conf` | 灰度512² → db4四子带259² → 双线性恢复512² → B0 |
| `efficientvit_b0_native` | `conf/train_efficientvit_b0_native.conf` | 灰度512² → db4四子带259² → B0，不恢复/裁剪 |

推荐先以恢复512方案做精度对照，原生259作为省显存消融。这里的512/259是默认dental数据的示例，
代码按实际H/W计算，也支持奇数、非方形输入。两种模式的默认参数均从头初始化，**不自动下载/加载预训练权重**。

## 思路与流程

保留原项目的“多尺度二维特征 → 几何查询 → 多视角聚合 → 三维Decoder”流程，替换二维Encoder。
B0的原始输出通道为 `[8,16,32,64,128]`，合计248；对C0单独增加1×1实值卷积8→16，
最终形成256通道的查询向量，继续供原聚合器和Decoder使用。

```mermaid
flowchart TD
    A[原始投影 V x 1 x 512 x 512] --> B[主流程 exp normalization]
    B --> C[一级 db4 symmetric DWT]
    C --> D[四子带 V x 4 x 259 x 259]
    D --> E{encoder_arch}
    E -->|efficientvit_b0_resize| F[双线性恢复到原始H/W]
    E -->|efficientvit_b0_native| G[直接保留原生子带]
    F --> H[B0 backbone 五级输出]
    G --> H
    H --> I[C0分支 1x1 Conv 8到16]
    H --> J[C1到C4保持16 32 64 128通道]
    I --> K[按原始探测器几何逐尺度采样]
    J --> K
    K --> L[拼接 每视角每体素256维]
    L --> M[原 Aggregate]
    M --> N[原3D Decoder]
    N --> O[三维重建体]
```

适配层只作用于C0输出分支；B0内部后续stage仍接原始8通道C0，未改动官方backbone结构。
8→16在二维图上计算一次，供后续所有体素查询复用。它是学习到的通道映射，不创造8维独立观测。

## B0架构与输出

```text
四子带输入
  └─ stem：3×3 stride=2 + 1个DSConv残差块       → C0，8通道
       └─ stage1：2个MBConv，首块stride=2       → C1，16通道
            └─ stage2：2个MBConv，首块stride=2  → C2，32通道
                 └─ stage3：下采样MBConv + 2个EfficientViTBlock → C3，64通道
                      └─ stage4：下采样MBConv + 2个EfficientViTBlock → C4，128通道

EfficientViTBlock：LiteMLA全局注意力残差分支 → MBConv局部分支
```

B0参数：widths=`[8,16,32,64,128]`，depths=`[1,2,2,2,2]`，attention dim=16。
全局注意力位于后两个stage，**不是一开始先做全局注意力**。各视角共享一套B0参数，视角在batch维，
其注意力只在同一投影内发生，跨视角仍由Aggregate融合。

下表为C0适配后的输出，省略视角数V：

| 特征 | 通道 | 恢复512 | 原生259 | 相对B0输入的累计stride |
|---|---:|---|---|---:|
| C0（8→16） | 16 | 256×256 | 130×130 | 2 |
| C1 | 16 | 128×128 | 65×65 | 4 |
| C2 | 32 | 64×64 | 33×33 | 8 |
| C3 | 64 | 32×32 | 17×17 | 16 |
| C4 | 128 | 16×16 | 9×9 | 32 |

不能直接拼接不同H/W的整张特征图。对于N个三维点，先从每张图采样，
再拼成 `[V,256,N]`。C4本身只有128通道，最终256来自五级特征。
Encoder总参数为682,824，其中C0适配层144个参数；小波滤波器是固定buffer。

## 几何坐标

原始探测器的H/W、源和探测器位置、u/v基向量、SAD/SID与三维物理空间保持原来的定义。
不能用259²或B0特征图大小替代原始512²探测器尺寸。

1. 用原项目几何将体素M投影为原探测器像素坐标 `(u,v)`。
2. 按DWT滤波支撑中心映射到小波网格；若恢复分辨率，再组合resize的像素中心映射。
3. 除以每级B0累计stride，得到该级特征图上的坐标。
4. 用该级实际H/W归一化，`grid_sample(..., align_corners=True)`双线性采样。

每轴的映射（n=原始长度，m=小波长度，L=实际滤波器长度）：

```text
pad_left = (2*(m-1) - n + L) // 2
o = (L-1)/2 - pad_left

原生模式：
    origin = o
    pitch  = 2
恢复模式（resize align_corners=False）：
    origin = o + m/n - 1
    pitch  = 2*m/n

feature_coordinate = (detector_coordinate - origin) / (pitch * stage_stride)
grid_coordinate = 2*feature_coordinate/(feature_length-1) - 1
```

db4/512²时，小波m=259，o=-2.5。恢复模式的origin=-2.994140625，pitch=1.01171875。
这是网格支撑中心约定；db4不是线性相位小波，不能理解为对所有频率的精确相位补偿。
原始探测器FOV外的查询特征置零。几何聚合器仍收到原探测器的归一化u/v、sinθ、cosθ，
可选depth；投影损失仍比较原始单通道测量，不比较小波子带。

## 配置和参数

两份专属配置均继承 `conf/train.conf`，只选择对应架构。
也可保留默认配置，直接加 `--encoder_arch efficientvit_b0_resize` 或 `--encoder_arch efficientvit_b0_native`。
CLI的显式arch优先于配置文件；不传CLI则保留配置值。

| 参数/配置 | 默认值 | 意义 |
|---|---|---|
| `--encoder_arch` | 从配置读取，默认standard | 选择原Encoder或这两种B0 |
| `-c/--conf` | `conf/train.conf` | 选择配置，推荐用本目录对应的两个预设 |
| `model.efficientvit.wavelet` | db4 | 小波基，滤波长度和坐标偏移从实际滤波器计算；改变后需重新训练/验证 |
| `model.efficientvit.level` | 1 | 当前只支持一级，四子带 |
| `model.efficientvit.mode` | symmetric | 当前只支持这一边界模式的网格映射 |
| `--wavelet_transform_module_name` | sample | B0使用内置DWT；不支持此处选QWT/QUAVE |
| `--encoder_qvariant` | 1 | B0要求为1，不在B0内做ResNet四元数替换 |
| `--encoder_qtail_layers` | 不设置 | B0不使用ResNet层尾QBlock，不能组合 |
| `--encoder_qblocktype` | 3 | 仅用于其他QEncoder，在B0中不生效 |
| `--no-wavelet-input-norm` | 不设置 | 其他QEncoder的子带归一化开关；B0没有额外子带归一化，此参数对B0不生效 |
| `--dropout/--dropout_where` | 0/latent | 沿用主项目；选encoder时在五级输出特征上应用dropout |
| `--no-amp` | 不设置 | 主项目默认CUDA AMP FP16；设置后关闭AMP |
| `POINT_CHUNK_SIZE`环境变量 | 主项目默认100000 | 每次查询的体素点数；建议20000起步 |

B0使用自己的BN和Hardswish/ReLU配置，原ResNet的block、层数、activation、normalization等配置不控制B0。
AMP覆盖Encoder、Aggregate与Decoder；DWT和几何保持FP32，LiteMLA内部按上游实现累加。
本模式要求输入4通道、聚合和Decoder接口256通道。其他fusion通过既有queryfeature接口接入，
本次主模型冒烟测试使用ada，未逐一验证与所有可选子模块的组合。

## 训练命令

在项目根目录，Bash（服务器）示例。恢复512：

```bash
POINT_CHUNK_SIZE=20000 python train.py \
  -c conf/train_efficientvit_b0_resize.conf \
  -n dental_b0_resize_5view \
  -D ./dataset/dental/syn_data --datatype dental \
  --train_scale 4 --fusion ada --start 0 --end 360 \
  --nviews 5 --angle_sampling uniform \
  --wavelet_transform_module_name sample \
  --dropout 0.1 --dropout_where all --epochs 200 --is_train
```

原生259：

```bash
POINT_CHUNK_SIZE=20000 python train.py \
  -c conf/train_efficientvit_b0_native.conf \
  -n dental_b0_native_5view \
  -D ./dataset/dental/syn_data --datatype dental \
  --train_scale 4 --fusion ada --start 0 --end 360 \
  --nviews 5 --angle_sampling uniform \
  --wavelet_transform_module_name sample \
  --dropout 0.1 --dropout_where all --epochs 200 --is_train
```

PowerShell先激活环境、设置分块，再执行单行命令：

```powershell
conda activate deeplearning
$env:POINT_CHUNK_SIZE="20000"
python train.py -c conf/train_efficientvit_b0_resize.conf -n dental_b0_resize_5view -D ./dataset/dental/syn_data --datatype dental --train_scale 4 --fusion ada --start 0 --end 360 --nviews 5 --angle_sampling uniform --dropout 0.1 --dropout_where all --epochs 200 --is_train
```

原生模式替换配置文件为 `conf/train_efficientvit_b0_native.conf`，实验名也单独设置。
更换view数使用 `--nviews 10` 或20，无需修改B0通道。
正式训练仍使用原始256³ GT；上述配置没有降低训练体积分辨率。

## 评估、checkpoint与旧权重

训练和独立评估必须使用同一个B0配置。例如恢复512：

```bash
python evaluate.py \
  -c conf/train_efficientvit_b0_resize.conf \
  -n dental_b0_resize_5view \
  -D ./dataset/dental/syn_data --datatype dental \
  --nviews 5 --start 0 --end 360 --angle_sampling uniform \
  --train_scale 4 --eval_scale 4 --fusion ada --dataname test \
  --dropout 0.1 --dropout_where all
```

默认加载 `train/checkpoints/<name>/ckpt_latest`，也可 `--checkpoint PATH` 指定完整主模型checkpoint。
TensorBoard、训练PSNR/定期SSIM、验证测试指标和推理计时继续使用原项目机制。

恢复同一实验：在原训练命令加 `--resume`。架构/小波设置写入checkpoint既有的
`native_encoder_config`元数据，恢复和评估会校验；该历史字段现在也记录B0配置。
`resize`和`native`不能混用严格resume，即使权重shape相同。

从旧ResNet实验迁移匹配形状的Aggregate/Decoder权重，或从另一种B0模式开始新实验，可追加：

```bash
--init_checkpoint ./train/checkpoints/<旧实验名>/ckpt_latest --init_lr 0.00001
```

这是权重迁移，重置epoch、优化器与调度器；不要与resume组合。
旧ResNet不能直接提供B0卷积权重，新的B0与适配层需要学习。
固定DWT滤波器由当前配置构造，不从迁移源覆盖。

## 冒烟测试与验证结果

```powershell
conda activate deeplearning
python -m unittest submodel.efficientvit_encoder.test_encoder -v
python -m submodel.efficientvit_encoder.smoke --variant both --nviews 5 --steps 2 --volume_size 128 --inference_size 256
```

只测一个模式：`--variant resize` 或 `--variant native`。`both`会启动两个顺序执行的独立进程。
`volume_size`是**测试脚本**中临时重采样GT后的训练体积大小，`inference_size`是测试重建大小；
不改变磁盘数据或正式训练预设。投影始终使用原始512²，Decoder依然保留6个残差块。
烟测投影损失用32条射线以缩短时间，正式训练仍默认1024。

2026-12-12，本地deeplearning/PyTorch2.4.0/RTX4060 Laptop 8GB、AMP开启，结果：

| 模式 | 两次128³训练步及有效参数更新 | 验证/独立evaluate路径 | checkpoint保存/严格恢复 | 256³推理且输出有限 | 训练阶段peak allocated |
|---|---|---|---|---|---:|
| 恢复512 | PASS | PASS | PASS | PASS | 2.406 GiB |
| 原生259 | PASS | PASS | PASS | PASS | 2.096 GiB |

两种模式均验证B0和适配层梯度有限且参数更新，DWT滤波器保持不变；
独立evaluate与trainer测试路径的PSNR/SSIM一致。这里对同一训练样本检查两条评估路径，
不是正式验证集/测试集性能评测，也不是训练收敛或重建质量结论。
显存含trainer训练后的指标计算，与此前单独模块基准的口径不同；不代表256³训练显存。
本地8GB下此前完整256³训练已出现OOM，因此本次用128³验证反向传播，256³验证推理。
服务器上完整256³训练仍需单独确认显存。

单元测试5项通过，覆盖五级shape、256通道查询、非方形网格插值坐标、无效FOV、
输入/Backbone/适配层梯度、配置冲突与模式元数据。
另与本地官方源码做了两种输入尺寸的一致性验证：state_dict严格加载、五级输出、
输入梯度及全部参数梯度均逐元素一致（FP32 CPU，覆盖linear/quadratic注意力分支）。
现有native_wavelet单元测试也通过回归。

冒烟详细日志/JSON/checkpoint在 `tmp/efficientvit_encoder_smoke/`，控制台日志在
`tmp/efficientvit_integrated_smoke.log`；这些是本地测试产物，不需上传服务器。

## 文件与服务器依赖

| 文件 | 用途 |
|---|---|
| `encoder.py` | 两种预处理、五级输出适配与物理坐标查询 |
| `backbone_b0.py` | 自包含的B0计算模块 |
| `config.py` | 训练/评估共用的参数校验 |
| `test_encoder.py` | 单元测试 |
| `smoke.py` | 真实dental主模型冒烟测试 |
| `LICENSE` / `NOTICE` | 上游Apache2.0许可证及来源/修改说明 |

主项目接入位置：`models/model.py`、`util/train_args.py`、`util/evaluate_args.py`、
`conf/train.conf`及两份新配置；复用trainer/evaluate已有的Encoder预处理接口和checkpoint校验。
原standard、qtail、native_wavelet选择保留。

上传服务器时带上本目录、配置及修改过的主项目文件即可，无需复制外部 `E:/workspace/efficientvit`。
依赖沿用现有项目的PyTorch、pytorch-wavelets/PyWavelets及数据/训练依赖；
不新增Triton、ONNX、timm依赖，不再使用临时benchmark中的动态导入/占位类方式。

B0源代码摘自 [mit-han-lab/efficientvit](https://github.com/mit-han-lab/efficientvit)，
commit `de7d7733cc0329f391b33f1f459271562ec27bd5`，见NOTICE与LICENSE。
