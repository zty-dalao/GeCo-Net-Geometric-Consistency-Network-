# Geometry-Aware Attenuation Learning for Sparse-View CBCT Reconstruction
[Zhentao Liu](https://zhentao-liu.github.io/), [Yu Fang](https://yuffish.github.io/), [Changjian Li](https://enigma-li.github.io/), [Han Wu](http://hanwu.website/), [Yuan Liu](https://liuyuan-pal.github.io/), [Dinggang Shen](https://idea.bme.shanghaitech.edu.cn/), and [Zhiming Cui](https://shanghaitech-impact.github.io/)

## [Paper](https://ieeexplore.ieee.org/document/10705334) | [Arxiv](https://arxiv.org/abs/2303.14739) | [Dataset](https://huggingface.co/datasets/Zhentao-Liu/TMI2024_SVCT_dataset) | [Project Page](https://shanghaitech-impact.github.io/Geometry-Aware-Attenuation-Learning-for-Sparse-View-CBCT-Reconstruction/)

This is the official repo of our paper **Geometry-Aware Attenuation Learning for Sparse-View CBCT Reconstruction** in **IEEE TMI 2024**. In this work, we describe a novel encoder-decoder framework for sparse-view CBCT reconstruction which integrates the inherent geometry of CBCT scanning system. It produces high quality CBCT reconstructions with sparse input (20 views or less) in a time-efficient manner, which aims to reduce radiation exposure.

![](./image/CBCT_recon_TMI.png)

[多尺度全局特征、几何调制与视角加权融合的实现及命令](submodel/global_geometry/README.md)

## 调整标准 Decoder 的 ResBlock 深度与隐藏通道

训练和评估都可用 `--res_blk_num` 覆盖配置中的块数，用 `--res_hidden_channels` 设置两层 3×3×3 卷积之间的通道数。仅适用于 `--decoder_arch standard`。省略参数时读取 `model.SRGAN.generator` 的对应配置，未配置隐藏宽度时沿用 `inplanes`（当前为 256）。当前 `conf/train.conf` 配置为 5 块，以下命令显式使用 6 块。

每块的残差分支为 256 → 192 → 256，第一层卷积后接 BN 和 GELU，第二层后接 BN 和 Dropout3d，再加回 256 通道的输入并激活。空间大小不变，Aggregate、交互模块和上采样接口保持不变。6 块的卷积核参数从 21.23 M 减少到 15.93 M。

```bash
POINT_CHUNK_SIZE=8192 python -u train.py \
  --name dental_no_wavelet_5view_gg_film_drop_0_1_all_r6_h192 \
  --datadir ./dataset/dental/syn_data --datatype dental \
  --encoder_arch standard --wavelet_transform_module_name none \
  --decoder_arch standard --res_blk_num 6 --res_hidden_channels 192 \
  --fusion gg_film --dropout 0.1 --dropout_where all \
  --train_scale 4 --start 0 --end 360 --nviews 5 --angle_sampling uniform \
  --epochs 200 --is_train
```

评估和续训时使用与权重匹配的块数和隐藏宽度。旧的 6 块全宽模型使用 `--res_blk_num 6 --res_hidden_channels 256`。独立交互 Decoder 的 `--spatial_hidden_channels` 不控制此处的宽度。

## 在标准 ResBlock 中插入或替换交互模块

保留 `--decoder_arch standard --fusion ada`，用 `--interaction_insert 3 5` 在原始 R3、R5 前插入，或用 `--interaction_replace 1 5` 替换 R1、R5。允许不同位置混用，不传位置时保持原基线。详见[调度规则、共享参数、训练与评估命令](submodel/interaction_block/README.md)。

## 可配置的交互式 Decoder

使用 `--decoder_arch interaction --fusion identity` 可以直接把 Encoder 的逐视角特征送入 Decoder。以 5 视角为例，每个体素保留 5 个 256 维方向观测，另有一个初始为零的 256 维本位特征。每轮先处理方向和射线消息，再更新本位特征与三维邻域。最终输出单通道衰减体。

若要加入全局调制和前置几何门控，将 `identity` 换成 `gg_film`、`gg_channel` 或 `gg_dynamic`。原有 `ada` 会提前合并视角，无法与这个 Decoder 搭配。

| 参数 | 默认值 | 作用 |
|---|---|---|
| `--interaction_blocks` | 2 | 低分辨率交互轮数，每轮均有射线交互 |
| `--spatial_hidden_channels` | 128 | 每轮 3D 残差瓶颈的中间宽度 |
| `--message_channels` | 256 | 方向消息、角度调制和本位注意力的宽度 |
| `--ray_channels` | 256 | 每个视角的射线消息平面通道数 |
| `--ray_side` | 64 | 射线消息平面边长 |
| `--direction_mode` | `graph` | `graph` 用几何边权，`attention` 用带几何偏置的自注意力，`none` 只关闭方向间直接交互 |
| `--block_bn` / `--no-block_bn` | 开启 | 在各交互块和第一级上采样块后加 BatchNorm3d。最终单通道输出不加 BN |

### 5 视角快速验证与训练

在仓库根目录用 PowerShell 运行。冒烟测试使用合成数据。训练与评估示例共用同一组参数，评估前需已有对应的训练权重。

```powershell
conda activate deeplearning
$env:POINT_CHUNK_SIZE = "8192"
python -m submodel.interaction_decoder.smoke --fusion identity --size 64

$common = @(
  "--name", "dental_5v_identity_interaction_bn",
  "--datadir", "./dataset/dental/syn_data", "--datatype", "dental",
  "--encoder_arch", "standard", "--wavelet_transform_module_name", "none",
  "--decoder_arch", "interaction", "--fusion", "identity",
  "--interaction_blocks", "2", "--spatial_hidden_channels", "128",
  "--message_channels", "256", "--ray_channels", "256", "--ray_side", "64",
  "--direction_mode", "graph", "--block_bn", "--train_scale", "4",
  "--nviews", "5", "--start", "0", "--end", "360", "--angle_sampling", "uniform"
)
python -u train.py @common --epochs 100 --is_train
python -u evaluate.py @common --eval_scale 4
```

加载旧版未加块后 BN 的交互式 Decoder 权重时，换用 `--no-block_bn` 并匹配原来的通道数和融合模式。详见[交互式 Decoder 的数据流、形状、测试结果和显存说明](submodel/interaction_decoder/README.md)。

## Updated Feature
- **[2024-10-24]** Debugging. We have provided a `if_intersect` function in `models/render.py` that decides whether X-rays intersect with bbx. No more bugs for no intersection in `ray_AABB` function.
- **[2024-10-21]** We have provided a new `angle2vec` function in `models/render.py` that incorporates both `PrimaryAngle` and `SecondaryAngle`, which are commonly used in real-world CBCT scanning system. You may refer to [DICOM Geometry](https://dicom.innolitics.com/ciods/x-ray-angiographic-image/xa-positioner/00181510) for more details about these two angles. And in our paper (DRR simulation for simulated datasets), we only consider about `PrimaryAngle` (rotation angle in our paper), assuming `SecondaryAngle` is set to zero by default. `SecondaryAngle` could also be applied for [Computed Laminography](https://iopscience.iop.org/article/10.1088/1361-6501/aafcae) (CL) imaging as discussed in issue [#2](https://github.com/ShanghaiTech-IMPACT/Geometry-Aware-Attenuation-Learning-for-Sparse-View-CBCT-Reconstruction/issues/2), just setting `SecondaryAngle` as the oblique alpha angle.

## Setup
First clone this repo. And then set up an environment and install packages. We use single A100 80G GPU card for training. Make sure you have enough resources.

    git clone https://github.com/ShanghaiTech-IMPACT/Geometry-Aware-Attenuation-Learning-for-Sparse-View-CBCT-Reconstruction.git
    cd Geometry-Aware-Attenuation-Learning-for-Sparse-View-CBCT-Reconstruction
    conda create -n CBCTrecon python=3.8
    conda activate CBCTrecon
    pip install torch==2.1.2+cu118 torchvision==0.16.2+cu118 --extra-index-url https://download.pytorch.org/whl/cu118
    pip install -r requirements.txt

## Dataset-Preparation

### Dental Dataset (Simulated)
We provide the preprocessed dental CBCT volumes in the dataset link. 130 cases in total, including 100 cases for training, 10 cases for validation, and 20 cases for testing. You may download them, and then put them in a self-built folder `./dataset/dental/raw_volume`. As for X-ray simulation, please refer to [DRR-Simulation](#DRR-Simulation).

### Spine Dataset (Simulated)
As for the spinal dataset, please refer to [CTSpine1K](https://github.com/MIRACLE-Center/CTSpine1K) for more details. We provide the preprocessed spine CT volumes in the dataset link. 130 cases in total, including 100 cases for training, 10 cases for validation, and 20 cases for testing. You may download them, and then put them in a self-built folder `./dataset/spine/raw_volume`. As for X-ray simulation, please refer to [DRR-Simulation](#DRR-Simulation).
### Walnut Dataset (Real-World)
As for the walnut dataset, please refer to [WalnutScan](https://github.com/cicwi/WalnutReconstructionCodes) for more details. It is a large-scale real-world walnut CBCT scans dataset collected for machine learning purpose. Many thanks to this great work. We provide the preprocessed walnut CBCT volumes, real-world projections, and geometry description files in the dataset link. 42 cases in total, including 32 cases for training, 5 cases for validation, and 5 cases for testing. You may download them, and then put them in a self-built folder `./dataset/walnut`.

The dataset split is set as default in `./data/dataset_split`. All datasets have been uploaded to [Hugging Face](https://huggingface.co/datasets/Zhentao-Liu/TMI2024_SVCT_dataset).

## DRR-Simulation

![](./image/DRR.png)

In our experiments, we apply Digitally Reconstructed Radiography (DRR) technique to simulate 2D X-ray projections of given 3D CBCT/CT volumes from dental/spine dataset. You need to first prepare your datasets as instructed in [Dataset-Preparation](#Dataset-Preparation). Then, run the following command.

    # for dental dataset
    python DRR_simulation.py --start=0 --end=360 --num=360 --sad=500 --sid=700 --datapath=./dataset/dental
    # for spine dataset
    python DRR_simulation.py --start=0 --end=360 --num=360 --sad=1000 --sid=1500 --datapath=./dataset/spine

In this way, you will get a data folder `./dataset/dental/syn_data` or `./dataset/spine/syn_data` that containing synthesized X-ray projections and geometry description files for each scanned object. It will generate 360 projections uniformly spaced within the angle range of [0, 360).

## Train
After preparing the dataset and X-ray simulation, you could run the following command to train your model.

    python train.py -n=<Expname> -D=./dataset/dental/syn_data --datatype=dental --train_scale=4 --fusion=ada --start=0 --end=360 --nviews=20 --angle_sampling=uniform --is_train 

In this way, you would train a model with 20 input views uniformly spaced within [0, 360) on dental dataset. The downsampling rate during training S=4, and it adopts adaptive feature fusing strategy proposed in our paper. Other hyperparameters are set as default. You may modify these hyperparamters to train your own model. The training process may take about 20 hours until convergence.

### 参数解析

|参数|含义|
|----|----|
|-n / --name|实验名称，例如 dental_wavelet_db4|
|-D / --datadir|数据集目录|
|--datatype|数据类型，控制数据划分和体素值截断|
|--train_scale|3D 体数据的训练下采样倍率|
|--fusion|多视角特征融合方式|
|--start|起始扫描角度，单位是度|
|--end|结束扫描角度，单位是度|
|--nviews|每个样本使用多少个投影视角|
|--angle_sampling|视角采样方式|
|--is_train|开启训练模式的开关|
|--dropout|主模型 dropout 概率，0 表示关闭，取值范围 [0, 1)|
|--dropout_where|dropout 插入位置，逗号分隔：encoder,latent,volume,decoder；all 表示全部，none 表示关闭|
|--l2_lambda|显式 L2 正则项权重，0 表示关闭|
|--l2_include_1d|L2 项是否同时惩罚一维参数（偏置、归一化层的 weight）|

未来控制显存的占用，在[models/model.py](E:/workspace/Geometry-Aware-Attenuation-Learning-for-Sparse-View-CBCT-Reconstruction-main/models/model.py) 加入了可调环境变量中POINT_CHUNK_SIZE，默认为**100000**，基一次查询多少点，命令可以更改为如下：
```bash
export POINT_CHUNK_SIZE=20000

python train.py \
  -n=dental_wavelet_db4_chunk20000 \
  -D=./dataset/dental/syn_data \
  --datatype=dental \
  --train_scale=4 \
  --fusion=ada \
  --start=0 \
  --end=360 \
  --nviews=20 \
  --angle_sampling=uniform \
  --is_train
```

这里因为fp32显存占用巨大，所以我们使用了amp混合精度：
| 结构 | 精度 |
| --- | --- |
|encoder                  |AMP / FP16|
|aggregator               |AMP / FP16|
|decoder                  |AMP / FP16|
|GradScaler               |启用|
|世界坐标生成              |FP32|
|射线-平面几何计算          |FP32|
|3D 点投影几何计算          |FP32|
|部分 grid_sample 输入     |与特征 dtype 匹配|
|volume rendering         |FP32|
|loss                     |FP32|

### 正则化（dropout + 显式 L2）

训练脚本新增两个互相独立的正则开关，**默认都关闭**，因此完全不改变原有实验的默认行为。

- `--dropout` + `--dropout_where`：主模型 dropout。

  `--dropout_where` 可以填 `encoder,latent,volume,decoder` 的任意子集（逗号分隔），
  `all` 表示全部，`none` 表示关闭。四个位置的含义：

  |位置|作用对象|
  |----|----|
  |`encoder`|2D 编码器缓存的多尺度特征图（`queryfeature` 实际采样的那些）|
  |`latent`|多视角聚合后的逐点特征 `[C, N]`，默认位置|
  |`volume`|reshape 后送入 3D 解码器的特征体 `[1, C, X/s, Y/s, Z/s]`|
  |`decoder`|3D 解码器残差块内部（`standard` 与 `spade` 两种解码器都支持）|

  `nn.Dropout` / `nn.Dropout3d` 不引入任何参数，所以 `state_dict` 与改动前**完全一致**，
  旧 checkpoint 可以直接加载；评估时 `G_render.eval()` 会自动关闭 dropout，
  因此 `evaluate.py` 不需要额外传这些参数。

- `--l2_lambda`：显式 L2 正则项 `0.5 * sum(w^2)`，作为独立损失项加到 `G_loss` 上，
  并在日志中记录为 `l2_loss`。默认只惩罚二维及以上的参数（跳过偏置与归一化层）；
  加 `--l2_include_1d` 后一并惩罚。

  **取值要小心**：本模型约 27.5M 参数，初始化时 `0.5 * sum(w^2) ≈ 2.8e3`（实测），
  所以 `--l2_lambda=1e-4` 会带来约 `0.28` 的损失项，很可能远超数据损失（3D L1 通常
  在 `1e-2` 量级），直接把权重压塌。合理量级是 **`1e-7 ~ 1e-5`，建议从 `1e-6` 起**。
  开训后看日志里的 `l2_loss` 与 `mse_loss_3d + gd1_loss` 的比例，先控制在 5% 以内。

  它和 Adam 的 `weight_decay` 是两套机制，同时开启会叠加，建议只用其中一种；
  如果只是想要标准的权重衰减，改用 `AdamW(weight_decay=...)` 通常更省事。

```bash
python train.py \
  -n=dental_reg \
  -D=./dataset/dental/syn_data \
  --datatype=dental \
  --train_scale=4 \
  --fusion=ada \
  --start=0 --end=360 --nviews=20 --angle_sampling=uniform \
  --is_train \
  --dropout=0.1 --dropout_where=latent \
  --l2_lambda=1e-6
```

## Evaluate
Once the above training converged, you could run the following command to evaluate your model on test dataset.

    python evaluate.py -n=<Expname> -D=./dataset/dental/syn_data --datatype=dental --train_scale=4 --fusion=ada --start=0 --end=360 --nviews=20 --angle_sampling=uniform --eval_scale=4 --resume_name=200

In this way, it would test the model with 20 input views uniformly spaced within [0, 360) on dental dataset. The downsampling rate during evaluation S=4. Resumed from 200 epoch. You may modify these hyperparameters to evaluate your own model.

Standalone evaluation must use the same projection preprocessing and model construction flags as training. For a checkpoint trained with QWT and dropout, append for example `--wavelet_transform_module_name=QWT --dropout=0.1 --dropout_where=latent`. `G_render.eval()` disables stochastic dropout during evaluation, as expected; the dropout flags reproduce and log the trained model layout rather than enabling random masking at test time.

### Dental val/test inference-time DiffVox refinement

`evaluate.py` can optionally keep the feed-forward dental reconstruction in memory and run 1--5 conservative DiffVox-style voxel updates against the raw sparse projections. This is restricted to `--dataname=val` or `test`; the main network's training gradients are unchanged. One step is one balanced multi-view ray minibatch and one Adam update, not a full pass through all detector pixels.

The same flags are also available on `train.py`. During training, the main network is trained normally; DiffVox is invoked only after the feed-forward reconstructions inside the periodic val/test loops. `--diffvox_interval=10` keeps refinement at epochs 10, 20, ... (and the final epoch), even though the current configuration runs the unrefined test metrics more frequently. DiffVox never contributes gradients to the main network.

The local DiffVox checkout is expected at `../DiffVox`. DiffDRR 0.6.1 and TorchIO must be installed in the same environment without replacing the existing PyTorch build. Example for three refinement steps:

```bash
python evaluate.py \
  -n=<Expname> \
  -D=./dataset/dental/syn_data \
  --datatype=dental --dataname=test \
  --train_scale=4 --eval_scale=4 --fusion=ada \
  --start=0 --end=360 --nviews=20 --angle_sampling=uniform \
  --resume_name=200 \
  --diffvox_steps=3 \
  --diffvox_root=../DiffVox \
  --diffvox_lr=0.0001 \
  --diffvox_rays_per_step=16384 \
  --diffvox_n_points=300 \
  --diffvox_tv_coeff=0.1 \
  --diffvox_init_coeff=0.1
```

The original output remains `volume_predict.nii.gz`. The refinement additionally writes `volume_predict_mu.nii.gz`, `volume_predict_diffvox_mu.nii.gz`, and `volume_predict_diffvox.nii.gz`. Add `--diffvox_save_steps` only when every intermediate attenuation volume is needed.

For periodic refinement while training, append for example:

```bash
python train.py <existing training arguments> --is_train \
  --diffvox_steps=3 \
  --diffvox_interval=10 \
  --diffvox_root=../DiffVox
```

Periodic val/test records include both `psnr_3d_clamp` / `ssim_3d_clamp` and `psnr_3d_diffvox` / `ssim_3d_diffvox`. Intermediate volumes remain in memory unless `--diffvox_save_steps` is passed.

You can also take a quick verification with the pretrained weights. Just find them in the [Hugging Face](https://huggingface.co/datasets/Zhentao-Liu/TMI2024_SVCT_dataset).

## Related Links
- Vector-based CBCT scanning geometry description (source, detector, uvector, vvector) is inspired by [WalnutScan](https://github.com/cicwi/WalnutReconstructionCodes) and [Astra-toolbox](https://github.com/astra-toolbox/astra-toolbox).
- Parts of our code are adapted from [PixelNeRF](https://github.com/sxyu/pixel-nerf) implementation.
- Pioneer NeRF-based framework for CBCT reconstruction: [NAF](https://github.com/Ruyi-Zha/naf_cbct), [SNAF](https://arxiv.org/abs/2211.17048).
- Check the concurrent work [DIF-Net](https://github.com/xmed-lab/DIF-Net) and its improvement [C2RV](https://github.com/xmed-lab/C2RV-CBCT) which also combine feature backprojection and generalization ability to solve sparse-view CBCT reconstruction as we do.
- It is recommended to observe medical data in nii format with [ITK-SNAP](http://www.itksnap.org/pmwiki/pmwiki.php/) or [3D Slicer](https://www.slicer.org/).

Thanks to all these great works.

## Contact
There may be some errors during code cleaning. If you have any questions on our code or our paper, please feel free to contact with the author: liuzht2022@shanghaitech.edu.cn, or raise an issue in this repo. We shall continue to update this repo. TBC.

## Citation
If you find this work is useful for you, please cite our paper.

    @ARTICLE{SVCT,
          author={Liu, Zhentao and Fang, Yu and Li, Changjian and Wu, Han and Liu, Yuan and Shen, Dinggang and Cui, Zhiming},
          journal={IEEE Transactions on Medical Imaging}, 
          title={Geometry-Aware Attenuation Learning for Sparse-View CBCT Reconstruction}, 
          year={2024},
          doi={10.1109/TMI.2024.3473970}
    }
