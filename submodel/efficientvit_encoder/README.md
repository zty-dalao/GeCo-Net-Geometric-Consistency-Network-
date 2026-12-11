# EfficientViT-B0：三个独立开关

小波、Encoder选择、恢复分辨率已解耦。B0只负责二维编码，
前处理位于独立文件 [projection.py](../wavelet_preprocess/projection.py)。
选择B0不会自动开启小波，也不会决定是否恢复分辨率。

## 三个参数

| 参数 | 取值/用法 | 意义 |
|---|---|---|
| --wavelet_transform_module_name | none / sample / QWT | 复用已有小波参数；none关闭小波，sample为实值DWT，QWT为已有四元数小波 |
| --encoder_arch | efficientvit_b0 / standard / qtail / native_wavelet | 只选择Encoder，B0不再分为两个架构 |
| --wavelet_restore_resolution | 开启；用 --no-wavelet_restore_resolution 关闭 | 小波后是否恢复到原始探测器H/W；默认开启 |

恢复开关也支持连字符拼写 --wavelet-restore-resolution /
--no-wavelet-restore-resolution；它们是同一个参数的别名。
未指定CLI参数时保留配置值。none跳过小波和resize，恢复开关开/关均保持原始尺寸。
原主流程的exp归一化继续由已有expnorm参数控制。

以dental原始512²图像为例：

| 小波选择 | 恢复开关 | B0实际输入 |
|---|---|---|
| none | 开或关 | [V,1,512,512] |
| sample（db4） | 开 | [V,4,512,512] |
| sample（db4） | 关 | [V,4,259,259] |
| QWT | 开 | [V,4,512,512] |
| QWT | 关 | [V,4,256,256] |

QWT使用项目已有的低频四元数实现；其原生尺寸和语义与db4四子带不同。
本次没有重写QWT滤波算法，只将包装器的恢复尺寸操作设为可选，默认保持旧行为。

## 训练命令

在原训练命令中追加以下任意一组即可。三个选择不再互相绑定。

灰度512²直接输入B0：

~~~bash
--encoder_arch efficientvit_b0 \
--wavelet_transform_module_name none \
--no-wavelet_restore_resolution
~~~

小波后恢复512：

~~~bash
--encoder_arch efficientvit_b0 \
--wavelet_transform_module_name sample \
--wavelet_restore_resolution
~~~

小波后保留259：

~~~bash
--encoder_arch efficientvit_b0 \
--wavelet_transform_module_name sample \
--no-wavelet_restore_resolution
~~~

完整服务器Bash示例：

~~~bash
POINT_CHUNK_SIZE=20000 python train.py \
  -n dental_b0_raw_5view \
  -D ./dataset/dental/syn_data --datatype dental \
  --train_scale 4 --fusion ada --start 0 --end 360 \
  --nviews 5 --angle_sampling uniform \
  --encoder_arch efficientvit_b0 \
  --wavelet_transform_module_name none \
  --no-wavelet_restore_resolution \
  --dropout 0.1 --dropout_where all --epochs 200 --is_train
~~~

切换小波实验时改小波与恢复参数，并单独命名实验。
PowerShell先激活deeplearning，再设置 $env:POINT_CHUNK_SIZE="20000"，
随后使用单行python命令。

## 配置与兼容

[conf/train_efficientvit_b0.conf](../../conf/train_efficientvit_b0.conf)只选择B0。
此前两份配置保留为组合预设，其内部都使用同一个efficientvit_b0架构：

- train_efficientvit_b0_resize.conf：B0 + sample + restore=true。
- train_efficientvit_b0_native.conf：B0 + sample + restore=false。

预设中的三个选择均可以由CLI独立覆盖。
旧efficientvit_b0_resize/efficientvit_b0_native架构名仅作为旧命令兼容入口；
解析后统一为B0和独立恢复设置。新命令使用 --encoder_arch efficientvit_b0。

共享小波配置现在位于conf/train.conf，不放在B0专属配置中：

~~~hocon
model.wavelet_transform_module_name = sample
model.projection {
    restore_resolution = true
    wavelet = db4
    level = 1
    mode = symmetric
}
model.encoder.arch = standard
~~~

wavelet/level/mode只用于sample；none不创建DWT滤波器。
当前显式坐标约定支持一级symmetric DWT；四个实值子带为LL/LH/HL/HH。
model.encoder.dim_in自动根据小波选择设置为1或4，无需手动改通道。

standard/qtail也能通过共享前处理接收灰度或原生尺寸小波图，
新路径使用显式坐标映射。默认standard+sample+恢复尺寸保留旧采样行为和权重键。
历史native_wavelet是另一套取消layer2下采样的ResNet专属预设，
仍要求sample且不恢复尺寸，不能当作通用Encoder。

## 架构与通道

~~~text
原始投影
  ↓ 小波参数：none / sample / QWT
灰度1通道 或 小波4通道
  ↓ 独立恢复开关：恢复原图H/W / 保留原生尺寸
  ↓ 独立Encoder选择
EfficientViT-B0五级输出
  ↓ C0支路1×1卷积8→16，其他支路保持16/32/64/128
分别按原探测器几何采样
  ↓ 拼接
[V,256,N] → 原Aggregate → 原3D Decoder
~~~

B0保持官方widths=[8,16,32,64,128]、depths=[1,2,2,2,2]、attention dim=16。
后两个stage使用LiteMLA，视角在batch维共享参数；跨视角仍由Aggregate融合。

| 特征 | 适配后通道 | 输入512² | 输入259² | 累计stride |
|---|---:|---|---|---:|
| C0（8→16） | 16 | 256² | 130² | 2 |
| C1 | 16 | 128² | 65² | 4 |
| C2 | 32 | 64² | 33² | 8 |
| C3 | 64 | 32² | 17² | 16 |
| C4 | 128 | 16² | 9² | 32 |

灰度输入直接使用1通道卷积，不复制成4通道。最终256维来自五级采样特征，
不是只使用最后128通道。C0适配层有144个参数，在二维图上一次计算后复用。

B0没有额外的四元数卷积或子带归一化，encoder_qvariant要求为1。
旧ResNet层数、QBlock类型与激活配置不控制B0。
dropout、AMP、Aggregate和Decoder参数沿用主项目。

## 几何与数据流

前处理返回“处理后的图像 + 像素网格元数据”，由主模型传给Encoder。
原始探测器H/W、源和探测器位置、u/v基向量、SAD/SID不变。

~~~text
灰度：origin=0，pitch=1
DWT：origin=(L-1)/2-pad_left，pitch=2
     pad_left=(2*(M-1)-N+L)//2
QWT：现有原生半尺度网格origin=0.5，pitch=2

若恢复尺寸（align_corners=False）：
    origin' = origin + pitch*(M/N-1)/2
    pitch'  = pitch*M/N

feature_coordinate = (detector_coordinate-origin)/(pitch*stage_stride)
grid_coordinate = 2*feature_coordinate/(feature_length-1)-1
~~~

逐尺度使用实际H/W和grid_sample(align_corners=True)。
FOV外特征置零，几何聚合器仍收到原始探测器坐标。
db4滤波支撑中心不是对所有频率的精确相位补偿。
DWT和几何保持FP32，CNN由主模型AMP控制；投影损失仍比较原测量图像。

## 评估与checkpoint

evaluate.py接受同样三个参数，必须和训练设置一致。例如灰度B0：

~~~bash
python evaluate.py -n dental_b0_raw_5view \
  -D ./dataset/dental/syn_data --datatype dental --dataname test \
  --nviews 5 --train_scale 4 --eval_scale 4 --fusion ada \
  --encoder_arch efficientvit_b0 --wavelet_transform_module_name none \
  --no-wavelet_restore_resolution --dropout 0.1 --dropout_where all
~~~

默认加载train/checkpoints/<name>/ckpt_latest，也可以 --checkpoint PATH。
TensorBoard、训练PSNR/定期SSIM、验证测试指标和推理计时继续使用原机制。

同一实验继续训练用 --resume。预处理、输入通道与网格约定记录在checkpoint的
native_encoder_config历史字段，恢复和评估会校验。
本次移动了固定滤波器的权重键并更新元数据版本，旧耦合版B0checkpoint请用
--init_checkpoint PATH迁移匹配权重，不直接严格resume。
灰度/小波间迁移时第一层通道数不同，该层会跳过；其他匹配层可迁移。
固定DWT滤波器由新配置构造，不从迁移源覆盖。

## 测试与结果

~~~powershell
conda activate deeplearning
python -m unittest submodel.efficientvit_encoder.test_encoder submodel.native_wavelet_encoder.test_native -v
python -m submodel.efficientvit_encoder.smoke --variant all --steps 2 --volume_size 128 --inference_size 256
~~~

all顺序启动raw/resize/native三个独立进程，也可单独指定这三个值。
both保留为两个DWT模式，QWT另有qwt_resize与qwt_native。
烟测仍输入5张原始512²投影；只在测试脚本中临时将训练GT重采样为128³以适应8GB显卡。
正式训练配置没有降低GT分辨率；烟测投影损失32射线，正式训练默认1024。
256³只检查推理，不能视为256³完整训练已通过。

2026-12-12，deeplearning / PyTorch2.4 / RTX4060 Laptop 8GB、AMP开启：

| 输入路径 | 两次128³训练更新 | 评估路径一致 | checkpoint保存/恢复 | 256³推理 |
|---|---|---|---|---|
| none：灰度512² | PASS | PASS | PASS | PASS |
| sample：恢复512² | PASS | PASS | PASS | PASS |
| sample：原生259² | PASS | PASS | PASS | PASS |
| QWT：恢复512² | PASS | PASS | PASS | PASS |
| QWT：原生256² | PASS | PASS | PASS | PASS |

梯度有限，B0与适配层均实际更新，DWT滤波器保持不变。
16项单元/回归测试通过，包含所有参数组合、灰度恒等、非方形几何、梯度、
standard新输入路径、旧默认行为、现有QWT恢复结果一致性与原native_wavelet回归。
这些短时随机初始化测试验证代码，不代表收敛或图像质量。

结果JSON位于tmp/efficientvit_encoder_smoke/*_latest.json，
三条主要路径日志为tmp/efficientvit_decoupled_smoke.log，
QWT另有tmp/efficientvit_qwt_{resize,native}_smoke.log。

## 文件与服务器

- encoder.py：纯B0五级特征与查询，不实现DWT/QWT/resize。
- backbone_b0.py：自包含官方B0计算模块。
- ../wavelet_preprocess/projection.py：独立前处理。
- ../wavelet_preprocess/geometry.py：共享坐标映射。
- ../wavelet_preprocess/args.py：三个参数的统一解析。
- config.py、test_encoder.py、smoke.py：校验与测试。
- LICENSE / NOTICE：上游许可证和修改说明。

上传主项目和上述子目录即可，无需外部E盘efficientvit仓库。
不新增ONNX、Triton或timm依赖。
B0来自 [mit-han-lab/efficientvit](https://github.com/mit-han-lab/efficientvit)，
commit de7d7733cc0329f391b33f1f459271562ec27bd5。
