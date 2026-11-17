# GPU wavelet preprocessing

Install the runtime dependency in the training environment:

```bash
python -m pip install pytorch-wavelets PyWavelets
```

The default transform accepts `[N, 1, H, W]` and returns `[N, 4, H, W]` in
`[LL, LH, HL, HH]` order using one-level `db4` DWT. Change `wavelet` to
`haar`, `db8`, `sym5`, etc. For `level=J`, the output has `1 + 3 * J`
channels, so update `model.encoder.dim_in` accordingly.

训练命令
```bash
python train.py   \
-n=dental_wavelet_db4_chunk20000_5view \
--datadir=./dataset/dental/syn_data \
--datatype=dental \
--train_scale=4 \
--fusion=ada \
--start=0 \
--end=360 \
--nviews=5 \
--angle_sampling=uniform \
--wavelet_transform_module_name=sample \
--is_train \
--epochs=200 \
--mse_lambda_2d=0 \
--gd1_lambda=0 \
--device=cuda
```
这里的**wavelet_transform_module_name=sample**，表示用wavelet_process中的db4，也可以是其它的小波变换等，直接对原始图像进行小波变换，如果是**QWT**，则表示用的是QWT文件夹中的小波变换