# 多尺度全局特征与几何加权融合

通过 `--fusion` 选择一个模式，替换原有 aggregator。默认的 `ada` 和旧模型保持不变。
下文 V 为视角数，N 为每块查询点数，C 为通道数（标准 Encoder 为 256）。

## 计算过程

1. 每次主模型 forward 在点分块循环外读取 `encoder.latent_list`。
   对同一视角的 Conv1 和 Layer1 到 Layer4 分别做空间 GAP，拼接 16、16、32、64、128 个通道。
   得到的 g 为 [V,C]，各视角独立。共享的 MLP 将每个 g 映射到调制参数，隐藏层宽度 128。
2. 对每块查询点，`queryfeature` 返回局部特征 v [V,C,N] 和几何 e [V,5,N]。
   e 按顺序包含归一化 u、v、sinθ、cosθ 和源到体素距离除以源到探测器中心距离（截断至 [0,1]）。
3. 按下表得到 x。调制参数在同一视角的所有点之间共享。

| 选择 | 方式 | x |
|---|---|---|
| `gg_channel` | 1，通道门控 | sigmoid(MLP(g)) ⊙ v |
| `gg_film` | 3，FiLM | (1 + γ(g)) ⊙ v + β(g) |
| `gg_dynamic` | 4，低秩动态投影 | v + B(s(g) ⊙ Av)，A 将 256 维降到 32 维，B 投回 256 维 |

4. 用 5→32→32 的逐点网络编码 e，与 x 拼接后映射到 64 维隐藏向量 h。
   一个分支产生通道门控，得到 f = x ⊙ (1 + tanh(gate(h)))。
   FiLM、动态投影的全局输出层和三种模式的几何门控输出层采用零初始化，残差分支从恒等映射开始。
5. 另一个分支为每个体素的每个视角输出一个标量 score(h)。
   沿 V 维做 FP32 softmax，得到系数 α。最终 F(M) = Σᵢ αᵢ(M) fᵢ(M)，输出 [C,N] 送往原 3D Decoder。
   不计算跨视角均值或方差。|u| 或 |v| 大于 1 的视角权重为零，所有视角越界时该点融合特征为零。

权重由图像和几何共同学习，不是固定的 FDK 权重。各视角共享网络，打分前不直接比较其他视角的特征。
最终标量系数对同一视角的全部通道相同，前面的门控可以逐通道调整。
软加权不能保证跨视角通道语义对齐，也不保证在只有重建监督时学出牙齿分割。

## 命令

从项目根目录运行 PowerShell。冒烟测试无需数据集，使用合成投影和真实主模型。
每条冒烟命令依次运行三个模式，检查输出、反向传播、融合参数更新后的非零梯度。

```powershell
conda activate deeplearning
python -m unittest submodel.global_geometry.test_fusion
python -m submodel.global_geometry.smoke --views 5
python -m submodel.global_geometry.smoke --views 10 --wavelet sample
python -m submodel.global_geometry.smoke --views 20
```

以下为牙科数据训练示例，按需运行其中一条。显存紧张时可以减小查询块。

```powershell
conda activate deeplearning
$env:POINT_CHUNK_SIZE = "20000"
$common = @(
  "--datadir", "./dataset/dental/syn_data", "--datatype", "dental",
  "--encoder_arch", "standard", "--wavelet_transform_module_name", "none",
  "--train_scale", "4", "--start", "0", "--end", "360",
  "--nviews", "5", "--angle_sampling", "uniform", "--epochs", "100", "--is_train"
)
python -u train.py --name dental_5v_gg_film --fusion gg_film @common
python -u train.py --name dental_5v_gg_channel --fusion gg_channel @common
python -u train.py --name dental_5v_gg_dynamic --fusion gg_dynamic @common
```

使用 `evaluate.py` 时传入与训练一致的 `--fusion`、编码器、投影预处理和视角参数。
不同融合方式的权重结构不同，不能直接互换完整 checkpoint。
