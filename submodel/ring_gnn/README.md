# 几何条件环状 GNN 聚合

针对每个三维查询点 M，Encoder 先从 V 张投影分别采样一个 256 维向量。
本模块把它们作为 V 个顶点，按照真实放射源角度排序并首尾相连，形成圆环。
它替换原 `ada` 融合器；主模型的 2D Encoder、投影坐标计算和 3D Decoder
保持原来的接口。5、10、20 view 使用同一组参数；输入 view 的排列不影响输出。

每个顶点同时读取：该视角采样向量、该张投影的一次性全图摘要、
该查询点的归一化探测器坐标、sin/cos 角度及归一化射线深度。
全图摘要由 Encoder 最深特征图的全局均值和 2×2 网格池化得到，
每张图只计算一次，在所有体素块间复用。它保留粗略布局，不保证识别组织身份。

每条有向环边使用 `sin/cos(θj−θi)`、两条源→M单位射线的点积、
两个视角各自的深度共5个几何值。可学习的 MLP 根据源/目标顶点特征
和这些已知几何生成消息及 sigmoid 消息门控。每层只接收左右两个邻居；
另有所有顶点的均值摘要，让10/20视角也能以 O(V) 获取全局信息。
默认两层。最后由更新后的顶点预测该体素的视角 softmax 权重，
加权融合原始采样向量和可学习修正，输出仍是 `[256, P]`。
探测器范围外的视角不参与融合；若全部无效，返回零特征。

这里的边几何是确定量，消息和门控是可学习量。模型学习多视角特征
可靠性，不能保证从单条 X 射线积分中精确分离重叠组织。

## 参数

| 参数 | 默认 | 含义 |
| --- | ---: | --- |
| `--fusion ring_gnn` | `ada` | 使用环状 GNN 替代原视角聚合器 |
| `--ring_hidden_channels` | 64 | 顶点/消息的隐藏通道数 |
| `--ring_layers` | 2 | 环状消息传递层数；5视角两层可达所有顶点 |
| `POINT_CHUNK_SIZE` | 100000 | 主模型每次查询的体素数，属于环境变量；实际训练建议从较小值开始 |

小波、Encoder 和恢复分辨率仍由已有参数分别控制。训练示例：

```bash
POINT_CHUNK_SIZE=2000 python train.py \
  -n=dental_ring_gnn_5view -D=./dataset/dental/syn_data \
  --datatype=dental --train_scale=4 --fusion=ring_gnn \
  --ring_hidden_channels=64 --ring_layers=2 \
  --start=0 --end=360 --nviews=5 --angle_sampling=uniform --is_train \
  --wavelet_transform_module_name=none
```

将 `--nviews` 改成10或20即可测试对应视角数。若要用现有小波，
把 `--wavelet_transform_module_name` 改为 `sample`，并按需要设置
`--wavelet_restore_resolution`；无需改变本模块。
若选用此前的 `--encoder_arch=detail_downsample`，环状 GNN 与已修正的
逐尺度投影采样可以同时使用；本模块自身不修正旧 Encoder 的采样坐标。

## 验证范围

`python -m unittest submodel.ring_gnn.test_fusion` 检查5/10/20视角的
形状、梯度和输入排列不变性。`python -m submodel.ring_gnn.smoke --views 5`
（也可用10、20）检查主模型 Encoder→GNN→Decoder→反向传播。
在本机 `deeplearning` 环境中，三种视角数的缩小体积冒烟测试均通过，
32³输出的 PyTorch 峰值 allocated 分别约271、323、424 MiB。
额外测试了5视角 `sample` 小波与 `detail_downsample` Encoder 的组合，
同样完成主模型前向和反向。
这些数不代表真实512²投影与256³重建的训练显存或速度。
