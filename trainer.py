import os.path
import torch.utils.data
from models.render import *
from util.util_func import *
from tools.diffvox_refine import refine_volume_with_diffvox
import datetime
import time
import json
import warnings
from models.loss import *
TENSORBOARD_IMPORT_ERROR = None
try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError as exc:
    SummaryWriter = None
    TENSORBOARD_IMPORT_ERROR = str(exc)

'''引入小波变换模块'''
from submodel.wavelet_preprocess.wavelet_process import real_value_wavelet_transformer 
from submodel.QWT.quave_to_real import QUAVEToRealChannels


class trainer():
    def __init__(self, G_render, train_data_loader, val_data_loader, test_data_loader, visual_data_loader, args,
                 conf, device=None):
        self.G_render = G_render
        self.args = args
        self.conf = conf
        self.device = device
        self.quave_to_real = None
        if args.wavelet_transform_module_name == 'QWT' and not hasattr(G_render, 'preprocess_projections'):
            self.quave_to_real = QUAVEToRealChannels(device=device)

        '''这里添加了AMP（自动混合精度）的初始化'''
        self.amp_enabled = str(device).startswith('cuda') and not args.no_amp
        self.scaler = torch.amp.GradScaler('cuda', enabled=self.amp_enabled)

        # dataloader
        self.train_data_loader = train_data_loader
        self.val_data_loader = val_data_loader
        self.test_data_loader = test_data_loader
        self.visual_data_loader = visual_data_loader

        # interval
        self.vis_interval = conf.get_int('train.print.vis_interval')    # 每隔多少 epoch 做一次可视化
        self.save_interval = conf.get_int('train.print.save_interval')  # 每隔多少 epoch 存一次历史 checkpoint
        self.val_interval = conf.get_int('train.print.val_interval')    # 每隔多少 epoch 验证一次
        self.test_interval = conf.get_int('train.print.test_interval')  # 每隔多少 epoch 测试一次
        self.train_ssim_interval = conf.get_int('train.print.train_ssim_interval')
        if self.train_ssim_interval < 1:
            raise ValueError('train_ssim_interval must be a positive integer')

        # loss lambda
        self.mse_lambda_2d = conf.get_float('train.G_loss.mse_lambda_2d')
        self.mse_lambda_3d = conf.get_float('train.G_loss.mse_lambda_3d')
        self.gd1_lambda = conf.get_float('train.G_loss.gd1_lambda')

        # 显式 L2 正则项权重：0 表示关闭（默认）。
        self.l2_lambda = conf.get_float('train.G_loss.l2_lambda')
        self.l2_include_1d = conf.get_bool('train.G_loss.l2_include_1d')

        # epoch
        self.is_train = args.is_train
        self.num_epochs = args.epochs
        self.resume_name = args.resume_name  # specify the resume epoch
        if not self.is_train:
            self.num_epochs = self.num_epochs + 1

        # render 
        self.ray_batch_size = conf.get_int('render.ray_batch_size') # 训练时 2D 损失随机采样的射线数
        self.factor = conf.get_float('render.factor')               # 体渲染采样步长 = volume_spacing * factor
        self.chunksize = conf.get_int('render.chunksize')           # composite 中每块并行处理的射线数（显存控制）
        
        # others
        self.expnorm = args.expnorm
        # We highly recommend to use expnorm, which results in similar projection intensity range between (0, 1].
        # It is beneficial for encoder to extract features, which usually leads to better performance and faster convergence.
        # 布尔开关，决定是否把投影从"衰减线积分域"用 exp(-img/divide) 转换到"(0,1] 透射率域"再喂给编码器/算损失；默认开启，且开启时训练效果更好（传 --expnorm 反而关闭，一般不建议）
        # 根据 args.datatype 设置体积截断范围和投影归一化除数：
        if args.datatype == 'dental':
            self.clamp_min = conf.get_float('data.dental.clamp_min')    # 对 GT/预测体素做 μ 值截断，用于损失计算和指标
            self.clamp_max = conf.get_float('data.dental.clamp_max')    # 对 GT/预测体素做 μ 值截断，用于损失计算和指标
            self.divide = 1                                             # 投影归一化时 exp(-img / divide)，spine 因为衰减系数数值不同所以除以 10
        if args.datatype == 'spine':
            self.clamp_min = conf.get_float('data.spine.clamp_min')
            self.clamp_max = conf.get_float('data.spine.clamp_max')
            self.divide = 10
        if args.datatype == 'Walnuts':
            self.clamp_min = conf.get_float('data.Walnuts.clamp_min')
            self.clamp_max = conf.get_float('data.Walnuts.clamp_max')
            self.divide = 1
            
        # logs
        self.logs_path = os.path.join(args.logs_path, args.name)
        os.makedirs(self.logs_path, exist_ok=True)
        self.visual_path = os.path.join(args.visual_path, args.name)
        os.makedirs(self.visual_path, exist_ok=True)
        self.checkpoints_path = os.path.join(args.checkpoints_path, args.name)
        os.makedirs(self.checkpoints_path, exist_ok=True)
        self.tensorboard_path = os.path.join(self.logs_path, 'tensorboard')
        self.writer = (SummaryWriter(self.tensorboard_path, flush_secs=10)
                       if SummaryWriter is not None else None)
        if self.writer is not None:
            print('TensorBoard logdir:', os.path.abspath(self.tensorboard_path))
            print(f'TensorBoard: train PSNR per batch/epoch; train SSIM every '
                  f'{self.train_ssim_interval} epoch(s), including epoch 0')
        else:
            warnings.warn('TensorBoard logging disabled: ' + str(TENSORBOARD_IMPORT_ERROR) +
                          '. Install in this Python environment: python -m pip install tensorboard',
                          RuntimeWarning)
        print('AMP:', 'enabled (float16 autocast + GradScaler)' if self.amp_enabled else 'disabled')

        # 旧实验迁移到新增码本结构：只载入名称/形状匹配的原层，不恢复旧优化器。
        init_checkpoint = getattr(args, 'init_checkpoint', None)
        if init_checkpoint:
            from submodel.vqae_fusion.weights import load_matching_main_weights
            report = load_matching_main_weights(self.G_render, init_checkpoint)
            with open(os.path.join(self.logs_path, 'init_weights_report.json'), 'w', encoding='utf-8') as stream:
                json.dump(report, stream, ensure_ascii=False, indent=2)

        # lr scheduler & optimizer
        init_lr = conf.get_float('lr_sche.init_lr')
        step_size = conf.get_float('lr_sche.step_size') # 每 50 个 epoch 衰减一次
        gamma = conf.get_float('lr_sche.gamma')         # 每次衰减为原来的 0.5
        self.G_optim = torch.optim.Adam(
            (p for p in self.G_render.parameters() if p.requires_grad), lr=init_lr)
        self.G_lr_scheduler = torch.optim.lr_scheduler.StepLR(self.G_optim, step_size=step_size,
                                                              gamma=gamma)  # StepLR，它是"按调用 step() 的次数"来衰减的。在 start() 里每个 epoch 结束调用一次 self.G_lr_scheduler.step()

        # loss
        self.mse_loss = torch.nn.L1Loss(reduction='mean')

        # load weights & optimizer & iterator
        self.begin_epochs = 0
        os.makedirs("%s/ckpt_history" % (self.checkpoints_path,), exist_ok=True)
        self.latest_model_path = "%s/ckpt_latest" % (self.checkpoints_path,)        # 永远覆盖写"最新"权重
        self.history_model_path = "%s/ckpt_history/ckpt_" % (self.checkpoints_path,)# 按 epoch 归档的历史权重
        if args.resume: 
            self.load_ckpt(self.resume_name)    # 断电加载

    def amp_context(self):
        # encoder / aggregator / decoder 使用 AMP；几何坐标和部分 volume rendering 保持 FP32。
        return torch.autocast(device_type='cuda', dtype=torch.float16, enabled=self.amp_enabled)

    def preprocess_projections(self, images):
        if hasattr(self.G_render, 'preprocess_projections'):
            return self.G_render.preprocess_projections(images)
        # Native/B0 encoders record original detector H/W BEFORE producing subbands.
        if hasattr(self.G_render.encoder, 'preprocess_projections'):
            return self.G_render.encoder.preprocess_projections(images)
        if self.args.wavelet_transform_module_name == 'none':
            return images
        if self.args.wavelet_transform_module_name == 'QWT':
            return self.quave_to_real(images)
        return real_value_wavelet_transformer(images)

    def l2_penalty(self):
        """显式 L2 正则项 0.5 * sum(w^2)，具体实现见 models/loss.py。

        默认跳过一维参数（偏置、归一化层的 weight/scale）；
        传 --l2_include_1d 可以把它们也算进去。
        """
        return l2_regularization(
            self.G_render, include_1d=self.l2_include_1d, device=self.device
        )

        
    def save_ckpt(self, epoch):
        data = {
            'iter': epoch + 1,
            'G_render': self.G_render.state_dict(),
            'G_optim': self.G_optim.state_dict(),
            'G_lr_scheduler': self.G_lr_scheduler.state_dict(),
            'scaler': self.scaler.state_dict(),
            'vq_fusion_config': getattr(self.G_render, 'vq_config', {}),
            'native_encoder_config': getattr(self.G_render, 'native_encoder_config', {}),
        }
        torch.save(data, self.latest_model_path)
        if (epoch % self.save_interval == 0) or epoch == self.num_epochs - 1:
            torch.save(data, self.history_model_path + str(epoch))

    def load_ckpt(self, resume_name=None):
        data = None
        if resume_name is None:
            if os.path.exists(self.latest_model_path):
                data = torch.load(self.latest_model_path, map_location=self.device, weights_only=False)
        else:
            if os.path.exists(os.path.join(self.history_model_path, resume_name)):
                data = torch.load(os.path.join(self.history_model_path, resume_name), map_location=self.device, weights_only=False)
        if data is None:
            raise FileNotFoundError('Resume checkpoint not found; use --init_checkpoint PATH for old-model weight transfer')
        if data is not None:
            if data.get('native_encoder_config', {}) != getattr(self.G_render, 'native_encoder_config', {}):
                raise ValueError('Encoder preprocessing configuration differs; resume with the same -c config, '
                                 'or use --init_checkpoint to start a new fine-tuning experiment')
            current_vq = getattr(self.G_render, 'vq_config', {})
            saved_vq = data.get('vq_fusion_config', {})
            for key in ('enabled', 'after_block', 'residual_scale', 'gt_align', 'align_weight'):
                if current_vq.get('enabled', False) or saved_vq.get('enabled', False):
                    if current_vq.get(key) != saved_vq.get(key):
                        raise ValueError(f'Resume VQ setting differs: {key}; use identical arguments '
                                         'or --init_checkpoint for a new experiment')
            if 'G_render' not in data:
                raise ValueError('Resume requires a full main-model checkpoint containing G_render')
            self.G_render.load_state_dict(data['G_render'], strict=True)
            if 'iter' in data: self.begin_epochs = data['iter']
            if 'G_optim' in data: self.G_optim.load_state_dict(data['G_optim'])
            if 'G_lr_scheduler' in data: self.G_lr_scheduler.load_state_dict(data['G_lr_scheduler'])
            if 'scaler' in data: self.scaler.load_state_dict(data['scaler'])

    def train_step(self, data, compute_ssim=False):
        device = self.device
        # data loading
        src_images = data["images"].to(device=device).squeeze(0)    # 从 DataLoader 返回的 batch dict 中取出投影图像张量。搬到计算设备（GPU cuda）。即 [20, 1, 512, 512]（20 个视角、单通道灰度、512×512）
        if self.expnorm:
            src_images = torch.exp(-src_images/self.divide)         # 学上把投影从衰减线积分域转到透射率/归一化强度域（Beer-Lambert）
        src_poses = data["poses"].to(device=device).squeeze(0)      # data["poses"]：从 batch 取出每个视角的扫描几何向量。形状：[1, N, 12] → [N, 12]，即 [20, 12]。每个视角的 12 维向量 vec 由 4 组三维坐标拼接而成（来自 transforms.json 的 frames[i]['vec']，由 angle2vec 生成）
        
        # basic information
        _, _, H, W = src_images.shape                                                                           # 得到投影高度/宽度。例如 H=W=512
        volume_phy = torch.tensor(data['paras']['volume_phy']).to(device).to(torch.float32)                     # 是体数据在三个维度的物理长度（单位 mm），形状 [3]。
        volume_origin = torch.tensor(data['paras']['volume_origin']).to(device).to(torch.float32)               # 体数据的物理原点（包围盒左下角），形状 [3]。仿真时生成：
        volume_spacing = torch.min(torch.tensor(data['paras']['volume_spacing'])).to(device).to(torch.float32)  # volume_spacing 原始是 [3] 的数组（X/Y/Z 三方向的体素间距），这里用 torch.min 取三个方向的最小值，得到一个标量。这样做的目的是以最密的体素间距为基准来定采样步长，保证任何方向都不会欠采样。
        render_step_size = volume_spacing * self.factor                                                         # self.factor 来自 conf['render.factor']（默认 0.5），即每个体素内采样 2 个点。这个步长决定了 composite（DRR / 2D 投影损失）沿每条射线等距采样的密度
        volume_gt = data['3Dvolume'].to(device=device).squeeze(0).to(torch.float32)                             # 加载 GT 体积
        volume_gt = torch.clamp(volume_gt, self.clamp_min, self.clamp_max)                                      # GT 体积截断，把 μ 值截断到物理合理的范围（按数据集：dental [0, 0.09009]、spine [0, 0.051744]、Walnuts [0, 0.084]）。作用：
        volume_resolution = torch.tensor(data['paras']['volume_resolution']).to(device).to(torch.int64)         # 各维度的体素数（如 [128, 128, 128]），转成 int64（后面 make_coords 用 torch.linspace 生成网格需要整数长度）。这个值决定了重建网格的采样点数
        
        loss_dict = {}

        # GT teacher 仅训练时运行，先生成无梯度目标，再执行有梯度主分支。
        # 输入为 ITK 的 ZYX 顺序、物理 mu 值；模块内完成训练归一化及 XYZ 对齐。
        vq_fusion = getattr(self.G_render, 'vq_fusion', None)
        if vq_fusion is not None:
            with self.amp_context():
                vq_fusion.prepare_teacher(volume_gt)

        '''
        这里对图像进行小波变换操作
        
        然后将self.G_render.encoder(src_images, src_poses)中的src_images换成小波变换后的图像images_after_wavelet_transformer
        '''
        images_after_wavelet_transformer = self.preprocess_projections(src_images)

        # 2d projection encoding
        '''这里要修改，小波+添加amp混合精度'''
        # self.G_render.encoder(src_images, src_poses)    # model的ResEncoder
        with self.amp_context():
            self.G_render.encoder(images_after_wavelet_transformer, src_poses)    # encoder 使用 AMP

        # 3d volume decoding
        '''这里要修改，小波+添加amp混合精度'''
        with self.amp_context():
            volume_predict = predict_3d_volume(model=self.G_render, volume_resolution=volume_resolution,
                                               volume_origin=volume_origin, volume_phy=volume_phy,
                                               scale=self.G_render.decoder.scale, device=device)                # aggregator / decoder 使用 AMP；坐标生成和几何计算在函数内保持 FP32

        self.G_optim.zero_grad()
        # 3d loss，体素空间级别的L1 loss
        mse_loss_3d = self.mse_loss(volume_predict, volume_gt) * self.mse_lambda_3d
        loss_dict['mse_loss_3d'] = round(mse_loss_3d.item(), 8)
        G_loss = mse_loss_3d
        if vq_fusion is not None:
            for name, auxiliary_loss in vq_fusion.aux_losses.items():
                G_loss = G_loss + auxiliary_loss
                loss_dict[name] = float(auxiliary_loss.detach())
            for name, value in vq_fusion.diagnostics.items():
                loss_dict[name] = float(value)

        # gd loss，梯度损失
        if self.gd1_lambda > 0:
            gd1_loss = gradient1_loss(volume_gt=volume_gt, volume_predict=volume_predict, loss_func=self.mse_loss) * self.gd1_lambda
            loss_dict['gd1_loss'] = round(gd1_loss.item(), 8)
            G_loss += gd1_loss

        # 2d ray batch loss
        if self.mse_lambda_2d > 0:
            pix_inds = torch.randint(0, self.args.nviews * H * W, (self.ray_batch_size,))
            images_gt_all = src_images.reshape(-1, 1)
            proj_gt = images_gt_all[pix_inds]
            src_rays = get_rays(src_poses, H, W)
            proj_rays = src_rays.view(-1, src_rays.shape[-1])[pix_inds].to(device=device)
            '''2D projection loss 中的 composite() 已显式使用 FP32'''
            with torch.autocast(device_type=torch.device(device).type, enabled=False):
                proj_predict = composite(rays=proj_rays, volume=volume_predict.float(), volume_origin=volume_origin,
                                         volume_phy=volume_phy, render_step_size=render_step_size,
                                         chunksize=self.chunksize).reshape(proj_gt.shape)  # volume rendering 保持 FP32
            if self.expnorm:
                proj_predict = torch.exp(-proj_predict/self.divide)
            mse_loss_2d = self.mse_loss(proj_predict, proj_gt) * self.mse_lambda_2d
            loss_dict['mse_loss_2d'] = round(mse_loss_2d.item(), 8)
            G_loss += mse_loss_2d

        # 显式 L2 正则项。必须在 backward 之前加到 G_loss 上；
        # 值为 0 时完全不计算，不影响原有训练开销。
        if self.l2_lambda > 0:
            l2_loss = self.l2_penalty() * self.l2_lambda
            loss_dict['l2_loss'] = round(l2_loss.item(), 8)
            G_loss = G_loss + l2_loss

        loss_dict['G_loss'] = round(G_loss.item(), 8)

        # update model
        '''这里的反向传播改为了amp版本'''
        if self.amp_enabled:
            self.scaler.scale(G_loss).backward()
            self.scaler.step(self.G_optim)
            self.scaler.update()
        else:
            G_loss.backward()
            self.G_optim.step()

        # first set G_render to eval state, calculate the PSNR, and turn it back to train state
        self.G_render.eval()
        with torch.no_grad():
            '''这里也要将self.G_render.encoder(src_images, src_poses)中的src_images换成小波变换后的图像images_after_wavelet_transformer'''
            # self.G_render.encoder(src_images, src_poses)
            with self.amp_context():
                self.G_render.encoder(images_after_wavelet_transformer, src_poses)  # encoder 使用 AMP

            with self.amp_context():
                volume_predict = predict_3d_volume(model=self.G_render, volume_resolution=volume_resolution,
                                                   volume_origin=volume_origin, volume_phy=volume_phy,
                                                   scale=self.G_render.decoder.scale, device=device)            # decoder 使用 AMP；几何坐标保持 FP32
            volume_predict_clamp = torch.clamp(volume_predict, self.clamp_min, self.clamp_max)
            # PSNR is calculated every time; SSIM is enabled only on the
            # configured training-SSIM epochs because it is considerably slower.
            loss_dict['psnr_3d_clamp'] = round(get_psnr(data_norm(volume_predict_clamp), data_norm(volume_gt)), 8)
            if compute_ssim:
                loss_dict['ssim_3d_clamp'] = round(
                    get_ssim_3d(data_norm(volume_predict_clamp), data_norm(volume_gt), data_range=1), 8
                )
        self.G_render.train()
        return loss_dict

    def test_step(self, data, run_diffvox=False, split='eval', epoch=None):
        device = self.device
        # data loading
        raw_src_images = data["images"].to(device=device).squeeze(0)
        src_images = raw_src_images
        if self.expnorm:
            src_images = torch.exp(-src_images/self.divide)
        src_poses = data["poses"].to(device=device).squeeze(0)
        obj_index = data["obj_index"][0]

        # basic information
        volume_phy = torch.tensor(data['paras']['volume_phy']).to(device).to(torch.float32)
        volume_origin = torch.tensor(data['paras']['volume_origin']).to(device).to(torch.float32)
        volume_gt = data['3Dvolume'].to(device=device).squeeze(0).to(torch.float32)
        volume_gt = torch.clamp(volume_gt, self.clamp_min, self.clamp_max)
        volume_resolution = torch.tensor(data['paras']['volume_resolution']).to(device).to(torch.int64)

        loss_dict = {
            'obj_index': obj_index,
        }

        '''
        这是新增的验证/测试推理速度计时。
        计时范围包含：投影预处理、Encoder、三维体素查询、aggregator 和 decoder；
        不包含数据从 DataLoader 取出和 PSNR/SSIM 计算。
        '''
        if self.amp_enabled:
            torch.cuda.synchronize(device)
        inference_start = time.perf_counter()

        # 2d projection encoding
        '''这里也需要进行小波变换'''
        images_after_wavelet_transformer = self.preprocess_projections(src_images)

        # self.G_render.encoder(src_images, src_poses)
        with self.amp_context():
            self.G_render.encoder(images_after_wavelet_transformer, src_poses)  # encoder 使用 AMP

        # 3d volume decoding
        with self.amp_context():
            volume_predict = predict_3d_volume(model=self.G_render, volume_resolution=volume_resolution,
                                               volume_origin=volume_origin, volume_phy=volume_phy,
                                               scale=self.G_render.decoder.scale, device=device)                # decoder 使用 AMP；几何坐标保持 FP32

        if self.amp_enabled:
            torch.cuda.synchronize(device)
        inference_time_sec = time.perf_counter() - inference_start
        
        # metrics calculation
        volume_predict_clamp = torch.clamp(volume_predict, self.clamp_min, self.clamp_max)
        loss_dict = {}
        loss_dict['psnr_3d_clamp'] = round(get_psnr(data_norm(volume_predict_clamp), data_norm(volume_gt)), 8)
        loss_dict['ssim_3d_clamp'] = round(get_ssim_3d(data_norm(volume_predict_clamp), data_norm(volume_gt), data_range=1), 8)
        loss_dict['inference_time_sec'] = inference_time_sec
        loss_dict['inference_voxels'] = int(volume_predict.numel())
        loss_dict['inference_voxels_per_sec'] = float(volume_predict.numel()) / max(inference_time_sec, 1e-6)

        if run_diffvox:
            spacing = tuple((volume_phy / (volume_resolution.to(torch.float32) - 1)).cpu().tolist())
            origin = tuple(volume_origin.cpu().tolist())

            def save_diffvox_step(record, step_volume):
                print('[DiffVox]', split, 'epoch:', epoch, 'object:', obj_index,
                      'step:', record.step,
                      'projection_before:', round(record.projection_loss, 8),
                      'projection_after:', round(record.projection_loss_after, 8))
                if self.args.diffvox_save_steps:
                    output_dir = os.path.join(
                        self.visual_path, 'diffvox', split,
                        'epoch_' + str(epoch), obj_index,
                    )
                    os.makedirs(output_dir, exist_ok=True)
                    tensor2nii(
                        step_volume,
                        os.path.join(output_dir, f'step_{record.step:02d}_mu.nii.gz'),
                        spacing=spacing,
                        origin=origin,
                    )

            refine_start = time.perf_counter()
            volume_refined, records = refine_volume_with_diffvox(
                initial_volume_zyx=volume_predict_clamp,
                projections=raw_src_images,
                poses=src_poses,
                volume_origin=volume_origin,
                volume_phy=volume_phy,
                steps=self.args.diffvox_steps,
                lr=self.args.diffvox_lr,
                rays_per_step=self.args.diffvox_rays_per_step,
                n_points=self.args.diffvox_n_points,
                tv_coeff=self.args.diffvox_tv_coeff,
                init_coeff=self.args.diffvox_init_coeff,
                clamp_max=self.clamp_max,
                diffvox_root=self.args.diffvox_root,
                seed=self.args.diffvox_seed,
                step_callback=save_diffvox_step,
            )
            if self.amp_enabled:
                torch.cuda.synchronize(device)
            loss_dict['diffvox_time_sec'] = time.perf_counter() - refine_start
            loss_dict['diffvox_proj_before'] = round(records[-1].projection_loss, 8)
            loss_dict['diffvox_proj_after'] = round(records[-1].projection_loss_after, 8)
            loss_dict['psnr_3d_diffvox'] = round(
                get_psnr(data_norm(volume_refined), data_norm(volume_gt)), 8
            )
            loss_dict['ssim_3d_diffvox'] = round(
                get_ssim_3d(data_norm(volume_refined), data_norm(volume_gt), data_range=1), 8
            )

        return loss_dict

    def vis_step(self, data, epoch=0, ):
        device = self.device
        # data loading
        src_images = data["images"].to(device=device).squeeze(0)
        if self.expnorm:
            src_images = torch.exp(-src_images/self.divide)
        src_poses = data["poses"].to(device=device).squeeze(0)
        obj_index = data["obj_index"][0]

        # basic information
        volume_phy = torch.tensor(data['paras']['volume_phy']).to(device).to(torch.float32)
        volume_origin = torch.tensor(data['paras']['volume_origin']).to(device).to(torch.float32)
        volume_gt = data['3Dvolume'].to(device=device).squeeze(0).to(torch.float32)
        volume_gt = torch.clamp(volume_gt, self.clamp_min, self.clamp_max)
        volume_resolution = torch.tensor(data['paras']['volume_resolution']).to(device).to(torch.int64)

        loss_dict = {
            'obj_index': obj_index,
        }

        # 2d projection encoding
        '''这里也需要进行小波变换'''
        images_after_wavelet_transformer = self.preprocess_projections(src_images)

        # self.G_render.encoder(src_images, src_poses)
        with self.amp_context():
            self.G_render.encoder(images_after_wavelet_transformer, src_poses)  # encoder 使用 AMP
        
        # 3d volume decoding
        with self.amp_context():
            volume_predict = predict_3d_volume(model=self.G_render, volume_resolution=volume_resolution,
                                               volume_origin=volume_origin, volume_phy=volume_phy,
                                               scale=self.G_render.decoder.scale, device=device)                # decoder 使用 AMP；几何坐标保持 FP32

        # alculate metrics with clamped volume for more accurate evaluation
        volume_predict_clamp = torch.clamp(volume_predict, self.clamp_min, self.clamp_max)
        loss_dict['psnr_3d_clamp'] = round(get_psnr(data_norm(volume_predict_clamp), data_norm(volume_gt)), 8)
        loss_dict['ssim_3d_clamp'] = round(get_ssim_3d(data_norm(volume_predict_clamp), data_norm(volume_gt), data_range=1), 8)

        # save the volume prediction
        os.makedirs(os.path.join(self.visual_path, obj_index + '/volume'), exist_ok=True)
        volume_gt_nii = self.visual_path + '/' + obj_index + '/volume/volume_gt.nii.gz'
        volume_predict_nii = self.visual_path + '/' + obj_index + '/volume/volume_' + str(epoch) + '.nii.gz'
        volume_gt_hu = mu2ct(volume_gt)  # convert mu to ct number
        volume_predict_hu = mu2ct(volume_predict)
        tensor2nii(volume_gt_hu, volume_gt_nii)
        tensor2nii(volume_predict_hu, volume_predict_nii) # record original volume rather than clamped volume for analysis convinience
        return loss_dict

    def start(self):
        
        if self.is_train:
            for epoch in range(self.begin_epochs, self.num_epochs):

                # 在每个 epoch 开始时，把"当前时间"和"当前学习率"追加写入日志文件 train/logs/<实验名>/train_lr.txt
                now = datetime.datetime.now()                                   # ① 获取当前时刻
                f_train_lr = open(self.logs_path + '/train_lr.txt', mode='a')   # ② 以"追加"模式打开日志文件
                f_train_lr.write(now.strftime('%Y-%m-%d %H:%M:%S') + ' Epoch:' + str(epoch) + ' G_lr:' + str(
                    self.G_optim.param_groups[0]["lr"]) + '\n')                 # ③ 写入一行记录
                f_train_lr.close()                                              # ④ 关闭文件

                # train with the train dataset
                print('Network Training')
                train_batch = 0
                train_psnr_3d_clamp = 0 
                compute_train_ssim = (epoch % self.train_ssim_interval == 0)
                train_ssim_3d_clamp = 0
                for train_data in self.train_data_loader:
                    train_losses = self.train_step(train_data, compute_ssim=compute_train_ssim)
                    if self.writer is not None:
                        global_step = epoch * len(self.train_data_loader) + train_batch
                        # Individual samples are visible before the first epoch
                        # finishes; keep epoch-mean tags on a separate x axis.
                        for key in ('psnr_3d_clamp', 'ssim_3d_clamp'):
                            if key in train_losses:
                                self.writer.add_scalar('train_batch/' + key, train_losses[key], global_step)
                        for key, value in train_losses.items():
                            if key.startswith('vq_'):
                                self.writer.add_scalar('train/' + key, value, global_step)
                    train_loss_str = fmt_loss_str(train_losses)
                    now = datetime.datetime.now()
                    f_train_ls = open(self.logs_path + '/train_ls.txt', mode='a')
                    f_train_ls.write(now.strftime('%Y-%m-%d %H:%M:%S') + ' Epoch:' + str(epoch) + ' Batch:' + str(
                        train_batch) + train_loss_str
                                    + " G_lr:" + str(self.G_optim.param_groups[0]["lr"])+'\n')
                    f_train_ls.close()
                    print("*** train:", now.strftime('%Y-%m-%d %H:%M:%S'), "Epoch:", epoch, "Batch:", train_batch,
                        train_loss_str, "G_lr:", str(self.G_optim.param_groups[0]["lr"]),)
                    train_batch = train_batch + 1

                    # batch psnr
                    train_psnr_3d_clamp = train_psnr_3d_clamp + train_losses['psnr_3d_clamp']
                    if compute_train_ssim:
                        train_ssim_3d_clamp += train_losses['ssim_3d_clamp']

                # epoch psnr
                train_psnr_3d_clamp = train_psnr_3d_clamp / train_batch
                now = datetime.datetime.now()
                f_train_psnr = open(self.logs_path + '/train_metric.txt', mode='a')
                f_train_psnr.write(
                    now.strftime('%Y-%m-%d %H:%M:%S') + ' Epoch:' + str(epoch) + ' train_psnr_3d_clamp:' + str(train_psnr_3d_clamp) + '\n')
                f_train_psnr.close()
                print("*** train:", now.strftime('%Y-%m-%d %H:%M:%S'), "Epoch:", epoch, 'train_psnr_3d_clamp:', str(train_psnr_3d_clamp))
                if compute_train_ssim:
                    train_ssim_3d_clamp = train_ssim_3d_clamp / train_batch
                    with open(self.logs_path + '/train_metric.txt', mode='a') as f_train_ssim:
                        f_train_ssim.write(
                            now.strftime('%Y-%m-%d %H:%M:%S') + ' Epoch:' + str(epoch) +
                            ' train_ssim_3d_clamp:' + str(train_ssim_3d_clamp) + '\n')
                    print("*** train:", "Epoch:", epoch, 'train_ssim_3d_clamp:', str(train_ssim_3d_clamp))
                if self.writer is not None:
                    self.writer.add_scalar('train/psnr_3d_clamp', train_psnr_3d_clamp, epoch)
                    if compute_train_ssim:
                        self.writer.add_scalar('train/ssim_3d_clamp', train_ssim_3d_clamp, epoch)
                    self.writer.flush()

                # network saving
                print("saving network & optimizer")
                self.save_ckpt(epoch)
                
                # validate with the val dataset
                if ((epoch % self.val_interval == 0) and (epoch > 0)) or epoch == self.num_epochs - 1:
                    print('Network validating')
                    run_val_diffvox = (self.args.diffvox_steps > 0 and
                                       (epoch % self.args.diffvox_interval == 0 or
                                        epoch == self.num_epochs - 1))
                    val_batch = 0
                    val_psnr_3d_clamp = 0
                    val_ssim_3d_clamp = 0
                    val_diffvox_batch = 0
                    val_psnr_3d_diffvox = 0
                    val_ssim_3d_diffvox = 0
                    val_diffvox_time_sec = 0.0
                    val_inference_time_sec = 0.0
                    val_inference_voxels = 0
                    for val_data in self.val_data_loader:
                        self.G_render.eval()
                        with torch.no_grad():
                            val_losses = self.test_step(
                                val_data, run_diffvox=run_val_diffvox,
                                split='val', epoch=epoch,
                            )
                        self.G_render.train()
                        val_loss_str = fmt_loss_str(val_losses)
                        now = datetime.datetime.now()
                        f_val_ls = open(self.logs_path + '/val_ls.txt', mode='a')
                        f_val_ls.write(now.strftime('%Y-%m-%d %H:%M:%S') + ' Epoch:' + str(epoch) + ' Batch:' + str(
                            val_batch) + val_loss_str + '\n')
                        f_val_ls.close()
                        print("*** validate:", now.strftime('%Y-%m-%d %H:%M:%S'), "Epoch:", epoch, "Batch:", val_batch, val_loss_str,)
                        val_batch = val_batch + 1

                        # batch psnr
                        val_psnr_3d_clamp = val_psnr_3d_clamp + val_losses['psnr_3d_clamp']
                        
                        # batch ssim
                        val_ssim_3d_clamp = val_ssim_3d_clamp + val_losses['ssim_3d_clamp']
                        val_inference_time_sec += val_losses['inference_time_sec']
                        val_inference_voxels += val_losses['inference_voxels']
                        if 'psnr_3d_diffvox' in val_losses:
                            val_diffvox_batch += 1
                            val_psnr_3d_diffvox += val_losses['psnr_3d_diffvox']
                            val_ssim_3d_diffvox += val_losses['ssim_3d_diffvox']
                            val_diffvox_time_sec += val_losses['diffvox_time_sec']

                    # epoch psnr
                    val_psnr_3d_clamp = val_psnr_3d_clamp / val_batch
                    # epoch ssim
                    val_ssim_3d_clamp = val_ssim_3d_clamp / val_batch
                    val_avg_inference_time_sec = val_inference_time_sec / val_batch
                    val_inference_voxels_per_sec = val_inference_voxels / max(val_inference_time_sec, 1e-6)
                    if val_diffvox_batch:
                        val_psnr_3d_diffvox /= val_diffvox_batch
                        val_ssim_3d_diffvox /= val_diffvox_batch
                        val_avg_diffvox_time_sec = val_diffvox_time_sec / val_diffvox_batch

                    now = datetime.datetime.now()
                    f_val_psnr = open(self.logs_path + '/val_metric.txt', mode='a')
                    f_val_psnr.write(
                        now.strftime('%Y-%m-%d %H:%M:%S') + ' Epoch:' + str(epoch) + ' val_psnr_3d_clamp:' + str(val_psnr_3d_clamp) + 
                        ' val_ssim_3d_clamp:' + str(val_ssim_3d_clamp) +
                        ' val_avg_inference_time_sec:' + str(val_avg_inference_time_sec) +
                        ' val_inference_voxels_per_sec:' + str(val_inference_voxels_per_sec) +
                        ((' val_psnr_3d_diffvox:' + str(val_psnr_3d_diffvox) +
                          ' val_ssim_3d_diffvox:' + str(val_ssim_3d_diffvox) +
                          ' val_avg_diffvox_time_sec:' + str(val_avg_diffvox_time_sec))
                         if val_diffvox_batch else '') + '\n')
                    f_val_psnr.close()
                    print("*** validate:", now.strftime('%Y-%m-%d %H:%M:%S'), "Epoch:", epoch, 'val_psnr_3d_clamp:', str(val_psnr_3d_clamp), 
                          'val_ssim_3d_clamp:'+ str(val_ssim_3d_clamp),
                          'avg_inference_time_sec:', str(val_avg_inference_time_sec),
                          'inference_voxels_per_sec:', str(val_inference_voxels_per_sec) + '\n')
                    if self.writer is not None:
                        self.writer.add_scalar('val/psnr_3d_clamp', val_psnr_3d_clamp, epoch)
                        self.writer.add_scalar('val/ssim_3d_clamp', val_ssim_3d_clamp, epoch)
                        self.writer.add_scalar('val/inference_time_sec', val_avg_inference_time_sec, epoch)
                        self.writer.add_scalar('val/inference_voxels_per_sec', val_inference_voxels_per_sec, epoch)
                        if val_diffvox_batch:
                            self.writer.add_scalar('val/psnr_3d_diffvox', val_psnr_3d_diffvox, epoch)
                            self.writer.add_scalar('val/ssim_3d_diffvox', val_ssim_3d_diffvox, epoch)
                            self.writer.add_scalar('val/diffvox_time_sec', val_avg_diffvox_time_sec, epoch)

                # test with the test dataset every epoch by default; the
                # dataset-level mean PSNR/SSIM is accumulated below.
                if (epoch % self.test_interval == 0) or epoch == self.num_epochs - 1:
                    print('Network Testing')
                    run_test_diffvox = (self.args.diffvox_steps > 0 and
                                        (epoch % self.args.diffvox_interval == 0 or
                                         epoch == self.num_epochs - 1))
                    test_batch = 0
                    test_psnr_3d_clamp = 0
                    test_ssim_3d_clamp = 0
                    test_diffvox_batch = 0
                    test_psnr_3d_diffvox = 0
                    test_ssim_3d_diffvox = 0
                    test_diffvox_time_sec = 0.0
                    test_inference_time_sec = 0.0
                    test_inference_voxels = 0
                    for test_data in self.test_data_loader:
                        self.G_render.eval()
                        with torch.no_grad():
                            test_losses = self.test_step(
                                test_data, run_diffvox=run_test_diffvox,
                                split='test', epoch=epoch,
                            )
                        self.G_render.train()
                        test_loss_str = fmt_loss_str(test_losses)
                        now = datetime.datetime.now()
                        f_test_ls = open(self.logs_path + '/test_ls.txt', mode='a')
                        f_test_ls.write(now.strftime('%Y-%m-%d %H:%M:%S') + ' Epoch:' + str(epoch) + ' Batch:' + str(
                            test_batch) + test_loss_str + '\n')
                        f_test_ls.close()
                        print("*** test:", now.strftime('%Y-%m-%d %H:%M:%S'), "Epoch:", epoch, "Batch:", test_batch, test_loss_str)
                        test_batch = test_batch + 1

                        # batch psnr
                        test_psnr_3d_clamp = test_psnr_3d_clamp + test_losses['psnr_3d_clamp']

                        # batch ssim
                        test_ssim_3d_clamp = test_ssim_3d_clamp + test_losses['ssim_3d_clamp']
                        test_inference_time_sec += test_losses['inference_time_sec']
                        test_inference_voxels += test_losses['inference_voxels']
                        if 'psnr_3d_diffvox' in test_losses:
                            test_diffvox_batch += 1
                            test_psnr_3d_diffvox += test_losses['psnr_3d_diffvox']
                            test_ssim_3d_diffvox += test_losses['ssim_3d_diffvox']
                            test_diffvox_time_sec += test_losses['diffvox_time_sec']

                    # epoch psnr
                    test_psnr_3d_clamp = test_psnr_3d_clamp / test_batch
                    # epoch ssim
                    test_ssim_3d_clamp = test_ssim_3d_clamp / test_batch
                    test_avg_inference_time_sec = test_inference_time_sec / test_batch
                    test_inference_voxels_per_sec = test_inference_voxels / max(test_inference_time_sec, 1e-6)
                    if test_diffvox_batch:
                        test_psnr_3d_diffvox /= test_diffvox_batch
                        test_ssim_3d_diffvox /= test_diffvox_batch
                        test_avg_diffvox_time_sec = test_diffvox_time_sec / test_diffvox_batch

                    now = datetime.datetime.now()
                    f_test_psnr = open(self.logs_path + '/test_metric.txt', mode='a')
                    f_test_psnr.write(
                        now.strftime('%Y-%m-%d %H:%M:%S') + ' Epoch:' + str(epoch) + ' test_psnr_3d_clamp:' + str(test_psnr_3d_clamp) + 
                        ' test_ssim_3d_clamp:'+ str(test_ssim_3d_clamp) +
                        ' test_avg_inference_time_sec:' + str(test_avg_inference_time_sec) +
                        ' test_inference_voxels_per_sec:' + str(test_inference_voxels_per_sec) +
                        ((' test_psnr_3d_diffvox:' + str(test_psnr_3d_diffvox) +
                          ' test_ssim_3d_diffvox:' + str(test_ssim_3d_diffvox) +
                          ' test_avg_diffvox_time_sec:' + str(test_avg_diffvox_time_sec))
                         if test_diffvox_batch else '') + '\n')
                    f_test_psnr.close()
                    print("*** test:", now.strftime('%Y-%m-%d %H:%M:%S'), "Epoch:", epoch, 'test_psnr_3d_clamp:', str(test_psnr_3d_clamp), 
                    'test_ssim_3d_clamp:', str(test_ssim_3d_clamp),
                    'avg_inference_time_sec:', str(test_avg_inference_time_sec),
                    'inference_voxels_per_sec:', str(test_inference_voxels_per_sec), '\n')
                    if self.writer is not None:
                        self.writer.add_scalar('test/psnr_3d_clamp', test_psnr_3d_clamp, epoch)
                        self.writer.add_scalar('test/ssim_3d_clamp', test_ssim_3d_clamp, epoch)
                        self.writer.add_scalar('test/inference_time_sec', test_avg_inference_time_sec, epoch)
                        self.writer.add_scalar('test/inference_voxels_per_sec', test_inference_voxels_per_sec, epoch)
                        if test_diffvox_batch:
                            self.writer.add_scalar('test/psnr_3d_diffvox', test_psnr_3d_diffvox, epoch)
                            self.writer.add_scalar('test/ssim_3d_diffvox', test_ssim_3d_diffvox, epoch)
                            self.writer.add_scalar('test/diffvox_time_sec', test_avg_diffvox_time_sec, epoch)

                # lr schedule
                if self.writer is not None:
                    self.writer.flush()
                self.G_lr_scheduler.step()

                # visualization with the visual dataset during training when meet the epoch condition
                if ((epoch % self.vis_interval == 0) and (epoch > 0)) or epoch == self.num_epochs - 1:
                    for vis_data in self.visual_data_loader:
                        print("Generating visualization")
                        self.G_render.eval()
                        with torch.no_grad():
                            vis_losses = self.vis_step(vis_data, epoch=epoch, )
                        self.G_render.train()
                        vis_loss_str = fmt_loss_str(vis_losses)
                        now = datetime.datetime.now()
                        f_vis_psnr = open(self.logs_path + '/visual_metric.txt', mode='a')
                        f_vis_psnr.write(now.strftime('%Y-%m-%d %H:%M:%S') + ' Epoch:' + str(epoch) + vis_loss_str + '\n')
                        f_vis_psnr.close()
                        print("*** visual:", now.strftime('%Y-%m-%d %H:%M:%S'), " Epoch:", epoch, vis_loss_str)

            if self.writer is not None:
                self.writer.close()
        
        # visualization when not training (must resume some trained net)
        else:
            epoch = self.begin_epochs
            for vis_data in self.visual_data_loader:
                print("Generating visualization")
                self.G_render.eval()
                with torch.no_grad():
                    vis_losses = self.vis_step(vis_data, epoch=epoch)
                self.G_render.train()
                vis_loss_str = fmt_loss_str(vis_losses)
                now = datetime.datetime.now()
                f_vis_psnr = open(self.logs_path + '/visual_metric.txt', mode='a')
                f_vis_psnr.write(now.strftime('%Y-%m-%d %H:%M:%S') + ' visualization:' + vis_loss_str + '\n')
                f_vis_psnr.close()
                print("*** visual:", now.strftime('%Y-%m-%d %H:%M:%S'), vis_loss_str)
            if self.writer is not None:
                self.writer.close()
