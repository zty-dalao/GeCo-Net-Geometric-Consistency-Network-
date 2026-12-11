import os
import time
from data.Dataset import CBCTDataset
from util.evaluate_args import parse_args
import datetime
from models.model import model
import torch.utils.data
from submodel.wavelet_preprocess.wavelet_process import real_value_wavelet_transformer
from models.render import *
from util.util_func import *
from tools.diffvox_refine import refine_volume_with_diffvox

def test_step():
    # data loading
    raw_src_images = data["images"].to(device=device).squeeze(0)
    src_images = raw_src_images
    if args.expnorm:
        src_images = torch.exp(-src_images/divide) 
    src_poses = data["poses"].to(device=device).squeeze(0)

    # basic information
    volume_phy = torch.tensor(data['paras']['volume_phy']).to(device).to(torch.float32)
    volume_origin = torch.tensor(data['paras']['volume_origin']).to(device).to(torch.float32)
    volume_gt = data['3Dvolume'].to(device=device).squeeze(0).to(torch.float32)  # GT volume of target object
    volume_gt = torch.clamp(volume_gt, clamp_min, clamp_max)
    volume_resolution = torch.tensor(data['paras']['volume_resolution']).to(device).to(torch.int64)

    if str(device).startswith('cuda'):
        torch.cuda.synchronize(device)
    reconstruction_start = time.perf_counter()
    # 2d projection encoding
    if hasattr(G_render, 'preprocess_projections'):
        encoded_images = G_render.preprocess_projections(src_images)
    elif hasattr(G_render.encoder, 'preprocess_projections'):
        encoded_images = G_render.encoder.preprocess_projections(src_images)
    elif G_render.encoder_conf.dim_in == 1:
        encoded_images = src_images
    elif args.wavelet_transform_module_name == 'QWT':
        encoded_images = quave_to_real(src_images)
    else:
        encoded_images = real_value_wavelet_transformer(src_images)
    with torch.autocast(device_type=torch.device(device).type, dtype=torch.float16, enabled=amp_enabled):
        G_render.encoder(encoded_images, src_poses)
    # 3d volume decoding
    with torch.autocast(device_type=torch.device(device).type, dtype=torch.float16, enabled=amp_enabled):
        volume_predict = predict_3d_volume(model=G_render, volume_resolution=volume_resolution,
                                        volume_origin=volume_origin, volume_phy=volume_phy,
                                        scale=args.eval_scale, device=device)
    volume_predict_clamp = torch.clamp(volume_predict, clamp_min, clamp_max)
    if str(device).startswith('cuda'):
        torch.cuda.synchronize(device)
    base_reconstruction_time = time.perf_counter() - reconstruction_start
    total_reconstruction_time = base_reconstruction_time

    diffvox_records = []
    diffvox_time = 0.0
    volume_refined = None
    spacing = tuple((volume_phy / (volume_resolution.to(torch.float32) - 1)).cpu().tolist())
    origin = tuple(volume_origin.cpu().tolist())
    if args.diffvox_steps > 0:
        diffvox_dir = os.path.join(visual_path, obj_index, 'volume', 'diffvox')
        os.makedirs(diffvox_dir, exist_ok=True)

        def save_diffvox_step(record, step_volume):
            print('[DiffVox] object:', obj_index,
                  'step:', record.step,
                  'projection_before:', round(record.projection_loss, 8),
                  'projection_after:', round(record.projection_loss_after, 8),
                  'seconds:', round(record.elapsed_seconds, 3))
            if args.diffvox_save_steps:
                tensor2nii(
                    step_volume,
                    os.path.join(diffvox_dir, f'step_{record.step:02d}_mu.nii.gz'),
                    spacing=spacing,
                    origin=origin,
                )

        refine_start = time.perf_counter()
        volume_refined, diffvox_records = refine_volume_with_diffvox(
            initial_volume_zyx=volume_predict_clamp,
            projections=raw_src_images,
            poses=src_poses,
            volume_origin=volume_origin,
            volume_phy=volume_phy,
            steps=args.diffvox_steps,
            lr=args.diffvox_lr,
            rays_per_step=args.diffvox_rays_per_step,
            n_points=args.diffvox_n_points,
            tv_coeff=args.diffvox_tv_coeff,
            init_coeff=args.diffvox_init_coeff,
            clamp_max=clamp_max,
            diffvox_root=args.diffvox_root,
            seed=args.diffvox_seed,
            step_callback=save_diffvox_step if args.diffvox_save_steps else None,
        )
        if str(device).startswith('cuda'):
            torch.cuda.synchronize(device)
        diffvox_io_time = sum(record.callback_seconds for record in diffvox_records)
        diffvox_time = time.perf_counter() - refine_start - diffvox_io_time
        total_reconstruction_time = time.perf_counter() - reconstruction_start - diffvox_io_time
        if not args.diffvox_save_steps:
            for record in diffvox_records:
                print('[DiffVox] object:', obj_index,
                      'step:', record.step,
                      'projection_before:', round(record.projection_loss, 8),
                      'projection_after:', round(record.projection_loss_after, 8),
                      'seconds:', round(record.elapsed_seconds, 3))

    # This boundary deliberately precedes NIfTI writes and quality metrics. All
    # input tensors were already on the GPU before reconstruction_start.
    diffvox_steps_time = sum(record.elapsed_seconds for record in diffvox_records)

    # record the reconstructed volume
    volume_gt_nii = visual_path + '/' + obj_index + '/volume/volume_gt.nii.gz'
    volume_predict_nii = visual_path + '/' + obj_index + '/volume/volume_predict.nii.gz'
    volume_gt_hu = mu2ct(volume_gt)  # convert mu to ct number
    volume_predict_hu = mu2ct(volume_predict)
    tensor2nii(volume_gt_hu, volume_gt_nii)
    tensor2nii(volume_predict_hu, volume_predict_nii) # record original volume rather than clamped volume for analysis convinience
    tensor2nii(
        volume_predict_clamp,
        visual_path + '/' + obj_index + '/volume/volume_predict_mu.nii.gz',
        spacing=spacing,
        origin=origin,
    )
    if volume_refined is not None:
        tensor2nii(
            volume_refined,
            visual_path + '/' + obj_index + '/volume/volume_predict_diffvox_mu.nii.gz',
            spacing=spacing,
            origin=origin,
        )
        tensor2nii(
            mu2ct(volume_refined),
            visual_path + '/' + obj_index + '/volume/volume_predict_diffvox.nii.gz',
            spacing=spacing,
            origin=origin,
        )

    loss_dict = {'obj_index':obj_index}
    # Keep elapse_time for compatibility with existing log parsers.
    loss_dict['elapse_time'] = round(base_reconstruction_time, 6)
    loss_dict['base_reconstruction_time_sec'] = round(base_reconstruction_time, 6)
    loss_dict['total_reconstruction_time_sec'] = round(total_reconstruction_time, 6)
    if diffvox_records:
        loss_dict['diffvox_time'] = round(diffvox_time, 6)
        loss_dict['diffvox_steps_time_sec'] = round(diffvox_steps_time, 6)
        loss_dict['diffvox_proj_before'] = round(diffvox_records[-1].projection_loss, 8)
        loss_dict['diffvox_proj_after'] = round(diffvox_records[-1].projection_loss_after, 8)
    # calculate metrics with clamped volume for more accurate evaluation
    loss_dict['psnr_3d_clamp'] = round(get_psnr(data_norm(volume_predict_clamp), data_norm(volume_gt)), 8)
    loss_dict['ssim_3d_clamp'] = round(get_ssim_3d(data_norm(volume_predict_clamp), data_norm(volume_gt), data_range=1), 8)
    if volume_refined is not None:
        loss_dict['psnr_3d_diffvox'] = round(get_psnr(data_norm(volume_refined), data_norm(volume_gt)), 8)
        loss_dict['ssim_3d_diffvox'] = round(get_ssim_3d(data_norm(volume_refined), data_norm(volume_gt), data_range=1), 8)
    return loss_dict

def fmt_loss_str(losses):
    return (" " + " ".join(k + ":" + str(losses[k]) for k in losses))

if __name__ == '__main__':
    args, conf = parse_args()
    device = args.device
    amp_enabled = str(device).startswith('cuda') and not args.no_amp
    quave_to_real = None

    # logs
    # you can change uniform/random angle sampling, angle samping range, input views, scale (reconstruction resolution)
    prefix = args.angle_sampling + '_start_' + str(args.start) + '_end_' + str(args.end) + '_nviews_' + str(args.nviews) + '_scale_' + str(args.eval_scale)
    if args.diffvox_steps:
        prefix += '_diffvox_steps_' + str(args.diffvox_steps) + '_lr_' + str(args.diffvox_lr)
    logs_path = os.path.join(args.logs_path, args.name, prefix)
    os.makedirs(logs_path, exist_ok=True)
    visual_path = os.path.join(args.visual_path, args.name, prefix)
    os.makedirs(visual_path, exist_ok=True)
    checkpoints_path = os.path.join(args.checkpoints_path, args.name)
    os.makedirs(checkpoints_path, exist_ok=True)

    # model
    G_render = model(model_conf=conf['model'], device=device)
    if args.wavelet_transform_module_name == 'QWT' and not hasattr(G_render, 'preprocess_projections'):
        from submodel.QWT.quave_to_real import QUAVEToRealChannels
        quave_to_real = QUAVEToRealChannels(device=device)
    if args.checkpoint:
        model_path = args.checkpoint
    elif args.resume_name is not None:
        model_path = os.path.join(checkpoints_path, 'ckpt_history', 'ckpt_'+args.resume_name)
    else:
        model_path = os.path.join(checkpoints_path, 'ckpt_latest')
    data = torch.load(model_path, map_location=device, weights_only=False)
    if data.get('native_encoder_config', {}) != G_render.native_encoder_config:
        raise ValueError('Use the same Encoder preprocessing configuration (-c) as the trained checkpoint')
    G_render.load_state_dict(data['G_render'], strict=True)

    # dataset & dataloader
    evaluate_dataset = CBCTDataset(args, args.dataname)
    evaluate_data_loader = torch.utils.data.DataLoader(
        evaluate_dataset,
        batch_size=args.batch_size,
        shuffle=False,
    )
    
    # clamp
    if args.datatype == 'dental':
        clamp_min = conf.get_float('data.dental.clamp_min')
        clamp_max = conf.get_float('data.dental.clamp_max')
        divide = 1
    if args.datatype == 'spine':
        clamp_min = conf.get_float('data.spine.clamp_min')
        clamp_max = conf.get_float('data.spine.clamp_max')
        divide = 10
    if args.datatype == 'Walnuts':
        clamp_min = conf.get_float('data.Walnuts.clamp_min')
        clamp_max = conf.get_float('data.Walnuts.clamp_max')
        divide = 1

    # evaluate
    G_render.eval()

    psnr_3d_clamp_list = []
    ssim_3d_clamp_list = []
    psnr_3d_diffvox_list = []
    ssim_3d_diffvox_list = []
    base_reconstruction_time_list = []
    diffvox_time_list = []
    total_reconstruction_time_list = []
    with torch.no_grad():
        for data in evaluate_data_loader:
            obj_index = data["obj_index"][0]
            os.makedirs(os.path.join(visual_path, obj_index + '/volume'), exist_ok=True)
            test_losses = test_step()
            test_loss_str = fmt_loss_str(test_losses)
            now = datetime.datetime.now()
            print("*** Evaluate:", now.strftime('%Y-%m-%d %H:%M:%S'), test_loss_str,)
            # batch logs
            psnr_3d_clamp_list.append(test_losses['psnr_3d_clamp'])
            ssim_3d_clamp_list.append(test_losses['ssim_3d_clamp'])          
            base_reconstruction_time_list.append(test_losses['base_reconstruction_time_sec'])
            total_reconstruction_time_list.append(test_losses['total_reconstruction_time_sec'])
            if 'psnr_3d_diffvox' in test_losses:
                psnr_3d_diffvox_list.append(test_losses['psnr_3d_diffvox'])
                ssim_3d_diffvox_list.append(test_losses['ssim_3d_diffvox'])
                diffvox_time_list.append(test_losses['diffvox_time'])
            f_test_psnr_batch = open(logs_path + '/metric_batch.txt', mode='a')
            f_test_psnr_batch.write(now.strftime('%Y-%m-%d %H:%M:%S') + test_loss_str + '\n')
            f_test_psnr_batch.close()
        # avg logs
        avg_dict = {}
        avg_dict['psnr_3d_clamp_mean'] = np.mean(psnr_3d_clamp_list)
        avg_dict['psnr_3d_clamp_std'] = np.std(psnr_3d_clamp_list)
        avg_dict['ssim_3d_clamp_mean'] = np.mean(ssim_3d_clamp_list)
        avg_dict['ssim_3d_clamp_std'] = np.std(ssim_3d_clamp_list)
        avg_dict['base_reconstruction_time_sec_mean'] = np.mean(base_reconstruction_time_list)
        avg_dict['total_reconstruction_time_sec_mean'] = np.mean(total_reconstruction_time_list)
        if psnr_3d_diffvox_list:
            avg_dict['psnr_3d_diffvox_mean'] = np.mean(psnr_3d_diffvox_list)
            avg_dict['psnr_3d_diffvox_std'] = np.std(psnr_3d_diffvox_list)
            avg_dict['ssim_3d_diffvox_mean'] = np.mean(ssim_3d_diffvox_list)
            avg_dict['ssim_3d_diffvox_std'] = np.std(ssim_3d_diffvox_list)
            avg_dict['diffvox_time_sec_mean'] = np.mean(diffvox_time_list)
        avg_dict_str = fmt_loss_str(avg_dict)

        now = datetime.datetime.now()
        f_test_psnr = open(logs_path + '/logs_avg.txt', mode='a')
        f_test_psnr.write(now.strftime('%Y-%m-%d %H:%M:%S') +  avg_dict_str + '\n')
        f_test_psnr.close()
        print("*** Evaluate:", now.strftime('%Y-%m-%d %H:%M:%S'), avg_dict_str,)
