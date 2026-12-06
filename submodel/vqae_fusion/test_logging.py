"""Read real TensorBoard events after running the actual epoch logging loop."""
from contextlib import redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest

import torch
from torch import nn
from torch.utils.tensorboard import SummaryWriter
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from trainer import trainer


class TensorBoardLoggingTests(unittest.TestCase):
    def test_batch_and_epoch_metrics_and_ssim_schedule(self):
        with tempfile.TemporaryDirectory() as directory:
            job = trainer.__new__(trainer)
            job.is_train = True
            job.begin_epochs, job.num_epochs = 0, 3
            job.logs_path = directory
            job.tensorboard_path = str(Path(directory) / 'tensorboard')
            job.writer = SummaryWriter(job.tensorboard_path)
            job.G_render = nn.Linear(1, 1)
            job.G_optim = torch.optim.SGD(job.G_render.parameters(), lr=0.01)
            job.G_lr_scheduler = torch.optim.lr_scheduler.StepLR(job.G_optim, step_size=50)
            job.train_data_loader = [None, None]
            job.val_data_loader = [None]
            job.test_data_loader = [None]
            job.visual_data_loader = []
            job.train_ssim_interval = 2
            job.val_interval, job.test_interval, job.vis_interval = 10, 1, 10
            job.save_ckpt = lambda epoch: None
            calls = []

            def train_step(data, compute_ssim=False):
                calls.append(compute_ssim)
                job.G_optim.step()
                result = {'psnr_3d_clamp': float(len(calls)), 'vq_align_loss': 0.1}
                if compute_ssim:
                    result['ssim_3d_clamp'] = 0.8
                return result

            job.train_step = train_step
            job.test_step = lambda data: dict(psnr_3d_clamp=20.0, ssim_3d_clamp=0.9,
                                              inference_time_sec=0.1, inference_voxels=64,
                                              inference_voxels_per_sec=640.0)
            with redirect_stdout(io.StringIO()):
                job.start()
            events = EventAccumulator(job.tensorboard_path).Reload()
            self.assertEqual(calls, [True, True, False, False, True, True])
            self.assertEqual([x.step for x in events.Scalars('train_batch/psnr_3d_clamp')], list(range(6)))
            self.assertEqual([x.step for x in events.Scalars('train_batch/ssim_3d_clamp')], [0, 1, 4, 5])
            epoch_psnr = events.Scalars('train/psnr_3d_clamp')
            self.assertEqual([x.step for x in epoch_psnr], [0, 1, 2])
            self.assertEqual([x.value for x in epoch_psnr], [1.5, 3.5, 5.5])
            self.assertEqual([x.step for x in events.Scalars('train/ssim_3d_clamp')], [0, 2])
            self.assertEqual(len(events.Scalars('test/psnr_3d_clamp')), 3)
            self.assertEqual(len(events.Scalars('val/ssim_3d_clamp')), 1)
            self.assertEqual(len(events.Scalars('train/vq_align_loss')), 6)


if __name__ == '__main__':
    unittest.main()
