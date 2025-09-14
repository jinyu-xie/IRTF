import random
import time
import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
import warnings

warnings.filterwarnings('ignore')


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


setup_seed(0)


# def psnr_n_ssim_gene(recovered, gt, iter, loss, psnr_best, count_best, t0):
#     Psnr_gt = psnr(gt, recovered)
#     Ssim_gt = ssim(gt, recovered, channel_axis=-1)

#     if Psnr_gt > psnr_best:
#         psnr_best = Psnr_gt
#         count_best = iter

#     print('iter:%4.d, loss:%4.9f, psnr:%2.5f, ssim:%1.5f, psnr_best:%2.5f, iter_best:%4.d, time:%4.5f.' % (
#     iter, loss, Psnr_gt, Ssim_gt, psnr_best, count_best, time.time() - t0))

#     return psnr_best, count_best


def psnr_n_ssim_superpixel(recovered, gt, observed, mask_pad, iter, loss, psnr_best, count_best, show_every, t0, show=True, data_type="cave"):
    recovered_np = torch.zeros(gt.shape)
    recovered_np[mask_pad == 1] = recovered.reshape(-1, 1).squeeze()

    Psnr_gt = psnr(gt, np.clip(recovered_np.numpy(), 0, 1))
    Ssim_gt = ssim(gt, np.clip(recovered_np.numpy(), 0, 1), channel_axis=-1)
    if Psnr_gt > psnr_best:
        psnr_best = Psnr_gt
        count_best = iter

    print('iter:%3.d, loss:%4.5f, psnr:%2.5f, ssim:%.5f, psnr_best:%2.5f, iter_best:%3.d, time:%4.5f.'
          % (iter, loss, Psnr_gt, Ssim_gt, psnr_best, count_best, time.time() - t0), end="\r")

    if show and iter % show_every == 0:
        show_band = [25, 15, 5] if data_type == "cave" else [0, 1, 2]
        fig, axes = plt.subplots(1, 3, figsize=(20, 20))
        axes[0].imshow(np.clip(gt[:, :, show_band], 0, 1))
        axes[1].imshow(np.clip(recovered_np[:, :, show_band], 0, 1))
        axes[2].imshow(np.clip(observed[:, :, show_band], 0, 1))
        plt.show()

    return psnr_best, count_best


def psnr_n_ssim_gene(mask, out, gt, mask_pad, iter, loss, psnr_best, count_best, t0):
    
    recovered = (mask * out).detach().cpu()

    recovered_np = torch.zeros(gt.shape)
    recovered_np[mask_pad == 1] = recovered.reshape(-1, 1).squeeze()

    Psnr_gt = psnr(gt, recovered_np.numpy())
    Ssim_gt = ssim(gt, recovered_np.numpy(), channel_axis=-1)

    if Psnr_gt > psnr_best:
        psnr_best = Psnr_gt
        count_best = iter

    print('iter:%4.d, loss:%4.9f, psnr:%2.5f, ssim:%1.5f, psnr_best:%2.5f, iter_best:%4.d, time:%4.5f.' % (
    iter, loss, Psnr_gt, Ssim_gt, psnr_best, count_best, time.time() - t0), end="\r")

    return psnr_best, count_best