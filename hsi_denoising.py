import time
import numpy as np
import scipy
import argparse
import torch
from utils import psnr_n_ssim_superpixel, setup_seed, psnr, ssim
from models import IRTF_for_irregulars
from dataloader import dataload_superpixels_denoising, DataLoader


parser = argparse.ArgumentParser(description="Run the task of denoising HSI with proposed method.")


parser.add_argument("--data_path", type=str, default="./HSI_Datasets/IndianPines/", help="The file path of the hsi data.")
parser.add_argument("--data_name", type=str, default="Indian_pines_corrected")
parser.add_argument("--mat_name", type=str, default="indian_pines_corrected")
parser.add_argument("--data_type", type=str, default="hsi")
parser.add_argument("--device", type=str, default="cuda", help="Specify device")
parser.add_argument("--slic_param", type=list, default=[50, 1], help="the param of slic, the number of superpixels and compactness")
parser.add_argument("--epoch", type=int, default=201)
parser.add_argument("--amount", type=float, default=0)
parser.add_argument("--expan", type=list, default=[0.05, 1])
parser.add_argument("--hnt_l", type=int, default=2)
parser.add_argument("--lr", type=float, default=3e-3)
parser.add_argument("--lambda0", type=float, default=1e-1)
parser.add_argument("--lambda1", type=float, default=1e-6)
parser.add_argument("--save_data", type=bool, default=True)
parser.add_argument("--show_data", type=bool, default=True)
parser.add_argument("--show_every", type=int, default=100)
args = parser.parse_args()

setup_seed(0)
t0 = time.time()
data_test = dataload_superpixels_denoising(
    args.data_path+args.data_name+".mat",
    args.mat_name,
    args.slic_param[0],
    args.slic_param[1],
    args.amount,
)
dataloader = DataLoader(
    data_test,
    batch_size=1,
    pin_memory=False,
    num_workers=0,
)
datas = next(iter(dataloader))
print('loading data costs %.5f seconds' % (time.time() - t0))

gt = datas["gt"][0].numpy()
mask_pad_list = datas["mask_pad_list"]
mask_pad_list = [value.to(args.device).permute(1, 2, 0) for value in mask_pad_list]
mask_pad_x_list = [value[:-1, :, :] * value[1:, :, :] for value in mask_pad_list]
mask_pad_y_list = [value[:, :-1, :] * value[:, 1:, :] for value in mask_pad_list]
mask_fake = np.ones_like(gt)
coords = datas["coords"][0]
superpixel_size = torch.from_numpy(
    np.array([[coords[i, 2]-coords[i, 0]+1, coords[i, 3]-coords[i, 1]+1] for i in range(coords.shape[0])], dtype=np.int32)
).to(args.device)

observed_np = datas["observed"][0].numpy()
observed = [datas["observed"][0].to(args.device)[coords[i][0]:coords[i][2] + 1, coords[i][1]:coords[i][3] + 1, :][mask_pad_list[i][:, :, 0] == 1, :]
            for i in range(coords.shape[0])]

print("There are %d superpixels." % (coords.shape[0]))

net = IRTF_for_irregulars(
    [[observed[i].shape[0], gt.shape[-1]] for i in range(coords.shape[0])],
    args.expan,
    args.hnt_l,
).to(args.device)

optim = torch.optim.Adam(lr=args.lr, params=net.parameters())
para = [x for x in net.parameters()]
num_params = sum([param.numel() for param in para])
print("Number of params:%.3fMb" % (num_params * 4 / 1024 / 1024))

psnr_best = 0
count_best = 0
best_output = 0
t0 = time.time()

for i in range(args.epoch):
    out_core = net()
    loss = 0
    for j in range(coords.shape[0]):

        trans_factor = torch.zeros((superpixel_size[j, 0], superpixel_size[j, 1], net.net[j].trans.weight.shape[1])).to(args.device)
        trans_factor[mask_pad_list[j][:, :, 0] == 1, :] = net.net[j].trans.weight
        loss += args.lambda0 * (
                torch.norm(mask_pad_x_list[j][:, :, 0].unsqueeze(-1) * (trans_factor[1:, :, :] - trans_factor[:-1, :, :]), 1) +
                torch.norm(mask_pad_y_list[j][:, :, 0].unsqueeze(-1) * (trans_factor[:, 1:, :] - trans_factor[:, :-1, :]), 1)
        )
        loss += args.lambda0 * torch.norm(net.net[j].hnt[2].weight[1:, :] - net.net[j].hnt[2].weight[:-1, :], 1)
        s_1 = torch.sum((torch.linalg.svdvals(out_core[j][1].permute(0, 2, 1).reshape(int(out_core[j][1].shape[0]), -1))))
        s_2 = torch.sum((torch.linalg.svdvals(out_core[j][1].permute(1, 2, 0).reshape(int(out_core[j][1].shape[1]), -1))))
        s_3 = torch.sum((torch.linalg.svdvals(out_core[j][1].permute(2, 1, 0).reshape(int(out_core[j][1].shape[2]), -1))))
        loss += args.lambda1 * (s_1 + s_2 + s_3)
        loss += 1e-3 * torch.norm((out_core[j][0]-observed[j]), 1)

    if i % 10 == 0:
        out_hsi = torch.zeros(gt.shape).to(args.device)
        for j in range(coords.shape[0]):
            out_hsi[coords[j][0]:coords[j][2] + 1, coords[j][1]:coords[j][3] + 1, :][mask_pad_list[j][:, :, 0] == 1, :] = out_core[j][0]

        psnr_best, count_best = psnr_n_ssim_superpixel(out_hsi.detach().cpu(), gt, observed_np, mask_fake, i, loss.item(), psnr_best, count_best, args.show_every, t0, args.show_data, args.data_type)
    optim.zero_grad()
    loss.backward()
    optim.step()

t1 = time.time() - t0
print(f"The PSNR and SSim of Observed are {psnr(gt, observed_np)}, {ssim(gt, observed_np, channel_axis=-1)}")

if args.save_data:
    scipy.io.savemat(args.data_path+args.data_name+"_irtf.mat", {args.mat_name: np.clip(out_hsi.cpu().detach().numpy(), 0, 1), "time": t1})
