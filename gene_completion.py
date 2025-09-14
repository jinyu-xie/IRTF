from utils import setup_seed, psnr_n_ssim_gene
from dataloader import DataLoader, dataload_gene_completion
import time
import argparse
import torch
import torch.nn as nn
import scipy
import numpy as np
from models import IRTF


parser = argparse.ArgumentParser(description="Run the task of completing gene data with proposed method.")


parser.add_argument("--data_path", type=str, default="genedata.mat", help="The filename of the gene data.")
parser.add_argument("--device", type=str, default="cuda", help="Specify device")
parser.add_argument("--epoch", type=int, default=1001)
parser.add_argument("--sample", type=int, default=10)
parser.add_argument("--rate", type=float, default=0.1)
parser.add_argument("--expan", type=list, default=[1, 4])
parser.add_argument("--hnt_l", type=int, default=2)
parser.add_argument("--lr", type=float, default=3e-3)
parser.add_argument("--lambda0", type=float, default=1e-1)
parser.add_argument("--lambda1", type=float, default=1e-6)
parser.add_argument("--save_data", type=bool, default=True)
args = parser.parse_args()


setup_seed(0)
t0 = time.time()
data_test = dataload_gene_completion(
    args.data_path,
    args.rate,
    args.sample,
)
dataloader = DataLoader(
    data_test,
    batch_size=1,
    pin_memory=False,
    num_workers=0,
)
datas = next(iter(dataloader))
print('loading data costs %.5f seconds' % (time.time() - t0))

gt_np = datas["gt"][0].numpy()
mask_pad = datas["mask_pad"][0].to(args.device)
gt = datas["gt"][0].to(args.device)[mask_pad == 1].reshape(-1, gt_np.shape[-1])
mask_x = mask_pad[:-1, :, :] * mask_pad[1:, :, :]
mask_y = mask_pad[:, :-1, :] * mask_pad[:, 1:, :]
mask = datas["mask"][0].to(args.device)[mask_pad == 1].reshape(-1, gt_np.shape[-1])
mask_pad_large = datas["mask_pad_large"][0].to(args.device)[mask_pad == 1].reshape(-1, gt_np.shape[-1])

net = IRTF(
    [gt.shape[0], gt_np.shape[-1]],
    args.expan,
    args.hnt_l,
).to(args.device)

optim = torch.optim.Adam(lr=args.lr, params=net.parameters(), weight_decay=1e-6)
loss_fun = nn.MSELoss()
p = [x for x in net.parameters()]
num_params = sum([param.numel() for param in p])
print("Number of params:%.3fMb" % (num_params * 4 / 1024 / 1024))

psnr_best = 0
count_best = 0
best_output = 0

t0 = time.time()
for i in range(args.epoch):
    out, core = net()
    loss = 0
    trans_factor = torch.zeros((gt_np.shape[0], gt_np.shape[1], net.trans.weight.shape[1])).to(args.device)
    trans_factor[mask_pad[:, :, 0] == 1, :] = net.trans.weight
    loss += args.lambda0 * (
            torch.norm(mask_x[:, :, 0].unsqueeze(-1) * (trans_factor[1:, :, :] - trans_factor[:-1, :, :]), 1) +
            torch.norm(mask_y[:, :, 0].unsqueeze(-1) * (trans_factor[:, 1:, :] - trans_factor[:, :-1, :]), 1)
    )
    loss += args.lambda0 * torch.norm(net.hnt[2].weight[1:, :] - net.hnt[2].weight[:-1, :], 1)
    s_1 = torch.sum((torch.linalg.svdvals(core.permute(0, 2, 1).reshape(int(core.shape[0]), -1))))
    s_2 = torch.sum((torch.linalg.svdvals(core.permute(1, 2, 0).reshape(int(core.shape[1]), -1))))
    s_3 = torch.sum((torch.linalg.svdvals(core.permute(2, 1, 0).reshape(int(core.shape[2]), -1))))
    loss += args.lambda1 * (s_1 + s_2 + s_3)
    loss += torch.norm((out - gt) * mask, 2)

    if i % 10 == 0:
        psnr_best, count_best = psnr_n_ssim_gene(mask_pad_large, out, gt_np, mask_pad, i, loss.item(), psnr_best, count_best, t0)
    optim.zero_grad()
    loss.backward()
    optim.step()

t1 = time.time() - t0

if args.save_data:
    recovered = torch.zeros(gt_np.shape)
    recovered[mask_pad == 1] = best_output

    scipy.io.savemat(f"gene_case{args.rate}_irtf.mat", {"Recovered": np.clip(recovered.numpy(), 0, 1), "time": t1})
