import argparse
import time

import numpy as np
import scipy
import torch
import torch.nn as nn

from dataloader import dataload_superpixel_completion, DataLoader
from models import IRTF
from utils import setup_seed, psnr_n_ssim_superpixel, psnr, ssim
import matplotlib.pyplot as plt
import cv2

parser = argparse.ArgumentParser(description="Run the task of completing msi superpixel with proposed method.")
data_namespace_cave = ["balloons_ms", "beads_ms", "cd_ms", "chart_and_stuffed_toy_ms",
                       "clay_ms", "cloth_ms", "egyptian_statue_ms", "face_ms",
                       "fake_and_real_beers_ms", "fake_and_real_food_ms", "fake_and_real_lemon_slices_ms", "fake_and_real_lemons_ms",
                       "fake_and_real_peppers_ms", "fake_and_real_strawberries_ms", "fake_and_real_sushi_ms", "fake_and_real_tomatoes_ms",
                       "feathers_ms", "flowers_ms", "glass_tiles_ms", "hairs_ms",
                       "jelly_beans_ms", "oil_painting_ms", "paints_ms", "photo_and_face_ms",
                       "pompoms_ms", "real_and_fake_apples_ms", "real_and_fake_peppers_ms", "sponges_ms",
                       "stuffed_toys_ms", "superballs_ms", "thread_spools_ms", "watercolors_ms"]
data_namespace_icvl = ["bguCAMP_0514-1659", "bguCAMP_0514-1712", "bguCAMP_0514-1718", "BGU_0403-1419-1", "bgu_0403-1439", "bgu_0403-1444", "BGU_0522-1113-1", "BGU_0522-1127", "BGU_0522-1201", "BGU_0522-1211",
                       "bulb_0822-0903", "eve_0331-1549", "eve_0331-1551", "eve_0331-1601", "eve_0331-1606", "eve_0331-1618", "eve_0331-1633", "eve_0331-1656", "eve_0331-1705", "gavyam_0823-0933",
                       "gavyam_0823-0944", "gavyam_0823-0945", "gavyam_0823-0950-1", "grf_0328-0949", "hill_0325-1235", "hill_0325-1242", "IDS_COLORCHECK_1020-1215-1", "IDS_COLORCHECK_1020-1223", "Labtest_0910-1502", "Labtest_0910-1504",
                       "Labtest_0910-1509", "Labtest_0910-1510", "Labtest_0910-1513", "lehavim_0910-1600", "lehavim_0910-1605", "lehavim_0910-1607", "lehavim_0910-1610", "Lehavim_0910-1622", "Lehavim_0910-1630", "Lehavim_0910-1633",
                       "Lehavim_0910-1717", "Lehavim_0910-1718", "Lehavim_0910-1725", "lst_0408-1012", "Master20150112_f2_colorchecker", "maz_0326-1048", "mor_0328-1209-2", "nachal_0823-1110", "nachal_0823-1118", "nachal_0823-1127",
                       "nachal_0823-1145", "nachal_0823-1147", "nachal_0823-1152", "nachal_0823-1210-4", "nachal_0823-1214", "nachal_0823-1220", "nachal_0823-1222", "objects_0924-1556", "objects_0924-1557", "objects_0924-1558",
                       "objects_0924-1600", "objects_0924-1601", "objects_0924-1605", "objects_0924-1610", "objects_0924-1611", "objects_0924-1612", "objects_0924-1619", "objects_0924-1620", "objects_0924-1623", "objects_0924-1624",
                       "objects_0924-1633", "objects_0924-1634", "objects_0924-1639", "objects_0924-1648", "objects_0924-1650", "omer_0331-1055", "omer_0331-1131", "omer_0331-1135", "omer_0331-1150", "peppers_0503-1308",
                       "peppers_0503-1311", "peppers_0503-1330", "peppers_0503-1332", "pepper_0503-1228", "plt_0411-1037", "plt_0411-1116", "plt_0411-1155", "plt_0411-1207", "plt_0411-1232-1", "prk_0328-1025",
                       "prk_0328-1034", "prk_0328-1045", "rmt_0328-1249-1", "rsh_0406-1356", "rsh_0406-1413", "rsh_0406-1427", "sami_0331-1019", "sat_0406-1157-1", "selfie_0822-0906", "tree_0822-0853"]
data_namespace_ntire2020 = []
for i in range(900):
    i_str = str(i+1)
    i_str = "0"*(3-len(i_str)) + i_str + ".png"
    data_namespace_ntire2020.append(i_str)

parser.add_argument("--data_path", type=str, default="./CAVE/", help="The file path of the msi data.")
parser.add_argument("--data_name", type=str, default=data_namespace_cave[0])
parser.add_argument("--data_type", type=str, default="cave", help="The type of the data, rgb or msi.")
parser.add_argument("--device", type=str, default="cuda", help="Specify device")
parser.add_argument("--slic_param", type=list, default=[100, 1], help="the param of slic, the number of superpixels and compactness")
parser.add_argument("--superpixel_index", type=int, default=0, help="choose one superpixel to run the task")
parser.add_argument("--epoch", type=int, default=3001)
parser.add_argument("--rate", type=float, default=0.1)
parser.add_argument("--expan", type=list, default=[0.05, 4])
parser.add_argument("--hnt_l", type=int, default=2)
parser.add_argument("--lr", type=float, default=3e-3)
parser.add_argument("--lambda0", type=float, default=1e-3)
parser.add_argument("--lambda1", type=float, default=1e-5)
parser.add_argument("--save_data", type=bool, default=True)
parser.add_argument("--show_data", type=bool, default=True)
parser.add_argument("--show_every", type=int, default=100)
args = parser.parse_args()


setup_seed(0)
t0 = time.time()
data_test = dataload_superpixel_completion(
    args.data_path + args.data_name,
    args.slic_param[0],
    args.slic_param[1],
    args.superpixel_index,
    args.rate,
    args.data_type,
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
mask_x = mask_pad[:-1, :, :] * mask_pad[1:, :, :]
mask_y = mask_pad[:, :-1, :] * mask_pad[:, 1:, :]
mask = datas["mask"][0].to(args.device)[mask_pad == 1].reshape(-1, gt_np.shape[-1])
observed_np = datas["observed"][0].numpy()
observed = datas["observed"][0].to(args.device)[mask_pad == 1].reshape(-1, gt_np.shape[-1])
coords = datas["coords_int"][0].numpy()

net = IRTF(
    [coords.shape[0], gt_np.shape[-1]],
    args.expan,
    args.hnt_l,
).to(args.device)
p = [x for x in net.parameters()]
num_params = sum([param.numel() for param in p])
print("Number of params:%.3fMb" % (num_params * 4 / 1024 / 1024))

optim = torch.optim.Adam(lr=args.lr, params=net.parameters())
loss_fun = nn.MSELoss()

psnr_best = 0
count_best = 0
best_output = 0
t0 = time.time()

for i in range(args.epoch):
    out, core = net()
    loss = 0

    # TV-CST
    trans_factor = torch.zeros((gt_np.shape[0], gt_np.shape[1], net.trans.weight.shape[1])).to(args.device)
    trans_factor[mask_pad[:, :, 0] == 1, :] = net.trans.weight
    loss += args.lambda0 * (
            torch.norm(mask_x[:, :, 0].unsqueeze(-1) * (trans_factor[1:, :, :] - trans_factor[:-1, :, :]), 1) +
            torch.norm(mask_y[:, :, 0].unsqueeze(-1) * (trans_factor[:, 1:, :] - trans_factor[:, :-1, :]), 1)
    )
    loss += args.lambda0 * torch.norm(net.hnt[2].weight[1:, :] - net.hnt[2].weight[:-1, :], 1)
    
    # SNN
    s_1 = torch.sum((torch.linalg.svdvals(core.permute(0, 2, 1).reshape(int(core.shape[0]), -1))))
    s_2 = torch.sum((torch.linalg.svdvals(core.permute(1, 2, 0).reshape(int(core.shape[1]), -1))))
    s_3 = torch.sum((torch.linalg.svdvals(core.permute(2, 1, 0).reshape(int(core.shape[2]), -1))))
    loss += args.lambda1 * (s_1+s_2+s_3)

    loss += torch.norm((out - observed) * mask, 2)

    if i % 10 == 0:
        psnr_best, count_best = psnr_n_ssim_superpixel(out.detach().cpu(), gt_np, observed_np, mask_pad.detach().cpu().numpy(), i, loss.item(), psnr_best, count_best, args.show_every, t0, args.show_data, args.data_type)

    optim.zero_grad()
    loss.backward()
    optim.step()

t1 = time.time() - t0
print(f"The PSNR and SSim of Observed are {psnr(gt_np, observed_np)}, {ssim(gt_np, observed_np, channel_axis=-1)}")

if args.save_data:
    scipy.io.savemat(f"{args.data_name}_{args.superpixel_index}_gt.mat", {"Ohsi": gt_np, "mask_pad": mask_pad.detach().cpu().numpy()})
    scipy.io.savemat(f"{args.data_name}_{args.superpixel_index}_case{args.rate}.mat", {"Nhsi": observed_np})
    recovered = torch.zeros(gt_np.shape).to(args.device)
    recovered[mask_pad == 1] = out.reshape(-1, 1).squeeze()
    scipy.io.savemat(f"{args.data_name}_{args.superpixel_index}_case{args.rate}_irtf.mat", {"Recovered": np.clip((recovered * mask_pad).detach().cpu().numpy(), 0, 1), "time": t1})
