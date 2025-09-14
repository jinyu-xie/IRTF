import random
import os
from torch.utils.data import DataLoader, Dataset
import h5py as h5
import scipy
from skimage import io
import numpy as np
from skimage.segmentation import slic
from skimage.segmentation import mark_boundaries
from skimage import util
from utils import setup_seed
import matplotlib.pyplot as plt
from scipy.interpolate import griddata
import cv2

setup_seed(0)


class dataload_gene_completion(Dataset):
    def __init__(self, filename, rate, sample):
        super().__init__()
        self.data = scipy.io.loadmat(filename)["data"].astype(np.float32).transpose(1, 2, 0)
        self.mask_pad_large = np.ones_like(self.data)
        self.mask_pad_large[self.data <= 0] = 0

        self.mask_pad = np.ones_like(self.data)
        self.mask_pad[self.data < 0] = 0

        self.mask = np.ones_like(self.data)
        if rate < 1:
            for i in range(self.data.shape[0]):
                for j in range(self.data.shape[1]):
                    for k in range(self.data.shape[2]):
                        if self.mask_pad_large[i, j, k] and random.random() > rate:
                            self.mask[i, j, k] = 0

        self.data /= self.data.max()

        self.data *= self.mask_pad_large
        self.mask *= self.mask_pad_large

    def __len__(self):
        return 1

    def __getitem__(self, idx):
        return {'gt': self.data, 'mask': self.mask, "mask_pad_large": self.mask_pad_large, "mask_pad": self.mask_pad}


class dataload_superpixel_denoising(Dataset):
    def __init__(self, filepath, n_segments, compactness, superpixel_index, case, data_type):
        super().__init__()
        if data_type == "cave":
            filenames = os.listdir(filepath)
            filenames = np.sort(filenames)
            for i in range(len(filenames)):
                temp = io.imread(filepath + '/' + filenames[i])
                if temp.shape[-1] == 4:
                    temp = temp[:, :, 0]
                if i == 0:
                    img = np.zeros((temp.shape[0], temp.shape[1], len(filenames)))
                    img[:, :, i] = temp / temp.max()
                    continue
                img[:, :, i] = temp / temp.max()
        elif data_type == "icvl":
            img = np.array(h5.File(filepath+".mat")["rad"]).transpose(1, 2, 0)[::-1, :, :]
            for i in range(img.shape[-1]):
                img[:, :, i] /= img[:, :, i].max()
        self.img_shape = img.shape

        self.gt = img.astype(np.float32)
        self.observed = util.random_noise(self.gt, mode='gaussian', seed=0, var=0.04).astype(np.float32)
        if case == 2:
            self.observed = util.random_noise(self.observed, mode='salt', seed=0).astype(np.float32)
        elif case == 3:
            add_band = np.random.permutation(self.observed.shape[-1])[:int(0.5 * self.observed.shape[-1])]
            for i in range(len(add_band)):
                add_col_num = np.random.randint(10) + 1
                add_col = np.random.permutation(self.gt.shape[1])[:add_col_num]
                self.observed[:, add_col, add_band[i]] += 0.2 * np.random.random_sample() + 0.5

        segments = slic(self.gt, n_segments=n_segments, compactness=compactness)
        fig, axes = plt.subplots(1, 1, figsize=(20, 20))
        axes.imshow(mark_boundaries(self.gt[:, :, [24, 14, 4]], segments, color=[1, 1, 1]))
        axes.spines['top'].set_linewidth(5.0)
        axes.spines['bottom'].set_linewidth(5.0)
        axes.spines['left'].set_linewidth(5.0)
        axes.spines['right'].set_linewidth(5.0)
        plt.title(filepath, fontsize='large', fontweight='bold')
        plt.savefig(filepath+".png", bbox_inches="tight")
        plt.show()
        if not superpixel_index:
            superpixel_x = int(input("请输入欲恢复的超像素中某一像素的x坐标:"))
            superpixel_y = int(input("请输入欲恢复的超像素中某一像素的y坐标:"))
            superpixel_index = segments[superpixel_x, superpixel_y]
        self.superpixel_index = superpixel_index
        print(f"你选取的超像素的索引为: {superpixel_index}")
        self.pixel_num = segments.max()
        self.coords = np.argwhere(segments == superpixel_index).astype(np.int32)

        self.mask_pad = np.zeros_like(self.gt)
        self.mask_pad[segments == superpixel_index, :] = 1
        self.mask_pad = self.mask_pad[self.coords[:, 0].min():self.coords[:, 0].max() + 1, self.coords[:, 1].min():self.coords[:, 1].max() + 1, :]
        self.gt = self.mask_pad * self.gt[self.coords[:, 0].min():self.coords[:, 0].max() + 1, self.coords[:, 1].min():self.coords[:, 1].max() + 1, :]
        self.observed = self.mask_pad * self.observed[self.coords[:, 0].min():self.coords[:, 0].max() + 1, self.coords[:, 1].min():self.coords[:, 1].max() + 1, :]

        self.observed *= self.mask_pad
        self.coords[:, 0] -= self.coords[:, 0].min()
        self.coords[:, 1] -= self.coords[:, 1].min()

    def __len__(self):
        return 1

    def __getitem__(self, idx):
        return {'gt': self.gt, 'observed': self.observed, 'mask_pad': self.mask_pad, 'coords_int': self.coords,
                "superpixel_index": self.superpixel_index}


class dataload_superpixel_completion(Dataset):
    def __init__(self, filepath, n_segments, compactness, superpixel_index, rate, data_type):
        super().__init__()

        if data_type == "cave":
            filenames = os.listdir(filepath)
            filenames = np.sort(filenames)
            for i in range(len(filenames)):
                if i == 0:
                    temp = io.imread(filepath + '/' + filenames[i])
                    img = np.zeros((temp.shape[0], temp.shape[1], len(filenames)))
                    img[:, :, i] = temp / temp.max()
                    continue
                temp = io.imread(filepath + '/' + filenames[i])
                img[:, :, i] = temp / temp.max()
        elif data_type == "icvl":
            img = np.array(h5.File(filepath + ".mat")["rad"]).transpose(1, 2, 0)[::-3, ::3, :]
            for i in range(img.shape[-1]):
                img[:, :, i] /= img[:, :, i].max()
        elif data_type == "rgb":
            # load png data
            img = io.imread(filepath).astype(np.float32) / 255
            # downsample 4\times
            img = img[::4, ::4, :]
        self.img_shape = img.shape
        self.gt = img.astype(np.float32)

        self.mask = np.ones_like(self.gt)
        for i in range(self.img_shape[0]):
            for j in range(self.img_shape[1]):
                for k in range(self.img_shape[2]):
                    if random.random() > rate:
                        self.mask[i, j, k] = 0

        self.observed = self.mask * self.gt
        segments = slic(self.gt, n_segments=n_segments, compactness=compactness)
        fig, axes = plt.subplots(1, 1, figsize=(20, 20))
        if data_type == "rgb":
            axes.imshow(mark_boundaries(self.gt, segments, color=[1, 1, 1]))
        else:
            axes.imshow(mark_boundaries(self.gt[:, :, [24, 14, 4]], segments, color=[1, 1, 1]))
        axes.spines['top'].set_linewidth(5.0)
        axes.spines['bottom'].set_linewidth(5.0)
        axes.spines['left'].set_linewidth(5.0)
        axes.spines['right'].set_linewidth(5.0)
        plt.title(filepath, fontsize='large', fontweight='bold')
        plt.savefig(filepath + ".png", bbox_inches="tight", dpi=300)
        plt.show()
        if not superpixel_index:
            superpixel_x = int(input("请输入欲恢复的超像素中某一像素的x坐标:"))
            superpixel_y = int(input("请输入欲恢复的超像素中某一像素的y坐标:"))
            superpixel_index = segments[superpixel_x, superpixel_y]
        print(f"你选取的超像素的索引为: {superpixel_index}")
        self.pixel_num = segments.max()

        self.coords = np.argwhere(segments == superpixel_index).astype(np.int32)

        self.mask_pad = np.zeros_like(self.gt)
        self.mask_pad[segments == superpixel_index, :] = 1
        self.mask_pad = self.mask_pad[self.coords[:, 0].min():self.coords[:, 0].max() + 1, self.coords[:, 1].min():self.coords[:, 1].max() + 1, :]

        self.gt = self.mask_pad * self.gt[self.coords[:, 0].min():self.coords[:, 0].max() + 1, self.coords[:, 1].min():self.coords[:, 1].max() + 1, :]
        self.observed = self.mask_pad * self.observed[self.coords[:, 0].min():self.coords[:, 0].max() + 1, self.coords[:, 1].min():self.coords[:, 1].max() + 1, :]
        self.mask = self.mask_pad * self.mask[self.coords[:, 0].min():self.coords[:, 0].max() + 1, self.coords[:, 1].min():self.coords[:, 1].max() + 1, :]

        self.coords[:, 0] -= self.coords[:, 0].min()
        self.coords[:, 1] -= self.coords[:, 1].min()
        print(0)

    def __len__(self):
        return 1

    def __getitem__(self, idx):
        return {'gt': self.gt, 'observed': self.observed, 'mask': self.mask, 'mask_pad': self.mask_pad, 'coords_int': self.coords}


class dataload_superpixels_denoising(Dataset):
    def __init__(self, filepath, name, n_segments, compactness, test=None):
        super().__init__()
        img = scipy.io.loadmat(filepath)[name].astype(np.float32)

        img = (img - np.min(img)) / (np.max(img) - np.min(img))
        self.gt = img.astype(np.float32)

        self.observed = self.gt
        if test:
            self.observed = util.random_noise(self.observed, mode='gaussian', seed=0, var=test).astype(np.float32)
        self.segments = slic(self.gt, n_segments=n_segments, compactness=compactness)

        fig, axes = plt.subplots(1, 1, figsize=(20, 20))
        axes.imshow(mark_boundaries(self.observed[:, :, [24, 14, 4]], self.segments, color=[1, 1, 1]))
        axes.spines['top'].set_linewidth(5.0)
        axes.spines['bottom'].set_linewidth(5.0)
        axes.spines['left'].set_linewidth(5.0)
        axes.spines['right'].set_linewidth(5.0)
        plt.title(filepath, fontsize='large', fontweight='bold')
        plt.show()
        self.coords = list()
        self.mask_pad_list = list()
        for i in range(self.segments.max()):
            coords_i = np.argwhere(self.segments == (i + 1)).astype(np.int32)
            coords_i = np.array([coords_i[:, 0].min(), coords_i[:, 1].min(), coords_i[:, 0].max(), coords_i[:, 1].max()], dtype=np.int32)
            self.coords.append(coords_i)

            mask_i = np.zeros_like(self.segments, dtype=np.float32)
            mask_i[self.segments == (i + 1)] = 1
            mask_i = mask_i[self.coords[i][0]:self.coords[i][2]+1, self.coords[i][1]:self.coords[i][3]+1]
            self.mask_pad_list.append(mask_i)
        self.coords = np.array(self.coords, dtype=np.int32)

    def __len__(self):
        return 1

    def __getitem__(self, idx):
        return {'gt': self.gt, 'observed': self.observed, 'coords': self.coords, 'mask_pad_list': self.mask_pad_list}
