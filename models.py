import torch
from torch import nn
import math
from scipy.fft import dct
import numpy as np
from utils import setup_seed


setup_seed(0)


class IRTF(nn.Module):
    def __init__(self, datasize: list, expan: list, hnt_l: int = 2):
        super(IRTF, self).__init__()
        self.datasize = datasize
        self.hnt_l = hnt_l
        self.expan = expan
        self.core_size = (
            int(np.sqrt(self.expan[0]*self.datasize[0])),
            int(np.sqrt(self.expan[0]*self.datasize[0])),
            int(self.expan[1]*self.datasize[1]),
            )
        self.core = nn.Parameter(torch.Tensor(*self.core_size))

        self.hnt = list()
        for i in range(self.hnt_l - 1):
            self.hnt.append(nn.Linear(int(self.expan[1] * self.datasize[1]), int(self.expan[1] * self.datasize[1]), bias=False))
            self.hnt.append(nn.LeakyReLU())
        self.hnt.append(nn.Linear(int(self.expan[1] * self.datasize[1]), int(self.datasize[1]), bias=False))
        self.hnt = nn.Sequential(*self.hnt)

        self.trans = nn.Linear(int(self.core_size[0] * self.core_size[1]), int(self.datasize[0]), bias=False)
        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.datasize[1])
        self.core.data.uniform_(-stdv, stdv)

    def forward(self):
        out = self.trans(self.hnt(self.core).reshape(-1, self.datasize[1]).T).T
        return out, self.core


class IRTF_for_irregulars(nn.Module):
    def __init__(self, datasize: list, expan: list, hnt_l: int = 2):
        super(IRTF_for_irregulars, self).__init__()
        self.datasize = datasize
        self.hnt_l = hnt_l
        self.expan = expan
        self.net = []
        for i in range(len(self.datasize)):
            self.net.append(IRTF(self.datasize[i], self.expan, self.hnt_l))
        self.net = nn.ParameterList(self.net)

    def forward(self):
        out_core = [value() for value in self.net]
        return out_core
