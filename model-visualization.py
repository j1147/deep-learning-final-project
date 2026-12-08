import torch
import torchvision
from torchvision.transforms import v2

import torch.nn as nn
import torch.nn.functional as F

import torch.optim as optim

import matplotlib.pyplot as plt

from datetime import datetime
from torchvision.models.swin_transformer import _swin_transformer;


def visualize():
	current_model = _swin_transformer(
		patch_size=[4, 4],
		embed_dim=96,
		depths=[2, 2, 2],
		num_heads=[3, 6, 12],
		window_size=[5, 5],
		stochastic_depth_prob=0.2,
		weights=None,
		progress=False,
		num_classes=10
	)

	current_model.load_state_dict(
		torch.load(f"./models/swin_sortasmall_v_12-7-2026_21'23'22_epoch_4")
	)