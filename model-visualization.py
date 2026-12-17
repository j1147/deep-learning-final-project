import torch
import torchvision
from torchvision.transforms import v2

import torch.nn as nn
import torch.nn.functional as F

import torch.optim as optim

import matplotlib.pyplot as plt

from datetime import datetime
from torchvision.models.swin_transformer import _swin_transformer;

import random

import numpy


from models import *





# Code ported from https://github.com/hamidkazemi22/vit-visualization/
class RepeatBatch(nn.Module):
	def __init__(self, repeat: int = 32):
		super().__init__()
		self.size = repeat

	def forward(self, img: torch.tensor):
		return img.repeat(self.size, 1, 1, 1)

class ColorJitter(nn.Module):
	def __init__(self, batch_size: int, shuffle_every: bool = False, mean: float = 1., std: float = 1.):
		super().__init__()
		self.batch_size, self.mean_p, self.std_p = batch_size, mean, std
		self.mean = self.std = None
		self.shuffle()
		self.shuffle_every = shuffle_every

	def shuffle(self):
		self.mean = (torch.rand((self.batch_size, 3, 1, 1,)).cuda() - 0.5) * 2 * self.mean_p
		self.std = ((torch.rand((self.batch_size, 3, 1, 1,)).cuda() - 0.5) * 2 * self.std_p).exp()

	def forward(self, img: torch.tensor) -> torch.tensor:
		if self.shuffle_every:
			self.shuffle()
		return (img - self.mean) / self.std


class GaussianNoise(nn.Module):
	def __init__(self, batch_size: int, shuffle_every: bool = False, std: float = 1., max_iter: int = 400):
		super().__init__()
		self.batch_size, self.std_p, self.max_iter = batch_size, std, max_iter
		self.std = None
		self.rem = max_iter - 1
		self.shuffle()
		self.shuffle_every = shuffle_every

	def shuffle(self):
		self.std = torch.randn(self.batch_size, 3, 1, 1).cuda() * self.rem * self.std_p / self.max_iter
		self.rem = (self.rem - 1 + self.max_iter) % self.max_iter

	def forward(self, img: torch.tensor) -> torch.tensor:
		if self.shuffle_every:
			self.shuffle()
		return img + self.std


class Jitter(nn.Module):
	def __init__(self, lim: int = 32):
		super().__init__()
		self.lim = lim

	def forward(self, x: torch.tensor) -> torch.tensor:
		off1 = random.randint(-self.lim, self.lim)
		off2 = random.randint(-self.lim, self.lim)
		return torch.roll(x, shifts=(off1, off2), dims=(2, 3))

class Tile(nn.Module):
	def __init__(self, rep: int = 384 // 16):
		super().__init__()
		self.rep = rep

	def forward(self, x: torch.tensor) -> torch.tensor:
		dim = x.dim()
		if dim < 3:
			raise NotImplementedError
		elif dim == 3:
			x.unsqueeze(0)
		final_shape = x.shape[:2] + (x.shape[2] * self.rep, x.shape[3] * self.rep)
		return x.unsqueeze(2).unsqueeze(4).repeat(1, 1, self.rep, 1, self.rep, 1).view(final_shape)


class Clip(nn.Module):
	@torch.no_grad()
	def forward(self, x: torch.tensor) -> torch.tensor:
		return x.clamp(min=0, max=1)


def new_init(size: int, batch_size: int = 1, last: torch.nn = None, padding: int = -1, zero: bool = False) -> torch.Tensor:
	output = torch.rand(size=(batch_size, 3, size, size)) if not zero else torch.zeros(size=(batch_size, 3, size, size))
	# output += 0.5
	output = output.cuda()
	if last is not None:
		big_size = size if padding == -1 else size - padding
		up = torch.nn.Upsample(size=(big_size, big_size), mode='bilinear', align_corners=False).cuda()
		scaled = up(last)
		cx = (output.patch_size(-1) - big_size) // 2
		output[:, :, cx:cx + big_size, cx:cx + big_size] = scaled
	output = output.detach().clone()
	output.requires_grad_()
	return output

def _round(num: float) -> str:
	if num > 100:
		return str(int(round(num, 0)))
	if num > 10:
		return str(round(num, 1))
	return str(round(num, 2))



class InvLoss:
	def __init__(self, coefficient: float = 1.0):
		self.c = coefficient
		self.name = ""
		self.last_value = 0

	def __call__(self, x: torch.tensor) -> torch.tensor:
		tensor = self.loss(x)
		self.last_value = tensor.item()
		return self.c * tensor

	def loss(self, x: torch.tensor):
		raise NotImplementedError

	def __str__(self):
		return f'{_round(self.c * self.last_value)}({_round(self.last_value)})'

	def reset(self) -> torch.tensor:
		return 0


class LossArray:
	def __init__(self):
		self.losses = []
		self.last_value = 0

	def __add__(self, other):
		self.losses.append(other)
		return self

	def __call__(self, x: torch.tensor):
		tensor = sum(l(x) for l in self.losses)
		self.last_value = tensor.item()
		return tensor

	def header(self) -> str:
		rest = '\t'.join(l.name for l in self.losses)
		return f'Loss\t{rest}'

	def __str__(self):
		rest = '\t'.join(str(l) for l in self.losses)
		return f'{_round(self.last_value)}\t{rest}'

	def reset(self):
		return sum(l.reset() for l in self.losses)




class BaseTotalVariation(nn.Module):
	def __init__(self, p: int = 2):
		super().__init__()
		self.p = p

	def forward(self, x: torch.tensor) -> torch.tensor:
		x_wise = x[:, :, :, 1:] - x[:, :, :, :-1]
		y_wise = x[:, :, 1:, :] - x[:, :, :-1, :]
		diag_1 = x[:, :, 1:, 1:] - x[:, :, :-1, :-1]
		diag_2 = x[:, :, 1:, :-1] - x[:, :, :-1, 1:]
		return x_wise.norm(p=self.p, dim=(2, 3)).mean() + y_wise.norm(p=self.p, dim=(2, 3)).mean() + \
			   diag_1.norm(p=self.p, dim=(2, 3)).mean() + diag_2.norm(p=self.p, dim=(2, 3)).mean()

class TotalVariation(InvLoss):
	def loss(self, x: torch.tensor):
		return self.tv(x) * numpy.prod(x.shape[-2:]) / self.size

	def __init__(self, p: int = 2, size: int = 224, coefficient: float = 1.):
		super().__init__(coefficient)
		self.tv = BaseTotalVariation(p)
		self.size = size * size



from torchvision.models.swin_transformer import SwinTransformerBlock


class LinearHook:
	def __init__(self, module: nn.Module):
		self.hook = module.register_forward_hook(self.hook_function)
		self.activations = None

	# This is what is called after the linear layer executes
	def hook_function(self, model, layer_in, layer_out):
		x = layer_out
		x = x[0] if isinstance(x, tuple) else x
		self.activations = x
		return self.activations
		


class MLPGELUHook(nn.Module):
	def __init__(self, model: nn.Module, layer: int = 0):
		super().__init__()
		self.classifier = model

		self.layers = [
			block.mlp for block in model.modules() if isinstance(block, SwinTransformerBlock)
		]

		self.layer = layer

		print(self.layers)


		# ViTHook(linear[0], True, 'high')
		# does this:
		# (in BasicHook)
		#	self.hook = linear[0].register_forward_hook(self.base_hook_fn)
		#	self.activations = None
		# (in ViTHook)
		#	self.base_hook_fn = (self, model, input_t, output_t):
		#		x = input_t || output_t
		#		x = x[0] if x is tuple
		#		return self.hook_fn(model, x)
		#	self.hook_fn = (self, model, x):
		#		self.activations = x

		self.fc1_hooks = [
			LinearHook(linear[0]) for linear in self.layers
		]

	def forward(self, x):

		#print('UN-funtunately!', self.fc1_hooks)
		model_output = self.classifier(x)

		hooked_output = [F.gelu(o.activations) for o in self.fc1_hooks]

		return hooked_output[self.layer], model_output

class SwinFeatureHook(InvLoss):
	def __init__(self, hook: MLPGELUHook, feature: int = 0, coefficient: float = 1):
		super().__init__(coefficient)
		self.hook = hook
		self.feature = feature

	def loss(self, x: torch.tensor):
		# Assuming this is the output MLPGELUHook.forward
		hooked_output, model_output = self.hook(x)

		# ViT code where the dimension is (batch, w*h, features?)
		# Swin has (batch, w, h, features?)

		# No CLS + two dimensional mean
		all_features = hooked_output.mean(dim=(1,2))

		# all_features (ViT): (batch, 384)

		#print(x.shape, hooked_output.shape, all_features.shape)
		#print(hooked_output.shape, hooked_output[:, :, :].mean(dim=1).shape)

		mn = min(all_features.shape)
		#print(-all_features[:mn, self.feature].diag().mean())
		return -all_features[:mn, self.feature].mean()





import collections


# Adapted from ImageNetVisualizer from the referenced repo
def modified_feature_visualizer(
	loss_array: LossArray = None, pre_aug: nn.Module = None, post_aug: nn.Module = None,
	steps: int = 2000, lr: float = 0.1, image: torch.tensor = None,
	optimizer: optim.Optimizer = None,
	save_every: int = 200,
	print_every: int = 5
):
	image = image.detach().clone().to('cuda:0').requires_grad_()

	optimizer = optimizer if optimizer is not None else optim.Adam([image], lr=lr, betas=(0.5, 0.99), eps=1e-8)
	lr_scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, 0.)

	print(f'#i\t{loss_array.header()}', flush=True)

	for i in range(steps + 1):
		optimizer.zero_grad()
		augmented = pre_aug(image) if pre_aug is not None else image
		loss = loss_array(augmented)

		if i % print_every == 0:
			print(f'{i}\t{loss_array}', flush=True)
		#if i % save_every == 0 and saver is not None:
		#	saver.save(image, i)

		# loss.backward(retain_graph=True)
		loss.backward()
		optimizer.step()
		lr_scheduler.step()

		image.data = (post_aug(image) if post_aug is not None else image).data

		loss_array.reset()
		torch.cuda.empty_cache()

	optimizer.state = collections.defaultdict(dict)
	return image






def visualize(model_name="swin-micro-modified", file=f"./models/swim_micro_modified_v_12-16-2026_20'0'45_epoch_19"):
	device = torch.device(torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else 'cpu')

	current_model, model_name = all_models[model_name]


	# modals = [swin_supersmall, swin_sortasmall, swin_ultrasmall, swin_micro]

	# for x in modals:
	# 	model, name = x
	# 	print(f'Total parameters in {name}: {sum(p.numel() for p in model.parameters())}')



	current_model.load_state_dict(
		torch.load(file)
	)

	current_model = current_model.to(device)

	block = current_model.features[0]
	
	#print(block[0].mlp[0])
	#print([m for m in block.modules()])

	#for m in current_model.modules():
	#	print('\n\n\n\n\nMODULE')
	#	print(m)
	#return

	#test = MLPHook(current_model)

	#daw = nn.Linear(10, 10, bias=True).
	
	image_size = 32


	# Notes
	# swin_ultrasmall_modified_enhanced
	# Layer 0: 8 features
	# Layer 1: 4 features
	# Layer 2: 2 features

	layers = [range(0, 8), range(0, 4), range(0, 2)]
	#layers = [range(0,0), range(0, 1)]
	#layers = [[383], [767], [1535]]
	layers = [
		range(100, 106),
		range(100, 106),
		range(100, 106)
	]

	for layer, features in enumerate(layers):
		for feature in features:
			loss = LossArray()
			loss += SwinFeatureHook(
				MLPGELUHook(current_model, layer=layer),
				feature=feature
			)
			loss += TotalVariation(2, image_size, coefficient=0.0005 * 3)


			pre, post = nn.Sequential(
				RepeatBatch(8),
				ColorJitter(8, shuffle_every=True),
				GaussianNoise(8, True, 0.5, 400),
				Tile(image_size // image_size),
				Jitter()
			), Clip()

			image = new_init(image_size, 1)

			image.data = modified_feature_visualizer(
				loss,
				image=image,
				pre_aug=pre,
				post_aug=post,
				steps=400,
				lr=0.1,
				print_every=10
			)

			torchvision.utils.save_image(image, f'./visualizations/visual_layer{layer}_feature{feature}.png')

	# saver.save(image) -> saver: ExperimentSaver




import argparse

parser = argparse.ArgumentParser()
parser.add_argument('-m', '--Model', help=f'Specifies the model name. Currently supported: {all_models.keys()}')
parser.add_argument('-f', '--File', help='Specifies the file path for the model file')

args = parser.parse_args()

model_name = ""
file = ""
if args.Model:
	model_name = args.Model

if args.File:
	file = args.File

visualize(model_name, file)