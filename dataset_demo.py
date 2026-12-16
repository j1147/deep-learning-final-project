import torch
import torchvision
from torchvision.transforms import v2

import torch.nn as nn
import torch.nn.functional as F

import torch.optim as optim

import matplotlib.pyplot as plt

from datetime import datetime

import random


def rotate(image):
	image = v2.functional.rotate(image, angle=-90)
	return v2.functional.hflip(image)


def view_dataset():

	image_size = 32

	transform = v2.Compose([
		v2.ToImage(),
		v2.RGB(),
		v2.Resize(image_size),
		rotate,
		v2.ToDtype(torch.float32, scale=True),
		v2.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
	])

	batch_size = 256

	emnist_testset = torchvision.datasets.EMNIST(
		root='./data',
		train=True,
		download=True,
		transform=transform,
		split='balanced'
	)
	emnist_loader = torch.utils.data.DataLoader(
		emnist_testset,
		batch_size=batch_size,
		shuffle=False,
		num_workers=2
	)

	images, labels = next(iter(emnist_loader))

	#print(images.shape)
	print(images[0][:, 10, :])
	#print(torch.randn(1, 32, 32))
	#"""

	images = [
		(image + torch.randn(1, image_size, image_size).expand(3, image_size, image_size) * (random.random() * 0.3) ** 2 * 3).clamp(-1, 1)
		for image in images
	]

	print(images[0][:, 10, :])

	for i in [0, 17, 40, 55, 60, 26, 30]:
		images[i] = (-torch.ones(3, image_size, image_size) + torch.randn(1, image_size, image_size).expand(3, image_size, image_size) * 0.3).clamp(-1, 1)
	#"""

	grid = torchvision.utils.make_grid(images[:64], nrow=8, normalize=True)

	print('The labels for this is', labels[:64])

	plt.figure(figsize=(32, 32))
	plt.imshow(grid.permute(1, 2, 0))
	plt.axis('off')
	plt.savefig('./grid.png')

if __name__ == '__main__':
	view_dataset()