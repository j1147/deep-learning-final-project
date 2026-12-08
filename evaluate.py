import torch
import torchvision
from torchvision.transforms import v2

import torch.nn as nn
import torch.nn.functional as F

import torch.optim as optim

import matplotlib.pyplot as plt

from datetime import datetime
from torchvision.models.swin_transformer import _swin_transformer;

USE_DEVICE = True

from models import *


def evaluate():
	device = torch.device(torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else 'cpu')
	
	transform = v2.Compose([
		v2.ToImage(),
		v2.RGB(),
		v2.Resize(32),
		v2.ToDtype(torch.float32, scale=True),
		v2.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
	])

	batch_size = 256

	mnist_digits_testset = torchvision.datasets.EMNIST(
		root='./data',
		train=True,
		download=True,
		transform=transform,
		split='digits'
	)
	mnist_digits_loader = torch.utils.data.DataLoader(mnist_digits_testset, batch_size=batch_size, shuffle=True, num_workers=2)


	current_model, model_name = swin_smalltest

	current_model.load_state_dict(
		torch.load(f"./models/swim_smalltest_v_12-7-2026_22'2'5_epoch_4")
	)

	block = current_model.features[1]

	print(block)
	return

	if USE_DEVICE:
		current_model = current_model.to(device)


	correct = 0
	total = 0
	with torch.no_grad():
		for data in mnist_digits_loader:
			images, labels = data
			if USE_DEVICE:
				images = images.to(device)
				labels = labels.to(device)

			predictive_output = current_model(images)

			unknown, predicted = torch.max(predictive_output, 1)
			total += labels.size(0)
			correct += (predicted == labels.data).sum().item()

	print(f'You got {correct} correct out of {total} total! (That\'s {100 * correct/total}!)')

if __name__ == '__main__':
	evaluate()