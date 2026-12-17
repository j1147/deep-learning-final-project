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

def modify_labels(labels):
	#print(labels)
	labels[labels > 9] = 10
	#print(labels)
	return labels


def evaluate(model_name, file, split='digits', train=False):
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
		train=train,
		download=True,
		transform=transform,
		split=split
	)
	mnist_digits_loader = torch.utils.data.DataLoader(mnist_digits_testset, batch_size=batch_size, shuffle=True, num_workers=2)


	current_model, model_name = all_models[model_name]

	current_model.load_state_dict(
		torch.load(file)
	)

	if USE_DEVICE:
		current_model = current_model.to(device)


	correct = 0
	total = 0
	printed = 0
	with torch.no_grad():
		for data in mnist_digits_loader:
			images, labels = data

			labels = modify_labels(labels)
			if USE_DEVICE:
				images = images.to(device)
				labels = labels.to(device)

			predictive_output = current_model(images)

			unknown, predicted = torch.max(predictive_output, 1)
			if printed < 20:
				#print(predicted)
				#print(labels.data)
				#print('\n\n\n\n\n')
				++printed
			total += labels.size(0)
			correct += (predicted == labels.data).sum().item()

	print(f'{model_name} got {correct} correct out of {total} total! (That\'s {100 * correct/total}%)')


	# prepare to count predictions for each class
	classes = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
	correct_pred = {classname: 0 for classname in classes}
	total_pred = {classname: 0 for classname in classes}

	# again no gradients needed
	with torch.no_grad():
		for data in mnist_digits_loader:
			images, labels = data
			labels = modify_labels(labels)
			if USE_DEVICE:
				images = images.to(device)
				labels = labels.to(device)
			outputs = current_model(images)
			_, predictions = torch.max(outputs, 1)
			# collect the correct predictions for each class
			for label, prediction in zip(labels, predictions):
				if label == prediction:
					correct_pred[classes[label]] += 1
				total_pred[classes[label]] += 1


	# print accuracy for each class
	for classname, correct_count in correct_pred.items():
		accuracy = 100 * float(correct_count) / total_pred[classname]
		print(f'Accuracy for class: {classname} is {accuracy:.1f} %')



import argparse

parser = argparse.ArgumentParser()
parser.add_argument('-m', '--Model', help=f'Specifies the model name. Currently supported: {all_models.keys()}')
parser.add_argument('-f', '--File', help='Specifies the file path for the model file')
parser.add_argument('-s', '--Split', help='Specifies the split used. "balanced" or "digits"')

args = parser.parse_args()

if args.Model:
	model_name = args.Model

if args.File:
	file = args.File

split = "balanced"

if args.Split:
	split = args.Split



if __name__ == '__main__':
	evaluate(model_name, file, split)