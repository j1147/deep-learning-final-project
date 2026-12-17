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

USE_DEVICE = True


def log(message):
	print(f'[{datetime.now()}] {message}')


from models import *

def modify_labels(labels):
	#print(labels)
	labels[labels > 9] = 10
	#print(labels)
	return labels



def main(model_name, batch_size=512, epochs=20, null_percent=0.33):
	# Get data
	device = torch.device(torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else 'cpu')
	log('Starting training with anti-examples')


	image_size = 32

	# Load data
	transform = v2.Compose([
		v2.ToImage(),
		v2.RGB(),
		v2.Resize(image_size),
		v2.ToDtype(torch.float32, scale=True),
		v2.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
	])

	#batch_size = 512
	mnist_digits_trainset = torchvision.datasets.EMNIST(
		root='./data',
		train=True,
		download=True,
		transform=transform,
		split='balanced'
	)
	mnist_digits_loader = torch.utils.data.DataLoader(mnist_digits_trainset, batch_size=batch_size, shuffle=True, num_workers=2)


	#print(mnist_digits_trainset.data.shape)
	#print(len(mnist_digits_trainset.classes))
	#return

	log('Loaded data')


	# Load model
	current_model, model_name = all_models[model_name]

	log(f'Total parameters in {model_name}: {sum(p.numel() for p in current_model.parameters())}')

	then = datetime.now()

	model_name += f'_v_{then.month}-{then.day}-{then.year}_{then.hour}\'{then.minute}\'{then.second}'
	output_file_name = f'./models/{model_name}.csv'

	print(f'Will save this model to {output_file_name}')

	if USE_DEVICE:
		current_model = current_model.to(device)


	# Hyper parameters and scheduling
	loss_function = nn.CrossEntropyLoss()
	optimizer = optim.SGD(current_model.parameters(), lr=0.001, momentum=0.9)
	scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=8, gamma=0.04)
	#epochs = 20


	# Write header
	with open(output_file_name, 'a') as output_stats:
		output_stats.write('Epoch,Loss,Accuracy,Time\n')


	# Train
	log(f'Starting training on modified EMNIST which has {len(mnist_digits_trainset)/batch_size} batches ({batch_size} per batch)')

	for epoch in range(epochs):
		log(f'Epoch {epoch} out of {epochs - 1}')

		current_model.train()

		running_loss = 0.0
		correct = 0

		total = 0

		for iii, data in enumerate(mnist_digits_loader, 0):
			images, labels = data

			this_batch_size = images.shape[0]

			# CHANGE 1: Exclude letters (categorized to null category)
			labels = modify_labels(labels)


			nulls = 0
			for i in range(0, labels.shape[0]):
				#print(labels[i], labels[i].item())
				if labels[i].item() == 10:
					nulls += 1
			
			#print(f'There are {nulls} in total (out of {this_batch_size})')

			# We want only half or less of each batch to be nulls
			nulls = (this_batch_size - nulls) * null_percent/(1 - null_percent)
			images_redistributed = []
			labels_redistributed = []
			for i in range(0, labels.shape[0]):
				if labels[i].item() == 10 and nulls > 0:
					images_redistributed.append(images[i])
					labels_redistributed.append(labels[i])
					nulls -= 1
				elif labels[i].item() != 10:
					images_redistributed.append(images[i])
					labels_redistributed.append(labels[i])

			images = images_redistributed
			labels = labels_redistributed

			labels = torch.stack(labels)

			this_batch_size = len(images)
			total += this_batch_size

			#print(labels)


			# CHANGE 2: Light random noise added
			images = [
				# image + torch.randn_like(image) * (random.random() * 0.15) ** 2
				#image + torch.randn(1, image_size, image_size).expand(3, 32, 32) * (random.random() * 0.3) ** 2 * 3
				(image + torch.randn(1, image_size, image_size).expand(3, image_size, image_size) * (random.random() * 0.3) ** 2 * 3).clamp(-1, 1)
				for image in images
			]

			# CHANGE 3: Some images contain nothing but noise
			for k in range(0, 5):
				j = k * this_batch_size//5
				images[j] = (
					-torch.ones(3, image_size, image_size)
					+ torch.randn(1, image_size, image_size).expand(3, image_size, image_size) * (random.random() * 0.3) ** 2 * 3
				).clamp(-1, 1)

			#images[0] = -torch.ones(3, 32, 32) + torch.randn(1, 32, 32).expand(3, 32, 32) * (random.random() * 0.1)
			#images[-1] = -torch.ones(3, 32, 32) + torch.randn(1, 32, 32).expand(3, 32, 32) * (random.random() * 0.1)
			#labels[0] = 10
			#labels[-1] = 10

			images = torch.stack(images)

			if USE_DEVICE:
				images = images.to(device)
				labels = labels.to(device)

			optimizer.zero_grad()

			with torch.set_grad_enabled(True):
				outputs = current_model(images)
				unknown, predictions = torch.max(outputs, 1)
				loss = loss_function(outputs, labels)

				loss.backward()
				optimizer.step()

			if iii % 100 == 99:
				log(f'Currently at batch {iii}')

			running_loss += loss.item() * images.size(0)
			correct += torch.sum(predictions == labels.data)

		scheduler.step()

		loss = running_loss/total
		accuracy = correct/total

		log(f'Loss: {loss}, accuracy: {accuracy}')

		with open(output_file_name, 'a') as output_stats:
			output_stats.write(f'{epoch},{loss},{accuracy},{datetime.now()}\n')

		if epoch % 5 == 4:
			log('Saving model to file')
			torch.save(current_model.state_dict(), f'./models/{model_name}_epoch_{epoch}')

	log('Finished training!')



import argparse

parser = argparse.ArgumentParser()
parser.add_argument('-m', '--Model', help=f'Specifies the model name. Currently supported: {all_models.keys()}')
parser.add_argument('-b', '--BatchSize', help='Batch size to use. May be different during training depending on the null percentange')
parser.add_argument('-e', '--Epochs', help='Number of epochs')
parser.add_argument('-p', '--PercentNulls', help='Percent of each batch that will possess the null class')

args = parser.parse_args()

if args.Model:
	model_name = args.Model
	if model_name.find('modified') < 0:
		raise ValueError('Must use the modified (11-class) variant for this training type')

batch_size = 256

if args.BatchSize:
	batch_size = abs(int(args.BatchSize))

epochs = 20

if args.Epochs:
	epochs = abs(int(args.Epochs))

null_percent = 0.5

if args.PercentNulls:
	null_percent = abs(float(args.PercentNulls))



if __name__ == '__main__':
	main(model_name, batch_size, epochs, null_percent)