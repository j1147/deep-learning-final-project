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


def log(message):
	print(f'[{datetime.now()}] {message}')


from models import *




def main(model_name, batch_size=256, epochs=20):
	# Get data
	device = torch.device(torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else 'cpu')
	log('Starting')


	# Load data
	transform = v2.Compose([
		v2.ToImage(),
		v2.RGB(),
		v2.Resize(32),
		v2.ToDtype(torch.float32, scale=True),
		v2.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
	])
	#batch_size = 256
	mnist_digits_trainset = torchvision.datasets.EMNIST(
		root='./data',
		train=True,
		download=True,
		transform=transform,
		split='digits'
	)
	mnist_digits_loader = torch.utils.data.DataLoader(mnist_digits_trainset, batch_size=batch_size, shuffle=True, num_workers=2)

	log('Loaded data')


	# Load model (10 class variant)
	current_model, model_name = swin_micro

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
	log(f'Starting training on MNIST which has {len(mnist_digits_trainset)/batch_size} batches ({batch_size} per batch)')

	for epoch in range(epochs):
		log(f'Epoch {epoch} out of {epochs - 1}')

		current_model.train()

		running_loss = 0.0
		correct = 0

		for i, data in enumerate(mnist_digits_loader, 0):
			inputs, labels = data

			if USE_DEVICE:
				inputs = inputs.to(device)
				labels = labels.to(device)

			optimizer.zero_grad()

			with torch.set_grad_enabled(True):
				outputs = current_model(inputs)
				unknown, predictions = torch.max(outputs, 1)
				loss = loss_function(outputs, labels)

				loss.backward()
				optimizer.step()

			if i % 100 == 99:
				log(f'Currently at batch {i}')

			running_loss += loss.item() * inputs.size(0)
			correct += torch.sum(predictions == labels.data)

		scheduler.step()

		loss = running_loss/len(mnist_digits_trainset)
		accuracy = correct/len(mnist_digits_trainset)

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

args = parser.parse_args()

if args.Model:
	model_name = args.Model
	if model_name.find('modified') >= 0:
		raise ValueError('Must use the normal (10-class) variant for this training type')

batch_size = 256

if args.BatchSize:
	batch_size = abs(int(args.BatchSize))

epochs = 20

if args.Epochs:
	epochs = abs(int(args.Epochs))

if __name__ == '__main__':
	main(model_name, batch_size, epochs)