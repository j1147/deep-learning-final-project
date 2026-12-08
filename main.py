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


def main():
	# Get data
	log('Starting')
	device = torch.device(torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else 'cpu')

	transform = v2.Compose([
		v2.ToImage(),
		v2.RGB(),
		v2.Resize(32),
		v2.ToDtype(torch.float32, scale=True),
		v2.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
	])

	batch_size = 256

	mnist_digits_trainset = torchvision.datasets.EMNIST(
		root='./data',
		train=True,
		download=True,
		transform=transform,
		split='digits'
	)
	mnist_digits_loader = torch.utils.data.DataLoader(mnist_digits_trainset, batch_size=batch_size, shuffle=True, num_workers=2)




	"""
	images, labels = next(iter(mnist_digits_loader))

	grid = torchvision.utils.make_grid(images[:16], nrow=4, normalize=True)

	plt.figure(figsize=(15, 15))
	plt.imshow(grid.permute(1, 2, 0))
	plt.axis('off')
	plt.savefig('./test.png')
	"""


	log('Loaded data')

	#swin_weights = torchvision.models.Swin_T_Weights.DEFAULT
	#swin = torchvision.models.swin_t(weights=swin_weights)

	log('Loaded model')

	# Default training: classify 10 digits
	#swin.head = nn.Linear(swin.head.in_features, 10)

	current_model, model_name = swin_ultrasmall

	log(f'Total parameters in {model_name}: {sum(p.numel() for p in current_model.parameters())}')

	then = datetime.now()

	model_name += f'_v_{then.month}-{then.day}-{then.year}_{then.hour}\'{then.minute}\'{then.second}'
	output_file_name = f'./models/{model_name}.csv'

	if USE_DEVICE:
		current_model = current_model.to(device)


	#
	loss_function = nn.CrossEntropyLoss()
	optimizer = optim.SGD(current_model.parameters(), lr=0.001, momentum=0.9)
	scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=8, gamma=0.04)

	epochs = 20

	log(f'Starting training on MNIST which has {len(mnist_digits_trainset)/batch_size} batches ({batch_size} per batch)')


	with open(output_file_name, 'a') as output_stats:
		output_stats.write('Epoch,Accuracy,Loss,Time')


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
			output_stats.write(f'{epoch},{loss},{accuracy},{datetime.now()}')

		if epoch % 5 == 4:
			log('Saving model to file')
			torch.save(current_model.state_dict(), f'./models/{model_name}_epoch_{epoch}')

	log('Finished training!')


	# correct = 0
	# total = 0
	# with torch.no_grad():
	# 	for data in testloader:
	# 		images, labels = data
	# 		if USE_DEVICE:
	# 			images = images.to(device)
	# 			labels = labels.to(device)

	# 		predictive_output = googlenet(images)

	# 		unknown, predicted = torch.max(predictive_output, 1)
	# 		total += labels.size(0)
	# 		correct += (predicted == labels.data).sum().item()

	# log(f'You got {correct} correct out of {total} total! (That\'s {100 * correct/total}!)')



if __name__ == '__main__':
	main()