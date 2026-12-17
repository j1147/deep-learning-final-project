# deep-learning-final-project

Project to analyze the effects of various negative data augmentation schemes on micro-sized variants of [Swin Transformers](https://arxiv.org/pdf/2103.14030).

I was team SN7 focusing on Noise for Knowledge: Effects of Outlier Exposure on Interpretability of MNIST-Trained Networks. This project was built on `torch-2.15.0+cu134` and `torchvision-0.29.2+cu134`. Additionally, `matplotlib` and `argparse` are needed for additional features.

You can run some of your own experiments with commands like:
```
python train_normal.py -m "swin-micro" -e 10 -b 256
python train_antiexamples.py -m "swin-micro-modified" -e 10 -b 256 -p 0.5
python evaluate.py -m "swin-micro" -f "./models/swim_micro_v_12-16-2026_19'27'47_epoch_19"
python model-visualization.py -m "swin-micro" -f "./models/swim_micro_v_12-16-2026_19'27'47_epoch_19"
```
More detail can be obtained by running these files with the `-h` flag.

Shoutout to `https://github.com/hamidkazemi22/vit-visualization/` for the feature visualizations. Some of their code has borrowed and modified slightly in `model-visualizations.py`.
