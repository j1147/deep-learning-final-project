from torchvision.models.swin_transformer import _swin_transformer;


swin_supersmall = (_swin_transformer(
		patch_size=[4, 4],
		embed_dim=96,
		depths=[2, 2],
		num_heads=[3, 6],
		window_size=[5, 5],
		stochastic_depth_prob=0.2,
		weights=None,
		progress=False,
		num_classes=10
	),
	'swin_supersmall'
)


swin_sortasmall = (_swin_transformer(
		patch_size=[4, 4],
		embed_dim=96,
		depths=[2, 2, 2],
		num_heads=[3, 6, 12],
		window_size=[5, 5],
		stochastic_depth_prob=0.2,
		weights=None,
		progress=False,
		num_classes=10
	),
	'swin_sortasmall'
)


swin_smalltest = (_swin_transformer(
		patch_size=[4, 4],
		embed_dim=96,
		depths=[1, 1, 1],
		num_heads=[1, 1, 1],
		window_size=[5, 5],
		stochastic_depth_prob=0.2,
		weights=None,
		progress=False,
		num_classes=10
	),
	'swim_smalltest'
)

swin_ultrasmall = (_swin_transformer(
		patch_size=[4, 4],
		embed_dim=96,
		depths=[1, 1],
		num_heads=[1, 1],
		window_size=[5, 5],
		stochastic_depth_prob=0.2,
		weights=None,
		progress=False,
		num_classes=10
	),
	'swim_ultrasmall'
)