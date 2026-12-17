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
swin_supersmall_modified = (_swin_transformer(
		patch_size=[4, 4],
		embed_dim=96,
		depths=[2, 2],
		num_heads=[3, 6],
		window_size=[5, 5],
		stochastic_depth_prob=0.2,
		weights=None,
		progress=False,
		num_classes=11
	),
	'swin_supersmall_modified'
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
swin_sortasmall_modified = (_swin_transformer(
		patch_size=[4, 4],
		embed_dim=96,
		depths=[2, 2, 2],
		num_heads=[3, 6, 12],
		window_size=[5, 5],
		stochastic_depth_prob=0.2,
		weights=None,
		progress=False,
		num_classes=11
	),
	'swin_sortasmall_modified'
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

swin_ultrasmall_modified = (_swin_transformer(
		patch_size=[4, 4],
		embed_dim=96,
		depths=[1, 1],
		num_heads=[1, 1],
		window_size=[5, 5],
		stochastic_depth_prob=0.2,
		weights=None,
		progress=False,
		num_classes=11
	),
	'swim_ultrasmall_modified'
)


swin_micro = (_swin_transformer(
		patch_size=[4, 4],
		embed_dim=96,
		depths=[1, 1, 1],
		num_heads=[2, 2, 2],
		window_size=[5, 5],
		stochastic_depth_prob=0.2,
		weights=None,
		progress=False,
		num_classes=10
	),
	'swin_micro'
)
swin_micro_modified = (_swin_transformer(
		patch_size=[4, 4],
		embed_dim=96,
		depths=[1, 1, 1],
		num_heads=[2, 2, 2],
		window_size=[5, 5],
		stochastic_depth_prob=0.2,
		weights=None,
		progress=False,
		num_classes=11
	),
	'swin_micro_modified'
)


all_models = {
	'swin-micro': swin_micro,
	'swin-micro-modified': swin_micro_modified,

	'swin-supersmall': swin_supersmall,
	'swin-supersmall-modified': swin_supersmall_modified,

	'swin-sortasmall': swin_sortasmall,
	'swin-sortasmall-modified': swin_sortasmall_modified,

	'swin-ultrasmall': swin_ultrasmall,
	'swin-ultrasmall-modified': swin_ultrasmall_modified,
}