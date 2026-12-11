"""Validate B0 selection for both training and standalone evaluation."""
ARCHITECTURES = ('efficientvit_b0_resize', 'efficientvit_b0_native')


def configure_efficientvit_encoder(args, conf, parser):
    arch = conf.get('model.encoder.arch', 'standard')
    if arch not in ARCHITECTURES:
        return
    if args.wavelet_transform_module_name != 'sample':
        parser.error('EfficientViT-B0 uses its own DWT preprocessing; select --wavelet_transform_module_name=sample')
    if args.encoder_qvariant != 1:
        parser.error('EfficientViT-B0 requires --encoder_qvariant=1; ResNet QBlocks are not used')
    if args.encoder_qtail_layers or conf.get('model.encoder.qtail_layers', []):
        parser.error('EfficientViT-B0 cannot be combined with encoder_qtail_layers')
    if int(conf.get('model.encoder.dim_in', 4)) != 4:
        parser.error('EfficientViT-B0 DWT input requires model.encoder.dim_in=4')
    if (int(conf.get('model.aggregator.latent_size', 256)) != 256 or
            int(conf.get('model.SRGAN.generator.inplanes', 256)) != 256):
        parser.error('EfficientViT-B0 adapter requires 256-channel aggregator and decoder')
    level = conf.get('model.efficientvit.level', 1)
    mode = conf.get('model.efficientvit.mode', 'symmetric')
    if level != 1 or mode != 'symmetric':
        parser.error('EfficientViT-B0 supports model.efficientvit.level=1 and mode=symmetric only')
