"""Keep config-selected encoder architecture unless CLI explicitly overrides it."""


def configure_native_encoder(args, conf, parser):
    arch = args.encoder_arch or conf.get('model.encoder.arch', 'standard')
    if arch == 'native_wavelet':
        if args.wavelet_transform_module_name != 'sample':
            parser.error('native_wavelet implements sample/DWT, not QWT/QUAVE')
        if args.encoder_qtail_layers:
            parser.error('native_wavelet uses qvariant; qtail layers are not supported in this preset')
        if conf.get('model.native_wavelet', None) is None:
            parser.error('native_wavelet needs -c conf/train_wavelet_native.conf')
    conf.put('model.encoder.arch', arch)
