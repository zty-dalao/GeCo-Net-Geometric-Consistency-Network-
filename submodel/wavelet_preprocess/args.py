"""Independent preprocessing selection, backbone selection and resize flag."""
LEGACY_B0 = {'efficientvit_b0_resize': True, 'efficientvit_b0_native': False}


def add_projection_arguments(parser):
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--wavelet_restore_resolution', '--wavelet-restore-resolution',
                       dest='wavelet_restore_resolution', action='store_true', default=None,
                       help='restore wavelet output to the original detector H/W; independent of Encoder')
    group.add_argument('--no-wavelet_restore_resolution', '--no-wavelet-restore-resolution',
                       dest='wavelet_restore_resolution', action='store_false', default=None,
                       help='keep the native wavelet output size; no effect with wavelet module=none')


def configure_projection(args, conf, parser):
    arch = args.encoder_arch or conf.get('model.encoder.arch', 'standard')
    restore = getattr(args, 'wavelet_restore_resolution', None)
    if restore is None:
        restore = LEGACY_B0.get(arch, conf.get('model.projection.restore_resolution', True))
    if arch in LEGACY_B0:
        arch = 'efficientvit_b0'
    name = args.wavelet_transform_module_name
    if name is None:
        name = conf.get('model.wavelet_transform_module_name', 'sample')
    args.wavelet_transform_module_name = name
    args.wavelet_restore_resolution = bool(restore)
    # Native-wavelet is an existing specialized ResNet preset, retained as-is.
    if arch == 'native_wavelet':
        if name != 'sample':
            parser.error('legacy native_wavelet Encoder requires sample; use standard/efficientvit_b0 for none or QWT')
        if restore:
            parser.error('legacy native_wavelet preset requires --no-wavelet_restore_resolution')
    if name == 'none' and args.encoder_qvariant != 1:
        parser.error('one-channel input requires encoder_qvariant=1; QConv stem requires four channels')
    conf.put('model.encoder.arch', arch)
    args.encoder_arch = arch
    conf.put('model.encoder.dim_in', 1 if name=='none' else 4)
    conf.put('model.wavelet_transform_module_name', name)
    conf.put('model.projection.restore_resolution', bool(restore))
