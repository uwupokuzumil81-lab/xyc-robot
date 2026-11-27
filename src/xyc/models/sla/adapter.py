"""SLA policy initialization from an exported action model."""

from pathlib import Path

from xyc.models.pi05.adapter import PI05Adapter


class SLAAdapter(PI05Adapter):
    name = 'sla'

    @staticmethod
    def training_options(options, *, smoke=False, no_pretrained=False):
        if no_pretrained and not smoke:
            raise ValueError('SLA requires the converted SLA PyTorch checkpoint')
        return PI05Adapter.training_options({'pretrained': None, **options}, smoke=smoke)

    def __init__(self, model_config, schema, statistics, *, initialize_pretrained=True):
        options = {'pretrained': None, **model_config}
        if initialize_pretrained and not options.get('smoke'):
            source = options['pretrained']
            if not source or not (Path(source).expanduser() / 'model.safetensors').is_file():
                raise ValueError('Set SLA model.pretrained to the local official PyTorch export directory')
        super().__init__(options, schema, statistics, initialize_pretrained=initialize_pretrained)
