"""Explicit joint-action representation, shared by training and checkpoint serving."""
import dataclasses
import json
from pathlib import Path

from openpi import transforms
from mme_vla_suite.training.config import RoboMMEDataConfig


@dataclasses.dataclass(frozen=True)
class AbsoluteJointDataConfig(RoboMMEDataConfig):
    def create(self, assets_dirs, model_config):
        config = super().create(assets_dirs, model_config)
        inputs = config.data_transforms.inputs
        outputs = config.data_transforms.outputs
        assert sum(isinstance(t, transforms.DeltaActions) for t in inputs) == 1
        assert sum(isinstance(t, transforms.AbsoluteActions) for t in outputs) == 1
        return dataclasses.replace(config, data_transforms=transforms.Group(
            inputs=[t for t in inputs if not isinstance(t, transforms.DeltaActions)],
            outputs=[t for t in outputs if not isinstance(t, transforms.AbsoluteActions)]))


def configure(factory, mode):
    if mode == 'delta_joint':
        return factory
    if mode != 'absolute_joint':
        raise ValueError(f'Unsupported action representation: {mode}')
    if type(factory) is not RoboMMEDataConfig:
        raise TypeError(f'Expected RoboMMEDataConfig, got {type(factory)}')
    return AbsoluteJointDataConfig(**{f.name: getattr(factory, f.name) for f in dataclasses.fields(factory)})


def save(config):
    mode = 'absolute_joint' if isinstance(config.data, AbsoluteJointDataConfig) else 'delta_joint'
    (Path(config.checkpoint_dir) / 'action_representation.json').write_text(json.dumps({'mode': mode}, indent=2))


def load(checkpoint):
    path = Path(checkpoint).parent / 'action_representation.json'
    if not path.exists():
        return 'delta_joint'
    value = json.loads(path.read_text())
    if set(value) != {'mode'} or value['mode'] not in ('delta_joint', 'absolute_joint'):
        raise ValueError(f'Invalid action representation: {value}')
    return value['mode']
