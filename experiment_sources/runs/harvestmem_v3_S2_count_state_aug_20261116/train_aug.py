import argparse
import importlib.util
import json
from pathlib import Path
import state_reference_augmentation as augmentation
from state_reference_augmentation import train,ek

def main():
    p=argparse.ArgumentParser();p.add_argument('--spec',type=Path,required=True);a=p.parse_args()
    spec=json.loads(a.spec.read_text());augmentation.configure(spec)
    entry=importlib.util.spec_from_file_location('official_train',Path.cwd()/'scripts/train.py')
    official=importlib.util.module_from_spec(entry);entry.loader.exec_module(official)
    config=train.train_config(spec)
    train.install_sampling_config(official,ek.KeyframeConfig(**spec['sampler']),spec['temporal_index'])
    official.main(config)

if __name__=='__main__':main()
