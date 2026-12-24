"""Check the release bundles and run a small CPU example of each interface."""
import hashlib
import importlib.util
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parent / 'models'


def load(name):
    folder = ROOT / name
    for entry in (folder / 'SHA256SUMS').read_text().splitlines():
        expected, filename = entry.split('  ', 1)
        if hashlib.sha256((folder / filename).read_bytes()).hexdigest() != expected:
            raise ValueError(f'{name}/{filename} failed verification. Check git lfs pull.')
    spec = importlib.util.spec_from_file_location(name, folder / 'model.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


if __name__ == '__main__':
    reader = load('unfiglet')
    text = (ROOT / 'unfiglet/example.txt').read_text(encoding='utf-8')
    result = reader.read_banner(text)
    if result != 'hello world':
        raise ValueError(f'Unexpected transcription: {result!r}')
    print('unfiglet:', result)
    # A dummy pattern tests the interface, not classification accuracy.
    prediction = load('ascii-guard-v2').classify_grid(' # \n###')
    if prediction['label'] not in ('chihuahua', 'muffin') or not math.isfinite(prediction['logit']):
        raise ValueError('Unexpected classifier output')
    print('ASCII Guard v2: CPU forward pass OK')
