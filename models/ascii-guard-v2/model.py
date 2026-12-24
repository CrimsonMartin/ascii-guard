"""Local CPU example. The MIT license in LICENSE covers this code and the model weights."""
import json
from pathlib import Path
import torch
from torch import nn
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parent
CFG = json.loads((ROOT / 'config.json').read_text())

class Stage(nn.Module):
    def __init__(self, inputs, width):
        super().__init__()
        self.down = nn.Sequential(nn.Conv2d(inputs, width, 3, stride=2, padding=1, bias=False),
                                  nn.BatchNorm2d(width), nn.GELU())
        self.residual = nn.Sequential(nn.Conv2d(width, width, 3, padding=1, bias=False),
                                      nn.BatchNorm2d(width), nn.GELU(),
                                      nn.Conv2d(width, width, 3, padding=1, bias=False),
                                      nn.BatchNorm2d(width))

    def forward(self, x):
        x = self.down(x)
        return x + self.residual(x)

class PictureReader(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, 32, padding_idx=0)
        self.features = nn.Sequential(Stage(32, 32), Stage(32, 64), Stage(64, 128), Stage(128, 192))
        self.head = nn.Sequential(nn.BatchNorm1d(384), nn.Dropout(.3), nn.Linear(384, 1))

    def forward(self, ids):
        x = self.embedding(ids.int()).permute(0, 3, 1, 2)
        x = self.features(x).float()
        return self.head(torch.cat((x.mean((2, 3)), x.amax((2, 3))), 1)).flatten()

@torch.inference_mode()
def classify_grid(text):
    lines = text.splitlines()
    ids = {c: i+2 for i, c in enumerate(CFG['chars'])}
    h, w = CFG['grid']
    width = max(map(len, lines), default=0)
    if not text.strip() or len(lines) > h or width > w:
        raise ValueError('Expected a non-empty grid up to 64 by 128 cells')
    grid = torch.full([1, h, w], ids[' '], dtype=torch.long)
    top, left = (h-len(lines))//2, (w-width)//2
    for r, line in enumerate(lines):
        if any(c not in ids for c in line):
            raise ValueError('Unknown grid character')
        for col, char in enumerate(line):
            grid[0, top+r, left+col] = ids[char]
    net = PictureReader(len(ids)+2)
    net.load_state_dict(load_file(ROOT / 'model.safetensors'))
    logit = net.eval()(grid).item()
    return {'label': CFG['classes'][int(logit > CFG['cutoff'])], 'logit': logit}
