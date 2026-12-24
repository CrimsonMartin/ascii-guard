"""Local CPU example. The MIT license in LICENSE covers this code and the model weights."""
import json
from pathlib import Path
import torch
from torch import nn
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parent
CFG = json.loads((ROOT / 'config.json').read_text())

class GridRecognizer(nn.Module):
    """Character-grid OCR: embed each cell, 2-D convs read letter shapes,
    height is pooled away, CTC runs across columns.

    Still text-native (no rasterising, no font): the only formatting used is
    the newline, to know where rows start. Width is down-sampled 2x, so a
    256-column grid gives 128 frames for phrases of a few dozen characters.
    """

    def __init__(self, vocab_size, n_classes, emb=32, ch=64, dropout=0.15):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb, padding_idx=0)

        # Edge padding replicates the border instead of zero-filling. With zero
        # padding, frame 0 carries a unique signature and CTC learns to emit
        # the first character *there* (an anchor) rather than where the letter
        # is - which degenerates into a constant first-letter guess.
        pm = "replicate"

        def block(i, o, pool):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, padding_mode=pm), nn.BatchNorm2d(o), nn.GELU(),
                                 nn.Conv2d(o, o, 3, padding=1, padding_mode=pm), nn.BatchNorm2d(o), nn.GELU(),
                                 nn.MaxPool2d(pool))
        self.body = nn.Sequential(
            block(emb, ch, (2, 1)),        # R/2
            block(ch, ch * 2, (2, 2)),     # R/4, C/2
            block(ch * 2, ch * 4, (2, 1)), # R/8
            block(ch * 4, ch * 4, (2, 1)), # R/16
        )
        self.seq = nn.Sequential(
            nn.Conv1d(ch * 4, ch * 4, 5, padding=2, padding_mode=pm), nn.GELU(),
            nn.Conv1d(ch * 4, ch * 4, 5, padding=2, padding_mode=pm), nn.GELU(),
            nn.Dropout(dropout),
        )
        self.head = nn.Conv1d(ch * 4, n_classes, 1)

    def forward(self, ids):                    # (B, R, C)
        x = self.emb(ids).permute(0, 3, 1, 2)  # (B, E, R, C)
        x = self.body(x)                       # (B, F, R/16, C/2)
        x = x.max(dim=2).values                # collapse height -> (B, F, C/2)
        x = self.seq(x)
        return self.head(x).transpose(1, 2)

@torch.inference_mode()
def read_banner(text):
    lines = text.splitlines()
    ids = {c: i+2 for i, c in enumerate(CFG['vocab']['chars'])}
    if not text.strip() or len(lines) > 12 or max(map(len, lines)) > 184:
        raise ValueError('Expected a non-empty banner up to 12 by 184 cells')
    grid = torch.full([1, *CFG['grid']], ids[' '], dtype=torch.long)
    top, left = CFG['margin']
    for r, line in enumerate(lines):
        if any(c not in ids for c in line):
            raise ValueError('Expected printable ASCII and line breaks')
        for col, char in enumerate(line):
            grid[0, top+r, left+col] = ids[char]
    chars = CFG['chars']
    net = GridRecognizer(len(ids)+2, len(chars)+1, ch=CFG['grid_channels'])
    net.load_state_dict(load_file(ROOT / 'model.safetensors'))
    symbols = net.eval()(grid).argmax(-1)[0].unique_consecutive().tolist()
    return ''.join(chars[i-1] for i in symbols if i)
