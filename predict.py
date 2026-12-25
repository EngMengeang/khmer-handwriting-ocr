#!/usr/bin/env python3
"""Read images of handwritten Khmer text lines with the CRNN + CTC model.

    python predict.py line.png [more.png ...]
    python predict.py line.png --lm-text khmer_sentences.txt     # beam search + language model

One image must hold ONE line of text.
"""
import argparse
import math
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

MAX_WIDTH = 1024
WEIGHTS = Path(__file__).resolve().parent / 'model' / 'best.pt'


def clean(text):
    """Unicode NFC, no zero-width characters, single spaces."""
    text = unicodedata.normalize('NFC', text)
    for z in ('\u200b', '\u200c', '\u200d', '\ufeff'):
        text = text.replace(z, '')
    return ' '.join(text.split())


def block(channels_in, channels_out, pool=None):
    layers = [nn.Conv2d(channels_in, channels_out, 3, padding=1), nn.BatchNorm2d(channels_out), nn.ReLU(True)]
    return layers + ([nn.MaxPool2d(pool)] if pool else [])


class CRNN(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        self.cnn = nn.Sequential(
            *block(1, 64, (2, 2)),        # height 64 -> 32, width / 2
            *block(64, 128, (2, 2)),      # height 32 -> 16, width / 4
            *block(128, 256),
            *block(256, 256, (2, 1)),     # height 16 -> 8
            *block(256, 256),
            *block(256, 256, (2, 1)),     # height 8 -> 4
            *block(256, 256, (4, 1)),     # height 4 -> 1
        )
        self.drop = nn.Dropout(0.3)
        self.rnn = nn.LSTM(256, 256, num_layers=2, bidirectional=True, batch_first=True, dropout=0.3)
        self.fc = nn.Linear(512, n_classes)

    def forward(self, x):
        features = self.cnn(x).squeeze(2).permute(0, 2, 1)   # (batch, steps, 256)
        out, _ = self.rnn(self.drop(features))
        return self.fc(self.drop(out))                       # (batch, steps, classes)


class CharLM:
    """Guesses the next character from the ones before it. Learned from the TRAINING texts only."""

    def __init__(self, texts, order=6):
        self.order = order
        self.counts = defaultdict(Counter)
        for text in texts:
            padded = '\x02' * (order - 1) + text
            for i in range(order - 1, len(padded)):
                for n in range(order):
                    self.counts[padded[i - n:i]][padded[i]] += 1
        self.totals = {context: sum(c.values()) for context, c in self.counts.items()}
        self.memory = {}

    def log_prob(self, prefix, char):
        context = ('\x02' * self.order + prefix[-self.order:])[-(self.order - 1):]
        if (context, char) not in self.memory:
            p = 1.0 / (len(self.counts['']) + 1)
            for n in range(self.order):            # start with short context, then trust longer ones (Witten-Bell)
                seen = self.counts.get(context[len(context) - n:])
                if not seen:
                    break
                total = self.totals[context[len(context) - n:]]
                p = (seen[char] + len(seen) * p) / (total + len(seen))
            self.memory[context, char] = math.log(p)
        return self.memory[context, char]


def add_logs(a, b):
    """log(exp(a) + exp(b)) without overflow."""
    if a < b:
        a, b = b, a
    return a if b == -math.inf else a + math.log1p(math.exp(b - a))


def beam_decode(log_probs, chars, lm, alpha, beta, width=16, top=8):
    """CTC prefix beam search: keep the `width` best texts instead of only the best character at each step.
    alpha = how much to trust the language model, beta = bonus per character."""
    char_id = {c: k for k, c in enumerate(chars, 1)}
    beams = {'': (0.0, -math.inf)}          # text -> (score if it ends in blank, score if it ends in a character)
    lm_score = {'': 0.0}
    for row in log_probs:
        if row[0] > -0.001:                 # surely blank: nothing new can start here
            beams = {t: (add_logs(b, c) + float(row[0]), -math.inf) for t, (b, c) in beams.items()}
            continue
        likely = [(int(k), float(row[k])) for k in np.argsort(row)[-top:] if k and row[k] > -9]
        new = defaultdict(lambda: [-math.inf, -math.inf])
        for text, (blank, char) in beams.items():
            total = add_logs(blank, char)
            same = new[text]
            same[0] = add_logs(same[0], total + float(row[0]))
            if text:
                same[1] = add_logs(same[1], char + float(row[char_id[text[-1]]]))
            for k, p in likely:
                c = chars[k - 1]
                longer = text + c
                before = blank if text and c == text[-1] else total   # a doubled letter needs a blank between
                if before == -math.inf:
                    continue
                entry = new[longer]
                entry[1] = add_logs(entry[1], before + p)
                if longer not in lm_score:
                    lm_score[longer] = lm_score[text] + lm.log_prob(text, c)
        best = sorted(new, key=lambda t: add_logs(*new[t]) + alpha * lm_score[t] + beta * len(t), reverse=True)
        beams = {t: tuple(new[t]) for t in best[:width]}
    return max(beams, key=lambda t: add_logs(*beams[t]) + alpha * lm_score[t] + beta * len(t))


def load_model(path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = CRNN(len(checkpoint['chars']) + 1)
    model.load_state_dict(checkpoint['model'])
    return model.to(device).eval(), checkpoint['chars'], checkpoint['height']


@torch.no_grad()
def log_probs(model, path, height, device):
    img = Image.open(path).convert('L')
    width = max(16, min(MAX_WIDTH, int(img.width * height / img.height)))
    img = img.resize((width, height), Image.BILINEAR)
    x = 1.0 - torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0)    # ink = 1, paper = 0
    out = model(x[None, None].to(device)).log_softmax(-1).float().cpu().numpy()[0]
    return out[:max(1, width // 4)]                                          # one step per 4 pixels


def greedy_decode(out, chars):
    ids = out.argmax(-1).tolist()
    return ''.join(chars[k - 1] for i, k in enumerate(ids) if k and (i == 0 or k != ids[i - 1]))


def main():
    parser = argparse.ArgumentParser(description='Khmer handwritten line OCR')
    parser.add_argument('images', nargs='+', help='image files, one text line each')
    parser.add_argument('--lm-text', help='UTF-8 file of Khmer text, one sentence per line, for the language model')
    parser.add_argument('--weights', default=WEIGHTS)
    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device == 'cpu':
        torch.backends.mkldnn.enabled = False      # oneDNN fails on some CPUs, e.g. Apple Silicon
    model, chars, height = load_model(args.weights, device)
    lm = None
    if args.lm_text:
        with open(args.lm_text, encoding='utf-8') as f:
            lm = CharLM([clean(line) for line in f if line.strip()])

    for path in args.images:
        out = log_probs(model, path, height, device)
        text = beam_decode(out, chars, lm, 0.5, 2.0) if lm else greedy_decode(out, chars)
        print(f'{path}\t{clean(text)}')


if __name__ == '__main__':
    main()
