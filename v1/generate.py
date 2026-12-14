# Mini GPT v1: het model zonder training.

# Alle gewichten zijn nog willekeurig, het model heeft dus nog niks geleerd.
# Dit script meet hoe slecht het is en laat het een stukje tekst schrijven.
# Zo weten we straks precies wat training verandert.
import math
from pathlib import Path

import torch

from model import GPT, Tokenizer

# Instellingen
SEED = 0              # zelfde seed = zelfde uitkomst
BLOCK_SIZE = 64       # hoeveel letters het model terug kan kijken
N_EMBD = 64           # lengte van de vector per letter
N_HEAD = 4            # aantal attention-heads per laag
N_LAYER = 4           # aantal blocks onder elkaar
BATCH_SIZE = 16       # aantal stukjes tekst om de loss op te meten
START_TEXT = "De "    # hier begint het model met schrijven
NEW_CHARS = 50       # hoeveel letters het model erbij mag schrijven

torch.manual_seed(SEED)

# De tekst inlezen en omzetten naar getallen
text = (Path(__file__).parent / "data" / "tekst.txt").read_text(encoding="utf-8")
tokenizer = Tokenizer(text)
data = torch.tensor(tokenizer.encode(text), dtype=torch.long)
print(f"Text: {len(text)} characters, {tokenizer.vocab_size} unique")

model = GPT(tokenizer.vocab_size, BLOCK_SIZE, N_EMBD, N_HEAD, N_LAYER)
model.eval()
print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

# 1. De loss meten op willekeurige stukjes tekst.
# y is gewoon x één letter opgeschoven: bij elke letter is de volgende het juiste antwoord.
starts = torch.randint(len(data) - BLOCK_SIZE - 1, (BATCH_SIZE,))
x = torch.stack([data[s:s + BLOCK_SIZE] for s in starts])
y = torch.stack([data[s + 1:s + BLOCK_SIZE + 1] for s in starts])
with torch.no_grad():
    _, loss = model(x, y)

# Als het model echt nergens iets van weet, is elke letter even waarschijnlijk.
# Dan is de loss precies ln(aantal letters). Daar zou de start dicht bij moeten zitten.
print(f"\nLoss untrained: {loss.item():.3f}")
print(f"Loss pure guessing: {math.log(tokenizer.vocab_size):.3f}  (ln {tokenizer.vocab_size})")

# 2. Wat denkt het model dat er na START_TEXT komt?
start_ids = torch.tensor([tokenizer.encode(START_TEXT)], dtype=torch.long)
with torch.no_grad():
    logits, _ = model(start_ids)
probs = torch.softmax(logits[0, -1], dim=-1)
top = torch.topk(probs, 5)
print(f"\nTop 5 guesses after {START_TEXT!r}:")
for p, i in zip(top.values, top.indices):
    print(f"  {tokenizer.decode([i.item()])!r:6} {p.item():.1%}")
print(f"  (every character equally likely would be {1 / tokenizer.vocab_size:.1%})")

# 3. Het model laten schrijven. Verwacht nog geen echte woorden!
out = model.generate(start_ids, NEW_CHARS)
print("\nGenerated text:")
print("-" * 60)
print(tokenizer.decode(out[0].tolist()))
print("-" * 60)
