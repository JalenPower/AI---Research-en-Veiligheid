# Mini GPT v1.1: het getrainde model laten schrijven.
#
# Laadt model.pt (dat maakt train.py) en laat het model verder schrijven.
import sys
from pathlib import Path

import torch

from model import GPT, Tokenizer

# Instellingen
SEED = 0              # andere seed = ander verhaal
START_TEXT = "De "    # hier begint het model mee (alleen letters die in tekst.txt staan)
NEW_CHARS = 300       # hoeveel letters het model erbij mag schrijven
TEMPERATURE = 1.0     # lager = veilig en saai, hoger = wild en creatief

path = Path(__file__).parent / "model.pt"
if not path.exists():
    sys.exit("No trained model found. Run train.py first.")

# Het opgeslagen model weer opbouwen: dezelfde letters, dezelfde grootte, dezelfde getallen
checkpoint = torch.load(path)
tokenizer = Tokenizer("".join(checkpoint["chars"]))
model = GPT(tokenizer.vocab_size, **checkpoint["settings"])
model.load_state_dict(checkpoint["model"])
model.eval()
print(f"Loaded model.pt (step {checkpoint['step']}, val loss {checkpoint['val_loss']:.3f})")

# Letters die het model niet kent kan het niet lezen
unknown = set(START_TEXT) - set(checkpoint["chars"])
if unknown:
    sys.exit(f"START_TEXT contains characters the model doesn't know: {unknown}")

torch.manual_seed(SEED)
start_ids = torch.tensor([tokenizer.encode(START_TEXT)], dtype=torch.long)
out = model.generate(start_ids, NEW_CHARS, TEMPERATURE)

print("\nGenerated text:")
print("-" * 60)
print(tokenizer.decode(out[0].tolist()))
print("-" * 60)
