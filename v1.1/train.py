# Mini GPT v1.1: het model trainen.
#
# Het model leest de tekst steeds opnieuw, gokt elke volgende letter
# en past zijn getallen telkens een klein beetje aan.
# Het beste model wordt opgeslagen in model.pt, zodat generate.py het kan gebruiken.
import time
from pathlib import Path

import torch

from model import GPT, Tokenizer

# Instellingen
SEED = 0              # zelfde seed = zelfde uitkomst
BLOCK_SIZE = 64       # hoeveel letters het model terug kan kijken
N_EMBD = 64           # lengte van de vector per letter
N_HEAD = 4            # aantal attention-heads per laag
N_LAYER = 4           # aantal blocks onder elkaar
BATCH_SIZE = 16       # aantal stukjes tekst per stap
LEARNING_RATE = 1e-3  # hoe groot elke stap is (1e-3 = 0.001)
STEPS = 1000          # hoe vaak we de gewichten aanpassen
EVAL_EVERY = 100      # om de hoeveel stappen we kijken hoe het gaat
EVAL_BATCHES = 20     # op hoeveel batches we de loss meten (meer = eerlijker getal)

torch.manual_seed(SEED)
folder = Path(__file__).parent

# De tekst inlezen en omzetten naar getallen
text = (folder / "data" / "tekst.txt").read_text(encoding="utf-8")
tokenizer = Tokenizer(text)
data = torch.tensor(tokenizer.encode(text), dtype=torch.long)

# 90% om van te leren, 10% om te controleren.
# Het model leert nooit van die laatste 10%, dus daar zie je of het echt iets snapt.
split = int(0.9 * len(data))
train_data = data[:split]
val_data = data[split:]
print(f"Text: {len(text)} characters, {tokenizer.vocab_size} unique")
print(f"Train: {len(train_data)} characters, val: {len(val_data)} characters")


def get_batch(d):
    # Pakt een paar willekeurige stukjes tekst.
    # y is x één letter opgeschoven: bij elke letter is de volgende het goede antwoord.
    starts = torch.randint(len(d) - BLOCK_SIZE - 1, (BATCH_SIZE,))
    x = torch.stack([d[s:s + BLOCK_SIZE] for s in starts])
    y = torch.stack([d[s + 1:s + BLOCK_SIZE + 1] for s in starts])
    return x, y


@torch.no_grad()  # bij meten hoeven we niks te leren
def estimate_loss():
    # Meet de loss op een paar batches en neemt het gemiddelde.
    # Eén batch is te veel toeval, het gemiddelde is eerlijker.
    model.eval()
    result = {}
    for name, d in [("train", train_data), ("val", val_data)]:
        losses = [model(*get_batch(d))[1].item() for _ in range(EVAL_BATCHES)]
        result[name] = sum(losses) / len(losses)
    model.train()
    return result


def sample(length=60):
    # Laat het model even een kort stukje schrijven, zodat je ziet hoe het gaat
    model.eval()
    start = torch.tensor([tokenizer.encode("De ")], dtype=torch.long)
    out = tokenizer.decode(model.generate(start, length)[0].tolist())
    model.train()
    return out.replace("\n", " ")


model = GPT(tokenizer.vocab_size, BLOCK_SIZE, N_EMBD, N_HEAD, N_LAYER)
print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}\n")

# AdamW past de gewichten aan. Het is een slimmere versie van SGD:
# elk gewicht krijgt zijn eigen stapgrootte.
optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

best_val = float("inf")
start_time = time.time()

for step in range(STEPS + 1):
    # Af en toe kijken hoe het gaat
    if step % EVAL_EVERY == 0:
        losses = estimate_loss()
        note = ""
        # Beter dan ooit op de controletekst? Dan bewaren we dit model.
        # Wordt het daarna slechter, dan houden we gewoon deze versie.
        if losses["val"] < best_val:
            best_val = losses["val"]
            torch.save({
                "model": model.state_dict(),   # alle getallen van het model
                "chars": tokenizer.chars,      # welke letters het kent
                "settings": {"block_size": BLOCK_SIZE, "n_embd": N_EMBD,
                             "n_head": N_HEAD, "n_layer": N_LAYER},
                "step": step,
                "val_loss": best_val,
            }, folder / "model.pt")
            note = "  <- saved"
        seconds = time.time() - start_time
        print(f"step {step:4d} | train {losses['train']:.3f} | val {losses['val']:.3f} | {seconds:3.0f}s{note}")
        print(f"          {sample()}")

    # Bij de laatste stap alleen nog meten, niet meer leren
    if step == STEPS:
        break

    # De 4 stappen, net als bij het cijfer-netwerk
    x, y = get_batch(train_data)
    _, loss = model(x, y)    # 1. forward en 2. loss
    optimizer.zero_grad()    # oude gradiënten wissen
    loss.backward()          # 3. backward: wie is schuldig aan de fout?
    optimizer.step()         # 4. update: elk gewicht een stapje beter

print(f"\nBest val loss: {best_val:.3f}, saved in model.pt")
print("Run generate.py to let the trained model write.")
