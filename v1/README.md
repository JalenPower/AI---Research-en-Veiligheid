Mini GPT

Een klein taalmodel dat tekst letter voor letter leert schrijven. Gebouwd met PyTorch, op dezelfde manier als de grote GPT-modellen, alleen veel kleiner.

Versies

v1 - het model zonder training, alle gewichten zijn nog willekeurig
v1.1 en verder - het model trainen en stap voor stap verbeteren

Bestanden

model.py - hoe het model in elkaar zit
generate.py - maakt het model aan en laat het tekst schrijven
data/tekst.txt - de tekst waar het model van leert

Gebruiken

python generate.py

Resultaat v1

Het model heeft nog niks geleerd, dus het schrijft willekeurige letters. De loss is ongeveer 3.7, bijna precies wat je krijgt als je bij elke letter gokt.
