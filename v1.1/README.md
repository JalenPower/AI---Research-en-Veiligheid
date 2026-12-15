Mini GPT v1.1

Het mini GPT model uit v1, maar nu getraind. Het model leest de tekst steeds opnieuw, gokt elke volgende letter en wordt elke stap een klein beetje beter.

Bestanden

model.py - hoe het model in elkaar zit (zelfde als v1)
train.py - traint het model en slaat het beste model op in model.pt
generate.py - laadt model.pt en laat het getrainde model schrijven
data/tekst.txt - de tekst waar het model van leert

Gebruiken

python train.py
python generate.py

Draai train.py voordat je generate.py gebruikt. Trainen duurt ongeveer 2 minuten.

Resultaat 1:


De loss gaat van 3.7 naar 2.36. Het model schrijft nu spaties, punten en stukjes die op Nederlandse woorden lijken. De tekst is nog veel te klein, dus na ongeveer 300 stappen begint het model de tekst uit zijn hoofd te leren. Daarom bewaart train.py alleen het beste model.

Resultaat 2:

Text: 2894 characters, 42 unique

Train: 2604 characters, val: 290 characters

Parameters: 208,810



step    0 | train 3.717 | val 3.731 |   1s  <- saved

         De zc,mfGlvwIkroNa zSot.?rjHjsjn,jeavEmiGzrrvSG,..lhljWm,keh kg

step  100 | train 2.183 | val 2.469 |   8s  <- saved

         De woaf zawldon Hn,, ogeit he dersenng in naateretatenaat he d 

step  200 | train 1.920 | val 2.361 |  17s  <- saved

         De bog. ster zat niet elcn zogon. Det jnMgeuwolst n , jroma haa

step  300 | train 1.720 | val 2.357 |  24s  <- saved

         De mouw.  Dengengen Derengechpr nin deten. Ie waal jngen.n In f

step  400 | train 1.448 | val 2.528 |  33s

         De jorg de stijn he mijkt kke en vagrst oogrkter nin een hecher

step  500 | train 1.165 | val 2.720 |  41s

         De tre nien. Als belkme beteed boud de het. Den hemid het prpel

step  600 | train 0.778 | val 3.032 |  49s

         De ijngen iets nap eeksn hoog denken en els hond tierken maan n

step  700 | train 0.515 | val 3.484 |  57s

         De sin dag begenen , wist een en zijn e nongede win, st woordwa

step  800 | train 0.363 | val 3.775 |  65s

         De been broogenk en de van stre rat bij eelk voorbeeld een paar

step  900 | train 0.261 | val 4.148 |  74s

         De voorbeelden en past bij elk voorbeeld een paar getallen aan.

step 1000 | train 0.246 | val 4.136 |  83s

         De nallear. In stater hen schov lkerkeen. Het programa naa het 


Na ongeveer 300 stappen begint het model de tekst uit tekst.txt te kopiëren in plaats van te leren hoe Nederlands werkt, omdat er te weinig data is. Je ziet het aan de val loss, die na stap 300 weer stijgt terwijl de train loss blijft dalen. Bij stap 900 schrijft het model bijna letterlijk een zin uit tekst.txt over.
