Eerste stappen naar AI research en veiligheid

Een neuraal netwerk dat handgeschreven cijfers (0-9) herkent. Eerst zelf geschreven in NumPy, daarna nagebouwd in PyTorch.

Bestanden

numpy_mlp.py - het netwerk in NumPy
pytorch_mlp.py - hetzelfde netwerk in PyTorch
experiments.py - test verschillende instellingen
predict.py - test het getrainde model op data/test_digits.csv
data/experiment_results.csv - resultaten van de experimenten

Gebruiken

python numpy_mlp.py
python pytorch_mlp.py
python experiments.py
python predict.py

Draai pytorch_mlp.py voordat je predict.py gebruikt.

Resultaat

Ongeveer 98% van de testcijfers wordt goed herkend.
