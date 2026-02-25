### 0. Remarque Global

Vous devez charger le jeu de données et identifier la variable cible, explorer les données pour comprendre leurs relations, nettoyer le dataset en traitant les valeurs manquantes et les encodages, puis entraîner et évaluer un modèle de classification pour prédire les catégories avec précision.

Encodez la cible avec :

```python
from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()
y_encoded = le.fit_transform(df['target'])
```

### 1. Dataset : Iris

* **Cible :** `species` (Classification multi-classe : *setosa*, *versicolor*, *virginica*).
* **Énoncé :** "Prédire la variété d'une fleur d'iris en fonction de la géométrie de ses pétales et de ses sépales."

```python
import seaborn as sns

df_iris = sns.load_dataset('iris')
```
---

### 2. Dataset : Penguins

* **Cible :** `species` (Classification multi-classe : *Adelie*, *Chinstrap*, *Gentoo*).
* **Énoncé :** "Identifier l'espèce d'un pingouin à partir de ses mesures physiques (bec, nageoires, masse) et de son lieu d'observation."

```python
import seaborn as sns

df = sns.load_dataset('penguins')
```
---

### 3. Dataset : Adult (Census Income)

* **Cible :** `class` (Classification binaire : `>50K` ou `<=50K`).
* **Énoncé :** "Déterminer si un individu gagne plus de 50 000 $ par an en fonction de son profil socio-démographique (éducation, âge, profession)."

```python
from sklearn.datasets import fetch_openml

# 1. Chargement (as_frame=True pour avoir du Pandas immédiatement)
dataset = fetch_openml(name='adult', version=2, as_frame=True)

# 2. Récupération du DataFrame et de la cible
df_adult = dataset.frame
```