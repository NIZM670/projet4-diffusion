# Fiche des données (`DATASHEET.md`)

> Aucun fichier brut lourd n'est déposé dans Git (le dossier `data/raw/` est exclu par `.gitignore`). Utilisez `python data/download_data.py --dataset fashion_mnist` pour récupérer les données automatiquement.

## 1. Jeu principal : Fashion-MNIST

| Caractéristique | Valeur |
|---|---|
| **Source** | Zalando Research — [github.com/zalandoresearch/fashion-mnist](https://github.com/zalandoresearch/fashion-mnist) |
| **Licence** | MIT License |
| **Volume** | 60 000 images d'entraînement + 10 000 images de test |
| **Format** | Niveaux de gris $28 \times 28$ (1 canal) |
| **Classes (10)** | 0: T-shirt/haut, 1: Pantalon, 2: Pull, 3: Robe, 4: Manteau, 5: Sandale, 6: Chemise, 7: Basket, 8: Sac, 9: Bottine |
| **Équilibre** | Parfaitement équilibré (6 000 images/classe en entraînement, 1 000/classe en test) |
| **Prétraitement** | Retournement horizontal aléatoire (`p=0.5`, entraînement uniquement) et normalisation linéaire vers $[-1, 1]$ |

### Sous-ensemble de démarrage (Baseline)
Conformément au cahier des charges, une première phase utilise **4 classes visuellement distinctes** (`[0, 1, 7, 8]` : T-shirt/haut, Pantalon, Basket, Sac) et **16 000 images** afin de valider le U-Net compact et le budget GPU en quelques minutes.

### Limites connues
- Faible résolution ($28 \times 28$) et absence de couleur : certaines classes proches visuellement (Pull, Manteau, Chemise) restent ambiguës même pour un classifieur supervisé.
- Données issues d'un catalogue e-commerce européen centré sur des vêtements isolés sur fond uniforme.

---

## 2. Extension optionnelle : CIFAR-10

| Caractéristique | Valeur |
|---|---|
| **Source** | Alex Krizhevsky (University of Toronto) — [cs.toronto.edu/~kriz/cifar.html](https://www.cs.toronto.edu/~kriz/cifar.html) |
| **Volume** | 50 000 images d'entraînement + 10 000 images de test |
| **Format** | Couleur RGB $32 \times 32$ (3 canaux) |
| **Classes (10)** | Avion, Automobile, Oiseau, Chat, Cerf, Chien, Grenouille, Cheval, Bateau, Camion |
| **Usage** | Activé uniquement si le pipeline Fashion-MNIST est terminé dans le budget GPU (`configs/cifar10_extension.yaml`) |
