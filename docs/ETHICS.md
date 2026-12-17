# Réflexion éthique (`ETHICS.md`)

Même si ce projet porte sur un jeu de données académique inoffensif (vêtements en niveaux de gris $28 \times 28$), les mécanismes étudiés (**diffusion**, **accélération d'inférence**, **guidance**) sont au cœur des modèles génératifs contemporains à grande échelle. Cette fiche résume les principaux enjeux identifiés par l'équipe.

## 1. Sobriété énergétique et impact environnemental
- **Constat** : les modèles de diffusion standards (DDPM à 1000 étapes) sont particulièrement énergivores à l'inférence car chaque image nécessite un millier d'appels au réseau de neurones.
- **Démarche du projet** : en privilégiant un **U-Net compact** (~1,8 M paramètres, < 1 Go VRAM), la précision mixte **FP16** et un échantillonneur **DDIM** (20 à 50 étapes), nous divisons le coût de calcul (et donc la consommation électrique par image générée) par un facteur **×20 à ×50** sans ré-entraîner le modèle.
- **Bonne pratique appliquée** : démarrer sur un sous-ensemble réduit (4 classes, 16 000 images) pour valider le code avant tout entraînement complet afin d'éviter le gaspillage de calcul GPU.

## 2. Mémorisation des données et propriété intellectuelle
- **Risque** : les modèles de diffusion peuvent mémoriser et reproduire presque à l'identique des exemples d'entraînement (risque pour la vie privée ou le droit d'auteur sur des jeux de données réels).
- **Mesure dans ce projet** :
  - Utilisation de **Fashion-MNIST** (licence MIT, aucune donnée personnelle ni visage humain).
  - Suivi de la métrique `nn_dist_real` (distance moyenne au plus proche voisin réel dans l'espace des features) dans `src/metrics.py` pour vérifier que le modèle génère des variations nouvelles plutôt que des copies exactes.

## 3. Biais de représentation et effet de la Guidance
- **Biais du jeu de données** : Fashion-MNIST reflète un catalogue de mode spécifique (Zalando Europe) et une taxonomie fixe de 10 catégories.
- **Amplification par la Classifier-Free Guidance (CFG)** : nos expériences montrent qu'augmenter l'échelle $w$ accroît la conformité à la classe demandée mais réduit la **diversité intra-classe** (`feature_diversity`). Transposé à des modèles génératifs humains, ce mécanisme amplifie les stéréotypes majoritaires et efface la diversité des cas minoritaires.

## 4. Transparence et risques de détournement
- **Risque à grande échelle** : l'accélération de la génération (DDIM et successeurs) rend la production de contenus synthétiques trompeurs (désinformation, deepfakes) moins coûteuse et plus accessible.
- **Principes retenus** :
  - Documentation ouverte de l'architecture, des limites et des jeux de données (`MODEL_CARD.md`, `DATASHEET.md`).
  - Étiquetage clair des images produites par l'application de démo comme **images synthétiques générées par modèle de diffusion**.
