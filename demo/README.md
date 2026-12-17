# Démo interactive (`demo/`)

Ce dossier contient l'application de démonstration (`app.py`) et accueille la courte vidéo de démonstration du projet.

## Lancement sur Google Colab / Kaggle

Exécutez le notebook [`notebooks/05_demo_interactive.ipynb`](../notebooks/05_demo_interactive.ipynb) :
- **Option 1** : widgets interactifs `ipywidgets` directement dans le notebook.
- **Option 2** : lancement de l'application Gradio avec `share=True` pour obtenir un lien web public temporaire.

## Lancement en local

```bash
python demo/app.py --checkpoint checkpoints/fashion_mnist_full/best.pt
```

Ajoutez `--share` pour générer une URL publique partageable.

## Scénario conseillé pour la courte vidéo de démo (60 à 90 secondes)

1. **Montrer DDPM (1000 étapes)** sur une classe (ex. *Basket* ou *Sac*) : noter la qualité et le temps de génération (plusieurs secondes).
2. **Passer à DDIM (50 étapes puis 20 étapes)** avec la **même graine** : montrer que l'image reste nette tout en étant générée **15× à 50× plus vite**.
3. **Faire varier la Guidance ($w = 0 \to 2.5 \to 5.0$)** : montrer le renforcement de la classe demandée et la diminution de diversité si $w$ est trop élevé.
4. **Commenter la frise de débruitage** (du bruit pur $t = T$ jusqu'à l'image finale $t = 0$).

> **Rappel Git** : si la vidéo dépasse 10–15 Mo, privilégiez une version compressée courte (`demo_video.mp4`, 720p, < 10 Mo) ou un lien externe dans ce `README.md`.
