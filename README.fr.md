# SVDD à noyau de Mahalanobis

[English](README.md) · **Français** · [Nederlands](README.nl.md) · [Tiếng Việt](README.vi.md)

Réseaux de capteurs sans fil · Évaluation des archives avec Python

Pour citer cette méthode

[Anomaly detection in wireless sensor networks via support vector data description with Mahalanobis kernels and discriminative adjustment](https://ieeexplore.ieee.org/abstract/document/8108030). 2017 4th NAFOSTED Conference on Information and Computer Science, pp. 7-12. IEEE, 2017.

## Tableau de bord des résultats

Après avoir téléchargé ou cloné le dépôt, ouvrez le [tableau de bord](docs/results-dashboard.html) dans votre navigateur. Il fonctionne hors ligne. Sélectionnez **Français** dans le menu en haut de la page.

![Tableau de bord des résultats](docs/images/interface.webp)

L’implémentation Python applique un noyau gaussien après blanchiment par covariance régularisée. Pour ce noyau à diagonale constante, le dual normalisé du SVM à une classe donne les poids SVDD. La distance au carré dans l’espace des caractéristiques est calculée explicitement. Les distances observées sur données normales déterminent la largeur du noyau par une heuristique. L’ajustement discriminant MATLAB d’origine n’est pas reproduit à l’identique.

Pour chaque capteur, un bloc séparé de 20 % permet de fixer le seuil par un quantile d’échantillon fini, sans accès aux étiquettes de test. L’étude compte 3 000 observations d’ajustement, 16 438 de calibration et 13 955 de test étiquetées.

Nouvelle exécution sous Python. Les classes des données de test archivées sont exceptionnellement faciles à distinguer. Les performances futures des capteurs restent à établir. Le chevauchement entre les échantillons historiques d’entraînement et de test n’a pas fait l’objet d’un audit indépendant.

Vecteurs de support du modèle enregistré et observations de test étiquetées. Cet affichage ne reconstitue pas le classificateur MATLAB original.

## Reproduire les résultats

```bash
python -m pip install -r python/requirements.txt
python python/detector.py --output python/results
cd python && python -m unittest -v test_detector
```

[Résultats Python](python/results/summary.json) · [Courbes ROC et précision-rappel](python/results/benchmark.png) · [Archives MATLAB](docs/images/saved-model-inspection.png)
