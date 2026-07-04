# Classification d'images satellites (Industrial vs Residential) avec Data Augmentation

**Auteur** : Tanguy CESAR
**Cadre** : Master TRIED (CNAM), 2025-2026
**Domaine** : Deep Learning, Computer Vision, CNN

---

## Objectif

Démontrer, sur un cas concret, l'impact de la **data augmentation** sur la
capacité de généralisation d'un CNN entraîné avec très peu de données.

Le notebook compare deux modèles entraînés sur le même petit jeu d'images
satellites (dataset [EuroSAT](https://github.com/phelber/EuroSAT), classes
`Industrial` et `Residential`) :

1. Un CNN entraîné **sans** augmentation → sur-apprentissage marqué et
   généralisation médiocre.
2. Le même CNN entraîné **avec** une stratégie d'augmentation complète
   (rotations 90°, flips, transformations photométriques) → réduction nette
   du sur-apprentissage et meilleure accuracy en test.

## Contenu

```
notebook_classification_data_augmentation.ipynb
```

Le notebook est organisé en 6 sections :
1. Configuration et imports
2. Préparation du dataset (échantillon volontairement réduit : 90 images/classe)
3. Visualisation et analyse statistique des images
4. CNN optimisé sans augmentation + analyse du sur-apprentissage
5. Application de la data augmentation (géométrique + photométrique)
6. Comparaison finale des performances

## Données

Le dataset utilisé est [EuroSAT](https://github.com/phelber/EuroSAT) (images
Sentinel-2, 64×64, licence libre). Il n'est **pas inclus** dans ce dépôt (trop
volumineux) : télécharger le jeu de données et placer les dossiers de classes
(`Industrial/`, `Residential/`) dans un dossier `Data/` à la racine avant
d'exécuter le notebook.

## Environnement

- Python 3, TensorFlow/Keras, scikit-learn, matplotlib, seaborn, PIL, numpy
