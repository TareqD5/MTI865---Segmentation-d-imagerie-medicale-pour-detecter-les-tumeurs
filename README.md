# MTI865---Segmentation-d-imagerie-medicale-pour-detecter-les-tumeurs par Deep Learning
Ce projet porte sur le développement et l'implémentation de modèles de Deep Learning pour la segmentation automatique de tumeurs cérébrales à partir d'images par Résonance Magnétique (IRM). L'objectif est d'assister les praticiens dans le diagnostic et le suivi des pathologies cérébrales.


##Présentation du Projet
La segmentation d'images médicales est une étape cruciale pour quantifier le volume des tumeurs et planifier les traitements. Dans ce projet, nous utilisons des réseaux de neurones convolutifs (CNN) pour isoler les régions tumorales des tissus sains.

Points clés de l'étude :
Prétraitement des images : Normalisation de l'intensité, correction du biais et redimensionnement des volumes IRM.

Architecture du Modèle : Mise en œuvre de réseaux de type U-Net adaptés à la segmentation 2D.

Fonctions de perte (Loss functions) : Utilisation du coefficient de Dice et de la cross-entropie pondérée pour gérer le déséquilibre de classes (la tumeur occupant une petite partie de l'image).

Évaluation : Mesure de la performance via le score de Dice, la précision et la sensibilité (Recall).


## Stack Technique
Langage : Python
Frameworks Deep Learning : PyTorch
Traitement d'images : OpenCV, SimpleITK, Scikit-Image
Analyse de données : NumPy, Matplotlib


## Résultats
Le modèle permet d'obtenir des masques de segmentation précis, facilitant la distinction entre l'œdème, la tumeur nécrosée et la tumeur active. Les résultats sont validés par comparaison avec les segmentations manuelles (Ground Truth).

Auteur : Tareq DERDAKI

Domaine : Imagerie Médicale / Deep Learning
