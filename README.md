# RetinoScan-AI — Interface Streamlit

## Détection de la Rétinopathie Diabétique par Deep Learning

RetinoScan-AI est une application médicale d'intelligence artificielle permettant de détecter automatiquement les niveaux de sévérité de la rétinopathie diabétique à partir d'images rétiniennes du fond de l'œil.

Le projet est basé sur le dataset **APTOS 2019** et utilise **EfficientNet-B3** comme architecture finale après comparaison de plusieurs modèles.

---

## Lancement rapide

```bash
cd retinopathy_app
pip install -r requirements.txt
python -m streamlit run app.py
```

> Assure-toi que le chemin vers ton dossier de résultats est correct dans `config.py` (variable `V7_DIR`).

---

## Objectif du projet

Classifier automatiquement les images rétiniennes selon 5 niveaux de sévérité de la rétinopathie diabétique.

| Classe | Description |
|---|---|
| No_DR | Aucune rétinopathie |
| Mild | Rétinopathie légère |
| Moderate | Rétinopathie modérée |
| Severe | Rétinopathie sévère |
| Proliferate_DR | Rétinopathie proliférative |

---

## Dataset

**APTOS 2019 Blindness Detection**

```
https://www.kaggle.com/datasets/sovitrath/diabetic-retinopathy-224x224-2019-data
```

Le dataset contient des images rétiniennes classifiées selon cinq niveaux de sévérité.

---

## Pipeline du projet

```
Image rétinienne → Préprocessing médical → EfficientNet-B3 → Classification → Évaluation → Grad-CAM
```

### Préprocessing médical

Les étapes appliquées (identiques à l'entraînement) :

1. **Suppression du fond noir** — crop des bordures noires des images de fond d'œil
2. **Redimensionnement** — resize à 300×300 pixels
3. **CLAHE** — amélioration du contraste sur le canal L (espace LAB)
4. **Normalisation ImageNet** — mean `[0.485, 0.456, 0.406]` / std `[0.229, 0.224, 0.225]`

Ces étapes améliorent la visibilité des lésions rétiniennes : microanévrismes, hémorragies, exsudats.

---

## Modèles testés

Plusieurs architectures et stratégies ont été expérimentées :

- EfficientNet-B0
- ResNet50
- DenseNet
- EfficientNet-B3
- EfficientNet-B4
- Classification ordinale
- CORAL
- BCE ordinal
- TTA (Test-Time Augmentation)
- Fine-tuning progressif en 2 étapes

**EfficientNet-B3 avec classification ordinale et TTA a donné les meilleurs résultats globaux.**

---

## Modèle final — EfficientNet-B3

| Composant | Détail |
|---|---|
| Backbone | EfficientNet-B3 (ImageNet pretrained) |
| Entrée | 300×300×3 |
| Tête | Dropout(0.3) → Linear(1536, 5) |
| Stratégie | Fine-tuning progressif 2 étapes |
| Inférence | TTA (Test-Time Augmentation) |
| Explicabilité | Grad-CAM |

---

## Métriques obtenues

### Avec TTA

| Métrique | Valeur |
|---|---|
| Accuracy | 0.469 |
| Macro F1-score | 0.382 |
| Quadratic Weighted Kappa (QWK) | 0.434 |

> Le **QWK** est la métrique principale car les classes sont ordinales — il pénalise les erreurs proportionnellement à leur distance ordinale.

---

## Explicabilité — Grad-CAM

L'application intègre Grad-CAM pour visualiser les régions de l'image qui ont le plus influencé la décision du modèle. Cela permet :

- d'améliorer l'interprétabilité du modèle
- de vérifier que le modèle se concentre sur les lésions pertinentes
- de renforcer la confiance clinique dans les prédictions

---

## Structure de l'application

```
retinopathy_app/
├── app.py                    # Point d'entrée principal
├── config.py                 # Chemins et constantes (mettre à jour V7_DIR)
├── requirements.txt
├── styles/
│   └── custom.css            # Thème sombre personnalisé
├── utils/
│   ├── preprocessing.py      # Crop + CLAHE + normalisation
│   ├── model_loader.py       # Chargement EfficientNet-B3
│   ├── prediction.py         # Inférence
│   ├── gradcam.py            # Implémentation Grad-CAM
│   └── visualization.py      # Graphiques de probabilités
└── pages/
    ├── home.py               # Page d'accueil + métriques
    ├── prediction.py         # Upload + prédiction + rapport
    ├── gradcam_page.py       # Visualisation Grad-CAM
    ├── dataset_insights.py   # Graphiques issus de l'entraînement
    └── about_project.py      # Méthodologie et architecture
```

---



L'application charge automatiquement :
- `final_model_aptos_ordinal_effnetb3.pth` — poids du modèle
- `confusion_matrix.png`, `training_curves_stage1.png`, `training_curves_stage2.png`
- `class_distribution.png`, `gradcam_examples.png`, `sample_images.png`
- `classification_report.txt`, `classification_report_tta.txt`
- `history.json`, `comparison.json`, `config.json`

---

## Fonctionnalités de l'interface

| Page | Fonctionnalité |
|---|---|
| Accueil | Métriques du modèle, explication médicale, échelle de sévérité |
| Prédiction | Upload image, preprocessing, inférence, rapport téléchargeable |
| Grad-CAM | Heatmap, overlay, exemples d'entraînement |
| Dataset Insights | Distribution, courbes d'entraînement, matrices de confusion, rapports |
| À propos | Méthodologie, architecture, stratégie d'entraînement, technologies |

---

## Technologies utilisées

- Python 3.11
- PyTorch + torchvision
- OpenCV
- NumPy / Pillow
- Matplotlib / Seaborn
- Streamlit
- Scikit-learn

---

## Perspectives futures

- Vision Transformers (ViT)
- Segmentation des lésions rétiniennes
- Entraînement sur datasets plus larges
- Amélioration du QWK
- Déploiement clinique

---

## Conclusion

Ce projet démontre le potentiel du Deep Learning pour la détection automatique de la rétinopathie diabétique.
EfficientNet-B3 combiné avec un préprocessing médical adapté, une classification ordinale et le Test-Time Augmentation a produit les meilleures performances sur le dataset APTOS 2019.
