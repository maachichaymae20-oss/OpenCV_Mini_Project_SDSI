# OpenCV : Détection d'objets et détection de visages (Master SDSI)

Mini-projet pratique et pédagogique en **Python** et **OpenCV 4.x** fonctionnant **exclusivement sur des images statiques** (`.jpg`, aucune webcam, aucun flux vidéo) et sur **CPU uniquement** (aucun GPU requis).

## Objectifs et contenu

Le projet suit les mêmes étapes dans le notebook de référence [`presentation_opencv_sdsi_classe.ipynb`](presentation_opencv_sdsi_classe.ipynb) et dans le script [`main.py`](main.py) :

1. **Importations et chemins** (`images/`, `models/`, `results/`).
2. **Chargement d'image** : représentation NumPy et comparaison **BGR vs RGB** (`etape2_bgr_vs_rgb.png`).
3. **Prétraitement** adapté à chaque méthode (`etape3_pretraitement_haar.png`) :
   - **Haar Cascade** : niveaux de gris + égalisation d'histogramme (`cv2.equalizeHist`).
   - **YOLOv4-tiny** : blob 4D `(1, 3, 416, 416)` RGB normalisé dans `[0, 1]` (`swapRB=True`).
4. **Chargement des modèles préentraînés** sur CPU (`haarcascade_frontalface_default.xml`, `yolov4-tiny.cfg`, `yolov4-tiny.weights`, `coco.names`).
5. **Détection de visages frontaux** avec **Haar Cascade** (`etape5_haar_seul.png`).
6. **Détection multi-classes (80 catégories MS COCO)** avec **YOLOv4-tiny**, seuil de confiance (`0.40`) et **NMS (IoU `0.40`)** (`etape6_yolo_avant_apres_nms.png`).
7. **Pipeline complet sur les 5 images `.jpg`** : annotation combinée, images annotées (`resultat_*.jpg`), planches Avant/Après (`comparaison_*.png`) et rapport JSON (`rapport_detections.json`).
8. **Expérience bonus (`minNeighbors`)** : comparaison `minNeighbors = 3, 5, 8` sur `04_bureau_travail.jpg` (`experience_min_neighbors.png`).
9. **Conclusion** : avantages, limites observées et pistes d'amélioration (YuNet, YOLOv8n/v11n ONNX, CLAHE, métriques quantitatives).

## Structure du projet

```text
OpenCV_Mini_Project_SDSI/
├── images/                                # Images statiques d'entrée (.jpg)
│   ├── 01_rue_chien_velo_voiture.jpg      # Benchmark public Darknet (dog.jpg)
│   ├── 02_personne_chien_cheval.jpg       # Benchmark public Darknet (person.jpg)
│   ├── 03_groupe_etudiants.jpg            # Scène de groupe (4 visages frontaux + objets)
│   ├── 04_bureau_travail.jpg              # Bureau étudiant (portrait + test faux positifs)
│   └── 05_match_football.jpg              # Échantillon officiel OpenCV (messi5.jpg)
│
├── models/                                # Modèles préentraînés (aucun entraînement requis)
│   ├── haarcascade_frontalface_default.xml
│   ├── yolov4-tiny.cfg
│   ├── yolov4-tiny.weights
│   └── coco.names
│
├── results/                               # Sorties générées automatiquement
│   ├── etape2_bgr_vs_rgb.png              # Étape 2 : BGR sans conversion vs RGB (main.py)
│   ├── etape3_pretraitement_haar.png      # Étape 3 : gris, égalisation et histogrammes (main.py)
│   ├── etape5_haar_seul.png               # Étape 5 : Haar Cascade seul sur 03_groupe_etudiants.jpg
│   ├── etape6_yolo_avant_apres_nms.png    # Étape 6 : YOLOv4-tiny avant / après NMS
│   ├── resultat_<image>.jpg               # Image annotée (visages Haar + objets YOLO)
│   ├── comparaison_<image>.png            # Planche côte à côte Originale / Annotée (main.py)
│   ├── experience_min_neighbors.png       # Comparaison minNeighbors = 3, 5, 8 (main.py)
│   └── rapport_detections.json            # Coordonnées, classes, scores et paramètres (main.py)
│
├── presentation_opencv_sdsi_classe.ipynb  # Notebook Jupyter de référence (étapes 1 à 9)
├── main.py                                # Script Python autonome synchronisé avec le notebook
├── download_models.py                     # Téléchargement automatique des 4 fichiers modèles
├── requirements.txt                       # Dépendances Python (OpenCV 4.x, NumPy, Matplotlib)
├── GUIDE_PEDAGOGIQUE.md                   # Guide pédagogique détaillé
└── README.md                              # Documentation du projet
```

## Installation

### Windows (PowerShell ou CMD)

```powershell
# 1. Se placer dans le dossier du projet
cd OpenCV_Mini_Project_SDSI

# 2. Créer et activer un environnement virtuel
python -m venv .venv
.venv\Scripts\activate

# 3. Installer les dépendances (OpenCV 4.x requis)
pip install -r requirements.txt

# 4. Télécharger les modèles préentraînés (si absents de models/)
python download_models.py
```

### Linux / macOS (Bash)

```bash
cd OpenCV_Mini_Project_SDSI
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python download_models.py
```

## Exécution

### Option A — Jupyter Notebook (référence principale pour la présentation)

```bash
# Installer Jupyter (une seule fois si nécessaire)
pip install jupyter

# Ouvrir le notebook et exécuter toutes les cellules dans l'ordre (Run All)
jupyter notebook presentation_opencv_sdsi_classe.ipynb
```

Vous pouvez aussi l'ouvrir directement dans **VS Code** (extension *Jupyter*) et cliquer sur **Run All**.

### Option B — Script Python (`main.py`)

```bash
# Traiter toutes les images .jpg et enregistrer les résultats dans results/
python main.py

# Même chose + affichage interactif dans des fenêtres OpenCV
python main.py --show
```

## Paramètres principaux

Les valeurs par défaut sont identiques dans `presentation_opencv_sdsi_classe.ipynb` et `main.py` :

| Paramètre | Valeur | Rôle |
| --- | :---: | --- |
| `IMAGE_DEMO_PEDAGOGIQUE` | `"03_groupe_etudiants.jpg"` | Image utilisée pour les figures des étapes 2, 3, 5 et 6 |
| `PIXEL_DEMO_BGR_RGB` | `(300, 240)` | Coordonnées `(y, x)` du pixel affiché en BGR vs RGB (étape 2) |
| `HAAR_SCALE_FACTOR` | `1.1` | Facteur de réduction de l'échelle à chaque passe Haar |
| `HAAR_MIN_NEIGHBORS` | `5` | Nombre minimal de rectangles voisins pour valider un visage |
| `HAAR_MIN_SIZE` | `(40, 40)` | Taille minimale d'un visage détecté (px) |
| `YOLO_TAILLE_ENTREE` | `(416, 416)` | Résolution d'entrée du réseau YOLOv4-tiny |
| `SEUIL_CONFIANCE_YOLO` | `0.40` | Seuil minimal de confiance par classe |
| `SEUIL_NMS_IOU` | `0.40` | Seuil IoU pour la suppression non-maximale (NMS) |
| `IMAGE_EXPERIENCE_MIN_NEIGHBORS` | `"04_bureau_travail.jpg"` | Image utilisée pour l'expérience bonus de l'étape 8 |
| `VALEURS_MIN_NEIGHBORS` | `[3, 5, 8]` | Valeurs testées pour illustrer la réduction des faux positifs |

## Sources des modèles et images

- **Haar Cascade** : dépôt officiel OpenCV (`opencv/opencv/data/haarcascades/haarcascade_frontalface_default.xml`).
- **YOLOv4-tiny** : dépôt officiel Darknet (`AlexeyAB/darknet` : `yolov4-tiny.cfg`, `yolov4-tiny.weights`, `coco.names`).
- **Images de benchmark** : `dog.jpg` et `person.jpg` (`pjreddie/darknet`), `messi5.jpg` (`opencv/opencv/samples/data`).
- **Images de démonstration de classe / bureau** : `03_groupe_etudiants.jpg` et `04_bureau_travail.jpg`.

## Dépannage rapide

| Erreur | Cause probable | Solution |
| --- | --- | --- |
| `AttributeError: module 'cv2' has no attribute 'CascadeClassifier'` | OpenCV 5.x installé | Installer `pip install "opencv-python>=4.8.0,<5.0.0"` |
| `Modèles manquants dans models/` | Fichiers `.weights`/`.cfg`/`.xml`/`.names` absents | Lancer `python download_models.py` |
| `Impossible de lire l'image` | Fichier `.jpg` corrompu ou chemin Windows avec accents (`cv2.imread`) | Vérifier l'intégrité du fichier et éviter les caractères accentués dans le chemin |
| Aucune détection de visage | Visage de dos, de profil, incliné ou < `40x40` px | Limite normale de Haar Cascade frontal |
| Faux positifs Haar Cascade | Motifs rectangulaires contrastés (fenêtre, plante, ombres) | Augmenter `minNeighbors` (ex. `8`, voir `experience_min_neighbors.png`) |
| Faux positif / objet raté (YOLO) | Seuil trop bas/haut ou limite du modèle *tiny* | Ajuster `SEUIL_CONFIANCE_YOLO` (ex. `0.30` à `0.55`) |
