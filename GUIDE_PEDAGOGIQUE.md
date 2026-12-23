# OpenCV : Détection d’objets et détection de visages — Guide pédagogique (Master SDSI)

Ce document accompagne le mini-projet exécutable situé dans [OpenCV_Mini_Project_SDSI](https://github.com/maachichaymae20-oss/OpenCV_Mini_Project_SDSI). Il regroupe la justification méthodologique, l’architecture du projet, les rappels Python/NumPy/OpenCV, **l’explication détaillée section par section** de [main.py](main.py), les **résultats expérimentaux réels** obtenus sur 5 images statiques, le guide d’installation (CPU uniquement) et la conclusion.

> [!IMPORTANT]
> **Règle respectée :** ce projet traite **uniquement des images statiques** (`.jpg`) stockées dans [images/](images/). Aucune webcam, caméra en direct ni flux vidéo n’est utilisé.

---

## 1. Choix des méthodes et distinction fondamentale

### Architecture globale du pipeline

```mermaid
flowchart LR
    A["Images statiques (images/*.jpg)"] --> B["Chargement NumPy (BGR)"]
    B --> C["Prétraitement Haar : Gris + equalizeHist"]
    B --> D["Prétraitement YOLO : Blob 416x416 RGB [0,1]"]
    C --> E["Haar Cascade (XML)"]
    D --> F["YOLOv4-tiny (cv2.dnn CPU)"]
    E --> G["Rectangles visages (vert)"]
    F --> H["Filtrage confiance + NMS"]
    H --> I["Rectangles objets + score (%)"]
    G --> J["Annotation + sauvegarde (results/)"]
    I --> J
```

### Pourquoi deux méthodes complémentaires ?

| Critère | Détection de visages : **Haar Cascade** | Détection d’objets : **YOLOv4-tiny (`cv2.dnn`)** |
| --- | --- | --- |
| **Type de modèle** | Classifieur classique en cascade (Viola–Jones, 2001) | Réseau de neurones convolutif profond (*Deep Learning*) |
| **Cible apprise** | **Une seule catégorie** : visages humains **frontaux** | **80 catégories** du jeu de données MS COCO (`person`, `car`, `dog`, `laptop`, `cup`, etc.) |
| **Entrée attendue** | Image en **niveaux de gris** (1 canal), fenêtres glissantes multi-échelles | Tenseur normalisé (`blob`) **RGB 416×416** dans `[0, 1]` |
| **Fichiers nécessaires** | 1 fichier XML (~908 Ko) | `.cfg` (3,2 Ko), `.weights` (~23 Mo), `coco.names` (0,6 Ko) |
| **Score de confiance** | **Non** (retourne seulement des boîtes filtrées par `minNeighbors`) | **Oui** (probabilité par classe entre `0` et `1`, ex. `94.1%`) |
| **Dépendance GPU** | Aucune (CPU pur) | Aucune (CPU pur via `cv2.dnn` OpenCV) |
| **Usage recommandé** | Pédagogie historique, visages frontaux simples | Détection multi-classes généraliste temps réel/léger |

> [!WARNING]
> **Haar Cascade n’est PAS un détecteur général d’objets du quotidien.** Il fonctionne par des filtres rectangulaires très simples (zones claires/sombres) appris sur des milliers de visages frontaux et de contre-exemples. Il échoue dès que le visage est de dos, fortement incliné ou occulté, et ne peut pas distinguer une tasse, un vélo, un chien et un ordinateur avec un seul fichier XML.

### Différence entre détection de visages et détection générale d’objets

- La **détection de visages** répond à une question **spécialisée** : *« Où se trouvent les visages humains dans l’image ? »* (1 classe géométriquement très régulière : deux yeux sombres sous le front, arête du nez claire, bouche plus sombre).
- La **détection générale d’objets** répond à une question **multi-classes** : *« Quels objets parmi $K$ catégories (ici $K = 80$) sont présents et où se trouvent-ils ? »* (formes, textures, poses et échelles très variées).
- Ainsi, sur une photo d’une personne vue de dos (image 2 ci-dessous), **YOLO détecte `personne (99.4%)`**, tandis que **Haar Cascade renvoie 0 visage** — ce qui est parfaitement cohérent !

---

## 2. Structure complète du projet et rôle de chaque fichier

```text
OpenCV_Mini_Project_SDSI/
├── images/                                # Entrée : images statiques (.jpg)
│   ├── 01_rue_chien_velo_voiture.jpg      # Benchmark public Darknet (dog.jpg)
│   ├── 02_personne_chien_cheval.jpg       # Benchmark public Darknet (person.jpg)
│   ├── 03_groupe_etudiants.jpg            # Scène de classe (4 visages frontaux + objets)
│   ├── 04_bureau_travail.jpg              # Portrait bureau (1 vrai visage + tests faux positifs)
│   └── 05_match_football.jpg              # Échantillon officiel OpenCV (messi5.jpg)
│
├── models/                                # Modèles préentraînés (aucun entraînement depuis zéro)
│   ├── haarcascade_frontalface_default.xml # Arbres et seuils Haar Cascade (visages frontaux)
│   ├── yolov4-tiny.cfg                    # Architecture des couches du réseau YOLOv4-tiny
│   ├── yolov4-tiny.weights                # Poids numériques appris sur MS COCO (23 Mo)
│   └── coco.names                         # 80 noms de classes (1 classe par ligne)
│
├── results/                               # Sorties générées automatiquement par main.py
│   ├── etape2_bgr_vs_rgb.png              # Étape 2 : BGR sans conversion vs RGB
│   ├── etape3_pretraitement_haar.png      # Étape 3 : gris, égalisation et histogrammes
│   ├── etape5_haar_seul.png               # Étape 5 : Haar Cascade seul
│   ├── etape6_yolo_avant_apres_nms.png    # Étape 6 : YOLOv4-tiny avant / après NMS
│   ├── resultat_<nom_image>.jpg           # Image annotée (cadres + étiquettes)
│   ├── comparaison_<nom_image>.png        # Planche Avant / Après en RGB (Matplotlib)
│   ├── experience_min_neighbors.png       # Comparaison minNeighbors = 3, 5, 8 (étape 8)
│   └── rapport_detections.json            # Données structurées : boîtes, classes, scores, NMS
│
├── presentation_opencv_sdsi_classe.ipynb  # Notebook Jupyter de référence (étapes 1 à 9)
├── download_models.py                     # Utilitaire de téléchargement automatique des modèles
├── main.py                                # Pipeline principal synchronisé avec le notebook
├── requirements.txt                       # Dépendances Python (OpenCV 4.x, NumPy, Matplotlib)
├── GUIDE_PEDAGOGIQUE.md                   # Guide pédagogique complet
└── README.md                              # Notice rapide d'installation et de dépannage
```

- [presentation_opencv_sdsi_classe.ipynb](presentation_opencv_sdsi_classe.ipynb) : référence principale du projet pour la présentation en classe (étapes 1 à 9).
- [main.py](main.py) : script principal autonome, synchronisé avec la logique et les fonctions du notebook.
- [download_models.py](download_models.py) : évite de télécharger manuellement les 4 fichiers de `models/` sous Windows, Linux ou macOS.
- [requirements.txt](requirements.txt) : fige `opencv-python>=4.8.0,<5.0.0` (point crucial : voir section 6).
- [README.md](README.md) : résumé opérationnel prêt pour le dépôt Git ou la remise au professeur.

---

## 3. Notions Python et Vision par ordinateur indispensables

Avant d’étudier le code ligne par ligne, voici les concepts clés à maîtriser à l’oral :

1. **Tableaux NumPy et représentation d’une image**
   En OpenCV, une image couleur n’est **pas** un fichier magique : c’est un tableau NumPy (`np.ndarray`) à 3 dimensions de type `uint8` (entiers non signés de `0` à `255`).
   - Exemple : pour `03_groupe_etudiants.jpg`, `image_bgr.shape` vaut `(756, 1344, 3)` → **756 lignes (hauteur)**, **1344 colonnes (largeur)**, **3 canaux**.
   - Une image en niveaux de gris n’a que 2 dimensions : `(756, 1344)`.
2. **Dimensions et convention `(y, x)` vs `(x, y)`**
   NumPy indexe `image[ligne, colonne]` soit `[y, x]`, alors que les fonctions de dessin OpenCV (`cv2.rectangle`, `cv2.putText`) attendent `(x, y)` (colonne d’abord, ligne ensuite). C’est une source classique de bugs d’inversion !
3. **Format BGR vs RGB**
   Pour des raisons historiques (matériel des années 1990), OpenCV charge les images dans l’ordre **BGR** (Bleu, Vert, Rouge), tandis que Matplotlib et la majorité des réseaux de neurones (dont YOLO) attendent **RGB** (Rouge, Vert, Bleu). Ne pas convertir BGR → RGB donne des images « bleutées » dans Matplotlib ou dégrade fortement la précision de YOLO.
4. **Prétraitement**
   - *Haar Cascade* : conversion en niveaux de gris (`cv2.cvtColor`) pour réduire le calcul par 3, puis égalisation d’histogramme (`cv2.equalizeHist`) pour mieux répartir les niveaux de contraste.
   - *YOLOv4-tiny* : création d’un **blob 4D** `(1, 3, 416, 416)` avec normalisation des pixels `pixel / 255.0` (valeurs flottantes dans `[0, 1]`) et `swapRB=True` (BGR → RGB).
5. **Coordonnées des rectangles (*bounding boxes*)**
   - Haar renvoie directement `(x, y, w, h)` : coin **haut-gauche** `(x, y)`, largeur `w`, hauteur `h`.
   - YOLO renvoie des valeurs **normalisées dans `[0, 1]`** sous la forme `(centre_x, centre_y, w, h)`. Il faut donc multiplier par la largeur/hauteur de l’image puis soustraire `w/2` et `h/2` pour retrouver `(x, y)`.
   - `cv2.rectangle` attend deux coins opposés : `(x, y)` (haut-gauche) et `(x + w, y + h)` (bas-droite).
6. **Scores de confiance et suppression non-maximale (NMS)**
   YOLO peut proposer plusieurs cadres très proches pour un même objet (ex. 5 boîtes autour du même chien). On applique d’abord un **seuil de confiance** (`>= 0.40`), puis la **NMS** (`cv2.dnn.NMSBoxes`) qui calcule le chevauchement **IoU** (*Intersection over Union*) : si deux boîtes se chevauchent au-delà de `0.40`, seule celle ayant le plus grand score est conservée.
7. **Modèles préentraînés**
   Entraîner un réseau comme YOLO depuis zéro demanderait des dizaines de milliers d’images annotées et des jours de calcul sur GPU. Utiliser un modèle préentraîné (on parle d’**inférence**) consiste à charger des poids déjà optimisés sur un grand dataset (MS COCO) pour prédire immédiatement sur nos images.
8. **Fichiers XML (Haar Cascade)**
   `haarcascade_frontalface_default.xml` contient une suite hiérarchique d’étages (*cascade*). À chaque fenêtre glissante, si le 1er étage échoue (zone trop uniforme), la fenêtre est rejetée instantanément. Seules les rares zones ressemblant à un visage traversent tous les étages → d’où la rapidité historique de Viola–Jones.

---

## 4. Explication pédagogique section par section de `main.py`

Le script [main.py](main.py) suit exactement la même logique que [presentation_opencv_sdsi_classe.ipynb](presentation_opencv_sdsi_classe.ipynb), structurée en 7 blocs lisibles :

### A. Importations et paramètres globaux

- **`import argparse, json` et `from pathlib import Path`** : gestion de l’option `--show`, export du rapport structuré `rapport_detections.json` et chemins portables Windows/Linux/macOS.
- **`import cv2`, `import matplotlib`, `import numpy as np`** : vision par ordinateur, génération de figures comparatives PNG et calcul matriciel.
- **`matplotlib.use("Agg")` puis `import matplotlib.pyplot as plt`** : active le backend non interactif *Agg* (génération de fichiers PNG sans interface graphique, évitant les conflits Qt/Tkinter avec OpenCV). Doit toujours être placé **avant** `import matplotlib.pyplot`.
- **`DOSSIER_PROJET = Path(__file__).resolve().parent`** : permet de lancer `main.py` depuis n’importe quel répertoire courant tout en retrouvant `images/`, `models/` et `results/`.
- **Hyperparamètres et constantes identiques au notebook** :
  - `IMAGE_DEMO_PEDAGOGIQUE = "03_groupe_etudiants.jpg"` et `PIXEL_DEMO_BGR_RGB = (300, 240)` : image et pixel `(y, x)` utilisés pour les figures pédagogiques des étapes 2, 3, 5 et 6.
  - `HAAR_SCALE_FACTOR = 1.1` : réduit l’image de 10 % à chaque niveau de la pyramide d’échelles.
  - `HAAR_MIN_NEIGHBORS = 5` : nombre minimal de rectangles voisins concordants pour valider un visage.
  - `HAAR_MIN_SIZE = (40, 40)` : ignore les candidats plus petits que `40×40` px.
  - `YOLO_TAILLE_ENTREE = (416, 416)` : résolution d’entrée native définie dans `yolov4-tiny.cfg`.
  - `SEUIL_CONFIANCE_YOLO = 0.40` : élimine les prédictions incertaines (`< 40%`).
  - `SEUIL_NMS_IOU = 0.40` : seuil de chevauchement IoU pour la suppression non-maximale.
  - `IMAGE_EXPERIENCE_MIN_NEIGHBORS = "04_bureau_travail.jpg"` et `VALEURS_MIN_NEIGHBORS = [3, 5, 8]` : expérience bonus de l’étape 8 du notebook.
- **`TRADUCTIONS_COCO`** : les **16 classes** en ASCII définies dans l’étape 6 du notebook (`velo`, `pc portable`, `telephone`, etc., volontairement sans accents car `cv2.FONT_HERSHEY_SIMPLEX` affiche mal les caractères accentués).

### B. Vérification de l’environnement et chargement des modèles (étapes 1 et 4)

1. **`verifier_environnement()`** : vérifie l’existence de `images/` et des 4 fichiers de `models/`, lève une `FileNotFoundError` explicite en cas de manque et crée `results/` (`mkdir(parents=True, exist_ok=True)`).
2. **`charger_classes_coco(chemin_noms)`** : lit `coco.names` en UTF-8, retire les espaces/retours à la ligne et ignore les lignes vides (80 classes ordonnées).
3. **`charger_modele_haar(chemin_xml)`** : charge `cv2.CascadeClassifier(str(chemin_xml))` et vérifie `if classifieur.empty():` pour détecter immédiatement un fichier XML invalide ou absent.
4. **`charger_modele_yolo(chemin_cfg, chemin_weights)`** : charge YOLOv4-tiny sur CPU avec `cv2.dnn.readNetFromDarknet(str(chemin_cfg), str(chemin_weights))` et récupère les couches de sortie via `reseau.getUnconnectedOutLayersNames()` (API directe d’OpenCV 4.x).

### C. Prétraitement des images (étape 3)

- **`pretraiter_pour_haar(image_bgr)`** : convertit BGR → niveaux de gris (`cv2.cvtColor`) puis applique `cv2.equalizeHist(gris)`, et renvoie le couple **`(gris, egalisee)`**.
- **`pretraiter_pour_yolo(image_bgr, taille=(416, 416))`** : appelle `cv2.dnn.blobFromImage` avec `scalefactor=1.0/255.0`, `size=taille`, `mean=(0, 0, 0)`, `swapRB=True`, `crop=False` → tenseur `float32` de forme `(1, 3, 416, 416)`.

### D. Détection de visages avec Haar Cascade (étape 5)

- **`detecter_visages(image_gris, classifieur_haar, min_neighbors=5, scale_factor=1.1, min_size=(40, 40))`** :
  - Attend explicitement l’image en **niveaux de gris** prétraitée à l’étape 3.
  - Appelle `classifieur_haar.detectMultiScale(...)`.
  - Renvoie une liste de boîtes `[[int(x), int(y), int(w), int(h)], ...]` directement sérialisables en JSON (entiers `int` Python natifs).
  - Rappel : Haar Cascade **ne retourne pas de score de confiance probabiliste**.

### E. Détection générale d’objets avec YOLOv4-tiny + NMS (étape 6)

- **`generer_palette(nb_classes)`** : génère 80 couleurs BGR reproductibles (`np.random.default_rng(seed=42)`) dans `[40, 230)`.
- **`detecter_objets(image_bgr, reseau_yolo, couches_sortie, classes_coco, seuil_conf=0.40, seuil_iou=0.40)`** :
  - Valide que `image_bgr` est bien une image couleur 3D non vide.
  - Décode chaque vecteur `det` de 85 valeurs (`det[0:4]` centre/dimensions normalisés, `det[4]` objectness, `det[5:]` scores des 80 classes déjà multipliés par `det[4]` dans Darknet/OpenCV).
  - Convertit avec arrondi (`round`) : `cx = float(det[0]) * w_img`, `bw = int(round(float(det[2]) * w_img))`, `x = int(round(cx - bw / 2.0))`.
  - **Protection NMS vide** : `if len(boites_brutes) == 0: return [], []` pour éviter les plantages de `cv2.dnn.NMSBoxes` sur certaines versions d’OpenCV 4.x.
  - **Recadrage exact dans les bornes de l’image** :
    `x1, y1 = max(0, x), max(0, y)` et `x2, y2 = min(w_img, x + bw), min(h_img, y + bh)`, puis `bw, bh = x2 - x1, y2 - y1` (ignore les boîtes de surface nulle).
  - Renvoie le couple **`(objets_finaux, boites_avant_nms)`** ; chaque objet contient `classe_en`, `classe_fr`, `id_classe`, `confiance`, `boite`.

### F. Annotation visuelle, planches comparatives et expérience `minNeighbors` (étapes 6, 7 et 8)

- **`dessiner_etiquette(img, texte, x, y, couleur, echelle=0.6)`** : calcule la taille du texte (`cv2.getTextSize`), recale l’étiquette pour qu’elle ne déborde jamais des bords, dessine un bandeau plein et le texte blanc anti-crénelé (`cv2.LINE_AA`).
- **`annoter_combine(img_bgr, boites_visages, objets, palette_couleurs)`** : travaille sur une copie (`img_bgr.copy()`), adapte l’épaisseur et la taille de police à la hauteur de l’image, trace d’abord les objets YOLO puis les visages Haar en vert par-dessus.
- **`sauvegarder_comparaison(...)`** : convertit les deux images BGR → RGB et enregistre une figure côte à côte à `150 dpi` puis appelle `plt.close(fig)`.
- **`executer_demos_pedagogiques(...)`** : reproduit les étapes 2, 3, 5 et 6 du notebook sur `03_groupe_etudiants.jpg` (affichages console + `etape2_bgr_vs_rgb.png`, `etape3_pretraitement_haar.png`, `etape5_haar_seul.png`, `etape6_yolo_avant_apres_nms.png`).
- **`executer_experience_min_neighbors(...)`** : reproduit l’étape 8 du notebook en testant `minNeighbors = [3, 5, 8]` sur `04_bureau_travail.jpg` et sauvegarde `results/experience_min_neighbors.png`.

### G. Orchestration et CLI

- **`traiter_dossier_images(afficher_fenetres=False)`** : liste `sorted(DOSSIER_IMAGES.glob("*.jpg"))`, charge les modèles une seule fois, affiche les informations générales (`OpenCV`, nombre de classes, 10 premières classes COCO, couches de sortie YOLO), exécute les **démonstrations pédagogiques** (`executer_demos_pedagogiques` : étapes 2, 3, 5 et 6), lit/écrit chaque image avec `cv2.imread` et `cv2.imwrite` (avec vérification d’erreur), affiche le tableau synthétique `Image | Taille | Haar | YOLO | Avant NMS` et le détail des détections, lance l’expérience `minNeighbors` si `04_bureau_travail.jpg` est présente, et enregistre `results/rapport_detections.json` (incluant `figures_pedagogiques`, `images` et `experience_min_neighbors`).
- **`analyser_arguments()` et `if __name__ == "__main__":`** : gère l’option `--show` (fenêtres `cv2.imshow` / `cv2.waitKey(0)` / `cv2.destroyAllWindows()`).

---

## 5. Résultats expérimentaux réels

Toutes les expériences ont été exécutées sur **CPU uniquement** avec **OpenCV 4.14.0**, `scaleFactor=1.1`, `minNeighbors=5`, `minSize=(40, 40)`, `YOLO 416×416`, `seuil_confiance=0.40`, `NMS IoU=0.40`.

### Synthèse quantitative (issue de [rapport_detections.json](results/rapport_detections.json))

| Image | Résolution | Visages (Haar) | Boîtes avant NMS | Objets (YOLO) | Observations clés |
| --- | --- | :---: | :---: | :---: | --- |
| `01_rue_chien_velo_voiture.jpg` | 768×576 | 0 | 5 | 3 | Chien, camion, vélo détectés ; petite moto à gauche ratée |
| `02_personne_chien_cheval.jpg` | 640×424 | 0 | 4 | 3 | Personne de dos : 0 visage Haar, mais `personne 99.4%` YOLO |
| `03_groupe_etudiants.jpg` | 1344×756 | **4** | 25 | **13** | 4/4 visages parfaits (dont lunettes) + objets de bureau |
| `04_bureau_travail.jpg` | 1152×864 | 4 (dont **3 FP**) | 12 | 5 | Cas d’école de faux positifs Haar (fenêtre, cou, plante) |
| `05_match_football.jpg` | 548×342 | 1 (décalé) | 8 | 6 | Ballon `94.1%`, joueur + 4 spectateurs flous ; visage incliné |

### Figures pédagogiques (étapes 2, 3, 5 et 6 — `03_groupe_etudiants.jpg`)

````carousel
![Étape 2 : BGR sans conversion vs RGB](results/etape2_bgr_vs_rgb.png)
<!-- slide -->
![Étape 3 : Niveaux de gris, égalisation d'histogramme et histogrammes](results/etape3_pretraitement_haar.png)
<!-- slide -->
![Étape 5 : Détection Haar Cascade seule (4 visages)](results/etape5_haar_seul.png)
<!-- slide -->
![Étape 6 : YOLOv4-tiny avant NMS (25 boîtes) vs après NMS (13 objets)](results/etape6_yolo_avant_apres_nms.png)
````

### Planches comparatives Avant / Après

````carousel
![Comparaison 01 : chien, camion et vélo](results/comparaison_01_rue_chien_velo_voiture.png)
<!-- slide -->
![Comparaison 02 : personne de dos, chien et cheval](results/comparaison_02_personne_chien_cheval.png)
<!-- slide -->
![Comparaison 03 : 4 visages frontaux et 13 objets](results/comparaison_03_groupe_etudiants.png)
<!-- slide -->
![Comparaison 04 : faux positifs Haar Cascade sur fenêtre, cou et plante](results/comparaison_04_bureau_travail.png)
<!-- slide -->
![Comparaison 05 : match de football, ballon et spectateurs flous](results/comparaison_05_match_football.png)
````

### Analyse critique image par image

1. **`01_rue_chien_velo_voiture.jpg` (benchmark Darknet `dog.jpg`)**
   - **Réussites** : `chien` (87,0 %), `camion` (81,5 %), `velo` (60,6 %), `0` faux positif visage.
   - **Erreurs/limites** : le rectangle du vélo est un peu large et englobe une partie du chien devant (**occultation partielle**) ; la **moto rouge** en arrière-plan à gauche n’est pas détectée (**petite taille + occultation par l’arbre**).

2. **`02_personne_chien_cheval.jpg` (benchmark Darknet `person.jpg`)**
   - **Réussites** : `personne` (99,4 %), `chien` (98,5 %), `cheval` (77,9 %).
   - **Intérêt pédagogique majeur** : l’homme est vu **de dos**, donc Haar Cascade détecte **0 visage**, alors que YOLO reconnaît la silhouette humaine à **99,4 %**.

3. **`03_groupe_etudiants.jpg` (scène de classe)**
   - **Réussites** : **4/4 visages frontaux parfaitement centrés** par Haar Cascade (même avec des lunettes !) ; **13 objets** YOLO : 4 `personne` (95,1 %–99,0 %), 2 `pc portable` (91,7 %, 97,9 %), 2 `plante` (99,5 %, 84,5 %), 3 `chaise` (60,3 %–79,5 %), 1 `bouteille` (91,5 %), 1 `tasse` (66,2 %).
   - **Objets non détectés** : le **sac à dos** partiellement masqué derrière la 1re étudiante, les **cahiers** posés à plat et les **stylos** (objets trop fins ou peu vus sous cet angle dans MS COCO).

4. **`04_bureau_travail.jpg` (portrait au bureau — cas d’école de faux positifs)**
   - **Réussites YOLO** : `personne` (97,7 %), `pc portable` (94,1 %), `plante` (89,4 %), `livre` (44,7 %).
   - **Erreurs notables** :
     - **Haar Cascade** génère **3 faux positifs** sur les 4 détections : la **fenêtre** (contraste rectangulaire), le **menton/cou** et la **plante en pot** !
     - **YOLO** rate le **smartphone**, la **tasse** et les **lunettes** (la classe *glasses* n’existe pas dans les 80 classes COCO), et propose une 2e boîte `plante` (49,0 %) qui englobe la plante du bord gauche.

5. **`05_match_football.jpg` (échantillon OpenCV `messi5.jpg`)**
   - **Réussites YOLO** : `ballon` (94,1 %), joueur principal `personne` (56,0 %) et 4 spectateurs dans les tribunes (47,0 %–62,4 %).
   - **Erreurs/limites** : le visage du joueur est **penché de trois-quarts**, ce qui produit un cadre Haar **décalé sur son épaule/arrière-plan** ; le cadre `personne` de Messi est un peu large (inclut ses bras écartés).

### Expérience bonus (étape 8) : impact du paramètre `minNeighbors` sur `04_bureau_travail.jpg`

Reproduite dans le notebook et dans `main.py` ([experience_min_neighbors.png](results/experience_min_neighbors.png)) :

![Impact de minNeighbors sur les faux positifs (04_bureau_travail.jpg)](results/experience_min_neighbors.png)

| Paramètre | Détections Haar (`04_bureau_travail.jpg`) | Effet observé |
| :---: | :---: | --- |
| `minNeighbors = 3` | 4 | Les 3 faux positifs sont présents |
| `minNeighbors = 5` (défaut) | 4 | Les 3 faux positifs restent présents |
| `minNeighbors = 8` | **2** | La fenêtre et la plante disparaissent |

On observe concrètement le **compromis sensibilité / spécificité** : augmenter `minNeighbors` supprime une grande partie des faux positifs sur les décors contrastés.

### Limites générales observées

- **Faux positifs** : filtres de Haar sensibles aux motifs rectangulaires contrastés (fenêtres, feuillage, ombres).
- **Faux négatifs (objets/visages manqués)** : objets petits, fins, posés à plat (stylos, smartphone) ou hors vocabulaire COCO (lunettes).
- **Pose et orientation** : Haar frontal échoue de dos ou de profil.
- **Occultation et encombrement** : un objet caché derrière un autre réduit la précision de la boîte (vélo/chien, sac à dos).
- **Éclairage et qualité** : le flou de mouvement, la faible lumière ou une égalisation d’histogramme trop agressive dégradent la détection.
- **Capacité du modèle *tiny*** : YOLOv4-tiny sacrifie une partie de la précision (surtout sur petits objets) au profit de la rapidité CPU.

---

## 6. Installation et exécution (CPU uniquement)

### 1. Contenu de `requirements.txt`

```text
opencv-python>=4.8.0,<5.0.0
numpy>=1.24.0,<3.0.0
matplotlib>=3.7.0
```

> [!CAUTION]
> **Piège réel vérifié :** installer `opencv-python` sans borne de version peut installer **OpenCV 5.x**, qui supprime `cv2.CascadeClassifier` et `cv2.dnn.readNetFromDarknet`. Garder la contrainte `opencv-python>=4.8.0,<5.0.0` dans [requirements.txt](requirements.txt) évite un crash immédiat !

### 2. Commandes pas à pas

**Windows (PowerShell / CMD) :**

```powershell
# Aller dans le dossier du projet
cd OpenCV_Mini_Project_SDSI

# Créer et activer un environnement virtuel isolé
python -m venv .venv
.venv\Scripts\activate

# Installer les dépendances compatibles (OpenCV 4.x)
pip install -r requirements.txt

# Télécharger automatiquement les 4 fichiers modèles (Haar XML + YOLOv4-tiny)
python download_models.py

# Lancer le script Python synchronisé avec le notebook :
python main.py

# Pour afficher aussi les fenêtres OpenCV pendant la soutenance :
python main.py --show
```

**Linux / macOS (Bash) :**

```bash
cd OpenCV_Mini_Project_SDSI
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python download_models.py
python main.py
```

Pour le notebook Jupyter de référence :

```bash
pip install jupyter
jupyter notebook presentation_opencv_sdsi_classe.ipynb
```

### 3. Solutions aux erreurs les plus fréquentes

| Message d’erreur | Cause | Solution |
| --- | --- | --- |
| `AttributeError: module 'cv2' has no attribute 'CascadeClassifier'` | OpenCV 5.x installé | Exécuter `pip install "opencv-python>=4.8.0,<5.0.0"` |
| `Modèles manquants dans models/` | Fichiers absents | Lancer `python download_models.py` (connexion Internet requise une seule fois) |
| `Impossible de lire l'image` | Fichier corrompu ou accents dans le chemin Windows (`cv2.imread`) | Vérifier l’image et déplacer le dossier dans un chemin sans accents |
| `python n'est pas reconnu` | Python absent du `PATH` Windows | Réinstaller Python en cochant *Add Python to PATH* ou utiliser `py` |
| `No module named 'cv2'` | Environnement virtuel non activé | Relancer `.venv\Scripts\activate` puis `pip install -r requirements.txt` |
| Fenêtre `cv2.imshow` ne répond pas | Fermeture via la croix sans `waitKey` | Appuyer sur une touche du clavier (ex. `Espace` ou `Entrée`) pour passer à l’image suivante |

---

## 7. Conclusion : avantages, limites et améliorations possibles

### Avantages du projet
- **Pédagogique et transparent** : met clairement en perspective une méthode classique (Haar Cascade) et un réseau profond (YOLOv4-tiny) dans un notebook structuré en 9 étapes et un script `main.py` entièrement synchronisé.
- **Léger et portable** : fonctionne **100 % sur CPU**, sans GPU NVIDIA ni PyTorch/TensorFlow.
- **Reproductible et prêt pour le jury** : modèles téléchargeables automatiquement, résultats complets enregistrés dans `results/` (4 figures pédagogiques des étapes 2, 3, 5 et 6, images annotées, planches Avant/Après, expérience `minNeighbors` et rapport JSON).

### Limites principales
- Haar Cascade produit facilement des faux positifs sur des décors contrastés et ne gère ni le profil ni l’occultation.
- YOLOv4-tiny reste limité aux 80 classes MS COCO et peine sur les petits objets ou les angles inhabituels.
- Pas encore de jeu de données annoté manuellement (vérité terrain) pour mesurer quantitativement la précision, le rappel et la métrique **mAP**.

### Pistes d’amélioration (étape 9 du notebook)
1. **Détection de visages moderne** : **OpenCV YuNet** (`cv2.FaceDetectorYN`, ONNX compatible OpenCV 4.x et 5.x).
2. **Détection d’objets plus récente** : **YOLOv8n / YOLOv11n ONNX**.
3. **Prétraitement adaptatif** : **CLAHE** (`cv2.createCLAHE`).
4. **Évaluation quantitative** : **Précision, Rappel, F1, mAP@0.5** sur un jeu de données annoté.
