"""
Mini-projet Master SDSI : « OpenCV : Détection d'objets et détection de visages »
(100 % images statiques, CPU uniquement)

Ce script reprend fidèlement la logique et la méthodologie du notebook de référence
presentation_opencv_sdsi_classe.ipynb :
  1. Vérification des dossiers et chargement des modèles préentraînés (CPU).
  2. Liste des images statiques (.jpg) présentes dans images/.
  3. Prétraitement adapté : niveaux de gris + égalisation d'histogramme (Haar),
     blob 4D 416x416 RGB normalisé [0, 1] (YOLOv4-tiny).
  4. Détection de visages frontaux avec Haar Cascade (Viola-Jones, XML).
  5. Détection multi-classes (80 catégories MS COCO) avec YOLOv4-tiny + NMS.
  6. Annotation combinée (boîtes + étiquettes sans débordement) et sauvegarde
     dans results/ (images annotées, planches Avant/Après, rapport JSON).
  7. Expérience bonus (étape 8 du notebook) : impact de minNeighbors (3, 5, 8)
     sur les faux positifs de 04_bureau_travail.jpg.
  8. Affichage optionnel des fenêtres OpenCV (--show).

Aucune webcam, caméra en direct ni flux vidéo n'est utilisé.
"""

import argparse
import json
from pathlib import Path

import cv2
import matplotlib
import numpy as np

# Backend non interactif pour générer les figures PNG sans interface graphique
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


# ---------------------------------------------------------------------------
# 1. PARAMÈTRES ET CHEMINS DU PROJET
# ---------------------------------------------------------------------------
DOSSIER_PROJET = Path(__file__).resolve().parent
DOSSIER_IMAGES = DOSSIER_PROJET / "images"
DOSSIER_MODELES = DOSSIER_PROJET / "models"
DOSSIER_RESULTATS = DOSSIER_PROJET / "results"

CHEMIN_HAAR_XML = DOSSIER_MODELES / "haarcascade_frontalface_default.xml"
CHEMIN_YOLO_CFG = DOSSIER_MODELES / "yolov4-tiny.cfg"
CHEMIN_YOLO_WEIGHTS = DOSSIER_MODELES / "yolov4-tiny.weights"
CHEMIN_COCO_NAMES = DOSSIER_MODELES / "coco.names"

# Hyperparamètres Haar Cascade (étape 5 du notebook)
HAAR_SCALE_FACTOR = 1.1
HAAR_MIN_NEIGHBORS = 5
HAAR_MIN_SIZE = (40, 40)

# Hyperparamètres YOLOv4-tiny (étapes 3 et 6 du notebook)
YOLO_TAILLE_ENTREE = (416, 416)
SEUIL_CONFIANCE_YOLO = 0.40
SEUIL_NMS_IOU = 0.40

# Expérience bonus minNeighbors (étape 8 du notebook)
IMAGE_EXPERIENCE_MIN_NEIGHBORS = "04_bureau_travail.jpg"
VALEURS_MIN_NEIGHBORS = [3, 5, 8]

# Couleur BGR pour les visages détectés par Haar Cascade
COULEUR_VISAGE_BGR = (0, 200, 0)
COULEUR_OBJET_DEFAUT_BGR = (255, 120, 0)

# Traductions ASCII des 16 classes COCO définies dans le notebook (étape 6)
TRADUCTIONS_COCO = {
    "person": "personne", "bicycle": "velo", "car": "voiture",
    "motorbike": "moto", "truck": "camion", "dog": "chien",
    "horse": "cheval", "backpack": "sac a dos", "bottle": "bouteille",
    "cup": "tasse", "chair": "chaise", "pottedplant": "plante",
    "laptop": "pc portable", "cell phone": "telephone", "book": "livre",
    "sports ball": "ballon",
}


# ---------------------------------------------------------------------------
# 2. VÉRIFICATION DES FICHIERS ET CHARGEMENT DES MODÈLES (ÉTAPES 1 ET 4)
# ---------------------------------------------------------------------------
def verifier_environnement():
    """Vérifie la présence du dossier images/ et des 4 fichiers de modèles."""
    if not DOSSIER_IMAGES.exists():
        raise FileNotFoundError(
            f"Le dossier des images est introuvable : {DOSSIER_IMAGES}"
        )

    fichiers_requis = [
        CHEMIN_HAAR_XML,
        CHEMIN_YOLO_CFG,
        CHEMIN_YOLO_WEIGHTS,
        CHEMIN_COCO_NAMES,
    ]
    manquants = [f.name for f in fichiers_requis if not f.exists()]
    if manquants:
        raise FileNotFoundError(
            f"Modèles manquants dans {DOSSIER_MODELES} : {', '.join(manquants)}. "
            "Exécutez 'python download_models.py' pour les télécharger."
        )

    DOSSIER_RESULTATS.mkdir(parents=True, exist_ok=True)


def charger_classes_coco(chemin_noms):
    """Charge la liste des noms de classes MS COCO."""
    with chemin_noms.open("r", encoding="utf-8") as f:
        classes = [ligne.strip() for ligne in f if ligne.strip()]
    if not classes:
        raise ValueError(f"Le fichier de classes est vide : {chemin_noms}")
    return classes


def charger_modele_haar(chemin_xml):
    """Charge le classifieur en cascade de Viola-Jones (visages frontaux)."""
    classifieur = cv2.CascadeClassifier(str(chemin_xml))
    if classifieur.empty():
        raise RuntimeError(f"Échec du chargement du XML Haar : {chemin_xml}")
    return classifieur


def charger_modele_yolo(chemin_cfg, chemin_weights):
    """Charge YOLOv4-tiny sur CPU et renvoie (réseau, couches_de_sortie)."""
    reseau = cv2.dnn.readNetFromDarknet(str(chemin_cfg), str(chemin_weights))
    couches_sortie = reseau.getUnconnectedOutLayersNames()
    return reseau, couches_sortie


# ---------------------------------------------------------------------------
# 3. PRÉTRAITEMENT DES IMAGES (ÉTAPE 3)
# ---------------------------------------------------------------------------
def pretraiter_pour_haar(image_bgr):
    """Convertit en niveaux de gris puis applique une égalisation d'histogramme."""
    gris = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    egalisee = cv2.equalizeHist(gris)
    return gris, egalisee


def pretraiter_pour_yolo(image_bgr, taille=YOLO_TAILLE_ENTREE):
    """Prépare le tenseur 4D (1, 3, 416, 416) RGB normalisé dans [0, 1] pour YOLO."""
    return cv2.dnn.blobFromImage(
        image_bgr,
        scalefactor=1.0 / 255.0,
        size=taille,
        mean=(0, 0, 0),
        swapRB=True,
        crop=False,
    )


# ---------------------------------------------------------------------------
# 4. DÉTECTION DE VISAGES — HAAR CASCADE (ÉTAPE 5)
# ---------------------------------------------------------------------------
def detecter_visages(
    image_gris,
    classifieur_haar,
    min_neighbors=HAAR_MIN_NEIGHBORS,
    scale_factor=HAAR_SCALE_FACTOR,
    min_size=HAAR_MIN_SIZE,
):
    """Détecte les visages frontaux avec Haar Cascade et renvoie [[x, y, w, h], ...]."""
    rects = classifieur_haar.detectMultiScale(
        image_gris,
        scaleFactor=scale_factor,
        minNeighbors=min_neighbors,
        minSize=min_size,
    )
    return [[int(x), int(y), int(w), int(h)] for (x, y, w, h) in rects]


# ---------------------------------------------------------------------------
# 5. DÉTECTION GÉNÉRALE D'OBJETS — YOLOv4-tiny + NMS (ÉTAPE 6)
# ---------------------------------------------------------------------------
def generer_palette(nb_classes):
    """Génère une palette reproductible de couleurs BGR lisibles."""
    rng = np.random.default_rng(seed=42)
    return [tuple(int(c) for c in col) for col in rng.integers(40, 230, size=(nb_classes, 3))]


def detecter_objets(
    image_bgr,
    reseau_yolo,
    couches_sortie,
    classes_coco,
    seuil_conf=SEUIL_CONFIANCE_YOLO,
    seuil_iou=SEUIL_NMS_IOU,
):
    """Exécute YOLOv4-tiny + NMS et renvoie (objets_finaux, boites_avant_nms)."""
    if image_bgr is None or image_bgr.size == 0 or image_bgr.ndim != 3:
        raise ValueError("detecter_objets() attend une image couleur BGR (H, W, 3).")

    h_img, w_img = image_bgr.shape[:2]
    blob = pretraiter_pour_yolo(image_bgr)
    reseau_yolo.setInput(blob)
    sorties = reseau_yolo.forward(couches_sortie)

    boites_brutes = []
    scores = []
    ids_classes = []

    for couche in sorties:
        for det in couche:
            scores_classes = det[5:]
            id_cls = int(np.argmax(scores_classes))
            conf = float(scores_classes[id_cls])
            if conf >= seuil_conf:
                cx = float(det[0]) * w_img
                cy = float(det[1]) * h_img
                bw = int(round(float(det[2]) * w_img))
                bh = int(round(float(det[3]) * h_img))
                x = int(round(cx - bw / 2.0))
                y = int(round(cy - bh / 2.0))
                boites_brutes.append([x, y, bw, bh])
                scores.append(conf)
                ids_classes.append(id_cls)

    # Protection : certaines versions d'OpenCV 4.x plantent si NMSBoxes reçoit une liste vide
    if len(boites_brutes) == 0:
        return [], []

    indices = cv2.dnn.NMSBoxes(boites_brutes, scores, float(seuil_conf), float(seuil_iou))
    objets_finaux = []

    for i in np.array(indices).flatten():
        i = int(i)
        x, y, bw, bh = boites_brutes[i]
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(w_img, x + bw), min(h_img, y + bh)
        x, y, bw, bh = x1, y1, x2 - x1, y2 - y1
        if bw <= 0 or bh <= 0:
            continue
        nom_en = classes_coco[ids_classes[i]]
        objets_finaux.append({
            "classe_en": nom_en,
            "classe_fr": TRADUCTIONS_COCO.get(nom_en, nom_en),
            "id_classe": int(ids_classes[i]),
            "confiance": round(scores[i], 4),
            "boite": [x, y, bw, bh],
        })

    return objets_finaux, boites_brutes


# ---------------------------------------------------------------------------
# 6. ANNOTATION VISUELLE ET PLANCHES COMPARATIVES (ÉTAPES 6, 7 ET 8)
# ---------------------------------------------------------------------------
def dessiner_etiquette(img, texte, x, y, couleur, echelle=0.6):
    """Dessine un bandeau lisible sans jamais dépasser des bords de l'image."""
    police = cv2.FONT_HERSHEY_SIMPLEX
    ep = 1 if echelle < 0.65 else 2
    (tw, th), base = cv2.getTextSize(texte, police, echelle, ep)
    xg = max(0, min(int(x), img.shape[1] - tw - 8))
    xd = min(img.shape[1], xg + tw + 8)
    yh = max(0, int(y) - th - base - 6)
    yb = yh + th + base + 6
    cv2.rectangle(img, (xg, yh), (xd, yb), couleur, -1)
    cv2.putText(img, texte, (xg + 4, yb - base - 2), police, echelle, (255, 255, 255), ep, cv2.LINE_AA)


def annoter_combine(img_bgr, boites_visages, objets, palette_couleurs):
    """Dessine les objets YOLO puis les visages Haar sur une copie de l'image."""
    out = img_bgr.copy()
    h_img = img_bgr.shape[0]
    ep = max(2, int(round(h_img / 300)))
    echelle = max(0.5, round(h_img / 1000, 2))
    for obj in objets:
        x, y, bw, bh = obj["boite"]
        col = palette_couleurs[obj["id_classe"]] if obj["id_classe"] < len(palette_couleurs) else COULEUR_OBJET_DEFAUT_BGR
        cv2.rectangle(out, (x, y), (x + bw, y + bh), col, ep)
        dessiner_etiquette(out, f"{obj['classe_fr']} {obj['confiance']*100:.1f}%", x, y, col, echelle)
    for (x, y, bw, bh) in boites_visages:
        cv2.rectangle(out, (x, y), (x + bw, y + bh), COULEUR_VISAGE_BGR, ep + 1)
        dessiner_etiquette(out, "Visage (Haar)", x, y, COULEUR_VISAGE_BGR, echelle)
    return out


def sauvegarder_comparaison(img_originale_bgr, img_annotee_bgr, nom_image, nb_visages, nb_objets, chemin_sortie):
    """Enregistre une planche côte à côte (Originale / Annotée) convertie en RGB."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), dpi=150)
    axes[0].imshow(cv2.cvtColor(img_originale_bgr, cv2.COLOR_BGR2RGB))
    axes[0].set_title(f"Originale : {nom_image}", fontweight="bold")
    axes[0].axis("off")

    axes[1].imshow(cv2.cvtColor(img_annotee_bgr, cv2.COLOR_BGR2RGB))
    axes[1].set_title(f"{nb_visages} visage(s) Haar | {nb_objets} objet(s) YOLO", fontweight="bold")
    axes[1].axis("off")

    plt.tight_layout()
    fig.savefig(chemin_sortie, bbox_inches="tight")
    plt.close(fig)


def executer_experience_min_neighbors(chemin_image, classifieur_haar, chemin_sortie, valeurs=VALEURS_MIN_NEIGHBORS):
    """Compare l'effet de minNeighbors sur les faux positifs (étape 8 du notebook)."""
    img_bureau = cv2.imread(str(chemin_image))
    if img_bureau is None:
        raise ValueError(f"Impossible de lire l'image : {chemin_image}")

    _, bureau_eg = pretraiter_pour_haar(img_bureau)
    resultats = {}

    fig, axes = plt.subplots(1, len(valeurs), figsize=(15, 4.5), dpi=150)
    for ax, mn in zip(axes, valeurs):
        vis = img_bureau.copy()
        faces = detecter_visages(bureau_eg, classifieur_haar, min_neighbors=mn)
        resultats[str(mn)] = len(faces)
        for (x, y, bw, bh) in faces:
            cv2.rectangle(vis, (x, y), (x + bw, y + bh), COULEUR_VISAGE_BGR, 4)
        ax.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
        ax.set_title(f"minNeighbors = {mn} -> {len(faces)} détection(s)", fontweight="bold")
        ax.axis("off")

    plt.suptitle(
        f"Impact de minNeighbors sur les faux positifs ({chemin_image.name})",
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout()
    fig.savefig(chemin_sortie, bbox_inches="tight")
    plt.close(fig)
    return resultats


# ---------------------------------------------------------------------------
# 7. PIPELINE PRINCIPAL
# ---------------------------------------------------------------------------
def traiter_dossier_images(afficher_fenetres=False):
    """Exécute le pipeline complet sur les images .jpg et sauvegarde les résultats."""
    verifier_environnement()
    images_paths = sorted(DOSSIER_IMAGES.glob("*.jpg"))
    if not images_paths:
        raise FileNotFoundError(f"Aucune image (.jpg) trouvée dans {DOSSIER_IMAGES}")

    classes_coco = charger_classes_coco(CHEMIN_COCO_NAMES)
    classifieur_haar = charger_modele_haar(CHEMIN_HAAR_XML)
    reseau_yolo, couches_sortie = charger_modele_yolo(CHEMIN_YOLO_CFG, CHEMIN_YOLO_WEIGHTS)
    palette_couleurs = generer_palette(len(classes_coco))

    print(f"OpenCV : {cv2.__version__}")
    print(f"Classes COCO chargées : {len(classes_coco)}")
    print(f"Couches de sortie YOLO : {couches_sortie}")
    print(f"{len(images_paths)} image(s) trouvée(s)\n")

    rapport = {
        "opencv_version": cv2.__version__,
        "parametres": {
            "haar_scale_factor": HAAR_SCALE_FACTOR,
            "haar_min_neighbors": HAAR_MIN_NEIGHBORS,
            "haar_min_size": list(HAAR_MIN_SIZE),
            "yolo_taille_entree": list(YOLO_TAILLE_ENTREE),
            "yolo_seuil_confiance": SEUIL_CONFIANCE_YOLO,
            "yolo_seuil_nms_iou": SEUIL_NMS_IOU,
        },
        "images": [],
        "experience_min_neighbors": None,
    }

    print(f"{'Image':<32} | {'Taille':<9} | {'Haar':<5} | {'YOLO':<5} | {'Avant NMS'}")
    print("-" * 74)

    for chemin in images_paths:
        try:
            img_bgr = cv2.imread(str(chemin))
            if img_bgr is None:
                raise ValueError(f"Impossible de lire l'image : {chemin}")
            h_i, w_i, canaux = img_bgr.shape

            _, img_eg = pretraiter_pour_haar(img_bgr)
            visages = detecter_visages(img_eg, classifieur_haar)
            objets, boites_avant_nms = detecter_objets(
                img_bgr, reseau_yolo, couches_sortie, classes_coco
            )

            annotee = annoter_combine(img_bgr, visages, objets, palette_couleurs)
            nom_resultat = f"resultat_{chemin.name}"
            nom_comparaison = f"comparaison_{chemin.stem}.png"

            if not cv2.imwrite(str(DOSSIER_RESULTATS / nom_resultat), annotee):
                raise IOError(f"Échec de l'enregistrement de {nom_resultat}")
            sauvegarder_comparaison(
                img_bgr,
                annotee,
                chemin.name,
                len(visages),
                len(objets),
                DOSSIER_RESULTATS / nom_comparaison,
            )

            print(
                f"{chemin.name:<32} | {w_i}x{h_i:<4} | {len(visages):<5} | "
                f"{len(objets):<5} | {len(boites_avant_nms)}"
            )

            rapport["images"].append({
                "fichier": chemin.name,
                "largeur": int(w_i),
                "hauteur": int(h_i),
                "canaux": int(canaux),
                "nb_visages": len(visages),
                "nb_boites_avant_nms": len(boites_avant_nms),
                "nb_objets": len(objets),
                "visages": visages,
                "objets": objets,
                "fichier_resultat": nom_resultat,
                "fichier_comparaison": nom_comparaison,
            })

            if afficher_fenetres:
                cv2.imshow(f"Resultat - {chemin.name}", annotee)
                print("  [Appuyez sur une touche dans la fenêtre OpenCV pour continuer...]")
                cv2.waitKey(0)
                cv2.destroyAllWindows()

        except Exception as erreur:
            print(f"  [ERREUR] Traitement interrompu pour {chemin.name} : {erreur}")

    # Détail lisible des détections par image
    print("\n--- Détails des détections ---")
    for entry in rapport["images"]:
        print(f"\n{entry['fichier']} ({entry['nb_visages']} visage(s) Haar, {entry['nb_objets']} objet(s) YOLO) :")
        for idx, boite in enumerate(entry["visages"], start=1):
            print(f"  Visage #{idx} (Haar) : boite={boite}")
        for obj in entry["objets"]:
            print(
                f"  - {obj['classe_fr']} ({obj['classe_en']}) : "
                f"{obj['confiance']*100:.1f}% | boite={obj['boite']}"
            )

    # Expérience bonus minNeighbors (étape 8 du notebook)
    chemin_bureau = DOSSIER_IMAGES / IMAGE_EXPERIENCE_MIN_NEIGHBORS
    if chemin_bureau.exists():
        nom_exp = "experience_min_neighbors.png"
        res_mn = executer_experience_min_neighbors(
            chemin_bureau, classifieur_haar, DOSSIER_RESULTATS / nom_exp
        )
        rapport["experience_min_neighbors"] = {
            "image": IMAGE_EXPERIENCE_MIN_NEIGHBORS,
            "resultats": res_mn,
            "fichier_comparaison": nom_exp,
        }
        print(f"\n--- Expérience minNeighbors ({IMAGE_EXPERIENCE_MIN_NEIGHBORS}) ---")
        for mn, count in res_mn.items():
            print(f"  minNeighbors = {mn} -> {count} détection(s)")
        print(f"  Planche enregistrée : {nom_exp}")

    chemin_rapport = DOSSIER_RESULTATS / "rapport_detections.json"
    with chemin_rapport.open("w", encoding="utf-8") as f:
        json.dump(rapport, f, ensure_ascii=False, indent=2)
    print(f"\nRapport complet enregistré : {chemin_rapport}")
    return rapport


def analyser_arguments():
    """Analyse les options passées en ligne de commande."""
    parseur = argparse.ArgumentParser(
        description=(
            "Mini-projet OpenCV : Détection de visages (Haar Cascade) et "
            "d'objets (YOLOv4-tiny) sur images statiques."
        )
    )
    parseur.add_argument(
        "--show",
        action="store_true",
        help="Affiche chaque image annotée dans une fenêtre OpenCV interactive.",
    )
    return parseur.parse_args()


if __name__ == "__main__":
    options = analyser_arguments()
    traiter_dossier_images(afficher_fenetres=options.show)
