"""Jeu de données, modèles de classes, prédiction et affichage."""

import csv
import os

import matplotlib.pyplot as plt
import numpy as np

import randmat
import shannon

# Ordre des classes : la classe i (à partir de 1) est la i-ème entrée.
GENERATEURS = {
    "coins": randmat.gen_coins,
    "diag_d": randmat.gen_diag_droite,
    "diag_g": randmat.gen_diag_gauche,
    "centre": randmat.Get_Matrice_Centre,
    "vline": randmat.gen_random_vline,
    "hline": randmat.gen_random_hline,
}
CLASSES = list(GENERATEURS)

Images = dict[int, list[np.ndarray]]


# --- Jeu de données ---------------------------------------------------------


def generer_images(n: int) -> Images:
    """Génère n images aléatoires par classe, en mémoire."""
    return {i: [gen() for _ in range(n)] for i, gen in enumerate(GENERATEURS.values(), start=1)}


def creer_image(image: np.ndarray, nom: str) -> None:
    """Écrit une image dans un fichier CSV."""
    with open(nom, "w", newline="") as f:
        csv.writer(f).writerows(image)


def sauver_images(images: Images, dossier: str) -> None:
    """Écrit les images dans dossier/Classe_i/image_j.csv."""
    for classe, liste in images.items():
        dossier_classe = os.path.join(dossier, f"Classe_{classe}")
        os.makedirs(dossier_classe, exist_ok=True)
        for j, image in enumerate(liste, start=1):
            creer_image(image, os.path.join(dossier_classe, f"image_{j}.csv"))


def load_from_csv(path: str, classe: int, image: int) -> np.ndarray:
    """Charge une image depuis dossier/Classe_i/image_j.csv."""
    with open(os.path.join(path, f"Classe_{classe}", f"image_{image}.csv")) as f:
        return np.array([[float(x) for x in ligne] for ligne in csv.reader(f)], dtype=np.float64)


def creer_dic_image(n1: int, n2: int, dossier: str = "img") -> Images:
    """Charge les images n1 à n2 (incluses) de chaque classe."""
    return {
        i: [load_from_csv(dossier, i, j) for j in range(n1, n2 + 1)]
        for i in range(1, len(CLASSES) + 1)
    }


# --- Modèles et prédiction --------------------------------------------------


def calcul_pdf_single(image: np.ndarray) -> np.ndarray:
    """Normalise une image pour que ses pixels somment à 1."""
    return image / np.sum(image)


def calcul_pdf(data: Images) -> list[np.ndarray]:
    """Modèle de chaque classe : image moyenne normalisée."""
    return [calcul_pdf_single(np.mean(images, axis=0)) for images in data.values()]


def CE_pdf(pdfs: list[np.ndarray]) -> np.ndarray:
    """Entropie croisée entre chaque paire de modèles."""
    return np.array([[shannon.Calculer_Entropie_Croisee(p, q) for q in pdfs] for p in pdfs])


def predire(image: np.ndarray, pdfs: list[np.ndarray]) -> int:
    """Classe (à partir de 1) dont le modèle a l'entropie croisée minimale."""
    pdf_image = calcul_pdf_single(image)
    entropies = [shannon.Calculer_Entropie_Croisee(pdf_image, pdf) for pdf in pdfs]
    return int(np.argmin(entropies)) + 1


# --- Affichage --------------------------------------------------------------


def afficher_matrice(mat: np.ndarray, titre: str, chemin: str) -> None:
    """Enregistre une matrice classe × classe sous forme d'image."""
    fig, ax = plt.subplots()
    fig.colorbar(ax.imshow(mat, cmap="viridis"))
    ax.set_xticks(range(len(CLASSES)), CLASSES)
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.set_title(titre)
    fig.savefig(chemin, bbox_inches="tight")
    plt.close(fig)


def afficher_image(image: np.ndarray, titre: str, chemin: str) -> None:
    """Enregistre une image en niveaux de gris."""
    fig, ax = plt.subplots()
    ax.imshow(image, cmap="gray")
    ax.set_title(titre)
    fig.savefig(chemin, bbox_inches="tight")
    plt.close(fig)
