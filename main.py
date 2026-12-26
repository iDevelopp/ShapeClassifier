"""Expérience complète : modèles, robustesse au bruit et sélection de pixels."""

import argparse
import os

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import kit  # noqa: E402
import randmat  # noqa: E402
import shannon  # noqa: E402

Position = tuple[int, int]


def calculer_pixels_discriminants(pdfs: list[np.ndarray]) -> list[Position]:
    """Trie les pixels du plus au moins discriminant.

    Le score d'un pixel est la moyenne des divergences KL entre toutes les
    paires de classes.
    """
    scores = np.mean(
        [
            shannon.divergence_kl_pixel(p, q)
            for k, p in enumerate(pdfs)
            for m, q in enumerate(pdfs)
            if k != m
        ],
        axis=0,
    )
    ordre = np.argsort(-scores, axis=None, kind="stable")
    return [(int(i), int(j)) for i, j in zip(*np.unravel_index(ordre, scores.shape), strict=True)]


def remplacer_pixels(image: np.ndarray, positions: list[Position]) -> np.ndarray:
    """Copie de l'image où les pixels donnés sont remplacés par epsilon."""
    copie = image.copy()
    for i, j in positions:
        copie[i, j] = randmat.epsilon
    return copie


def calculer_accuracy(
    images: kit.Images,
    pdfs: list[np.ndarray],
    dbs: list[int],
    pixels_enleves: list[Position] | None = None,
) -> np.ndarray:
    """Taux de réussite (%) par classe (lignes) et niveau de signal (colonnes)."""
    accuracy = np.zeros((len(images), len(dbs)))
    for c, (classe, liste) in enumerate(images.items()):
        if pixels_enleves:
            liste = [remplacer_pixels(image, pixels_enleves) for image in liste]
        for d, db in enumerate(dbs):
            reussites = sum(
                kit.predire(randmat.bruitage(image, db), pdfs) == classe for image in liste
            )
            accuracy[c, d] = 100 * reussites / len(liste)
    return accuracy


def plot_accuracy(dbs: list[int], acc: np.ndarray, acc_kl: np.ndarray, chemin: str) -> None:
    """Courbes par classe : pixels complets (plein), sélection KL (pointillés)."""
    fig, ax = plt.subplots()
    for c, nom in enumerate(kit.CLASSES):
        (ligne,) = ax.plot(dbs, acc[c], label=nom)
        ax.plot(dbs, acc_kl[c], linestyle="dashed", color=ligne.get_color())
    ax.set_xlabel("Signal (dB)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Plein : 64 pixels. Pointillés : sélection KL")
    ax.legend()
    fig.savefig(chemin, bbox_inches="tight")
    plt.close(fig)


def lire_arguments(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=int, default=1000, help="images d'apprentissage par classe")
    parser.add_argument("--test", type=int, default=1000, help="images de test par classe")
    parser.add_argument("--max-db", type=int, default=14, help="niveau de signal maximal")
    parser.add_argument("--keep", type=int, default=27, help="pixels gardés par la sélection KL")
    parser.add_argument("--seed", type=int, default=0, help="graine aléatoire")
    parser.add_argument("--out", default="results", help="dossier des graphiques")
    parser.add_argument("--export-csv", metavar="DIR", help="exporte aussi les images de test")
    args = parser.parse_args(argv)
    if args.train < 1 or args.test < 1 or args.max_db < 0 or not 1 <= args.keep <= 64:
        parser.error("--train et --test >= 1, --max-db >= 0, --keep entre 1 et 64")
    return args


def main(argv: list[str] | None = None) -> None:
    args = lire_arguments(argv)
    np.random.seed(args.seed)
    os.makedirs(args.out, exist_ok=True)

    pdfs = kit.calcul_pdf(kit.generer_images(args.train))
    images_test = kit.generer_images(args.test)
    if args.export_csv:
        kit.sauver_images(images_test, args.export_csv)

    kit.afficher_matrice(
        kit.CE_pdf(pdfs), "Entropie croisée entre classes", os.path.join(args.out, "entropy.png")
    )

    pixels = calculer_pixels_discriminants(pdfs)
    masque = np.zeros((8, 8))
    for i, j in pixels[: args.keep]:
        masque[i, j] = 1
    kit.afficher_image(masque, "Pixels gardés", os.path.join(args.out, "pixels.png"))

    dbs = list(range(args.max_db + 1))
    acc = calculer_accuracy(images_test, pdfs, dbs)
    acc_kl = calculer_accuracy(images_test, pdfs, dbs, pixels[args.keep :])
    plot_accuracy(dbs, acc, acc_kl, os.path.join(args.out, "accuracy.png"))

    print(f"{'dB':>3} {'64 pixels':>10} {f'{args.keep} pixels':>10}")
    for d, db in enumerate(dbs):
        print(f"{db:>3} {acc[:, d].mean():>9.1f}% {acc_kl[:, d].mean():>9.1f}%")
    print(f"Graphiques enregistrés dans {args.out}/")


if __name__ == "__main__":
    main()
