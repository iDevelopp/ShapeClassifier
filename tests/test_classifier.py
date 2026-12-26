import numpy as np
import pytest

import kit
import main
import randmat
import shannon


@pytest.fixture(autouse=True)
def seed():
    np.random.seed(1234)


@pytest.fixture(scope="module")
def pdfs():
    np.random.seed(0)
    return kit.calcul_pdf(kit.generer_images(400))


def lit(image):
    """Positions of the pixels that are switched on."""
    return {(int(i), int(j)) for i, j in np.argwhere(image > 0.5)}


# --- shannon ---


def test_cross_entropy_of_uniform_distribution_is_its_entropy():
    p = np.full((8, 8), 1 / 64)
    assert shannon.Calculer_Entropie_Croisee(p, p) == pytest.approx(6)


def test_cross_entropy_takes_the_log_of_the_first_argument():
    p, q = np.array([0.5, 0.5]), np.array([0.25, 0.75])
    assert shannon.Calculer_Entropie_Croisee(p, q) == pytest.approx(1)
    assert shannon.Calculer_Entropie_Croisee(q, p) == pytest.approx(-0.5 * np.log2(0.25 * 0.75))


def test_cross_entropy_is_minimal_for_identical_distributions():
    q = np.array([0.1, 0.2, 0.7])
    best = shannon.Calculer_Entropie_Croisee(q, q)
    for p in ([0.2, 0.1, 0.7], [1 / 3] * 3, [0.05, 0.05, 0.9]):
        assert shannon.Calculer_Entropie_Croisee(np.array(p), q) > best


def test_cross_entropy_handles_zero_probability():
    value = shannon.Calculer_Entropie_Croisee(np.array([0.0, 1.0]), np.array([0.5, 0.5]))
    assert value == pytest.approx(-0.5 * np.log2(shannon.EPSILON))


def test_kl_divergence():
    assert shannon.divergence_kl_pixel(0.3, 0.3) == pytest.approx(0)
    assert shannon.divergence_kl_pixel(0.5, 0.25) == pytest.approx(0.5 * np.log(4 / 3))
    assert shannon.divergence_kl_pixel(0.1, 0.6) > 0


# --- randmat ---

ALLOWED = {
    "coins": {(0, 0), (0, 7), (7, 0), (7, 7)},
    "diag_d": {(i, i) for i in range(8)},
    "diag_g": {(i, 7 - i) for i in range(8)},
    "centre": {(i, j) for i in range(2, 6) for j in range(2, 6)},
    "vline": {(i, j) for i in range(8) for j in (3, 4)},
    "hline": {(i, j) for i in (3, 4) for j in range(8)},
}


@pytest.mark.parametrize("name", kit.CLASSES)
def test_generators_only_light_the_pixels_of_their_shape(name):
    seen = set()
    for _ in range(100):
        image = kit.GENERATEURS[name]()
        assert image.shape == (8, 8)
        assert image.min() > 0  # epsilon, so that the logarithm is defined
        seen |= lit(image)
    assert seen == ALLOWED[name]


def test_threshold_controls_the_density():
    assert lit(randmat.gen_diag_droite(seuil=1)) == set()
    assert lit(randmat.gen_diag_droite(seuil=-1)) == ALLOWED["diag_d"]
    assert lit(randmat.gen_centre(seuil=-1)) == {(3, 3), (3, 4), (4, 3), (4, 4)}


@pytest.mark.parametrize(("db", "flipped"), [(0, 64), (3, 32), (10, 6), (20, 0)])
def test_noise_flips_the_expected_number_of_pixels(db, flipped):
    image = randmat.gen_coins()
    before = image.copy()
    noisy = randmat.bruitage(image, db)
    assert len(lit(image) ^ lit(noisy)) == flipped
    np.testing.assert_array_equal(image, before)


def test_decoupage_splits_the_image_into_2x2_blocks():
    blocks = randmat.decoupage(np.arange(64).reshape(8, 8))
    assert len(blocks) == 16
    assert blocks[0] == (0, 1, 8, 9)
    assert blocks[-1] == (54, 55, 62, 63)


# --- kit ---


def test_csv_round_trip(tmp_path):
    images = kit.generer_images(3)
    kit.sauver_images(images, str(tmp_path))
    loaded = kit.creer_dic_image(2, 3, str(tmp_path))
    assert list(loaded) == [1, 2, 3, 4, 5, 6]
    for classe, liste in loaded.items():
        assert len(liste) == 2
        np.testing.assert_allclose(liste, images[classe][1:])


def test_models_are_probability_distributions(pdfs):
    assert len(pdfs) == 6
    for pdf in pdfs:
        assert pdf.sum() == pytest.approx(1)
        assert (pdf > 0).all()


def test_each_model_is_closest_to_itself(pdfs):
    matrix = kit.CE_pdf(pdfs)
    assert matrix.shape == (6, 6)
    assert np.argmin(matrix, axis=0).tolist() == list(range(6))


def test_clean_images_are_classified(pdfs):
    images = kit.generer_images(100)
    assert main.calculer_accuracy(images, pdfs, [40]).mean() > 95


# --- main ---


def test_accuracy_increases_with_the_signal(pdfs):
    acc = main.calculer_accuracy(kit.generer_images(60), pdfs, [0, 5, 14]).mean(axis=0)
    assert acc[0] < 5 < acc[1] < acc[2]
    assert acc[2] > 90


def test_discriminating_pixels(pdfs):
    pixels = main.calculer_pixels_discriminants(pdfs)
    assert len(set(pixels)) == 64
    # (0, 1) belongs to no shape: it carries no information.
    assert (0, 1) in pixels[-24:]
    assert (0, 1) not in pixels[:40]


def test_pixel_replacement_leaves_the_original_image_untouched():
    image = np.ones((8, 8))
    masked = main.remplacer_pixels(image, [(0, 0), (7, 7)])
    assert image.sum() == 64
    assert lit(image) - lit(masked) == {(0, 0), (7, 7)}


def test_removing_uninformative_pixels_costs_little_but_27_is_too_few(pdfs):
    """Guards the result reported in the README."""
    images = kit.generer_images(150)
    pixels = main.calculer_pixels_discriminants(pdfs)
    full = main.calculer_accuracy(images, pdfs, [10]).mean()
    keep_40 = main.calculer_accuracy(images, pdfs, [10], pixels[40:]).mean()
    keep_27 = main.calculer_accuracy(images, pdfs, [10], pixels[27:]).mean()
    assert abs(full - keep_40) < 4
    assert full - keep_27 > 5


def test_command_line_run_is_reproducible(tmp_path, capsys):
    args = ["--train", "20", "--test", "5", "--max-db", "2", "--out", str(tmp_path / "out")]
    main.main([*args, "--export-csv", str(tmp_path / "csv")])
    first = capsys.readouterr().out
    main.main(args)
    assert capsys.readouterr().out == first
    assert {p.name for p in (tmp_path / "out").iterdir()} == {
        "accuracy.png",
        "entropy.png",
        "pixels.png",
    }
    assert len(list((tmp_path / "csv").rglob("*.csv"))) == 30


@pytest.mark.parametrize(
    "args", [["--train", "0"], ["--test", "0"], ["--max-db", "-1"], ["--keep", "65"]]
)
def test_invalid_arguments_are_rejected(args):
    with pytest.raises(SystemExit) as error:
        main.main(args)
    assert error.value.code == 2
