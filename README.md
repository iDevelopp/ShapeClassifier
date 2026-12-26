# ShapeClassifier

[![CI](https://github.com/iDevelopp/ShapeClassifier/actions/workflows/ci.yml/badge.svg)](https://github.com/iDevelopp/ShapeClassifier/actions/workflows/ci.yml)

A classifier for six noisy 8×8 shapes, built from information theory alone:
no neural network and no machine learning library. Each class is modelled by a
probability distribution, and an image is assigned to the class with the lowest
cross-entropy.

The project measures how accuracy changes with noise, and tests whether
Kullback-Leibler (KL) divergence can find pixels that are safe to ignore. It
started as third-year coursework at the University of Toulon. The original
report is in [docs/CompteRenduProjet.pdf](docs/CompteRenduProjet.pdf) (French).

## Method

```mermaid
flowchart LR
    G["Random images<br/>6 classes"] --> T[Training set]
    G --> E[Test set]
    T --> M["Class models<br/>normalised mean image"]
    M --> K["KL divergence<br/>pixel ranking"]
    E --> N["Noise<br/>flip n pixels"]
    K -.->|optional pixel selection| N
    N --> C["Cross-entropy<br/>with each model"]
    M --> C
    C --> P[Class with the minimum]
```

1. **Data.** Images are generated at random: corners, two diagonals, centre,
   vertical line, horizontal line. Each pixel of a shape is on with
   probability 0.65.
2. **Models.** The mean image of a class is normalised to sum to 1.
3. **Noise.** At a signal level of `x` dB, `64 / 10^(x/10)` pixels are
   inverted: all of them at 0 dB, 6 of them at 10 dB.
4. **Prediction.** The class whose model has the lowest cross-entropy wins.
5. **Pixel selection.** Pixels are ranked by the mean KL divergence between all
   pairs of classes. The lowest-ranked ones can be masked.

## Results

Mean accuracy over the six classes, with 1,000 training and 1,000 test images
per class (`--seed 0`):

| Signal | All 64 pixels | Best 40 pixels | Best 27 pixels |
|---:|---:|---:|---:|
| 3 dB | 20.3 % | 19.5 % | 19.4 % |
| 5 dB | 62.1 % | 61.9 % | 51.4 % |
| 7 dB | 85.7 % | 84.4 % | 70.7 % |
| 10 dB | 94.0 % | 94.3 % | 83.8 % |
| 14 dB | 97.2 % | 97.4 % | 91.4 % |

![Accuracy against signal level for each class](docs/accuracy.png)

*Solid lines use all 64 pixels, dashed lines the 27 best-ranked ones.*

- KL ranking identifies pixels that carry no information: 24 of the 64 can be
  masked with almost no effect on accuracy.
- It does not improve accuracy. Keeping only 27 pixels, as in the original
  coursework, removes pixels that belong to the two line shapes, and those are
  the classes that lose accuracy.

These figures replace the conclusion of the 2024 report on this point. The
original script relied on a hard-coded pixel list, and its two diagonal labels
were swapped.

## Getting started

You need Python 3.11 or later.

```bash
git clone https://github.com/iDevelopp/ShapeClassifier.git
cd ShapeClassifier
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

The full experiment takes a few seconds. It prints the accuracy table and
writes three charts to `results/`.

| Option | Default | Meaning |
|---|---:|---|
| `--train N` | 1000 | Training images per class |
| `--test N` | 1000 | Test images per class |
| `--max-db N` | 14 | Highest signal level |
| `--keep N` | 27 | Pixels kept by the KL selection |
| `--seed N` | 0 | Random seed |
| `--out DIR` | `results` | Chart directory |
| `--export-csv DIR` | off | Also writes the test images as CSV files |

For example, to reproduce the 40-pixel column:

```bash
python main.py --keep 40
```

## Project structure

| Path | Role |
|---|---|
| `shannon.py` | Cross-entropy and KL divergence |
| `randmat.py` | Shape generators and noise |
| `kit.py` | Dataset, class models, prediction, charts |
| `main.py` | Pixel ranking, experiment and command line |
| `tests/` | Test suite |

Code identifiers and comments are in French.

## Testing and code quality

```bash
pip install -r requirements-dev.txt
pytest --cov
ruff check .
ruff format --check .
```

Coverage is 100 % of lines and branches, and the build fails under 90 %. The
tests check mathematical properties (cross-entropy is minimal for identical
distributions, models sum to 1), the pixels each generator may light, and the
two results stated above.

GitHub Actions runs the linter, the formatter check and the tests on Python
3.11 and 3.14, for every push to `main` and every pull request.

## Known limitations

- The data is synthetic. Nothing here shows how the method behaves on real
  images.
- Shapes are always centred and have a fixed size, so the models are not
  invariant to translation or scale.
- Below about 4 dB, most images are misclassified.
- Images are processed one at a time, which is slow for large datasets.

## Possible improvements

- Compare with a baseline such as naive Bayes or logistic regression.
- Average several seeds and report confidence intervals.
- Choose the number of pixels to keep on a validation set.

## Credits

Ivan Cros. The line generators are by Mathis Sedkaoui, and the cross-entropy
function is based on code by Lucie Quarta, as noted in the source files.

## License

No license has been chosen yet, so all rights are reserved by default.
