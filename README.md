# Scalable product duplicate detection with LSH and hybrid shingles

Code for the individual paper of *Text Mining and Recommender Systems* (FEM21037,
Erasmus School of Economics). The task: find which of 1,624 TV listings from four
Web shops (Amazon, Newegg, Best Buy, TheNerds) describe the same product, without
comparing every pair, by using locality-sensitive hashing (LSH).

The method has three steps:

1. **Hybrid shingles.** Each listing becomes a set of *character 3-grams of the
   model-code-like tokens* in its title (e.g. `un55f6400afxza`) plus the
   *remaining descriptive title words* (brand, size, resolution, refresh rate),
   after normalising units and removing shop boilerplate and stop words.
2. **Minhash + LSH (implemented from scratch).** 720 universal-hash minhash
   functions give a signature per listing; banding with `b` bands of `r` rows
   selects candidate pairs. Varying `r` (with `b = floor(720 / r)`) traces the
   trade-off between the fraction of comparisons and pair completeness.
3. **Classifier on candidate pairs.** A logistic regression on 12 pair features
   (minhash similarity, code 3-gram Jaccard, shared model code, brand / size /
   refresh / resolution conflicts, same shop, ...) decides which candidates are
   duplicates. Its decision threshold is tuned on the training data for F1.

Evaluation follows the assignment: 10 bootstraps (training = distinct drawn
products, about 63%; test = never-drawn products), reporting pair quality, pair
completeness, F1\* and F1 against the fraction of comparisons. The same pipeline
is also run with two earlier representations, title model words (MSMP) and title
plus key-value model words (MSMP+), so that only the representation differs.

## Repository structure

```
data/TVs-all-merged.json        the data set (from personal.eur.nl/frasincar/datasets)
dupdetect/
  data.py                       load listings, build gold duplicate pairs (modelID is used only here)
  clean.py                      title / value normalisation (units, shop names, hyphens)
  representations.py            hybrid shingles (ours) and the MSMP / MSMP+ baselines
  lsh.py                        minhashing, banding, (b, r) grid -- no LSH library
  features.py                   per-listing attributes and pair features for candidates only
  classifier.py                 logistic regression + F1-optimal threshold
  metrics.py                    PQ, PC, F1*, F1, fraction of comparisons
  experiment.py                 bootstrap evaluation over all (b, r) settings (CLI)
  report.py                     summary tables and the two figures used in the paper (CLI)
  inspect_classifier.py         classifier coefficients and thresholds per bootstrap (CLI)
  no_classifier.py              F1 of each representation without the classifier (CLI)
  representation_analysis.py    exact-Jaccard comparison of representations (CLI)
results/                        raw per-bootstrap results and summaries (sensitivity/ holds the q = 2, 4 runs)
paper/                          LaTeX source (Springer LNCS), references, figure and compiled PDF
```

## How to run

Python 3.10 or newer.

```bash
pip install -r requirements.txt

# 1. Bootstrap experiment: roughly an hour for all three representations on a 2-core machine,
#    about 15 minutes with --reps hybrid. Writes results/runs_<representation>.csv
python -m dupdetect.experiment --bootstraps 10 --out results

# 2. Classifier coefficients and thresholds at r = 5 (used in Figure 1d)
python -m dupdetect.inspect_classifier --rows 5

# 3. Summaries and both figures (paper/figures/curves.pdf and intuition.pdf)
python -m dupdetect.report --results results --figures paper/figures

# 4. Optional: exact-Jaccard comparison of the representations
python -m dupdetect.representation_analysis

# 5. Optional: F1 without the classifier (all candidates / similarity cut-off)
python -m dupdetect.no_classifier

# 6. Optional: sensitivity to the q-gram length (q = 2 and q = 4)
python -m dupdetect.experiment --reps hybrid_q2 hybrid_q4 --no-all-pairs --out results/sensitivity
```

Useful options of `dupdetect.experiment`: `--reps hybrid msmp msmp_plus` (which
representations), `--hashes 720` (signature length), `--max-rows 40` (largest r),
`--seed 2026`, `--no-all-pairs` (skip the exhaustive no-LSH reference).

To compile the paper: `cd paper && latexmk -pdf main.tex`.

## Notes

* The `modelID` field is never used by the representation, LSH or features; it
  only labels training pairs and scores the test pairs.
* Pair features are computed for LSH candidates only, never for all pairs (the
  "all pairs" setting exists solely as a reference point).
* Results are deterministic for a given `--seed`.
