# GalleryEcho

Can an auditor recognize a continued image retrieval model when its gallery changes and the only visible output is a ranked list of item identifiers? GalleryEcho compares the *intersection counts* of two lists within one service. Identifiers never need to agree across galleries.

This repository contains the verification algorithms, comparison methods, a feature-to-ranking simulator, aggregate counts for five image domains, and synthetic tests. Start with the count replay to check the measured results. The generated examples only test the implementation.

## Quick start

Use Python 3.12 in a clean environment. From the repository root, run

```sh
python -m pip install -r requirements.txt
python -B -m galleryecho.reproduce
python -B -m galleryecho.benchmark --all --exact
python -B -m unittest discover -s tests -v
```

The first command installs NumPy and SciPy. The replay recomputes 32 selector and score combinations, their paired contrasts and pointwise intervals, then checks agreement with the reference values to an absolute tolerance of 1e-12. The benchmark generates random features and evaluates a single case. The optional training test runs when PyTorch is present.

For feature-based training on CPU, add PyTorch and run a small end-to-end simulation.

```sh
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -B -m galleryecho.train --synthetic
```

The examples read no remote data. For numerical reproducibility, use one BLAS thread and stable input ordering. For GPU training, use a compatible PyTorch build and pass `--device cuda`. Different floating-point kernels and random number streams can change near ties.

## What one verification uses

For every candidate pair, count the common top-10 items under the source and six peers, each on four proxy galleries. Write $S$ for the sum of four source counts and $P$ for the sum of 24 peer counts. Sort by $|6S-P|$, break ties by candidate indices and greedily select disjoint pairs. A 16-image budget gives eight pairs. If a target returns intersection count $h$, the contribution of that pair is

$$
  \operatorname{sign}(6S-P)\,(h-P/24).
$$

Average the contributions. A higher score indicates closer agreement with the registered pattern. The signal requires consistent identifiers across queries to the **same** gallery. Each list must contain distinct items.

```python
from galleryecho import enroll, observed, signed
from galleryecho.benchmark import synthetic

local, vectors, replies = synthetic()
ids, counts = enroll(local[..., :10], budget=16)
# In an actual test send only these 16 candidate images, in this order.
top10 = replies[0, ids, :10]
print(signed(counts, observed(top10)))
```

The compact API uses NumPy. The separate symmetric rank test uses 20 registrations, including the predesignated claim. Run `enroll(bank, rank_test=True)` and pass the resulting counts and target overlaps to `rank_p`. The row ranks need exchangeability under the null. Searching for the best claim among the rows invalidates the single-claim interpretation.

## Running new experiments

### With ranked identifiers

```sh
python -B -m galleryecho.benchmark --rankings case.npz --owner-seed 87606
```

Supply a local NumPy archive without object arrays. Use at least 32 candidates and keep their order fixed across all arrays.

| Array | Shape | Meaning |
| --- | --- | --- |
| `local` | 7 × 4 × N × 20 | Nonnegative integer rankings of the source followed by six peers on four proxy galleries |
| `vectors` | 7 × N × D | Unit-length local candidate embeddings for comparison methods |
| `replies` | M × N × K | Cached target rankings, matched continuation first and independent controls next, K ≥ 10 |

The cache supports repeated comparisons. Each panel sees only its chosen 16 queries. Multiple panels spend separate budgets. Within each proxy gallery, preserve a common item order across local models for the two single-item entropy comparisons. Pair intersections themselves are invariant to independent bijective relabeling within each model and gallery.

### With image embeddings

```sh
python -B -m galleryecho.train --features features.npz --cfg 0
```

Provide disjoint train, candidate and gallery images. The input file contains `train` of shape T × D, integer `labels` of length T covering 0 through C−1, `candidates` of shape N × D, and `galleries` of shape 8 × G × D with G > 20. Supply finite nonzero float32 embeddings. Gallery rows 0–3 are proxies, 4–6 are evaluation galleries, and 7 supplies transferred calibration. Row order resolves exact retrieval ties. The caller controls dataset access, image preprocessing, backbone extraction and disjoint sampling.

The simulator normalizes each input and fits 128-dimensional linear retrieval heads with normalized class proxies. It uses AdamW, learning rate 0.002, weight decay 0.01, batch size 512 and logit scale 24. For configuration `c`, seeds start at `87600 + 100*c`. Offsets 0–5 are peers, 6–21 are sources, 22–60 are held-out calibration models and 61–92 are independent controls. At epoch 4, registration uses only local predictions. The matched positive is the same head continued through epoch 8. The simulator also trains calibration and control heads for eight epochs. It evaluates nine selectors and sixteen readouts, returning one CSV row per combination. Configuration numbers select the seed block. They do not load a dataset.

### Comparison methods and extensions

- `galleryecho/core.py` gives the short reference algorithm. `selection.py`, `entropy.py` and `exact.py` implement the larger design set, twelve random draws and an optional exact fixed-cardinality matching solver. The latter optimizes the enrollment objective only.
- `FBI` adapts the marginal entropy criterion of Maho, Furon and Le Merrer (2023). `Zhang` adapts the conditional entropy criterion of Zhang et al. (2025), falling back to marginal entropy after saturation. For an empirical seven-model response partition with cell sizes $s_i$, entropy equals $\log_2 7-\log_2(\prod_i s_i^{s_i})/7$. Comparing the products across four galleries permits exact integer ordering. Ties use candidate index order. Both variants enforce the same disjoint-pair budget. `FBIone` and `ZhangOne` use individual top-1 labels.
- `Teacher` adapts the first-hit criterion of Chen et al. (2022). It prioritizes close source pairs that share their first item on the first proxy gallery. The benchmark reports the number of qualifying pairs. `First` is the corresponding target first-hit readout. `Owner`, `Gap` and `Near` select by source count, embedding similarity contrast and source embedding similarity, respectively.
- `readout.py` and `batchmetrics.py` include signed, linear and rank-aware scores alongside adaptations of SAC (Guan et al., 2022), ModelDiff (Li et al., 2021), linear CKA (Kornblith et al., 2019) and other representation comparisons. These are implementations adapted to the same ranked-output interface. The selector and score are independent experimental factors.
- `service.py`, `train.py` and `variants.py` cover training, stable ranking and lineage controls. `inference.py` implements crossed resampling and conservative calibration. `relabel.py` integrates independent position-level identifier loss. `transfer.py` fits a multi-depth predictor from six peers. `rank.py` and `active.py` provide symmetric selection and sequential querying. The tests show small examples of these interfaces.

## Reading the measured results

`results/credits.csv` records twice the matched comparison credit summed across three fixed target galleries. Each string starts with `c` followed by 32 digits in control order. A win contributes 2, a tie within 1e-12 contributes 1 and a loss contributes 0. Rows index the 16 sources in each configuration. `reference.csv` stores the comparison values for verification. `operating.csv` and `lineage.csv` contain counts for decisions and model variants, including the shared-initialization control.

Configuration 0 is ImageNet-1K with CLIP ViT-B/16. Pairs 1–2, 3–4, 5–6 and 7–8 correspond to Food-101, DomainNet Real, ImageNet-R and iWildCam, respectively. Each pair uses ResNet-50 then ConvNeXt-Tiny. Each image domain has weight 1/5, split equally across its backbones. The matched AUC compares the continuation with independent controls within a source and gallery. The replay independently resamples source rows and control columns 5,000 times per configuration, keeping galleries fixed and pairing methods on each draw. Intervals condition on the chosen datasets, features, splits, galleries and peer bank.

The main `Delta / Echo` AUC is **0.9617** with a 95% interval of **0.9518–0.9712**. `Delta / Linear` reaches **0.9613**, so these data do not establish a clear advantage of the signed readout over the linear score. At nominal 5% with 39 calibration controls, a score must strictly exceed the second-highest control score. The observed false-positive rate is **3.22%** with matched calibration and **15.42%** when transferring the cutoff across galleries. Against models sharing the initialization, the AUC falls to **0.6667** and the transferred false-positive rate reaches **61.88%**. A high score alone cannot establish copying or ownership.

The count replay verifies the reported summaries without recovering individual rankings. The source images, exact private partitions, embeddings, model weights, per-service responses and raw query traces are excluded. New feature-based runs depend on the supplied data and software environment. The extension modules implement additional algorithms without bundling every evaluation run.

## Data, citation and responsible use

Obtain datasets, encoders and weights from their providers and comply with their terms. Third-party libraries retain their own licenses. No software license has been granted for this repository. Contact the authors for reuse permission. See [CITATION.cff](CITATION.cff) for software attribution and [SECURITY.md](SECURITY.md) for responsible reporting.

The automated checks run the tests, a synthetic feature simulation and the count verifier. Use `python -B scripts/release_audit.py --history` from a clean, full Git checkout to inspect working files and local history. The audit accepts only small text sources and the listed aggregate tables. Keep environments, caches and private data outside the checkout.
