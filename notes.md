# Survival Risk Engine: Notes

---

## 1. Data

### METABRIC (breast cancer): *training and testing*

- **1,904 patients**: clinical records, tumour gene expression (**489 genes**), up to **~25** years of follow up.
- `time` = months followed; `event` = 1 if the patient died (**1,103 died, 801 alive**).
- **Dropped:** 173 mutation columns, columns that *leak the outcome* (overall_survival, overall_survival_months, death_from_cancer), IDs and near-duplicates.
- **Dropped:** tumor_stage (*26% missing*), 3-gene classifier (*derived from genes*), tumour laterality (*not prognostic*).
- **Filled gaps:** text columns with "Unknown", number columns with the median.
- One-hot encoded text columns. **Final table: 540 columns, no missing values.**
- `cohort` (study batch number) excluded from all models, since it's *not a fact about the patient*.

### TCGA (breast cancer): *external test*

- **1,094 patients** from different US hospitals, **151 deaths**. *Short follow-up, so few deaths.*
- Genes measured by **RNA sequencing**, not microarrays like METABRIC.
- **476 of METABRIC's 489 genes** matched.
- Only **4 clinical features** exist in both datasets: age, ER, PR, HER2.
- Survival time converted from days to months.

### GSE65682 (sepsis): *second disease*

- **479 ICU patients** with 28-day follow up, **114 deaths**.
- Clinical features: *age and gender only*.
- 24,646 microarray probes; kept the **1,000 most variable** (a filter that *doesn't look at outcomes*). Probes aren't mapped to gene names.

---

## 2. Methods

### Models

- **Cox regression:** the standard medical survival model. *Penalised* to keep weights stable.
- **Random survival forest:** many decision trees; can capture *combinations* of features.
- **DeepSurv:** a **PyTorch** neural network (537 -> 64 -> 32 -> 1, ReLU, dropout 0.3) trained with a **custom Cox partial-likelihood loss**, Adam (lr 1e-3, weight decay 1e-4) and *early stopping* (patience 30).

### Metric

- **Concordance index (C-index):** how often the model ranks the patient who died first as higher risk. *0.5 = coin flip, 1.0 = perfect.*

### Validation

- **METABRIC:** 80/20 split stratified on death (*1,523 train, 381 test*). Scaling fit on training data only. Cox penalizer (**1.0**) picked on a validation split of the training set.
- **TCGA:** models trained on METABRIC with the shared features, scored on TCGA. Genes **standardised within each dataset separately**, because the two platforms measure on different scales.
- **Sepsis:** **5-fold stratified cross-validation**, because a single test set would only have *~96 patients*.

---

## 3. Results

### Do clinical factors predict survival? *(METABRIC survival curves)*

**Overall:** half of patients died within **154.5 months** (*about 13 years*). The end of the curve is unreliable because few patients were followed that long.

**ER status (p = 0.022):** ER-negative patients die faster in the **first 5 years**. The curves cross around **165 months**, because ER-positive cancers can come back late.

**Grade (p = 0.0000064):** higher grade means worse survival. **Grade 3 is worst, grade 1 best.** *Strongest difference of the four.* Grade 3 includes 72 patients filled in with the median.

**Chemotherapy (p = 0.007):** chemo patients look worse early, but that's **confounding**: *sicker patients get chemo*. The curves cross around **170 months** (*maybe chemo patients are younger, to check*).

*The curves can't show cause and effect, as the chemo chart proves.*

### Does gene data help?

| Setting                        | Without genes | With genes | Change     |
| ------------------------------ | ------------- | ---------- | ---------- |
| METABRIC, 48 clinical features | 0.659         | 0.656      | *none*     |
| TCGA, 4 clinical features      | 0.663         | **0.708**  | **+0.045** |
| Sepsis, age + gender           | 0.580         | **0.667**  | **+0.087** |

**Answer: genes help when clinical information is limited.** With detailed clinical data, they add nothing, because much of what they carry is *already in grade, ER status and PAM50 subtype*.

### Does DeepSurv beat simpler models?

| Model                  | METABRIC test | TCGA      | Sepsis (CV)       |
| ---------------------- | ------------- | --------- | ----------------- |
| Cox (clinical + genes) | 0.656         | **0.708** | **0.667 ± 0.063** |
| Random survival forest | **0.680**     | 0.702     | 0.625 ± 0.042     |
| DeepSurv               | 0.634         | 0.671     | 0.601 ± 0.052     |

**Answer: no.** At these data sizes (*hundreds to a couple of thousand patients*), DeepSurv was last or near last everywhere. It **overfit quickly**: on METABRIC, validation peaked around *epoch 34* and training stopped at *epoch 64*.

### Do the models generalise to new hospitals?

| Model (4 clinical features +/- genes) | METABRIC test | TCGA      |
| ------------------------------------- | ------------- | --------- |
| Cox (4 clinical)                      | 0.610         | 0.663     |
| Cox (4 clinical + genes)              | 0.616         | **0.708** |
| Random survival forest                | 0.635         | 0.702     |
| DeepSurv                              | 0.573         | 0.671     |

**Answer: yes.** Every model worked on patients from **different hospitals**, measured on a **different platform**. TCGA scores are higher partly because its short follow up means mostly early deaths, which are easier to rank, so this shows the models *hold up*, not that they're *better* on TCGA.

---

## 4. API

- **FastAPI** service serving **DeepSurv** trained on METABRIC with *4 clinical features + 476 genes*.
- `POST /predict` returns a **risk score** and its **percentile** among training patients; `GET /health` checks it's running.
- Missing genes return a **422 error**. *Automated tests pass.*
- Example: a METABRIC test patient scored at the **46th percentile**.

---

## 5. Limitations

- Only **4 clinical features** were shared between METABRIC and TCGA.
- TCGA has *short follow up and few deaths*, so its scores are noisy.
- METABRIC's test set is **381 patients**, so differences of *~0.02* between models could be luck.
- Missing grades were *median filled*, which slightly blurs the grade 3 group.
- Sepsis probes are *unmapped*, so the important genes cannot be named.
- **Research demo only.**
