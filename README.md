# Survival Risk Engine

---

A survival prediction API that estimates a breast cancer patient's risk from their clinical profile and tumour gene expression, using a PyTorch neural network (DeepSurv) trained on real patient data.

> **Research demo only.** This is a student project! Not a medical device. Do not use it to make decisions about anyone's health.

![API docs page](images/api_docs.png)

---

## What it does

Send the API a patient's age, **ER/PR/HER2 status** and the activity levels of **476 tumour genes**. It returns a *risk score* and how that risk compares with the patients the model was trained on.

![Example prediction](images/api_predict.png)

---

## Results

Models were scored with the *concordance index* (C-index): 0.5 is a coin flip, 1.0 is perfect.

| Dataset                                   | Patients | Best model             | C-index |
| ----------------------------------------- | -------- | ---------------------- | ------- |
| METABRIC (breast cancer)                  | 1,904    | Random survival forest | 0.680   |
| TCGA (breast cancer, different hospitals) | 1,094    | Cox (clinical + genes) | 0.708   |
| GSE65682 (sepsis, 28-day)                 | 479      | Cox (clinical + genes) | 0.667   |

### Key findings:

- The models held up against patients from different hospitals, along with being measured using different technology.
- Gene data helped most when clinical information was limited (**+0.045** on TCGA, **+0.087** on sepsis).
- At this data size, DeepSurv did not beat the simpler models.

#### Survival curves (METABRIC)

<p>
  <img src="images/km_overall.png" width="49%">
  <img src="images/km_er_status.png" width="49%">
  <img src="images/km_grade.png" width="49%">
  <img src="images/km_chemo.png" width="49%">
</p>

> Higher tumour grade and ER-negative status meant **worse** survival. *Chemotherapy patients appear worse **only because sicker patients receive chemotherapy** (confounding)*.

Full analysis and notes are in [notes.md](notes.md).

---

## Build + Run

```bash
nix-shell                     # Python and all packages
bash download_data.sh         # download the datasets into data/
python clean_metabric.py      # clean the data
python split.py
python clean_tcga.py
python save_model.py          # train and save the model
uvicorn api:app --reload      # start the API
```

Then open http://127.0.0.1:8000/docs to try it out.

---

## Using the API

`POST /predict`

```json
{
  "age_at_diagnosis": 62.5,
  "er_positive": 1,
  "pr_positive": 1,
  "her2_positive": 0,
  "genes": { "brca1": -0.42, "brca2": 0.13, "...": "..." }
}
```

Response:

```json
{
  "risk_score": -0.2622,
  "risk_percentile": 46.1,
  "interpretation": "Higher predicted risk than 46% of training patients",
  "disclaimer": "Research demo only. Not for medical use."
}
```

`GET /health` confirms the API is running.

---

## Built with

`Python`, `pandas`, `PyTorch`, `lifelines`, `scikit-survival`, `FastAPI`, `Nix`
