# Oral Lesion Screening - Phase 1 (Environment + Data Ingestion)

Replication of "A Grad-CAM-Guided, Uncertainty-Aware Deep Learning Framework for
Multi-Class Oral Lesion Screening Across Datasets". Screening aid only, not a diagnosis.

## Datasets used (both open, CC BY 4.0 on Mendeley Data; confirm on each page)
| Dataset | Content | Used for |
|---|---|---|
| NDB-UFES (doi:10.17632/bbmmm4wgr8) | 237 H&E images, 69 patients: OSCC 91, leukoplakia with dysplasia 89, leukoplakia without dysplasia 57 | OSCC, Dysplasia, OPMD |
| Rahman et al. (doi:10.17632/ftmp4cvtmb) | 1,224 H&E images (100x and 400x): normal epithelium 290, OSCC 934; 230 patients, no patient IDs shipped | Normal, extra OSCC |

Label mapping (assumption): Normal = normal epithelium; OPMD = leukoplakia WITHOUT dysplasia;
Dysplasia = leukoplakia WITH dysplasia; OSCC = carcinoma. `modality` is kept as a field.

## Run in Colab / Kaggle
1. Download both datasets from Mendeley in your browser (their file URLs are not stable for scripts).
   Unzip into `data/raw/ndb_ufes/` and `data/raw/rahman_oral_histo/`
   (Colab: put the zips on Google Drive, mount, unzip. Kaggle: upload as a private Dataset, copy to /kaggle/working).
2. Colab cells:
```python
!git clone <your-repo-url> oral-lesion-screening   # or upload this folder
%cd oral-lesion-screening
!pip install -q -r requirements.txt
!python -m src.data.cli inspect     # read this output first
!python -m src.data.cli run
!pytest -q
```
3. Send me the `inspect` output and `reports/phase1/audit.json`. Adapters are config-driven, and
   I will adjust `configs/default.yaml` (CSV column names, label rules) to match the real layouts.

## Outputs
`data/manifests/{manifest_raw,manifest_valid,rejects,split_manifest}.csv`, `reports/phase1/*`.
