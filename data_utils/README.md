## Raw MIDAS download

Request `midas_dataset.zip` from the team shared Google Drive, or from original source: https://stanfordaimi.azurewebsites.net/datasets/f4c2020f-801a-42dd-a477-a1a8357ef2a5, put the zip under data/

```bash
# from derm_vlms/
cd data
unzip midas_dataset.zip
mv midas_dataset/release_midas.xlsx .
mkdir -p images/midas
shopt -s nullglob
mv midas_dataset/*.{jpg,jpeg,JPG,JPEG,png,PNG} images/midas/
rm -rf midas_dataset midas_dataset.zip
cd ..
```

After this, the layout should be:

```
data/
├── release_midas.xlsx
└── images/
    └── midas/
        ├── s-prd-396524710.jpg
        ├── s-prd-396524711.jpg
        ├── s-prd-421312871.jpeg
        ├── s-prd-602888318.JPG
        └── ...
```

Keep every image extension. The release is mostly `.jpg`, plus `.jpeg` and `.JPG`. `image_tabular_mapping` drops a row when the file is missing, and `uid` is the row index, so a `.jpg`-only copy changes `midas_share.parquet` (18 fewer rows, shifted `uid`s, and shorter `lesion_images` lists).

> **Note:** Scratch auto-purges files not accessed for ~60 days. Keep a backup copy on `/standard` or another non-purged filesystem.

---

# Data Utils

Raw MIDAS data → shared parquet → case mapping.

---

| # | Script                                                 | What it does                                       | Input                                                | Output                                                               | IDs created                        |
| - | ------------------------------------------------------ | -------------------------------------------------- | ---------------------------------------------------- | -------------------------------------------------------------------- | ---------------------------------- |
| 1 | `data_summary.ipynb`                                 | Explore raw MIDAS data                             | `data/release_midas.xlsx`                          | —                                                                   | —                                 |
| 2 | `data_process.ipynb`                                 | Process tabular data, assign `uid`, save parquet | `data/release_midas.xlsx` + `data/images/midas/` | `data_share/midas_share.parquet` + `midas_share_dictionary.json` | `uid` (row order), `lesion_id` |
| 3 | `cd data_utils/` `python generate_case_mapping.py` | Derive `case_id ↔ lesion_id` mapping            | `data_share/midas_share.parquet`                   | `data_share/case_mapping.parquet`                                  | `case_id`                        |

**Supporting files:** `utils.py` (processing + image prep), `tabular2text.py` (tabular → text), `__init__.py` (exports)

---

## ID Derivation

| ID            | How generated                                              | Interpretable?                  |
| ------------- | ---------------------------------------------------------- | ------------------------------- |
| `uid`       | Row index + 1 in parquet (frozen)                          | Yes — canonical ordering key   |
| `lesion_id` | `= {midas_record_id}_{midas_location}_{midas_iscontrol}` | Yes — patient + site + control |
| `case_id`   | `= {rank_by_min_uid}_{image_mode}`                       | Derivable from uid + mode       |

```
lesion_id = {midas_record_id}_{midas_location}_{midas_iscontrol}
                    │
         rank by min(uid) + image_mode
                    │
                    ▼
                 case_id
```
