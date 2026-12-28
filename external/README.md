# Open external datasets (component-level checks, step 28)

These files are redistributed unchanged (except for the renaming shown) under their original licences. They are used
only by `scripts/Script/28_external_validation.py` to check components of the dryer model (Supplementary Note S6); they contain no data from the reference dryer.

| File | Source | Licence | MD5 |
|---|---|---|---|
| `zenodo22987157_banana.csv` | `banana.csv` of D. Rodríguez-Ortiz et al., *Drying kinetics and microclimate data of six foods in a tunnel-type solar dryer*, Zenodo, 2026, https://doi.org/10.5281/zenodo.22987157 | CC BY 4.0 | 6934a78675d9c7abb25f07c9778bba3f |
| `dryad931zcrjpz_Fig_3.csv`, `_Fig_5.csv`, `_Fig_8.csv` | `Fig_3.csv`, `Fig_5.csv`, `Fig_8.csv` of S. A, S. Duraipandi, D. Buddhi, *Several parameters data of the direct solar dryer*, Dryad, 2022, https://doi.org/10.5061/dryad.931zcrjpz (Zenodo record 7434669) | CC0 1.0 | def6be0124c2e4782b7bb4dc9dcfced9, 85eb5a87057dbc378f51fcfe35e53201, 7a8dbc902d3b3f6e4a711c0275bfd222 |
| `dryad931zcrjpz_README.md` | the dataset's own README | CC0 1.0 | 0de241fe31e41f9bd0e617fe39de48b3 |

The MD5 checksums of the downloaded originals agreed with those published in the two records. The fan-OFF rate ratio
check uses only a statement of a published article (Elangovan & Natarajan, *Food Technol. Biotechnol.* 59 (2021)
137–146, CC BY 4.0), so no file is needed.

Datasets considered but not used: the Thai greenhouse banana dataset (Mendeley Data 87tfjn5s2h) reports
end-of-run moisture and colour at fixed temperatures only (its download page also required an interactive bot check);
household refrigerator power data (REFIT, UK-DALE) are multi-gigabyte records of domestic appliances and do not represent
refrigeration of a drying batch.
