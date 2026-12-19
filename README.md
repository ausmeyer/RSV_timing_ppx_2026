# Nirsevimab timing and infant RSV protection

Analysis code for *Nirsevimab Timing and Infant RSV Protection: Predictive Modeling* in *Pediatrics*.

## Run the analysis

Use Python 3.10–3.12, R 4.2 or later, Make, and an internet connection.
The commands `python3` and `Rscript` must be on your path. On Linux, the R
package `sf` may require the system development libraries for GDAL, GEOS,
PROJ, and udunits2.

```sh
git clone https://github.com/ausmeyer/RSV_timing_ppx_2026.git
cd RSV_timing_ppx_2026
make
```

`make` creates a local Python virtual environment, installs the required
packages, downloads the public inputs, and runs the full analysis. Allow
about 30–45 minutes for the primary model and ten sensitivity analyses.
To run again with the dependencies already installed, use `make reproduce`.

## Data and interpretation

Each run downloads the latest public values for the study period from
July 1, 2023 through June 20, 2026. CDC can revise historical observations,
so the estimates may differ from the published values even with the same
date cutoff. The repository contains code only. The pipeline writes
downloads and processed observations to `data/` on your computer.

- [CDC NSSP](https://data.cdc.gov/d/rdmq-nq56) provides weekly percentages of emergency department visits associated with RSV across all ages for three seasons.
- [CDC NHSN](https://data.cdc.gov/d/ua7e-t2fy) provides weekly RSV admissions. The primary series covers ages 0–4. The 2023–24 season did not meet the reporting threshold, leaving 2024–25 and 2025–26.
- The U.S. Census Bureau provides [2023 population estimates by age](https://www2.census.gov/programs-surveys/popest/datasets/2020-2023/state/asrh/sc-est2023-alldata6.csv) and [state boundaries](https://www2.census.gov/geo/tiger/GENZ2022/shp/cb_2022_us_state_20m.zip).

The model compares September–March, October–April, and year-round
administration with October–March. Uptake applies at the first eligible
visit in each annual window. Untreated infants may remain eligible in the
next window if younger than 8 months. Prior recipients receive no further
doses. The year-round policy is evaluated at steady state. Model inputs
and the reporting thresholds are in [config.yaml](config.yaml).

## Results

The pipeline generates all results locally.

| Path | Contents |
| --- | --- |
| `results/summary.txt` | Seasonal activity, modeled protection, and estimated hospitalizations averted |
| `results/tables/` | 13 CSV files with jurisdiction-level estimates, bootstrap intervals, parameters, and scenario comparisons |
| `results/figures/` | Figures 1–5 and the two supplemental time series in PNG and PDF |

Hospitalizations averted are modeled differences from the October–March
baseline. Negative values indicate more expected hospitalizations under
the alternative window.

The code is licensed under the [MIT License](LICENSE). See [CITATION.cff](CITATION.cff) for citation details.
