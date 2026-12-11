# Airport gate assignment as graph coloring: Hazrat Shahjalal International Airport, Dhaka

This repository holds the code and data of the project paper

> **A Unified Spectral Graph Coloring Framework for Static and Dynamic Resource Allocation**
> Md Abdullah Shadid Chowdhury, MTH 490 Project, Department of Mathematics, University of Dhaka, 2026.

The scripts below reproduce the computed tables and figures of the paper.

## What the project does

Assigning flights to airport gates is a graph coloring problem. Each flight is a vertex, two flights that need a gate at the same time are joined by an edge, and the fewest gates needed is the chromatic number χ of this conflict graph. The project applies the model to Hazrat Shahjalal International Airport (HSIA), Dhaka.

* **Static case (Chapter 4).** Twenty HSIA flights on their planned times. The spectral bounds are computed, and an integer program with clique constraints shows that exactly six gates are needed.
* **Dynamic case (Chapter 5).** All 365 days of HSIA's 2022 departures. Each day is planned on its scheduled times and replayed on its actual times. Giving each flight the free gate that has been idle longest (LE-idle), with all gates open from the start, had fewer clashes than a random free gate and than the lowest-numbered free gate on every day of 2022: 45% and 66% fewer over the year.
* **Spectral bounds (Chapters 2 and 5).** The Hoffman, Wilf and Ando–Lin bounds are compared with χ. On unit interval graphs, Wilf's upper bound is at most 2χ − 2 (Theorem 2.18), and regular streams of flights attain it (Table 1).

A *clash* is a pair of flights planned one after the other on the same gate in which the earlier flight leaves the gate after the later one is ready.

## Requirements

The code was tested with Python 3.13, NumPy 2.5, SciPy 1.18 and PuLP 3.3.0.

```
pip install -r requirements.txt
```

PuLP is needed only by `sample20.py` and `appendix_a.py`. Install version 3.3.0: PuLP 4 changed how variables are created and no longer ships the CBC solver.

## Contents

| File | What it is |
|---|---|
| `pathpowers.py` | Chapter 2: spectral bounds on path powers (Table 1) |
| `sample20.py` | Chapter 4: every number of the twenty-flight case study |
| `appendix_a.py` | The first code listing of Appendix A, exactly as printed in the paper |
| `prepare_data.py` | Builds `data/hsia2022_departures.csv` from the original dataset |
| `data_summary.py` | Section 5.1: size of the data and its delay statistics |
| `rerun.py` | Chapter 5: the main full-year study (planning rules, exact optima, spectral bounds) |
| `rerun2.py` | Chapter 5: LE-risk, bounds per bank, week-block bootstrap, random rule with buffers |
| `rerun_extra.py` | Chapter 5: buffers, robustness check, largest guaranteed gap |
| `replay.py` | Chapter 5: recovery replay with gate changes or waiting |
| `idle_bruteforce.py` | Chapter 5: exhaustive check of Corollary 5.5 on small instances |
| `data/hsia2022_departures.csv` | The 2022 departures used in Chapter 5 |
| `results/` | The output of every script, for comparison |

The second listing of Appendix A (`omega`, `sweep`, `clashes`, `exact_plan`) is a shortened form of the functions `omega`, `sweep`, `clashes` and `assign` in `rerun.py`.

## Data

`data/hsia2022_departures.csv` holds 31,567 departures from HSIA on the 365 days of 2022 (52 to 116 a day; 20,883 international and 10,684 domestic). It is made from the public dataset

> Chowdhury, F., Mahmud, S. Z., Mashruk, S. M., Basunia, A. T., Hasib, K. M., & Alam, M. S. (2025). *Hazrat Shajalal International Airport Flight Delay Prediction Dataset-2022* (Version 1) [Data set]. Mendeley Data. https://doi.org/10.17632/5vm229zszk.1

which was released with the study of Chowdhury et al., *Case Studies on Transport Policy* 23 (2026) 101663, https://doi.org/10.1016/j.cstp.2025.101663. Please cite the dataset if you use this file.

| Column | Meaning |
|---|---|
| `kind` | always `dep` (the dataset has departures only) |
| `date` | date of the scheduled departure |
| `sched`, `actual` | scheduled and actual departure, local time (HH:MM) |
| `iata` | destination airport |
| `flight`, `airline` | flight number and airline code |
| `type` | `International` or `Domestic` |
| `delay` | delay in minutes as given in the dataset |
| `shift` | actual minus scheduled departure in minutes, from the full dates and times; the scripts use this column |

To rebuild the file, download the CSV file of the dataset from Mendeley Data and run

```
python prepare_data.py <dataset file>.csv data/hsia2022_departures.csv
```

This gives the same file. It computes each delay from the full dates, so a departure after midnight is not mistaken for an early one, files each departure under the date of its scheduled time and drops 9 exact duplicates.

Two assumptions of the study should be kept in mind. The dataset has no arrivals and no gate numbers, and each departure is assumed to occupy its gate for τ = 60 minutes before it leaves (Definition 5.1); Table 18 repeats the study for τ from 30 to 120 minutes.

## How to run

Run the commands from the repository folder.

```
python pathpowers.py
python sample20.py
python appendix_a.py
python data_summary.py data/hsia2022_departures.csv
python rerun.py data/hsia2022_departures.csv
python rerun2.py data/hsia2022_departures.csv main
python rerun2.py data/hsia2022_departures.csv bufrand
python rerun_extra.py data/hsia2022_departures.csv buffer
python rerun_extra.py data/hsia2022_departures.csv robust
python rerun_extra.py data/hsia2022_departures.csv maxgap
python replay.py data/hsia2022_departures.csv
python idle_bruteforce.py
```

Each command takes from a few seconds to about two minutes. `rerun.py` writes the daily results to `results_daily.csv`; `rerun2.py ... main` reads that file, so run `rerun.py` first, and writes `results_daily_extra.csv`. All random choices use fixed seeds, so the output should match the files in `results/`, which have the same names as the scripts.

## Which script gives which result

| In the paper | Script | Output in `results/` |
|---|---|---|
| Table 1 (path powers) | `pathpowers.py` | `pathpowers.txt` |
| Chapter 4: Tables 3, 4 and 6 to 12, and the eigenvalues and bounds of Section 4.2 | `sample20.py` | `sample20.txt` |
| Appendix A, first listing | `appendix_a.py` | `appendix_a.txt` |
| Section 5.1: number of departures, duplicates | `prepare_data.py` | (prints one line) |
| Section 5.1: departures per day, delay statistics | `data_summary.py` | `data_summary.txt` |
| Table 15: gates per day, rows on Wilf's bound | `rerun.py` | `rerun.txt` |
| Table 15: rows on the Hoffman and Ando–Lin bounds, banks per day | `rerun2.py ... main` | `rerun2_main.txt` |
| Corollary 5.5: exhaustive check on small instances (Section 5.4) | `idle_bruteforce.py` | `idle_bruteforce.txt` |
| Sections 5.5 and 5.6, Table 16 (all rows except LE-risk) | `rerun.py` | `rerun.txt`, `results_daily.csv` |
| Table 16, LE-risk row; the week-block bootstrap intervals of Section 5.6 | `rerun2.py ... main` | `rerun2_main.txt`, `results_daily_extra.csv` |
| Table 17 and Figure 16: gates, extra gates, LE-first, LE-idle | `rerun_extra.py ... buffer` | `rerun_extra_buffer.txt` |
| Table 17 and Figure 16: Random column | `rerun2.py ... bufrand` | `rerun2_bufrand.txt` |
| Section 5.7, "Is there a stronger guarantee?" | `rerun_extra.py ... maxgap` | `rerun_extra_maxgap.txt` |
| Table 18 (robustness check) | `rerun_extra.py ... robust` | `rerun_extra_robust.txt` |
| Section 5.8, Table 19 (replay) | `replay.py` | `replay.txt` |

The "vs Random" and "vs first" columns of Table 18 are 1 − LE-idle/Random and 1 − LE-idle/LE-first, computed from the columns printed by the script.

### Names of the planning rules in the code

| In the code | In the paper |
|---|---|
| `first` | LE-first (textbook left-edge: lowest-numbered free gate) |
| `idle` | LE-idle (free gate idle longest, all gates open from the start) |
| `lazy` | LE-idle, gates opened when needed |
| `random` | Random free gate (mean of 20 runs) |
| `risk2` (in `rerun2.py`) | LE-risk |
| `optP` | Exact optimum, pooled delays |
| `optA` | Exact optimum, airline delays |
| `hind` | Hindsight optimum (delays known) |

`rerun.py` also reports `risk`, an earlier form of LE-risk that looks only at the delay of the previous flight on the gate. The paper uses `risk2`, which looks at the difference of the two delays.

## How to cite

Chowdhury, M. A. S. (2026). *A Unified Spectral Graph Coloring Framework for Static and Dynamic Resource Allocation*. MTH 490 project paper, Department of Mathematics, University of Dhaka. Code and data: https://github.com/AbdullahShadidC/hsia-gate-coloring
