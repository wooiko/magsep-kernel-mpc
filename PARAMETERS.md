# Process parameters: validation

Object: finishing stage of wet low-intensity magnetic separation of magnetite
ore, two PBM 90/250 drum separators in parallel. Values are in
[`parameters.toml`](src/magsep/data/parameters.toml). Calculated figures are
printed by `uv run python -m magsep.validation`.

Statuses: **source**, **calculation**, **assumption** (range for the sensitivity
analysis), **replaced** (the starting candidate was rejected). `design` marks a
choice of this study.

## Register

| Parameter | Candidate | Value | Range | Status | Basis |
|---|---|---|---|---|---|
| Separators in parallel | 1 | 2 | – | replaced | One drum would get 208 t/h of solids; rated 100–160 t/h [1] |
| Rated solids per drum, t/h | – | 160 | 100–160 | source | [1], feed 0–6 mm; finer feed lowers it |
| Feed grade, % Fe | – | 57 | 56–58 | source | [3] |
| Induction B, T | 0.13 | 0.154 | 0.08–0.18 | replaced | 0.148 and 0.160 T on the drum surface [2]; units for 0.03–0.3 T can be ordered [2] |
| Pulp density ρ, kg/m³ | 1400 (1200–1600) | 1400 | 1240–1530 | replaced | 25–45 % solids for a counter-current tank [4] |
| Pulp flow Q, m³/h | 400 | 400 | 200–600 | calculation | 104 t/h and 80 m³/h/m per drum: within [1] and below the limits of [4] |
| Concentrate grade, % Fe | 60–72 | 66 | 60–70 | replaced | 68.7 [3]; 69.5 after flotation [5]; pure magnetite is 72.4 |
| Lowest acceptable grade, % Fe | 65 | 65 | – | design | Requirement of this study; soft limit of the controllers |
| Fe recovery, % | 55–95 | 80 | 55–96 | assumption | 79.4 for a circuit [3], 92–96 for one stage [6]; no source below 74 |
| Dead time, s | 120–180 | 120 | 60–180 | assumption | Analyser with one to three streams [7] |
| Time constant, s | 480 (300–600) | 120 | 30–480 | replaced | Bath < 90 s by calculation, sump 15–120 s [8] |
| Grade noise σ, % Fe | 1.5 | 1.5 | 0.7–2.6 | source | 1–4 % relative [7] |
| Recovery noise σ, % | 2.0 | 4.2 | 0.5–7.4 | replaced | Propagation of assay errors |
| Noise correlation | 0 | −0.55 | −0.6–0 | replaced | Same propagation |
| Move limit of B, T | 0.005 | 0 | – | replaced | Permanent magnets |
| Move limit of ρ, kg/m³ | 20 | 20 | 10–40 | assumption | No source found |
| Move limit of Q, m³/h | 50 | 50 | 25–100 | assumption | No source found |
| Grade loss from magnet wear, per 1000 steps | 0.1–0.3 % | 0 | – | replaced | 53–158 % a year; ferrite loses about 0.02 % per decade of time [9] |
| Grade drift over a run, % Fe | 3–5 | 4 | 3–5 | assumption | No source found |
| Recovery drift over a run, % | 5–8 | 6.5 | 5–8 | assumption | No source found |
| Outliers, share of samples | 0.21 | 0.05 | 0.01–0.21 | assumption | No source found |
| Outlier σ, in noise σ | 3–6 | 4.5 | 3–6 | assumption | No source found |
| Stuck sensor, steps | 3–10 | 6 | 3–16 | assumption | No source found |

## Static characteristics

    grade    = gmin + (gmax − gmin) / (1 + exp(k (B − B0))) − c1 (ρ − ρopt)² − c3 (Q − Qnom)
    recovery = rmax · (1 + g (ρ − ρnom)) · (1 − exp(−Qs / Q)) · (1 − exp(−c2 B))

| Coefficient | Value | Range | Status | Basis |
|---|---|---|---|---|
| gmin, % Fe | 60 | 58–62 | assumption | Above the feed grade |
| gmax, % Fe | 69.5 | 68.5–70 | assumption | [3], [5] |
| k, 1/T | 20 | 4–40 | assumption | Low end is the slope of [6] |
| B0, T | 0.181 | – | calculation | Solved for 66 % Fe at the operating point |
| ρopt, kg/m³ | 1400 | 1250–1450 | assumption | 1250–1300 reported for a different separator [3] |
| c1, % Fe/(kg/m³)² | 1.8e-4 | 0.5e-4–4e-4 | assumption | About 3 % Fe at the edge of the ρ range |
| c3, % Fe/(m³/h) | −0.005 | −0.01–0.01 | assumption | Sign from [10], size unknown |
| rmax, % | 96 | – | source | [6] |
| c2, 1/T | 31 | – | calculation | Two points of [6] |
| Qs, m³/h | 734 | – | calculation | Form after [11], solved for 80 % recovery |
| g, 1/(kg/m³) | 2e-4 | −5e-4–5e-4 | assumption | [10] and [6] disagree on the sign |

Ore types: only the ordering is kept. All three sets are assumptions. The ranges of
M and Q end at the MX value or before it, so the ordering holds across them.

| Ore | gmax | k | B0 | ρopt |
|---|---|---|---|---|
| M | 70 (69.5–70) | 24 (20–40) | 0.18 (0.17–0.181) | 1350 (1250–1400) |
| MX | 69.5 | 20 | 0.181 | 1400 |
| Q | 68.5 (67.5–69.5) | 16 (4–20) | 0.185 (0.181–0.2) | 1450 (1400–1500) |

## Supplementary variant

Only for amendment 1 of [`PROTOCOL.md`](PROTOCOL.md); values are in
[`magsep_supplement/parameters.toml`](src/magsep_supplement/parameters.toml).

| Parameter | Value | Range | Status | Basis |
|---|---|---|---|---|
| Interaction cx, % Fe/(kg/m³ · m³/h) | 1e-4 | −1e-4–1e-4 | assumption | No source found |
| Part of the dead time that does not depend on the flow, s | 60 | 60–120 | assumption | One stream of the analyser [7] |

- **Size of cx.** At the corner of the input ranges (1530 kg/m³, 600 m³/h) it costs 2.6 % Fe,
  about as much as c1 costs at the edge of the density range. A larger term would dominate the
  map without any evidence for it. [6] names an interaction of solids content with drum speed and
  with intensity, but kept the flow constant.
- **Sign of cx.** Positive: more solids on the drum carry more gangue into the concentrate. This is
  a mechanism, not a measurement.
- **Dead time.** That the time in a full line is its volume divided by the flow is a calculation.
  The split of 120 s into 60 s and 60 s is the assumption. Over 200–600 m³/h the total is
  180–100 s, within the range of the register.

## Rejected candidates

1. **Grade rising with induction.** The candidate S-curve rose with B, and so did
   recovery, so the two outputs did not conflict. Measurements show the opposite
   trend for grade: 50.2 % Fe at 0.12 T against 48.1 % at 0.34 T, 1.4 m/s [6]
   (at 1 m/s the trend is not monotonic); grade fell with induction in [12] and
   with a smaller gap in [10]. The S-shape is kept with the sign of k reversed.
   No source confirms the S-shape itself.
2. **One separator at 400 m³/h.** See the register. The load limit still matters
   with two: at Q = 600 and ρ = 1600 each drum would get 235 t/h. The box of input
   ranges is therefore wider than the rated load. The model reports the load; see
   [`MODEL.md`](MODEL.md).
3. **Time constant of 300–600 s from the bath.** The lower half of the whole
   machine envelope, less the drum, holds at most 5.0 m³. At 200 m³/h per drum
   that is 90 s. A longer constant needs other equipment, such as sumps. The range
   goes up to 480 s so that the sensitivity analysis covers the candidate.
4. **Independent noises.** Recovery is not measured; it is calculated from the
   feed, concentrate and tailings assays. For a feed of 57 % Fe and an assay
   error of 2.3 % relative its noise is 4.2 %. A candidate of 2.0 % would need
   assays of about 1.1 % relative, or a poorer feed.
5. **Magnet wear and moves of B.** GOST [1] provides for turning the magnet system,
   which changes the position of the field, not its strength. Slow drift is still
   simulated, as a change of ore.

## Conditions and gaps

- The dead time assumes an analyser with few streams. A 12-stream analyser has a
  cycle of 12–16 min [7], longer than the control step and the 10-step horizon.
- At ρ = ρopt the grade does not respond to small changes of ρ, so near that point
  Q does most of the work.
- The recovery noise is constant in the model, but the same error propagation gives
  6.2 % at 70 % recovery and 2.1 % at 90 %.
- Drift of ±3–5 % Fe and ±5–8 % recovery over 480 steps has no source and stays an
  assumption.
- Capacities in [4] are for a 1.2 m drum; the drum here is 0.9 m.
- [6], [10] and [12] used other ores: a low-grade ore and cyanidation tailings.
  They support directions, not sizes, of the effects.
- Web sources were read through an automated page extractor, [11] as an abstract
  only. GOST table 1 was read from the scan.

## Sources

1. GOST 10512-93, Magnetic and electromagnetic separators, table 1 and clause 2.3.
2. Rudgormash, [PBM-90/250 data](https://www.rudgormash.ru/?mcat=1353&rec=84447545).
3. N. G. Sinelnikova, 2009, [thesis abstract](https://earthpapers.net/povyshenie-effektivnosti-obogascheniya-magnetitovyh-kvartsitov-na-osnove-primeneniya-separatorov-s-kombinirovannoy-amplit) on magnetite quartzite separation.
4. Metso, [Wet low intensity magnetic separators](https://www.metso.com/globalassets/saleshub/documents---episerver/lims_iron_ore_brochure-en.pdf).
5. Sizykh, Poperechnikova, Nagaeva, [Eurasian Mining 2015, no. 1](https://rudmet.net/media/articles/Article_EM_01_15_pp.35-37.pdf).
6. Seyfi, Pourghahramani, IJMGE 59-2, 2025, [10.22059/IJMGE.2025.395655.595259](https://ijmge.ut.ac.ir/article_102438_bc6acb300285149686b24403a3a3fc73.pdf).
7. Metso, [Courier 5X/6X SL](https://www.metso.com/globalassets/portfolio/brochure-courier-5x-6x-sl-online-analyzers-4924-11-23-en-mng.pdf).
8. Metso, [Slurry pump handbook](https://www.metso.com/globalassets/insights/ebooks/handbook---slurry-pump-handbook-4900-06-23-en-mng.pdf).
9. Glass et al., [Stability tests of permanent magnets built with strontium ferrite](https://proceedings.jacow.org/pac97/papers/pdf/2P013.PDF), PAC 1997.
10. Chen, Jiang, Xian, Chen, [Separations 2024, 11, 120](https://doi.org/10.3390/separations11040120).
11. Rayner, Napier-Munn, Int. J. Miner. Process. 69, 2003, [10.1016/S0301-7516(02)00122-9](https://www.sciencedirect.com/science/article/abs/pii/S0301751602001229).
12. Jiang et al., [Minerals 2022, 12, 524](https://doi.org/10.3390/min12050524).
