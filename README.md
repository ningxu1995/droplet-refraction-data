# Confocal sizing of water-in-oil droplets: data and code

Data and code for the paper by Ning Xu and Yanbo Zhao on refraction laws for confocal sizing of water-in-oil droplets.

## Contents

| File | Content |
|---|---|
| `data/droplets.csv` | the 24 measurements of 23 droplets, one row each (ids 5 and 6 are the same droplet) |
| `data/model_runs_objectives.csv` | ray model at the settings of the four objectives |
| `data/model_runs_matched.csv` | ray model with index-matched immersion |
| `data/figdata.pkl` | image crops, radial profiles, outlines and model sections drawn in the figures (Python pickle of NumPy arrays) |
| `fig1.py` to `fig4.py`, `figS1.py` to `figS3.py` | one script per figure |
| `ray_model.py` | Monte Carlo ray model of the confocal image of a droplet |

## Use

    pip install -r requirements.txt
    python fig3.py            # writes fig3.png
    python ray_model.py       # check of two model cases, about 1 min
    python ray_model.py all   # recomputes all model runs

Each figure script has its adjustable parameters at the top. `ray_model.py` compiles a small C routine on first use and needs a C compiler.

## Columns of `data/droplets.csv`

| Column | Meaning |
|---|---|
| `id` | measurement number |
| `table_S5` | number of the measurement in Table S5 |
| `grp` | objective (10X, 20X, 40XWI, 100X) |
| `stack` | name of the raw image stack (40X-H2O-3D007 to 3D009 were recorded with the 100x objective) |
| `R_TD` | transmitted-light radius R_T (um) |
| `R_F` | fluorescence radius R_F (um) |
| `RF_over_RTD` | R_F / R_T |
| `sigF_RT` | edge width of the fluorescence profile / R_T |
| `H_over_2RTD` | apparent height / 2R_T, in stage coordinates |
| `H2R_resc` | apparent height / 2R_T after axial rescaling by n_o / n_i |
| `zeq_rel` | height of the widest plane as a fraction of the apparent height |
| `V_ratio` | apparent volume / true volume |
| `Pi` | pinhole parameter |
| `R_corr_over_RT` | R_F divided by the width law, over R_T |
| `V_corr_over_V` | apparent volume divided by the volume law with a flat-interface factor of 0.95, over the true volume |
| `m_width`, `n_oil_width` | index ratio and oil index from the inverted width law |

## Raw data

The raw image stacks are available from the corresponding author on request (ningxuoptics@gmail.com).

## License

Code: MIT. Data: CC BY 4.0.
