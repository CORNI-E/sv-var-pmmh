# VaR sous volatilité stochastique par PMMH adaptatif

Projet du cours *Hidden Markov models and Sequential Monte Carlo methods* (N. Chopin, ENSAE, IP Paris).

Reproduction de : Yang, Chatpatanasiri & Sattayatham (2017), *Value at risk estimation under stochastic volatility
models using adaptive PMCMC methods*, Communications in Statistics – Simulation and Computation 46(9),
DOI [10.1080/03610918.2016.1235188](https://doi.org/10.1080/03610918.2016.1235188).

Samatar Aberkane, Edgar Cornillet, Paul-Jean Girault, Margarita Sakoyan.

**Livrables :** slides dans [`slides/`](slides/) (`presentation.pdf` en français, `presentation_en.pdf` en anglais),
notebook récapitulatif [`notebooks/resultats.ipynb`](notebooks/resultats.ipynb).

## Modèle

$$y_t = \mu_t + \varepsilon_t e^{h_t/2} + J_t\Delta_t,\qquad
h_{t+1} = \theta + \varphi(h_t-\theta) + \sigma_\eta\big(\rho\,\varepsilon_t + \sqrt{1-\rho^2}\,\xi_t\big),\qquad
\mu_{t+1} = \alpha + \beta(\mu_t-\alpha) + \sigma_\zeta\zeta_t$$

avec $J_t \sim \mathcal B(\lambda)$, $\Delta_t \sim \mathcal N(0,\sigma_J^2)$ et $\varepsilon_t, \xi_t, \zeta_t$ i.i.d. $\mathcal N(0,1)$.
Paramètres, dans l'ordre de l'article : $(\lambda, \sigma_J, \theta, \varphi, \sigma_\eta, \rho, \alpha, \beta, \sigma_\zeta)$.

## Démarche

1. **Filtre particulaire** (bootstrap, sauts intégrés analytiquement) : volatilité filtrée et estimateur sans biais $\hat L(\Theta)$
   de la vraisemblance. Validé contre Kalman (cas linéaire), contre `particles` et par le PIT.
2. **PMMH non adaptatif** : marche aléatoire sur $\mathbb R^9$ (reparamétrisation), priors de la section 4 de l'article.
   Validé sur un modèle linéaire gaussien où Kalman donne la postérieure exacte ; $N$ choisi pour que l'écart-type de $\log\hat L$ soit entre 1 et 1,5.
3. **PMMH adaptatif** (éq. 3.14) : covariance de la proposition apprise au fil de la chaîne.
4. **VaR à un jour** : quantile de la prédictive, moyennée sur les tirages a posteriori ; comparaison au GARCH(1,1)
   (normal et Student), tests de Kupiec et de Christoffersen.

Données : S&P 500, 100 × log-rendements, du 21/07/2005 au 31/12/2014 (2378 rendements).

## Résultats principaux

| | Résultat |
|---|---|
| Filtre | Validé ; λ et σ_J sont presque plats dans la vraisemblance. |
| PMMH | Postérieure exacte retrouvée sur le modèle linéaire gaussien. Sur données simulées, σ_J n'est pas identifié (4 petits sauts) : 0,18 avec le prior de l'article, 0,69 avec un prior vague, pour une vraie valeur de 2. |
| Adaptatif | Sur le S&P 500, à budget égal, ESS multiplié par 1,2 à 5,8 (par 5 à 6 pour λ) ; aucun run piégé dans le mode « sauts rares » (1 run sur 5 par prior en non adaptatif). |
| Données réelles | Volatilité persistante (φ ≈ 0,98), levier fort (ρ ≈ −0,85). |
| VaR | Calibrée sur données simulées. Sur le S&P 500 dans l'échantillon, aucune méthode ne passe Kupiec (SV : 1,9 % d'exceptions à 1 %). Hors échantillon 2012-2014, le SV passe, à égalité avec le GARCH Student. Cause identifiée : queue gauche plus lourde que celle du modèle (asymétrie des PIT ≈ −0,3). |

Bilan : le gain de la proposition adaptative est reproduit ; la supériorité de la VaR du modèle SV sur le GARCH ne l'est pas.

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
pytest
```

En cas d'échec de `requirements.txt` (versions figées, Python 3.14), utiliser `pip install -e ".[dev]"`.

## Reproduction

Commandes à lancer depuis la racine. Les runs PMMH sur données réelles sont longs (20 à 30 min par run) ; leurs sorties
`.pkl` sont fournies dans [`runs/`](runs/) :

```bash
unzip -o runs/pmmh_runs_SP500.zip -d src/svvar/inference/results/
unzip -o runs/pmmh_runs_SP500_adaptive.zip -d src/svvar/inference/results/
```

| Figures | Commande | Prérequis |
|---|---|---|
| `E1`-`E5` (filtre) | `python src/svvar/model/experiments/phase1.py` | aucun |
| `A_real_SP500_volatility` | `python src/svvar/model/experiments/a_real_volatility.py --series SP500` | `svjl_real/` |
| `b1`-`b5` (validation PMMH) | `python src/svvar/inference/experiments/b_lgss_validation.py` puis `b_lgss_figures.py` | aucun |
| `b6`-`b8` (simulé) | `python src/svvar/inference/experiments/b_svjl_simulated.py --runs 10 --N 500` puis `b_svjl_figures.py` | aucun |
| `b9`-`b11` (S&P 500) | `python src/svvar/inference/experiments/b_svjl_real.py --series SP500 --runs 5 --N 500 --pilot 1000 --iter 5000 --mode src/svvar/inference/results/sp500_pilot.pkl` puis `b_svjl_real_figures.py --series SP500 --burn 1000` | `sp500_pilot.pkl` |
| `b12`, `b13` (adaptatif, S&P 500) | même commande avec `--adaptive`, puis `b_svjl_real_adaptive_figures.py --series SP500` | `sp500_pilot.pkl` |
| `c1`, `c2` | `python src/svvar/inference/experiments/c_adaptive_gaussian9d.py` | aucun |
| `c3` (adaptatif, simulé) | `python src/svvar/inference/experiments/c_svjl_simulated.py --runs 10 --N 500` puis `c_svjl_figures.py` | aucun |
| `d1`-`d3` (VaR, S&P 500) | `python src/svvar/risk/experiments/d_var_sp500.py` | `svjl_real/` |
| `d4` (VaR, simulé) | `python src/svvar/risk/experiments/d_var_simulated.py` | `b_svjl_simulated.py --priors vague --runs 5` |
| `d5` (hors échantillon 2012-2014) | `python src/svvar/risk/experiments/d_var_sp500_oos.py --train 1624` | `b_svjl_real.py --train 1624` |
| `d6` (tableau 2) | `python src/svvar/risk/experiments/d_var_table2.py` | `svjl_real/`, `svjl_real_adaptive/` |
| Backtests GARCH | `python scripts/run_garch_var.py` | aucun |

Les figures sont dans `src/svvar/*/figures/`, les tableaux dans `src/svvar/*/results/`.
Préfixer une commande par `FIG_LANG=en` produit les versions anglaises (`*_en.png`) utilisées par `presentation_en.tex`.

## Structure

```
src/svvar/model/       modèle, simulateur, filtre particulaire (svjl/)
src/svvar/inference/   priors, PMMH, proposition adaptative, diagnostics (IACT, ESS), modèle linéaire gaussien de validation
src/svvar/risk/        données, GARCH(1,1), VaR du modèle SV, tests de Kupiec et de Christoffersen
src/svvar/*/experiments/  scripts des expériences et des figures
tests/                 tests pytest
data/                  séries de prix en cache
runs/                  sorties des runs PMMH sur le S&P 500 (.pkl zippés)
slides/                présentation (Beamer)
notebooks/             récapitulatif des résultats
```

## Choix de modélisation

- Rendements en % : $y_t = 100\,(\log p_t - \log p_{t-1})$ ; σ_J est un écart-type.
- VaR = quantile d'ordre τ de la prédictive à un jour ; exception si $y_t < \mathrm{VaR}_t$. Poids du saut dans la VaR : λ.
- Deux priors sur σ_J² : celui de l'article, IG(2,5 ; 0,05), et un prior vague, IG(2 ; 1).
- L'article utilise T = 2114 (dates communes à trois indices) ; nous utilisons les 2378 rendements du S&P 500.
