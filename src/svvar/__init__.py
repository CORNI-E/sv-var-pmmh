"""svvar : VaR sous volatilité stochastique avec sauts et levier, estimée par PMMH adaptatif.

Projet HMM & SMC (ENSAE), reproduction de Yang, Chatpatanasiri & Sattayatham (2017),
« Value at risk estimation under stochastic volatility models using adaptive PMCMC methods ».

Sous-packages :
- svvar.model     : simulateur et filtre particulaire .
- svvar.inference : PMMH, priors, diagnostics, proposition adaptative.
- svvar.risk      : données, VaR GARCH(1,1), test de Kupiec, quantile de mélange, VaR du modèle SV.
"""
