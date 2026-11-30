# Neural modeling of global soil water dynamics with physical consistency

## Abstract

Developing data-driven Earth system models (ESMs) requires stable and physically consistent representations of land processes. Here we develop a physics-guided deep-learning framework (PGDL) that combines the governing structure of soil water dynamics with neural representations of unresolved water and energy fluxes. The framework enables efficient global training and transfers across hydroclimatic regimes and land surface models. Across three widely used land models, PGDL achieves one-step accuracy comparable to four purely data-driven baselines while reducing errors by 69–84% during extended autoregressive rollouts. PGDL also preserves physically consistent relationships between water and energy fluxes and soil moisture storage, whereas purely data-driven models develop biased and sometimes unrealistic relationships. These process-level differences lead to more realistic soil moisture memory and substantially improved drought representation. Retaining essential physical dynamics, rather than resolving the full governing equations, therefore provides an efficient and stable pathway for integrating land processes into future hybrid Earth system models.



**PGDL combines a learned representation of unresolved water and energy processes with a physical state transition for soil moisture.** In the manuscript, it matches the short-term accuracy of purely data-driven models while producing more physically consistent and stable global land-surface simulations.

<p align="center">
  <img src="assets/fig2_rollout.png" alt="Thirty-day soil-moisture and surface-flux prediction: PGDL remains more stable than the data-driven baseline as lead time increases" width="920">
</p>
<p align="center"><sub>Thirty-day autoregressive prediction against the Noah reference simulation · Manuscript Figure 2</sub></p>

## Main findings

- A physics-guided deep learning framework integrates essential soil water dynamics with neural representations of water and energy fluxes
- Physical guidance reduces prediction errors by 69–84% during extended autoregressive simulations of global land surface processes
- Physics-guided modelling better preserves soil moisture memory and improves the representation of drought development and recovery 


## Explore the repository

[Model code](model/) · [Figure notebooks](figures/notebooks/) · [Figure data](data/)
