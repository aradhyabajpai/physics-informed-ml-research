# Physics-Informed Machine Learning Research

### Exploring the learning of physical systems through conventional Artificial Neural Networks and Physics-Informed Neural Networks.

![Status](https://img.shields.io/badge/Research-Learning%20%26%20Implementation-blue)

---

## Overview

This repository documents an ongoing research project investigating the application of Physics-Informed Neural Networks (PINNs) in learning physical systems, alongside a comparison with conventional Artificial Neural Networks (ANNs).

The central motivation is to explore how incorporating physical laws and mathematical constraints into neural network training influences their ability to model physical phenomena.

Rather than assuming that physics-informed approaches are inherently superior, this research aims to examine their respective capabilities, limitations and trade-offs through computational experiments.

## Research Question

How does incorporating governing physical equations into neural network training influence a model's ability to learn and generalise physical systems compared with conventional data-driven neural networks?

## Research Objectives

- Understand the mathematical and computational foundations of conventional ANNs and PINNs.
- Investigate how governing differential equations can be incorporated into neural network loss functions.
- Implement and compare conventional ANN and PINN approaches.
- Examine model accuracy, physical consistency and generalisation under different data conditions.
- Evaluate the limitations and computational trade-offs of physics-informed learning.

## Experimental Framework

The initial experimental case study focuses on the **simple harmonic oscillator**, governed by:

\[
\frac{d^2x}{dt^2}+\omega^2x=0
\]

The comparison will involve:

- **Conventional ANN:** Learning from supplied data.
- **PINN:** Learning through a combination of data-based and physics-based constraints.

## Evaluation Parameters

- Prediction accuracy
- Physics-based residuals
- Generalisation with limited or noisy data
- Training behaviour
- Computational requirements

## Repository Structure

| Directory | Purpose |
|---|---|
| `docs/` | Research questions, objectives and methodology |
| `theory/` | Mathematical and theoretical foundations |
| `experiments/` | Model implementations and experiments |
| `results/` | Experimental observations and visualisations |
| `references/` | Research papers and academic sources |

## Current Research Status

**Phase:** Learning and initial implementation

The project is currently focused on:

- Differential equations and mathematical modelling
- Neural network fundamentals
- PyTorch and automatic differentiation
- Foundations of physics-informed learning

Experimental findings and subsequent research milestones will be documented as the project progresses.

## Research Integrity

This project distinguishes between established literature, initial hypotheses and experimentally observed findings.

No comparative conclusions will be drawn without supporting experimental evidence.

## Tools and Technologies

- Python
- PyTorch
- NumPy
- Matplotlib

## Collaboration

This repository is open to future research collaboration. Contributions, discussions and suggestions are welcome.

---

*An evolving exploration of machine learning, computational physics and scientific computing.*
