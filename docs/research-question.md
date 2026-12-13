# Research Question

## Central Research Question

How does incorporating governing physical equations into neural network training influence a model's ability to learn and generalise physical systems compared with conventional data-driven neural networks?

## Motivation

Artificial Neural Networks can approximate complex relationships through training on data. However, when modelling physical systems, the available data may be limited, noisy or insufficient to fully represent the underlying behaviour.

Physics-Informed Neural Networks introduce mathematical and physical constraints into the learning process by incorporating governing differential equations into the model's loss function.

This research explores whether and under what conditions incorporating physical knowledge changes the learning behaviour and performance of neural networks.

## Research Subquestions

1. How effectively can conventional ANNs approximate the behaviour of a known physical system using training data?
2. How does incorporating governing differential equations affect the training process of a PINN?
3. How do the two approaches compare in terms of prediction accuracy and physical consistency?
4. How does the availability or quality of training data influence their performance?
5. What computational trade-offs and limitations arise from physics-informed training?

## Initial Experimental Scope

The initial investigation will use the simple harmonic oscillator as a case study.

The governing equation is:

\[
\frac{d^2x}{dt^2}+\omega^2x=0
\]

This system provides a mathematically defined physical process against which neural network predictions can be evaluated.

## Scope and Limitations

The initial investigation focuses on a relatively simple physical system to establish and evaluate the experimental framework.

Conclusions from this case study will be limited to the conditions and experiments actually investigated. They will not automatically be generalised to more complex physical systems.

## Research Approach

The investigation will involve theoretical study, computational implementation and comparative experimentation.

The research question and experimental scope may be refined as the literature review and initial experiments develop.
