# DEEP Equilibrium Propagation

This project implements Equilibrium Propagation (EP) for complete directed neural networks.

## Project topic

The project studies a biologically plausible alternative to backpropagation. It extends the equilibrium-propagation method for arbitrary network architectures.

The implementation includes:

- A DEEP neuronal dynamics model.
- A learning rule for arbitrary directed network architectures.
- L1 regularization.
- A sparsity-inducing method that removes weak connections.
- A dynamical-system analysis based on Lyapunov theory.
- Comparisons with asymmetric equilibrium-propagation models.

## Notebooks

- `logical_operations_DEEP.ipynb` - Implements the DEEP model for logical operations.
- `logical_operations_DEEP_oh.ipynb` - Implements DEEP with one-hot output encoding.
- `logical_operations_EP_asym.ipynb` - Implements the asymmetric EP baseline.

## Report results

The saved notebook outputs show the following logical-operation results:

- The one-hot DEEP notebook predicts `[0, 1, 1, 0]`.
- It gives zero mean squared error and zero classification error for the free and weak-clamped phases in the saved run.
- The asymmetric EP notebook gives `[0, 1, 1, 0]` in its weak-clamped phase.
- It gives 0.001 mean squared error and zero classification error in that weak-clamped phase.
- The standard DEEP notebook output contains invalid `NaN` values in one saved run and 100% classification error. A later saved prediction is `[0, 1, 1, 0]`.

These outputs show that results vary by implementation and configuration. The one-hot DEEP and weak-clamped asymmetric EP runs give the clearest successful saved results.

The notebooks also provide Gershgorin stability checks for weight matrices. The saved outputs show that stability is not guaranteed in every configuration.

## Main functions

- `train` - Trains one or more models.
- `test_predcitions` - Predicts outputs for a batch of inputs.
- `constrain_weights` - Enforces the selected network architecture.
- `hard_sigmoid` - Limits neuron states to a bounded range.
- `weigths_init` - Initializes synaptic weights.
- `states_init` - Initializes neuron states.
- `avg_neq` - Calculates classification error.

## Training parameters

The notebooks expose parameters for:

- Hidden neuron count.
- Epoch count.
- First-phase and second-phase relaxation iterations.
- State and weight learning steps.
- Clamping factor.
- STDP parameters.
- L1 regularization strength.
- Weight-removal threshold.
- Sparsification temperature.

## Requirements

The original repository uses Python 3.6.5 and Jupyter notebooks. It uses NumPy, Matplotlib and NetworkX.

Use a virtual environment and the original scientific Python dependencies. Model `.save` files are generated at run time and are not included in this cleaned copy.
