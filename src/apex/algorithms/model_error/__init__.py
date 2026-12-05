"""Model error characterization (MEC).

- :mod:`.lstm`: the physics-guided LSTM well residual model's forward pass.
- :mod:`.pretraining`: its networks fitted to a prior ensemble (PyTorch, imported when called).
- :mod:`.kernel`: the Gaussian-RBF kernel residual model and its initialization.
"""

from apex.algorithms.model_error import kernel, lstm

__all__ = ["kernel", "lstm"]
