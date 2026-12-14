"""The physics-guided LSTM well residual model of model error characterization.

Ported from PET-fork
-----------------------
PET module : Examples/.../Brugge/ml_model_error.py (``LSTMWellModel.forward``,
             ``get_nn_params``, ``assign_nn_params``) and simulator/eclipse.py
             (``add_me_residual``), the checkout's working copy
PET commit : 1348861b08314b8b3f3e1ccf886c7c095273e202 (not public)
Reference  : Luo, X. (2026). Dealing with model errors in ensemble-based history
             matching through a LSTM-based network. SPE Europe Subsurface Conference,
             SPE-231898-MS, https://doi.org/10.2118/231898-MS; Hochreiter, S. &
             Schmidhuber, J. (1997). Long short-term memory. Neural Computation, 9(8),
             1735-1780.
Differences: NumPy instead of torch, forward only (history matching updates the
             parameters through the smoother, never by training); the same parameter
             layout and float32 arithmetic (PET-fork forms u (2 (s - 0.5)) from 0-d
             tensors before rounding to float32, a difference of at most ~1 ulp).

For one well with ``I`` input features, ``O`` outputs and ``L`` report times, the network is
one LSTM layer of hidden size ``H`` with ``c_0 = h_0 = 0`` (the gates as in Hochreiter &
Schmidhuber 1997, torch's form; the method, Luo 2026)::

    i_t = sigma(W_i x_t + b_ii + U_i h_{t-1} + b_hi)      (input gate)
    f_t = sigma(W_f x_t + b_if + U_f h_{t-1} + b_hf)      (forget gate)
    g_t = tanh (W_g x_t + b_ig + U_g h_{t-1} + b_hg)      (internal cell)
    o_t = sigma(W_o x_t + b_io + U_o h_{t-1} + b_ho)      (output gate)
    c_t = f_t * c_{t-1} + i_t * g_t,   h_t = o_t * tanh(c_t)

followed, at each report time, by a fully connected layer of its own and the "Scale"
function: ``r_t = u * (2 sigma(F_t h_t + e_t) - 1)``, zero where the well is shut.

The parameter vector ``theta`` is torch's ``named_parameters`` order: ``weight_ih`` (4H, I)
with the gates stacked (i, f, g, o), ``weight_hh`` (4H, H), ``bias_ih`` (4H), ``bias_hh``
(4H), then ``fc_t.weight`` (O, H) and ``fc_t.bias`` (O) for t = 0..L-1, each flattened in
row-major (C) order.

With ``cell = "gru"`` (the MEC revision's baseline, comment C6) the recurrent layer is a GRU
(Cho et al. 2014, torch's ``nn.GRU`` form) with ``h_0 = 0``::

    r_t = sigma(W_r x_t + b_ir + U_r h_{t-1} + b_hr)      (reset gate)
    z_t = sigma(W_z x_t + b_iz + U_z h_{t-1} + b_hz)      (update gate)
    n_t = tanh (W_n x_t + b_in + r_t * (U_n h_{t-1} + b_hn))
    h_t = (1 - z_t) * n_t + z_t * h_{t-1}

with ``weight_ih`` (3H, I), ``weight_hh`` (3H, H), ``bias_ih`` (3H), ``bias_hh`` (3H) stacked
(r, z, n), and the same output layers: ``3H(I + H) + 6H + L(OH + O)`` parameters. Checked
against torch's ``nn.GRU`` (``tests/data/reference/mec_gru_forward.npz``).

With ``shared_head = True`` (``architecture = "shared"``) the network
has one output layer for every report time, ``fc.weight`` (O, H) and ``fc.bias`` (O) after the
recurrent layer: ``G H (I + H) + 2 G H + O H + O`` parameters whatever ``L``, so one network
can serve several wells' sequences. :func:`latent_residuals` is the same "Scale" function on
latents given directly (``architecture = "independent"`` and ``"constant"``), no network.

Cho, K., van Merriënboer, B., Gulcehre, C., Bahdanau, D., Bougares, F., Schwenk, H. &
Bengio, Y. (2014). Learning phrase representations using RNN encoder-decoder for statistical
machine translation. EMNLP 2014, 1724-1734.
"""

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

__all__ = ["Cell", "WellNetwork", "latent_residuals", "well_residuals"]

#: The recurrent layer: ``"lstm"`` (the PG-LSTM) or ``"gru"``.
Cell = Literal["lstm", "gru"]
#: Gates per cell: the rows of ``weight_ih`` are ``gates * H``.
_GATES = {"lstm": 4, "gru": 3}


@dataclass(frozen=True, slots=True)
class WellNetwork:
    """The shape of one well's PG-LSTM network.

    Attributes
    ----------
    input_size
        Features per report time, ``I``.
    hidden_size
        LSTM hidden size, ``H``.
    output_size
        Output data types, ``O``.
    n_steps
        Report times, ``L``.
    cell
        The recurrent layer, ``"lstm"`` (default) or ``"gru"``.
    shared_head
        One output layer for every report time (``fc``) rather than one per time
        (``fc_t``), ``n_steps`` then only checks the sequences.
    """

    input_size: int
    hidden_size: int
    output_size: int
    n_steps: int
    cell: Cell = "lstm"
    shared_head: bool = False

    def __post_init__(self) -> None:
        """Validate the sizes and the cell."""
        for name in ("input_size", "hidden_size", "output_size", "n_steps"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive, got {getattr(self, name)}")
        if self.cell not in _GATES:
            raise ValueError(f"cell must be 'lstm' or 'gru', got {self.cell!r}")

    @property
    def recurrent_params(self) -> int:
        """Parameters of the recurrent layer: ``G H (I + H) + 2 G H``, ``G`` its gates."""
        g, h = _GATES[self.cell], self.hidden_size
        return g * h * (self.input_size + h) + 2 * g * h

    @property
    def n_params(self) -> int:
        """Number of parameters: the recurrent layer's plus ``L(OH + O)`` (``OH + O`` shared)."""
        h, o = self.hidden_size, self.output_size
        return self.recurrent_params + self.n_heads * (o * h + o)

    @property
    def n_heads(self) -> int:
        """Output layers: one per report time, or one shared by all (``shared_head``)."""
        return 1 if self.shared_head else self.n_steps

    def head(self, t: int) -> str:
        """Return the name of report time ``t``'s output layer, ``fc_t`` or the shared ``fc``."""
        return "fc" if self.shared_head else f"fc_{t}"

    def unpack(self, theta: NDArray[np.floating]) -> dict[str, NDArray[np.float32]]:
        """Split ``theta`` ``(n_params,)`` into the named float32 arrays (torch's layout)."""
        theta = np.asarray(theta)
        if theta.shape != (self.n_params,):
            raise ValueError(f"theta must be ({self.n_params},), got {theta.shape}")
        # torch copies the float64 vector into float32 parameters (load_state_dict).
        flat = theta.astype(np.float32)
        h, i, o = self.hidden_size, self.input_size, self.output_size
        g = _GATES[self.cell]
        shapes = [
            ("weight_ih", (g * h, i)),
            ("weight_hh", (g * h, h)),
            ("bias_ih", (g * h,)),
            ("bias_hh", (g * h,)),
        ]
        for t in range(self.n_heads):
            shapes += [(f"{self.head(t)}.weight", (o, h)), (f"{self.head(t)}.bias", (o,))]
        arrays: dict[str, NDArray[np.float32]] = {}
        start = 0
        for name, shape in shapes:
            size = int(np.prod(shape))
            arrays[name] = flat[start : start + size].reshape(shape)
            start += size
        return arrays


def _sigmoid(x: NDArray[np.float32]) -> NDArray[np.float32]:
    # Split by sign so that exp never overflows (float32 overflows past ~88).
    out = np.empty_like(x)
    positive = x >= 0
    out[positive] = 1 / (1 + np.exp(-x[positive]))
    z = np.exp(x[~positive])
    out[~positive] = z / (1 + z)
    return out


def well_residuals(
    network: WellNetwork,
    features: NDArray[np.floating],
    theta: NDArray[np.floating],
    scale: NDArray[np.floating],
    open_mask: NDArray[np.bool_],
) -> NDArray[np.float64]:
    """Return one well's residuals for an ensemble of feature sequences and parameters.

    Parameters
    ----------
    network
        The network's shape.
    features
        Input features, ``(L, I, n)``: report time, feature, member.
    theta
        Parameters, ``(n_params, n)``.
    scale
        ``u`` per output, ``(O,)``: the residual lies in ``(-u, u)``.
    open_mask
        Whether each output counts at each report time, ``(L, O)``; ``False`` gives 0.

    Returns
    -------
    NDArray
        The residuals ``r``, ``(L, O, n)``, float64 values of float32 arithmetic.
    """
    n_steps, n_in = network.n_steps, network.input_size
    features = np.asarray(features)
    theta = np.asarray(theta)
    if features.ndim != 3 or features.shape[:2] != (n_steps, n_in):
        raise ValueError(f"features must be ({n_steps}, {n_in}, n), got {features.shape}")
    n = features.shape[-1]
    if theta.shape != (network.n_params, n):
        raise ValueError(f"theta must be ({network.n_params}, {n}), got {theta.shape}")
    scale = np.asarray(scale, dtype=np.float32)
    if scale.shape != (network.output_size,):
        raise ValueError(f"scale must be ({network.output_size},), got {scale.shape}")
    open_mask = np.asarray(open_mask, dtype=bool)
    if open_mask.shape != (n_steps, network.output_size):
        raise ValueError(
            f"open_mask must be ({n_steps}, {network.output_size}), got {open_mask.shape}"
        )
    x = features.astype(np.float32)
    h_size = network.hidden_size
    result = np.empty((n_steps, network.output_size, n))
    for j in range(n):  # each member has its own weights
        p = network.unpack(theta[:, j])
        h = np.zeros(h_size, dtype=np.float32)
        c = np.zeros(h_size, dtype=np.float32)
        # The input projections of every step at once, as torch does.
        projected = x[:, :, j] @ p["weight_ih"].T + p["bias_ih"]  # (L, G H)
        for t in range(n_steps):
            if network.cell == "gru":
                # torch's nn.GRU: the reset gate scales the hidden part of n (b_hn inside).
                hidden = p["weight_hh"] @ h + p["bias_hh"]
                r_gate = _sigmoid(projected[t, :h_size] + hidden[:h_size])
                z_gate = _sigmoid(projected[t, h_size : 2 * h_size] + hidden[h_size : 2 * h_size])
                n_gate = np.tanh(projected[t, 2 * h_size :] + r_gate * hidden[2 * h_size :])
                h = (np.float32(1) - z_gate) * n_gate + z_gate * h
            else:
                gates = projected[t] + (p["weight_hh"] @ h + p["bias_hh"])
                i_gate = _sigmoid(gates[:h_size])
                f_gate = _sigmoid(gates[h_size : 2 * h_size])
                g_gate = np.tanh(gates[2 * h_size : 3 * h_size])
                o_gate = _sigmoid(gates[3 * h_size :])
                c = f_gate * c + i_gate * g_gate
                h = o_gate * np.tanh(c)
            head = network.head(t)
            s = _sigmoid(p[f"{head}.weight"] @ h + p[f"{head}.bias"])
            # The "Scale" function: u (2 s - 1), in (-u, u); torch computes 2 (s - 0.5).
            r = scale * (np.float32(2) * (s - np.float32(0.5)))
            result[t, :, j] = np.where(open_mask[t], r, np.float32(0))
    return result


def latent_residuals(
    latents: NDArray[np.floating], scale: NDArray[np.floating], open_mask: NDArray[np.bool_]
) -> NDArray[np.float64]:
    """Return residuals from latents given directly, no network.

    The output layers' "Scale" function on ``theta`` itself: ``r = u (2 sigma(theta) - 1)``
    in float32, zero where an output is masked, as :func:`well_residuals` forms it.

    Parameters
    ----------
    latents
        ``theta`` per report time and output, ``(L, O, n)``.
    scale
        ``u`` per output, ``(O,)``.
    open_mask
        Whether each output counts at each report time, ``(L, O)``.

    Returns
    -------
    NDArray
        The residuals ``(L, O, n)``, float64 values of float32 arithmetic.
    """
    latents = np.asarray(latents)
    if latents.ndim != 3:
        raise ValueError(f"latents must be (L, O, n), got {latents.shape}")
    n_steps, n_out = latents.shape[:2]
    scale = np.asarray(scale, dtype=np.float32)
    if scale.shape != (n_out,):
        raise ValueError(f"scale must be ({n_out},), got {scale.shape}")
    open_mask = np.asarray(open_mask, dtype=bool)
    if open_mask.shape != (n_steps, n_out):
        raise ValueError(f"open_mask must be ({n_steps}, {n_out}), got {open_mask.shape}")
    s = _sigmoid(latents.astype(np.float32))
    r = scale[:, None] * (np.float32(2) * (s - np.float32(0.5)))
    return np.where(open_mask[:, :, None], r, np.float32(0)).astype(np.float64)
