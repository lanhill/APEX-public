"""Pre-training of ``pg_lstm``'s well networks on a prior ensemble.

Reference : Luo, X., model error characterization for ensemble-based history matching
            through a physics-guided long short-term memory network (manuscript; its
            revision's Exp2, Eq. (pretraining)); Kingma, D. P. & Ba, J. (2015). Adam: a
            method for stochastic optimization. ICLR 2015.

Before history matching, the networks' parameters ``theta`` are fitted once, by gradient
descent, to what the prior ensemble's simulations miss. With ``N`` prior members ``m_j``,
simulated data ``g(m_j)``, observations ``d_o`` and the run's (diagonal) ``C_d``::

    J(theta) = (1/N) sum_j (d_o - g(m_j) - r(m_j, theta))^T C_d^-1 (d_o - g(m_j) - r(m_j, theta))

One ``theta`` is shared by every member: it is a fit, not an ensemble. Data a well's
shut-well rule zeroes (``r = 0`` whatever ``theta``) and data the caller leaves out (held
out, unobserved) carry weight 0. Adam (torch's defaults, ``betas = (0.9, 0.999)``,
``eps = 1e-8``, no weight decay) takes one full-batch step per epoch. The wells' networks are
independent and ``J`` is a sum over wells, so training them jointly equals training each
alone (Adam is element-wise).

The networks are torch's own ``nn.LSTM`` / ``nn.GRU`` (batch first, one layer, zero initial
states) and one ``nn.Linear`` per report time, then ``u (2 (sigmoid - 1/2))`` and the open
mask: :mod:`.lstm`'s forward pass, whose flat ``theta`` is the modules' ``named_parameters``
in order, each flattened row-major (checked against the NumPy kernel in
``tests/unit/algorithms/test_mec_pretraining.py``).

Reproducibility: torch's CPU generator seeded inside ``fork_rng`` (``manual_seed(seed)``);
the ``"prior"`` initialization's NumPy draws from the caller's ``rng`` (the service builds
``default_rng(seed)``, so one recorded seed drives both); ``use_deterministic_algorithms
(True)``, a fixed thread count (1 by default), float32 as torch's default dtype while the
modules are made; the caller's generator state, threads, flags and default dtype are
restored afterwards.

Differences from the method author's own pre-training (PET-fork @ 1348861,
``pipt/misc_tools/LSTM_for_model_errors_pretraining.py`` ``train_lstm_model``, called with
75 epochs by the Brugge script) lists them: (a) it minimises an
unweighted ``nn.MSELoss`` of ``r`` against ``d_o - g``, without ``C_d^-1`` (its normalised
targets are computed but unused); APEX follows the manuscript's Eq. with ``C_d^-1`` by
default, and ``weights`` of 1 (the service's ``weighting = "unit"``) give the unweighted
fit; (b) it averages over the ``N L O`` entries of each well and (c) trains each well with
an Adam of its own: both equal APEX's sum up to a per-well constant factor, to which Adam
is invariant but for ``eps``; it also keeps held-out and shut data in the loss, which APEX
leaves out; (d) its
verification block starts the history match from the perturbations alone
(``nn_params = diff``; ``theta* + diff`` commented out), a defect not reproduced: APEX's
initial ensemble is ``theta* + N(0, 0.001^2)``.

PyTorch is the ``torch`` extra, imported only when called: history matching needs none.
"""

import importlib
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from types import ModuleType
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
from numpy.typing import NDArray

from apex.algorithms.model_error.lstm import WellNetwork

if TYPE_CHECKING:  # the torch extra
    import torch

__all__ = [
    "TORCH_EXTRA",
    "Initialization",
    "PretrainingResult",
    "PretrainingWell",
    "load_theta",
    "module_theta",
    "pretrain",
    "require_torch",
    "well_module",
]

#: The extra that installs PyTorch.
TORCH_EXTRA = "torch"
#: The parameters before training: torch's default initialization, or ``N(0, prior_std^2)``.
Initialization = Literal["torch", "prior"]


def require_torch() -> ModuleType:
    """Return the ``torch`` module.

    Raises
    ------
    ImportError
        Without PyTorch, naming the extra that installs it.
    """
    try:
        return importlib.import_module("torch")
    except ImportError as error:
        raise ImportError(
            f"pre-training pg_lstm needs PyTorch, the {TORCH_EXTRA!r} extra: "
            f"uv sync --inexact --all-packages --extra {TORCH_EXTRA} "
            "(history matching does not)"
        ) from error


@dataclass(frozen=True, eq=False)
class PretrainingWell:
    """One well's network and its training data.

    Attributes
    ----------
    network
        The network's shape and cell.
    features
        Inputs per member, ``(L, I, N)``: report time, input, member.
    target
        ``d_o - g(m_j)`` per member, ``(L, O, N)`` (any value where ``weights`` is 0).
    weights
        ``1 / sigma^2`` of each datum, ``(L, O)``; 0 leaves it out of the loss.
    scale
        The residual scale ``u`` per output, ``(O,)``.
    open_mask
        Where the residual counts (the shut-well rule), ``(L, O)``; ``False`` gives 0.
    """

    network: WellNetwork
    features: NDArray[np.floating]
    target: NDArray[np.floating]
    weights: NDArray[np.floating]
    scale: NDArray[np.floating]
    open_mask: NDArray[np.bool_]

    def __post_init__(self) -> None:
        """Validate the shapes and the weights."""
        net = self.network
        steps, outputs = net.n_steps, net.output_size
        if self.features.ndim != 3 or self.features.shape[:2] != (steps, net.input_size):
            raise ValueError(
                f"features must be ({steps}, {net.input_size}, N), got {self.features.shape}"
            )
        n = self.features.shape[-1]
        if n < 1:
            raise ValueError("pre-training needs at least one member")
        if self.target.shape != (steps, outputs, n):
            raise ValueError(f"target must be ({steps}, {outputs}, {n}), got {self.target.shape}")
        for name, array in (("weights", self.weights), ("open_mask", self.open_mask)):
            if array.shape != (steps, outputs):
                raise ValueError(f"{name} must be ({steps}, {outputs}), got {array.shape}")
        if self.scale.shape != (outputs,):
            raise ValueError(f"scale must be ({outputs},), got {self.scale.shape}")
        if not np.all(np.isfinite(self.weights)) or np.any(self.weights < 0):
            raise ValueError("weights must be finite and non-negative")
        used = np.broadcast_to(self.weights[:, :, None] > 0, self.target.shape)
        if not np.all(np.isfinite(self.features)) or not np.all(np.isfinite(self.target[used])):
            raise ValueError("features and the weighted targets must be finite")

    @property
    def n_members(self) -> int:
        """Members, ``N``."""
        return int(self.features.shape[-1])


@dataclass(frozen=True, eq=False)
class PretrainingResult:
    """The fitted parameters and the loss's course.

    Attributes
    ----------
    theta
        ``theta*``, every well's parameters in order, ``(n_params,)``: float64 holding the
        float32 values of the trained networks.
    initial_theta
        The parameters before training, ``(n_params,)``.
    loss_history
        ``J`` before each epoch's step, ``(epochs,)``.
    final_loss
        ``J(theta*)``.
    well_losses
        Each well's share of ``J(theta*)``.
    """

    theta: NDArray[np.float64]
    initial_theta: NDArray[np.float64]
    loss_history: NDArray[np.float64]
    final_loss: float
    well_losses: tuple[float, ...] = field(default=())


def well_module(
    network: WellNetwork, scale: NDArray[np.floating], open_mask: NDArray[np.bool_]
) -> "torch.nn.Module":
    """Return one well's network as a torch module (torch's default initialization).

    Its ``forward`` maps inputs ``(n, L, I)`` (batch first) to residuals ``(n, L, O)``;
    its ``named_parameters`` are :class:`~.lstm.WellNetwork`'s layout.

    Raises
    ------
    ImportError
        Without PyTorch.
    """
    require_torch()  # names the extra when torch is missing
    import torch
    from torch import nn

    recurrent_class = nn.LSTM if network.cell == "lstm" else nn.GRU

    # Constants of the forward pass, not parameters (so named_parameters is theta's layout).
    scale_tensor = torch.tensor(np.asarray(scale, dtype=np.float32))
    mask_tensor = torch.tensor(np.asarray(open_mask, dtype=bool))

    class WellModule(nn.Module):
        """``pg_lstm``'s well network (module docstring)."""

        def __init__(self) -> None:
            super().__init__()
            self.recurrent = recurrent_class(
                network.input_size, network.hidden_size, num_layers=1, batch_first=True
            )
            self.heads = nn.ModuleList(
                nn.Linear(network.hidden_size, network.output_size) for _ in range(network.n_steps)
            )

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            hidden, _ = self.recurrent(x)  # (n, L, H); zero initial states
            s = torch.stack(
                [torch.sigmoid(head(hidden[:, t])) for t, head in enumerate(self.heads)], dim=1
            )
            r = scale_tensor * (2 * (s - 0.5))  # torch's 2 (s - 0.5), as the kernel
            return torch.where(mask_tensor, r, torch.zeros((), dtype=r.dtype))

    # float32 whatever torch's default dtype, as pg_lstm's kernel.
    return WellModule().to(torch.float32)


def module_theta(module: "torch.nn.Module") -> NDArray[np.float64]:
    """Return a module's parameters as the flat vector ``(n_params,)`` (float32 values)."""
    return np.concatenate(
        [p.detach().cpu().numpy().reshape(-1) for p in module.parameters()]
    ).astype(np.float64)


def load_theta(module: "torch.nn.Module", theta: NDArray[np.floating]) -> None:
    """Copy the flat vector ``theta`` ``(n_params,)`` into a module's parameters (float32).

    Raises
    ------
    ValueError
        If ``theta`` is not of the module's size.
    """
    require_torch()
    import torch

    flat = np.asarray(theta, dtype=np.float32)
    sizes = [p.numel() for p in module.parameters()]
    if flat.shape != (sum(sizes),):
        raise ValueError(f"theta must be ({sum(sizes)},), got {flat.shape}")
    start = 0
    with torch.no_grad():
        for parameter, size in zip(module.parameters(), sizes, strict=True):
            values = flat[start : start + size].reshape(tuple(parameter.shape))
            parameter.copy_(torch.from_numpy(values.copy()))
            start += size


@contextmanager
def _deterministic(seed: int, threads: int) -> Iterator[None]:
    """Seed torch's CPU generator and make it deterministic; restore everything afterwards."""
    require_torch()
    import torch

    previous = (
        torch.get_num_threads(),
        torch.are_deterministic_algorithms_enabled(),
        torch.is_deterministic_algorithms_warn_only_enabled(),
        torch.get_default_dtype(),
    )
    try:
        torch.set_num_threads(threads)
        torch.use_deterministic_algorithms(True)
        # The modules are made in float32, pg_lstm's precision, whatever the caller's default.
        torch.set_default_dtype(torch.float32)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(seed))
            yield
    finally:
        torch.set_num_threads(previous[0])
        torch.use_deterministic_algorithms(previous[1], warn_only=previous[2])
        torch.set_default_dtype(previous[3])


def pretrain(
    wells: Sequence[PretrainingWell],
    *,
    epochs: int,
    seed: int,
    learning_rate: float = 1e-3,
    initialization: Initialization = "torch",
    prior_std: float = 1e-3,
    threads: int = 1,
    rng: np.random.Generator | None = None,
) -> PretrainingResult:
    """Fit one ``theta`` for every well's network to the prior's misses (module docstring).

    Parameters
    ----------
    wells
        Each well's network and data, in ``theta``'s order; they must have the same members.
    epochs
        Full-batch Adam steps.
    seed
        Seeds torch's generator (the ``"torch"`` initialization), and NumPy's for
        ``"prior"`` when no ``rng`` is given.
    learning_rate
        Adam's step size (1e-3).
    initialization
        ``"torch"`` (default): torch's default initialization of ``nn.LSTM``/``nn.GRU``
        and ``nn.Linear`` (every parameter ``U(-1/sqrt(H), 1/sqrt(H))``), drawn well by
        well after ``manual_seed(seed)``; ``"prior"``: ``pg_lstm``'s prior,
        ``N(0, prior_std^2)`` from ``rng`` over the whole vector.
    prior_std
        The ``"prior"`` initialization's standard deviation.
    threads
        Torch's thread count while training (1: bit-identical runs).
    rng
        The ``"prior"`` initialization's generator; ``None``: ``default_rng(seed)``.

    Returns
    -------
    PretrainingResult
        ``theta*`` and the loss's course.

    Raises
    ------
    ValueError
        If there is no well, no datum with weight, the members differ, or an option is
        out of range.
    ImportError
        Without PyTorch.
    """
    if not wells:
        raise ValueError("pre-training needs at least one well")
    if epochs < 1:
        raise ValueError(f"epochs must be positive, got {epochs}")
    if not learning_rate > 0:
        raise ValueError(f"learning_rate must be positive, got {learning_rate}")
    if initialization not in ("torch", "prior"):
        raise ValueError(f"initialization must be 'torch' or 'prior', got {initialization!r}")
    if not prior_std > 0:
        raise ValueError(f"prior_std must be positive, got {prior_std}")
    if threads < 1:
        raise ValueError(f"threads must be positive, got {threads}")
    n = wells[0].n_members
    if any(w.n_members != n for w in wells):
        raise ValueError("every well's data must have the same members")
    if not any(np.any((w.weights > 0) & w.open_mask) for w in wells):
        raise ValueError("no datum carries weight: nothing to fit")

    require_torch()
    import torch

    with _deterministic(seed, threads):
        modules = [well_module(w.network, w.scale, w.open_mask) for w in wells]
        if initialization == "prior":
            total = sum(w.network.n_params for w in wells)
            generator = np.random.default_rng(seed) if rng is None else rng
            draws = prior_std * generator.standard_normal(total)
            start = 0
            for module, well in zip(modules, wells, strict=True):
                load_theta(module, draws[start : start + well.network.n_params])
                start += well.network.n_params
        initial = np.concatenate([module_theta(m) for m in modules])
        # The ensemble axis is last in APEX's arrays; torch's batch is first.
        inputs = [
            torch.from_numpy(np.ascontiguousarray(np.moveaxis(w.features, -1, 0), np.float32))
            for w in wells
        ]
        targets = [
            torch.from_numpy(
                np.ascontiguousarray(
                    np.moveaxis(
                        np.where(
                            (w.weights > 0)[:, :, None] & w.open_mask[:, :, None], w.target, 0.0
                        ),
                        -1,
                        0,
                    ),
                    np.float32,
                )
            )
            for w in wells
        ]
        # A datum the open mask zeroes is r = 0 whatever theta: out of J, whatever its weight.
        weights = [
            torch.from_numpy(np.where(w.open_mask, w.weights, 0.0).astype(np.float32))
            for w in wells
        ]

        def losses() -> list["torch.Tensor"]:
            # (1/N) sum_j (target_j - r_j)^T C_d^-1 (target_j - r_j), well by well.
            return [
                (weight * (target - module(x)) ** 2).sum() / n
                for module, x, target, weight in zip(modules, inputs, targets, weights, strict=True)
            ]

        parameters = [p for m in modules for p in m.parameters()]
        optimizer = torch.optim.Adam(parameters, lr=learning_rate)
        history = np.empty(epochs)
        for epoch in range(epochs):
            optimizer.zero_grad()
            # Any: torch's stubs leave backward untyped, and without torch it is Any anyway.
            loss = cast(Any, torch.stack(losses()).sum())
            history[epoch] = float(loss.detach())
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            per_well = losses()
            final_loss = float(torch.stack(per_well).sum())
            final = tuple(float(v) for v in per_well)
        theta = np.concatenate([module_theta(m) for m in modules])
    return PretrainingResult(
        theta=theta,
        initial_theta=initial,
        loss_history=history,
        final_loss=final_loss,
        well_losses=final,
    )
