"""Errors of the geophysics kernels that depend on a member's state.

The simulator (phase 2) turns exactly these into a member's non-transient
``SimulationError``, and nothing broader: an ordinary ``ValueError`` from a kernel is a
configuration or programming error and must stop the run, not pass as one member's
physics.
"""


class GeophysicsModelError(ValueError):
    """A member's model is outside a geophysical kernel's validity (its own fault).

    Attributes
    ----------
    quantity
        What is out of range (e.g. ``"CO₂ density"``), when the kernel names it; ``None``
        otherwise. It lets a caller tell whose value was refused without reading the
        message.
    """

    quantity: str | None = None

    def __init__(self, *args: object, quantity: str | None = None) -> None:
        super().__init__(*args)
        if quantity is not None:
            self.quantity = quantity
