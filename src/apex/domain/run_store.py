"""A run kept in the run store: its description and its inputs' digest.

The store itself is :mod:`apex.storage.run_store`; simulators record into it through the
protocol :class:`apex.core.simulation.RunRecorder`.
"""

import hashlib
import re
from collections.abc import Mapping

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

#: A stack id or input digest: a SHA-256 in hexadecimal (also keeps paths inside the store).
DIGEST = re.compile(r"^[0-9a-f]{64}$")


#: Bumped when the meaning of a stored run's files changes.
FORMAT = 1


class StoredRunMeta(BaseModel):
    """What a stored run is and where it came.

    Host names make it private: a store is never published.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    format: int = FORMAT
    stack_id: str = Field(pattern=DIGEST.pattern)
    input_digest: str = Field(pattern=DIGEST.pattern)
    producer: str = Field(description="What wrote it: collect, build, history_match, import...")
    source: str = Field(
        description="Where its inputs came from: prior, design, posterior, check, optimizer, "
        "final_check, collect, ..."
    )
    member: int | None = None
    run: str | None = Field(default=None, description="The producing run or collection.")
    stop_at: str | None = None
    case_name: str = Field(
        pattern=r"^[A-Za-z0-9_][A-Za-z0-9_+-]*$",
        description="The stored files' case name (no extension).",
    )
    apex_commit: str | None = None
    created: str = Field(description="When it was stored (ISO 8601, UTC).")
    host: str | None = None
    attempts: int | None = None
    solver_fallback: str | None = None
    extra: dict[str, str | int | float | bool] = Field(default_factory=dict)


def input_digest(state: Mapping[str, NDArray[np.generic]], stop_at: str | None = None) -> str:
    """Return the digest naming a member's simulator inputs.

    Over each variable's name, shape and bytes as C-contiguous float64, in name order, and
    the report date the run stops at (``None``: the whole schedule). The arrays are those a
    simulator receives (``MemberInput.state``: after the parameterizations).
    """
    digest = hashlib.sha256(b"apex-run-inputs-2\0")

    def field(data: bytes) -> None:
        digest.update(len(data).to_bytes(8, "little"))
        digest.update(data)

    field(str(len(state)).encode())
    for name in sorted(state):
        array = np.ascontiguousarray(state[name], dtype=np.float64)
        field(name.encode())
        field(repr(array.shape).encode())
        field(array.tobytes())
    field((stop_at or "").encode())
    return digest.hexdigest()
