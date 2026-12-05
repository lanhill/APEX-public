"""``apex model-error pretrain``: ``pg_lstm``'s networks fitted to a run of the prior.

PyTorch is the ``torch`` extra.
"""

from pathlib import Path
from typing import Annotated

import typer

from apex.core.errors import ApexError

model_error_app = typer.Typer(
    no_args_is_help=True,
    help="Model-error models (MEC): pre-training of pg_lstm's networks.",
)


def register(app: typer.Typer) -> None:
    """Add ``apex model-error`` to ``app``."""
    app.add_typer(model_error_app, name="model-error")


@model_error_app.command("pretrain")
def pretrain_command(
    run_dir: Annotated[
        Path,
        typer.Argument(help="A finished run of the prior with pg_lstm's save_inputs."),
    ],
    epochs: Annotated[int, typer.Option(help="Full-batch Adam steps (e.g. 75, 150, 1000).")],
    seed: Annotated[int, typer.Option(help="The seed of the initialization.")],
    out: Annotated[
        Path,
        typer.Option(
            "--out",
            help="theta* as .npz (one array named after the state variable); the record is "
            "written beside it as .json.",
        ),
    ],
    iteration: Annotated[int, typer.Option(help="The run's iterate (0: the prior).")] = 0,
    learning_rate: Annotated[float, typer.Option(help="Adam's step size.")] = 1e-3,
    initialization: Annotated[
        str,
        typer.Option(
            help="'torch': torch's default initialization (default); 'prior': "
            "N(0, prior-std^2) from the seed."
        ),
    ] = "torch",
    prior_std: Annotated[float, typer.Option(help="The 'prior' initialization's std.")] = 1e-3,
    threads: Annotated[int, typer.Option(help="Torch's threads (1: bit-identical).")] = 1,
    weighting: Annotated[
        str,
        typer.Option(
            help="'inverse_variance': each datum weighed by 1/sigma^2, the run's C_d "
            "(default); 'unit': unweighted, as the method author's code."
        ),
    ] = "inverse_variance",
) -> None:
    """Fit one theta for pg_lstm's networks to what the run's prior forecasts miss."""
    from apex.services.model_error_pretraining import pretrain_run

    if initialization not in ("torch", "prior"):
        typer.echo(f"error: --initialization must be 'torch' or 'prior', got {initialization!r}",
                   err=True)  # fmt: skip
        raise typer.Exit(2)
    if weighting not in ("inverse_variance", "unit"):
        typer.echo(f"error: --weighting must be 'inverse_variance' or 'unit', got {weighting!r}",
                   err=True)  # fmt: skip
        raise typer.Exit(2)
    try:
        record = pretrain_run(
            run_dir, out, epochs=epochs, seed=seed, iteration=iteration,
            learning_rate=learning_rate, prior_std=prior_std, threads=threads,
            initialization="prior" if initialization == "prior" else "torch",
            weighting="unit" if weighting == "unit" else "inverse_variance",
        )  # fmt: skip
    except ImportError as error:
        typer.echo(f"error: {error}", err=True)
        raise typer.Exit(1) from error
    except (ApexError, ValueError, OSError) as error:
        typer.echo(f"error: {error}", err=True)
        raise typer.Exit(1) from error
    typer.echo(
        f"theta* ({record['n_params']} parameters, {record['members']} members): {out}\n"
        f"loss {record['initial_loss']:.6g} -> {record['final_loss']:.6g} after "
        f"{record['epochs']} epochs, {record['wall_clock_s']:.1f} s; "
        f"record {out.with_suffix('.json')}"
    )
