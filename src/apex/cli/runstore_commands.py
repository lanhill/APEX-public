"""``apex runstore import``: a run's kept member runs put in a run store."""

from pathlib import Path
from typing import Annotated

import typer

from apex.core.errors import ApexError

runstore_app = typer.Typer(
    no_args_is_help=True,
    help="Run stores: simulator runs of expensive models, kept for reuse.",
)


def register(app: typer.Typer) -> None:
    """Add ``apex runstore`` to ``app``."""
    app.add_typer(runstore_app, name="runstore")


@runstore_app.command("import")
def import_command(
    run_dir: Annotated[Path, typer.Argument(help="A history-matching run's folder.")],
    store: Annotated[Path, typer.Option("--store", help="The run store's folder.")],
    iteration: Annotated[
        int, typer.Option(help="The iterate whose kept member folders are imported.")
    ] = 0,
    ensemble: Annotated[
        Path | None,
        typer.Option(
            "--ensemble",
            help="The members' states: one (size, n) array per state variable, columns by "
            "member id (default: the iterate's checkpoint, else the run's prior drawn again).",
        ),
    ] = None,
    source: Annotated[
        str | None, typer.Option(help="The runs' source (default: prior, or iterate).")
    ] = None,
) -> None:
    """Store the finished member runs a run kept; failed and unfinished ones are left out."""
    from apex.services.run_store import import_run
    from apex.storage.run_store import RunStore

    try:
        result = import_run(run_dir, RunStore(store), iteration=iteration,
                            ensemble_file=ensemble, source=source)  # fmt: skip
    except (ApexError, ValueError, OSError) as error:
        typer.echo(f"error: {error}", err=True)
        raise typer.Exit(1) from error
    typer.echo(f"stack {result.stack_id[:12]}: {len(result.stored)} stored, "
               f"{len(result.present)} already held, {len(result.skipped)} left out")  # fmt: skip
    for member, why in sorted(result.skipped.items()):
        typer.echo(f"  member {member}: {why}")


@runstore_app.command("mirror")
def mirror_command(
    source: Annotated[str, typer.Argument(help="A run store: a folder, or host:path.")],
    target: Annotated[str, typer.Argument(help="Its other copy: a folder, or host:path.")],
) -> None:
    """Make two copies of a run store hold the same runs (copied each way, never removed)."""
    from apex.services.run_store import mirror

    try:
        result = mirror(source, target)
    except ApexError as error:
        typer.echo(f"error: {error}", err=True)
        raise typer.Exit(1) from error
    typer.echo(f"{result.to_target} runs copied to {target}, {result.to_source} to {source}")
