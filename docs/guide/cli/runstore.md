---
audience: public
items:
  - cli:apex runstore import
  - cli:apex runstore mirror
---

# The apex runstore commands

## Goal

A run store is a folder (or a `host:path` location) that keeps the finished runs of your history-matching work. This lesson teaches the two `apex runstore` commands:

- `apex runstore import` puts the finished member runs of a history-matching run into a run store.
- `apex runstore mirror` makes two copies of a run store hold the same runs.

## Prerequisites

- APEX is installed, and you run commands from the APEX folder as `uv run apex ...`.
- For `import`: the folder of a history-matching run that has finished some members.
- For `mirror`: two run stores, each given as a folder or as `host:path`.

## Step 1: Import a run's members with `apex runstore import`

`apex runstore import` stores the finished member runs that a run kept. Failed and unfinished members are left out.

The command takes one argument and one required option:

| Name | Kind | Required | Default | Meaning |
|---|---|---|---|---|
| `run_dir` | argument | yes | none | A history-matching run's folder. |
| `--store` | option | yes | none | The run store's folder. |
| `--iteration` | option | no | `0` | The iterate whose kept member folders are imported. |
| `--ensemble` | option | no | none | The members' states: one (size, n) array per state variable, columns by member id. Without it, APEX uses the iterate's checkpoint, else the run's prior drawn again. |
| `--source` | option | no | none | The runs' source. Without it, APEX uses prior, or iterate. |

The simplest form imports iterate 0:

```bash
uv run apex runstore import path/to/run_dir --store path/to/store
```

To import a later iterate, add `--iteration`:

```bash
uv run apex runstore import path/to/run_dir --store path/to/store --iteration 2
```

Use `--ensemble` only when you want to supply the members' states yourself; otherwise leave it out and let APEX take them from the iterate's checkpoint. Likewise, leave `--source` out unless you need to label the runs' source differently from the default.

## Step 2: Mirror two stores with `apex runstore mirror`

`apex runstore mirror` makes two copies of a run store hold the same runs. Runs are copied each way, and nothing is ever removed. Afterwards both copies hold the union of the runs that either had.

It takes two required arguments, `source` and `target`. Each is a run store: a folder, or `host:path`.

```bash
uv run apex runstore mirror path/to/store myhost:path/to/store
```

Because the copy goes both ways, the order of `source` and `target` does not decide which side wins: each side receives what it lacks.

## Worked example

You ran a history match on your workstation and want a copy of its results on a shared machine.

1. Import the finished members of iterate 0 and of iterate 1 into a local store:

```bash
uv run apex runstore import runs/hm_case --store stores/hm
uv run apex runstore import runs/hm_case --store stores/hm --iteration 1
```

2. Mirror the local store with the copy on the shared machine:

```bash
uv run apex runstore mirror stores/hm sharedhost:stores/hm
```

3. A colleague imports their own runs into the shared copy. Run the same `mirror` command again, and both copies now hold your runs and theirs.

## Pitfalls

- `import` keeps only finished members. If a run seems to be missing from the store, it probably failed or had not finished.
- `--store` is required for `import`; the command does not guess a store.
- `--iteration` defaults to `0`. To store a later iterate, name it.
- `mirror` never removes runs. Deleting a run from one copy does not delete it from the other, and a later `mirror` copies it back.
- Either side of `mirror` can be `host:path`, so check the host and path you type: a mistyped location names a different store.

## What to read next

- The other pages in the CLI section of the guide, for the commands that produce the history-matching runs you import.
