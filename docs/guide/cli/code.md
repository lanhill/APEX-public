---
audience: public
items:
  - cli:apex code freeze
  - cli:apex code hold
  - cli:apex code list
  - cli:apex code release
  - cli:apex code remove
  - cli:apex run
  - plugin:surrogate_designs:run
---

# The `apex code` commands

This lesson shows you how to manage the frozen copies of your commits with five commands: `apex code freeze`, `apex code list`, `apex code hold`, `apex code release` and `apex code remove`.

## Goal

By the end you will be able to:

- make (or complete) the frozen copy of a commit with `apex code freeze`,
- see the frozen copies, what uses each, and the holds with `apex code list`,
- keep a commit's copies, here and on the hosts, with `apex code hold`, and let them go again with `apex code release`,
- delete a copy you no longer need with `apex code remove`.

A copy that a job or a process uses is *in use*, and `apex code remove` refuses to remove it.

## Prerequisites

- APEX installed as described in the README. Run every command from the APEX folder, as `uv run apex ...`.
- A commit, branch or tag to freeze. If you give none, `HEAD` is used.
- Optionally, a services root other than the default. The default is `$APEX_HOME`, otherwise `~/.apex/service`. Every `apex code` command on this page accepts `--root` to point somewhere else.

## Steps

### 1. Freeze a commit: `apex code freeze`

- `commit` is optional. It can be a commit, a branch or a tag. The default is `HEAD`.
- `--root` sets the services root.

The command makes the frozen copy of the commit and prints the copy's folder. If a copy is incomplete, run the same command again: it completes the copy and prints the folder.

```bash
uv run apex code freeze
uv run apex code freeze main
uv run apex code freeze v1.0
```

The first command freezes `HEAD`, the second a branch, the third a tag.

### 2. List the copies: `apex code list`

```bash
uv run apex code list
```

The listing shows the frozen copies, what uses each one, and the holds. The reason you gave to `apex code hold` is shown here too. Use `--root` if your copies are not in the default services root.

The value you give to `apex code remove` is the copy's 12-character commit. Take it from this listing.

### 3. Hold a commit's copies: `apex code hold`

```bash
uv run apex code hold HEAD --reason "Baseline for the history match"
```

- `commit` is required: a commit, branch or tag.
- `--reason` is required. Say who needs the copies, and for what. `apex code list` shows it.
- `--until` is optional. It is the last day the hold lasts, as `YYYY-MM-DD`. Without it, the hold lasts until you release it.
- `--root` sets the services root.

A hold keeps the commit's frozen copies, both here and on the hosts.

```bash
uv run apex code hold main --reason "Baseline for the history match" --until 2027-03-31
```

### 4. Release a hold: `apex code release`

```bash
uv run apex code release HEAD
```

`commit` is required: the held commit, or a branch or tag. After the release, the commit's copies follow the clean-ups' rules again. `--root` sets the services root.

### 5. Remove a copy: `apex code remove`

```bash
uv run apex code remove 0123456789ab
```

- `commit` is required. It is the copy's 12-character commit, as shown by `apex code list`.
- `--root` sets the services root.

The command refuses to remove a copy while a job or a process uses it.

## Worked example

Freeze the current commit. The command prints the copy's folder:

```bash
uv run apex code freeze
```

Keep the copies while you work on a history match, until the end of March:

```bash
uv run apex code hold HEAD --reason "Baseline for the history match" --until 2027-03-31
```

Check the copy, what uses it and the hold:

```bash
uv run apex code list
```

When you are done, release the hold:

```bash
uv run apex code release HEAD
```

Then find the copy's 12-character commit in the listing and remove it (the value below is only an illustration; use one from your own listing):

```bash
uv run apex code remove 0123456789ab
```

If a job or a process still uses the copy, the command refuses. Run `apex code list` to see what uses it and try again once that work is done. If you use a services root other than the default, pass the same `--root` to every command:

```bash
uv run apex code freeze main --root /data/apex-services
uv run apex code list --root /data/apex-services
uv run apex code remove 0123456789ab --root /data/apex-services
```

## Pitfalls

- **`remove` is refused while the copy is in use.** Check `apex code list` for what uses it.
- **`remove` takes the 12-character commit.** Copy it from `apex code list`.
- **`hold` needs a reason.** Without `--reason` the command does not run.
- **A hold without `--until` does not expire.** Run `apex code release` when nobody needs the copies any more.
- **Keep `--root` consistent.** Each command works on one services root. If you freeze with a custom `--root` but list without it, you look at a different root and the copy does not appear.
- **`freeze` defaults to `HEAD`.** Name a branch, tag or commit if you want something else.

## What to read next

- `apex run` starts a history-matching run from a TOML configuration. It takes the configuration as its argument. `--max-steps` stops it after that many analysis steps, and you can continue later with `apex resume`. `--progress` (on by default) shows progress on standard error, and `--no-progress` turns it off:

```bash
uv run apex run run.toml --max-steps 5
```

- In the `surrogate_designs` registry, the `run` plugin gives the forecasts a history-matching run already holds (`run_dir`). It starts no simulator runs, and it has no options of its own.
