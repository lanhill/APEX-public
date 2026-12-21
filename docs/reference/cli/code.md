---
audience: public
generated: reference
---

# The apex code commands: reference

Every one of these 5 items, with its options, as APEX's code defines them. Written from the code; the user guide teaches their use.

## `apex code freeze`

Make (or complete) the frozen copy of a commit; print its folder.

```bash
uv run apex code freeze COMMIT
```

| option | default | description |
|---|---|---|
| `--root` | | Services root (default: $APEX_HOME, else ~/.apex/service). |

## `apex code hold`

Keep a commit's frozen copies, here and on the hosts, until released.

```bash
uv run apex code hold COMMIT
```

| option | default | description |
|---|---|---|
| `--reason` | | Who needs its copies, and for what (shown by apex code list). |
| `--until` | | The last day it holds (YYYY-MM-DD); default: until released. |
| `--root` | | Services root (default: $APEX_HOME, else ~/.apex/service). |

## `apex code list`

List the frozen copies, what uses each, and the holds (apex code hold).

```bash
uv run apex code list
```

| option | default | description |
|---|---|---|
| `--root` | | Services root (default: $APEX_HOME, else ~/.apex/service). |

## `apex code release`

Release a hold: the commit's copies follow the clean-ups' rules again.

```bash
uv run apex code release COMMIT
```

| option | default | description |
|---|---|---|
| `--root` | | Services root (default: $APEX_HOME, else ~/.apex/service). |

## `apex code remove`

Remove a frozen copy (refused while a job or a process uses it).

```bash
uv run apex code remove COMMIT
```

| option | default | description |
|---|---|---|
| `--root` | | Services root (default: $APEX_HOME, else ~/.apex/service). |
