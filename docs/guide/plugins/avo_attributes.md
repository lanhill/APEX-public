---
audience: public
items:
  - cli:apex plugins
  - cli:apex report
  - cli:apex resume
  - cli:apex run
  - cli:apex runs list
  - cli:apex stop
  - plugin:avo_attributes:max
  - plugin:avo_attributes:mean
  - plugin:avo_attributes:min
  - plugin:avo_attributes:rms
  - plugin:avo_attributes:sum_negative
  - plugin:avo_attributes:time_shift
  - plugin:avo_attributes:trace
  - plugin:surrogate_designs:run
---

# Avo attributes

The `avo_attributes` plugins decide which quantity APEX computes from the model's data and compares with the data you match against in a history-matching run. A different attribute gives a different mismatch.

`uv run apex plugins` lists plugins grouped by registry. The `avo_attributes` registry holds seven plugins: `max`, `mean`, `min`, `rms`, `sum_negative`, `time_shift` and `trace`. Most of them reduce the samples of a trace inside a window to one amplitude attribute. `trace` returns the windowed trace itself, and `time_shift` returns a two-way time instead of an amplitude.

## Goal

By the end of this lesson you will be able to:

- say what each of the seven plugins computes;
- pick the right one for a question such as "where is the strongest peak?" or "is there a soft-sand or gas indication?";
- work out by hand what each amplitude attribute returns for a few samples, and what `trace` returns for a longer trace;
- tell when `time_shift` is the right choice and what kind of value it gives you;
- compare two attributes by running the same case twice and reading both reports.

## Prerequisites

- A basic idea of amplitude versus offset (AVO) analysis, and of a seismic trace as a series of amplitude samples.
- An idea of the window: the contiguous range of samples an attribute looks at, for example "the 3rd to the 7th sample of the trace". The amplitude attributes work only on the samples inside it.
- Two terms used below:
  - An **analysis step** is one update round of the history-matching run.
  - The **data mismatch** measures the difference between the attribute computed from the model and the same attribute of the data you match against. `apex report` prints its history.
- Access to the `apex` command line from the APEX folder.
- A working run configuration: the TOML file you pass to `apex run`.

None of the plugins has an option, and that includes a window option. You do not set the window on the attribute plugin. When you copy a configuration that already runs and change only the name of the attribute plugin, everything else stays as it was. That is what you want when comparing attributes, because every attribute then looks at the same samples.

If your configuration names no AVO attribute plugin, the default, `rms`, is in use. To check that two copies of a configuration are a fair comparison, open both TOML files side by side and confirm that the only difference is the attribute plugin name.

## The plugins

One term first. **Two-way time** is the time a wave takes to travel down to a reflector and back up. Only `time_shift` works with times; all the others work with amplitudes.

None of these plugins has any options, so there is nothing to tune. You choose the behaviour by choosing the plugin.

| Plugin | What it returns |
|---|---|
| `max` | The most positive amplitude over the window (a peak). |
| `min` | The most negative amplitude over the window (a trough). |
| `mean` | The mean amplitude over the window. |
| `rms` | The root mean square amplitude over the window, `sqrt(mean(s²))`. This is the default. |
| `sum_negative` | The sum of the negative amplitudes over the window (a soft-sand or gas indicator). |
| `time_shift` | The two-way time to the reservoir's base. It is a time, so its mismatch is a mismatch of times, not of amplitudes. |
| `trace` | The whole trace: the samples in the window, zero outside it. |

## Steps

1. Decide the question you are asking.
2. Pick the plugin:
   - Strongest positive reflection: `max`.
   - Strongest negative reflection: `min`.
   - Overall bias of the window: `mean`.
   - Overall energy, regardless of sign: `rms`, the default.
   - Evidence of soft sand or gas: `sum_negative`.
   - The two-way time to the reservoir's base: `time_shift`.
   - The samples themselves, not a single number: `trace`.
3. Check that the plugin is installed:

   ```
   uv run apex plugins
   ```

   The AVO attribute plugins are the ones in the `avo_attributes` registry. The name you picked should be there, with no options. If it is not listed, it is not available in your installation, so pick another. For the full descriptions as JSON, add the `--json` flag:

   ```
   uv run apex plugins --json
   ```

4. Copy a run configuration that already works and save the copy under its own name, such as `config_max.toml`. In the copy, search the file for the plugin names (`rms`, `max`, `min`, `mean`, `sum_negative`, `time_shift`, `trace`). The attribute setting is the line, inside quotes, whose value is one of those names. Change only the quoted value and keep everything else on the line and in the file exactly as it was. For example, if the line ends with the value `"rms"`, the edited line ends with `"max"` and nothing else changes. Add no options, because these plugins have none.

   If the search finds no such line, the configuration is using the default `rms`. To compare `rms` with another plugin, start from a configuration that does name an attribute plugin, for both runs, so that you edit the same line in each copy. Do not add an attribute line to a configuration by guesswork.

5. Start the run:

   ```
   uv run apex run config_max.toml
   ```

   Without `--max-steps`, the command sets no limit: the run goes on until it finishes under its configuration, or until you stop it with `apex stop`. To stop after a chosen number of analysis steps, use `--max-steps`. For example, to stop after four steps:

   ```
   uv run apex run config_max.toml --max-steps 4
   ```

   Progress is shown on standard error. Use `--no-progress` to turn it off (`--progress` is the default; both `apex run` and `apex resume` accept it).

6. Find the run directory. `apex report`, `apex resume` and `apex stop` each take the directory of a run as their argument; in the commands below, `RUN_DIR` stands for that directory. To see the runs APEX has catalogued, oldest first, use:

   ```
   uv run apex runs list
   ```

   The run you just started is the last entry in the list. Use its directory in place of `RUN_DIR`. The list is read from the services root, which by default is `$APEX_HOME`, or `~/.apex/service` when that variable is not set. If your runs are catalogued in a different folder, give that folder with `--root`:

   ```
   uv run apex runs list --root ~/.apex/service
   ```

   Write down which run directory belongs to which configuration file, for example in a text file next to your configuration copies.

7. Continue a stopped or interrupted run from its last checkpoint with `apex resume`:

   ```
   uv run apex resume RUN_DIR
   ```

   `apex resume` accepts `--max-steps` too, so you can stop it again after a chosen number of analysis steps:

   ```
   uv run apex resume RUN_DIR --max-steps 8
   ```

   After any resume, run `apex report` and count the mismatch values it lists. That count, not the number you typed, tells you how many steps the run holds and what you can compare.

8. Look at the result. `apex report` prints the data mismatch history and the performance metrics of a run:

   ```
   uv run apex report RUN_DIR
   ```

   Add `--plots` to also write the result figures as PNG and PDF. They go to `RUN_DIR/report` unless you give another directory with `--output`. `--font-size` sets the font size of the figures in points (default 12.0):

   ```
   uv run apex report RUN_DIR --plots --output figures
   ```

9. To compare two plugins, make one copy of the configuration per plugin and change only the attribute plugin in each copy. Start both runs the same way, with the same `--max-steps` value:

   ```
   uv run apex run config_rms.toml --max-steps 4
   uv run apex run config_max.toml --max-steps 4
   ```

   Run `apex report` on each run directory and count the mismatch values each report lists. Compare histories only over the steps both runs have.

   To bring both runs further, resume each one with the same limit, then read both reports again and count the values again:

   ```
   uv run apex resume RUN_DIR_RMS --max-steps 8
   uv run apex resume RUN_DIR_MAX --max-steps 8
   ```

   If the two reports list a different number of values, compare only the first steps that both histories have. Never continue just one of the two and then compare the full histories.

   Then read two things in each report: the final mismatch, and whether the history is still falling at the last step or has flattened out. A simple rule of thumb, once a history lists at least four values: compare the last value with the one three places earlier, and treat the history as flattened when it changed by less than 5% of the earlier value. With fewer values, continue the run before applying it.

   The amplitude attributes `max`, `min`, `mean`, `rms` and `sum_negative` are different statistics of the same samples, so their mismatch values are not interchangeable numbers. Compare the shape of the histories, not the raw values. `trace` returns samples and `time_shift` returns a time, so do not compare their mismatch values with those of the amplitude attributes at all.

   To stop a run that is going, use `uv run apex stop RUN_DIR`. It asks the run to stop at its next checkpoint, so the run may continue briefly before it stops. `apex resume` then continues it.

## Worked example

### Reading two histories

The numbers below are invented to show the pattern. Suppose the reports of two runs list these mismatch values for the same six steps:

| Step | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| `rms` run | 9.0 | 5.1 | 4.2 | 4.1 | 4.1 | 4.1 |
| `max` run | 12.0 | 9.5 | 7.4 | 5.9 | 4.8 | 3.9 |

Apply the rule from step 9 by comparing step 6 with step 3:

- `rms`: (4.2 − 4.1) / 4.2 = 0.1 / 4.2, about 2.4%. That is under 5%, so the history has flattened.
- `max`: (7.4 − 3.9) / 7.4 = 3.5 / 7.4, about 47%. The history is still falling.

The `max` run may be worth continuing. If you do, resume both runs with the same `--max-steps` limit, count the values in each report, and compare them only over the steps both reports have.

Do not conclude that `max` is the better attribute because its final value is lower. The two values are different statistics and are not comparable. The only safe conclusion is that the `max` run has not flattened yet and the `rms` run has.

### Amplitude attributes by hand

Suppose the window contains five samples:

```
0.2  -0.5  0.4  -0.1  0.6
```

- `max`: the largest value is **0.6**.
- `min`: the smallest value is **-0.5**.
- `mean`: (0.2 − 0.5 + 0.4 − 0.1 + 0.6) / 5 = 0.6 / 5 = **0.12**.
- `rms`: the squares are 0.04, 0.25, 0.16, 0.01 and 0.36, which sum to 0.82. The mean is 0.164, and its square root is about **0.405**.
- `sum_negative`: the negative samples are -0.5 and -0.1, so the sum is **-0.6**.

Notice that `mean` is small (0.12) even though the window contains large swings. `rms` (about 0.405) reflects the size of those swings, because squaring removes the sign.

### The `trace` plugin on a longer trace

`trace` keeps the samples in the window and sets the samples outside it to zero. Take a trace of nine samples and a window that covers the 3rd to the 7th sample:

```
Input trace:   0.1  -0.3   0.2  -0.5   0.4  -0.1   0.6   0.3  -0.2
Window:                    [ 0.2  -0.5   0.4  -0.1   0.6 ]
Output (trace): 0    0     0.2  -0.5   0.4  -0.1   0.6    0     0
```

The five samples inside the window are kept unchanged. The four outside it are set to **0**.

### The `time_shift` plugin

`time_shift` returns the two-way time to the reservoir's base. It does not average or sum amplitudes, and it has no options, so you give it no value yourself.

For example, if the model puts the base of the reservoir at 2.10 s, the attribute for that model is 2.10 s. The mismatch for this plugin is therefore a mismatch of times, not of amplitudes.

There is no sample arithmetic to check by hand, and you cannot compare its mismatch with that of the amplitude attributes. You judge it the same way as the others: read the mismatch history with `apex report` and see whether it falls and then flattens.

Choose it when your question is about *when* the reservoir's base appears in two-way time, rather than *how strong* the amplitude is. "How deep in time is the base of the reservoir?" is a question for `time_shift`, while "is the reflection from the reservoir stronger?" is a question for `max` or `rms`.

## Pitfalls

- **Expecting options.** These plugins have none, so there is no threshold, window or other parameter to set on them. A setting you add anyway is not valid for the plugin. Remove it and choose a different plugin to get different behaviour.
- **Changing more than the plugin name when comparing.** Swap only the plugin name and compare the two files to confirm nothing else differs.
- **Using `mean` to judge strength.** Positive and negative samples cancel in the mean. Use `rms` for overall energy.
- **Confusing `min` with `sum_negative`.** `min` is one value, the deepest trough. `sum_negative` adds up every negative sample, so it reflects all of them.
- **Forgetting that `rms` is the default.** If you want a peak or trough, choose `max` or `min` explicitly.
- **Reading `trace` as a single number.** It returns samples. Inside the window they are unchanged, and outside it they are zero.
- **Mixing up `time_shift` with an amplitude attribute.** It returns a two-way time, so do not average it with, or plot it on the same scale as, amplitudes.
- **Comparing mismatch values across attributes.** Compare the shape of the histories, and never compare `trace` or `time_shift` runs with amplitude runs.
- **Comparing runs of different length.** Count the values in each report before you compare, resume both runs with the same limit, not just one, and compare only the steps both have.
- **Assuming what `--max-steps` adds on resume.** Count the values in the report after the resume instead of relying on the number you typed.
- **Applying the flattening rule too early.** It needs at least four values in the history.
- **Letting two runs get mixed up.** Give each configuration copy its own name and note which run directory came from which; `uv run apex runs list` shows the catalogued runs, oldest first.
- **Treating `sum_negative` as proof.** It is an indicator of soft sand or gas, not a confirmation. Compare it with other evidence.
- **Picking a plugin from another registry.** `uv run apex plugins` lists plugins from every registry. For example, `run` in the `surrogate_designs` registry is not an AVO attribute. Only the plugins in the `avo_attributes` registry belong where your configuration names the attribute plugin.

## What to read next

- Try the comparison from step 9 on a small case of your own: start both configurations with `--max-steps 4`, read each with `uv run apex report RUN_DIR`, and compare the histories over the steps both have.
- Use `uv run apex stop RUN_DIR` to pause a run at its next checkpoint when you want to look at a partial history, and `uv run apex resume RUN_DIR` to continue it.
