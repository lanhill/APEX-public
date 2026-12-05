---
audience: public
items:
  - cli:apex plugins
  - cli:apex report
  - cli:apex resume
  - cli:apex run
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

The `avo_attributes` plugins decide which quantity APEX computes from the model's data and compares with the data you matched against in a history-matching run. A different attribute gives a different mismatch.

There are seven plugins: `max`, `mean`, `min`, `rms`, `sum_negative`, `time_shift` and `trace`. Most of them reduce the samples of a trace inside a window to one amplitude attribute. `trace` returns the windowed trace itself, and `time_shift` returns a two-way time instead of an amplitude.

## Goal

By the end of this lesson you will be able to:

- say what each of the seven plugins computes over a window;
- pick the right one for a question such as "where is the strongest peak?" or "is there a soft-sand or gas indication?";
- work out by hand what each amplitude attribute returns for a few samples, and what `trace` returns for a longer trace;
- tell when `time_shift` is the right choice and what kind of value it gives you;
- compare two attributes by running the same case twice and reading both reports.

## Prerequisites

- A basic idea of amplitude versus offset (AVO) analysis, and of a seismic trace as a series of amplitude samples.
- An idea of the window: the contiguous range of samples an attribute looks at, for example "the 3rd to the 7th sample of the trace". The attribute works only on the samples inside it.
- Two terms used below:
  - An **analysis step** is one update round of the history-matching run.
  - The **data mismatch** is the measure of how far the attribute computed from the model is from the same attribute of the data you match against. A history-matching run tries to make it smaller.
- Access to the `apex` command line from the APEX folder.
- A working run configuration (the TOML file you pass to `apex run`).

None of the plugins has an option, and that includes a window option. You do not set the window on the attribute plugin. The window comes with the run configuration you start from. When you copy a configuration that already runs and change only the attribute plugin's name, everything else stays as it was, the window included. That is what you want when comparing attributes, because every attribute then looks at the same samples.

In your working configuration, look for the line that names the AVO attribute plugin. If there is no such line, the default, `rms`, is in use. To use another attribute, you add a line that names it. To check that two copies of a configuration are a fair comparison, open both TOML files side by side and confirm that the only difference is the attribute plugin name.

## The plugins

None of these plugins has any options, so there is nothing to tune. You choose the behaviour by choosing the plugin.

| Plugin | What it returns over the window |
|---|---|
| `max` | The most positive amplitude (a peak). |
| `min` | The most negative amplitude (a trough). |
| `mean` | The mean amplitude. |
| `rms` | The root mean square amplitude, `sqrt(mean(s²))`. This is the default. |
| `sum_negative` | The sum of the negative amplitudes (a soft-sand or gas indicator). |
| `time_shift` | The two-way time to the reservoir's base, used for the time shift. |
| `trace` | The whole trace: the samples in the window, zero outside it. |

Two-way time is the time a wave takes to travel down to a reflector and back up. With `time_shift`, the plugin returns this time for the model, and the quantity compared is a time, not an amplitude. A mismatch means the model's time and the data's time differ.

## Steps

1. Decide the question you are asking of the window.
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

   `apex plugins` lists every plugin with its options. Look for the `avo_attributes` plugins: the name you picked should be there, with no options. If it is not listed, it is not available in your installation, so pick another. For the full descriptions as JSON, add the `--json` flag:

   ```
   uv run apex plugins --json
   ```

4. Copy a run configuration that already works. In the copy, find the line that names the AVO attribute plugin (for example `rms`) and replace only that name with the plugin you picked (for example `max`). If the file has no such line, the default `rms` is used, so add a line naming your plugin where the attribute plugin is named in your other configurations. Add no options, because these plugins have none, and leave everything else, the window included, unchanged. Save each copy under its own name, such as `config_max.toml`, so the copies stay apart.
5. Start the run:

   ```
   uv run apex run config_max.toml
   ```

   To stop after a chosen number of analysis steps, use `--max-steps`. For example, to stop after one step:

   ```
   uv run apex run config_max.toml --max-steps 1
   ```

   Progress is shown on standard error. Use `--no-progress` to turn it off (`--progress` is the default; both `apex run` and `apex resume` accept it).

   Continue a stopped or interrupted run from its last checkpoint with `apex resume` and the directory of the run (`RUN_DIR` stands for that directory):

   ```
   uv run apex resume RUN_DIR
   ```

   `apex resume` also accepts `--max-steps`. Without it, the number of steps is not limited by the command.
6. Look at the result. Keep a note of which run directory belongs to which configuration file, for example in a text file next to your configuration copies, because every later command takes the run directory. `apex report` prints the data mismatch history and the performance metrics of a run:

   ```
   uv run apex report RUN_DIR
   ```

   The mismatch history is a list of mismatch values, one per analysis step, so its length is the number of steps the run has taken. Add `--plots` to also write the result figures as PNG and PDF. They go to `RUN_DIR/report` unless you give another directory with `--output`. `--font-size` sets the font size of the figures in points (default 12.0):

   ```
   uv run apex report RUN_DIR --plots --output figures
   ```

7. To compare two plugins, make one copy of the configuration per plugin and change only the attribute plugin in each copy. Start both runs the same way, with the same `--max-steps` value:

   ```
   uv run apex run config_rms.toml --max-steps 3
   uv run apex run config_max.toml --max-steps 3
   ```

   Run `apex report` on each run directory and count the entries in each mismatch history. Compare histories only over the steps both runs have. To look further, continue both runs by the same amount, for example `uv run apex resume RUN_DIR --max-steps 3` on each one, then report again and recount. Never continue just one of the two and then compare the full histories. If that happens, compare only the first steps that both histories have.

   Then read two things in each report: the final mismatch, and whether the history is still falling at the last step or has flattened out. A rule you can apply: compare the last mismatch with the one three steps earlier, and treat the history as flattened when it changed by less than 5% of the earlier value.

   The amplitude attributes `max`, `min`, `mean`, `rms` and `sum_negative` are different statistics of the same samples, so their mismatch values are not interchangeable numbers. Compare the shape of the histories, not the raw values. `trace` returns samples and `time_shift` returns a time, so do not compare their mismatch values with those of the amplitude attributes at all.

   To stop a run that is going, use `uv run apex stop RUN_DIR`. It asks the run to stop at its next checkpoint, and `apex resume` continues it.

## Worked example

### Reading two histories

The numbers below are invented to show the pattern. Both runs have the same six steps, and the mismatch after each is:

| Step | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| `rms` run | 9.0 | 5.1 | 4.2 | 4.1 | 4.1 | 4.1 |
| `max` run | 12.0 | 9.5 | 7.4 | 5.9 | 4.8 | 3.9 |

Apply the rule from step 7 by comparing step 6 with step 3:

- `rms`: (4.2 − 4.1) / 4.2 = 0.1 / 4.2, about 2.4%. That is under 5%, so the history has flattened.
- `max`: (7.4 − 3.9) / 7.4 = 3.5 / 7.4, about 47%. The history is still falling.

The `max` run may be worth continuing. If you do, continue the `rms` run by the same number of steps, or compare the two only over their first six steps. Otherwise the two histories have different lengths and the comparison is unfair.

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

`time_shift` returns the two-way time to the reservoir's base. It does not average or sum amplitudes, and it has no options, so you give it no value yourself. Its result is a time, so its mismatch is a mismatch of times, not of amplitudes. There is no sample arithmetic to check by hand.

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
- **Comparing runs of different length.** Count the steps in each report before you compare, and continue both runs by the same amount, not just one.
- **Letting two runs get mixed up.** Give each configuration copy its own name and note which run directory came from which.
- **Treating `sum_negative` as proof.** It is an indicator of soft sand or gas, not a confirmation. Compare it with other evidence.

## What to read next

- Try the comparison from step 7 on a small case of your own: start both configurations with `--max-steps 1`, read each with `uv run apex report RUN_DIR`, and compare the first steps of the histories. Then continue both with `uv run apex resume RUN_DIR --max-steps 1` and compare again.
- Use `uv run apex stop RUN_DIR` to pause a run at its next checkpoint when you want to look at a partial history.
- `uv run apex plugins` also lists plugins from other registries. For example, `run` in the `surrogate_designs` registry is not an AVO attribute and does not belong in the attribute line of your configuration.
