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

A **history-matching run** adjusts a model until its results agree with the data you match against. The `avo_attributes` plugins decide which quantity APEX computes from the model's data for that comparison. The difference between that quantity and the same quantity from your data is the **data mismatch**. A different attribute gives a different mismatch.

`uv run apex plugins` lists every plugin with its options. The `avo_attributes` registry holds seven plugins: `max`, `mean`, `min`, `rms`, `sum_negative`, `time_shift` and `trace`. Most of them reduce the samples of a trace inside a **window** to one amplitude attribute. The window is the contiguous range of samples the attribute looks at. Your run configuration sets it, not the plugin. `trace` returns the windowed trace itself. `time_shift` returns a **two-way time** instead of an amplitude. Two-way time is the time a wave takes to travel down to a reflector and back up.

Terms used below:

- The **reservoir's base** is the lower boundary of the reservoir layer.
- A **time shift** is how much earlier or later that base appears, in two-way time, in the model than in the data. The `time_shift` plugin supplies the model's side of that comparison.
- An **analysis step** is one pass of the run's analysis, the unit that `--max-steps` counts. You do not need to know how many mismatch values one step adds to the history. You only compare the history lengths in the report.
- A **checkpoint** is a point where the run saves its state. `apex resume` continues from the last checkpoint, and `apex stop` takes effect at the next one.
- The **mismatch history** is the list of data mismatch values that `apex report` prints for a run.
- The **services root** is the folder where APEX records the runs it has started. `apex runs list` reads its list from there.

## Goal

By the end of this lesson you will be able to:

- say what each of the seven plugins computes;
- pick the right one for a question such as "how strong is the strongest positive peak?" or "is there a soft-sand or gas indication?";
- work out by hand what each amplitude attribute returns for a few samples, and what `trace` returns for a longer trace;
- tell when `time_shift` is the right choice and what kind of value it gives you;
- read the mismatch history that `apex report` prints, and compare two runs fairly.

Note that `max` returns the amplitude of the peak, not its position in time. None of the seven plugins reports where in the window a peak lies.

## Prerequisites

- A basic idea of amplitude versus offset (AVO) analysis, and of a seismic trace as a series of amplitude samples.
- An idea of the window: the contiguous range of samples an attribute looks at, for example "the 3rd to the 7th sample of the trace". The attributes work only on the samples inside it.
- Access to the `apex` command line from the APEX folder.
- A working run configuration: the TOML file you pass to `apex run`.

### Where the window comes from

None of the seven plugins has an option, and that includes a window option. You cannot set a window on a plugin, and changing the plugin never changes the window. The window is part of the setup of your run, which is the configuration you pass to `apex run`. The plugin only receives it. `uv run apex plugins` does not show it, because it lists plugins and their options only.

The windows in the hand examples below (five samples, or the 3rd to the 7th sample of nine) are only illustrations chosen to keep the arithmetic short. They are not the window of any real run.

## The plugins

There is nothing to tune: you choose the behaviour by choosing the plugin. Six of them return amplitudes (or, for `trace`, the windowed samples); `time_shift` returns a time.

| Plugin | What it returns |
|---|---|
| `max` | The most positive amplitude over the window (a peak). |
| `min` | The most negative amplitude over the window (a trough). |
| `mean` | The mean amplitude over the window. |
| `rms` | The root mean square amplitude over the window, `sqrt(mean(s²))`. This is the default. |
| `sum_negative` | The sum of the negative amplitudes over the window (a soft-sand or gas indicator). |
| `time_shift` | The two-way time to the reservoir's base. Comparing it with the same time from the data gives the time shift. It is a time, not an amplitude. |
| `trace` | The whole trace: the samples in the window, zero outside it. |

## Steps

1. Decide the question you are asking.
2. Pick the plugin:
   - Strongest positive reflection: `max`.
   - Strongest negative reflection: `min`.
   - Overall bias of the window: `mean`.
   - Overall energy, regardless of sign: `rms`, the default.
   - Evidence of soft sand or gas: `sum_negative`.
   - The two-way time to the reservoir's base, to measure the time shift: `time_shift`.
   - The samples themselves, not a single number: `trace`.
3. Check that the plugin is installed:

   ```
   uv run apex plugins
   ```

   The AVO attribute plugins are the ones in the `avo_attributes` registry. The name you picked should be there, with no options. If it is not listed, it is not available in your installation, so pick another. For the full descriptions as JSON, add `--json`:

   ```
   uv run apex plugins --json
   ```

4. Prepare the configuration. Save a copy of a run configuration that already works under its own name, such as `config_max.toml`. Then change only the AVO attribute.

   **How to recognise the attribute line.** Open the copy and look for a line whose value is exactly one of the seven plugin names (`max`, `mean`, `min`, `rms`, `sum_negative`, `time_shift` or `trace`), for example the value `"rms"` in quotes. The key on the left of that line is whatever your configuration uses. Leave the key and the section it sits in untouched, and replace only the value with the plugin you picked, written exactly as in the table above. Add no options, because these plugins have none.

   **If the configuration has no such line.** The attribute is then not chosen explicitly, and the run uses the default, `rms`. This is not an error. To get another plugin you must add an attribute line, written in the same form as the attribute line of any configuration that names one. Copy the key, its section and the quoting from that configuration, and put your plugin name as the value. Do not guess a key name.

   Before comparing two runs, check that the attribute is the only difference between the two files.

5. Start the run:

   ```
   uv run apex run config_max.toml
   ```

   Without `--max-steps` no step limit is set. To limit the number of analysis steps, for example to four:

   ```
   uv run apex run config_max.toml --max-steps 4
   ```

   The run works in the foreground, so this terminal is busy until it ends or reaches the step limit. Progress is shown on standard error. Use `--no-progress` to turn it off (`--progress` is the default; both `apex run` and `apex resume` accept it).

6. Find the run directory. `apex report`, `apex resume` and `apex stop` each take the directory of a run as their argument; below, `RUN_DIR` stands for it. To see the runs APEX has catalogued, oldest first:

   ```
   uv run apex runs list
   ```

   Because the terminal that started the run is busy, run this command from a second terminal opened in the APEX folder while the run is in progress, or in the first terminal once the run has finished. Either way the list is oldest first, so the run you just started is the last entry, even after it has finished. Look at the list right after you start each run and write down its directory next to the configuration file name you used, so that runs and configurations stay paired.

   The list is read from the services root. By default that is the folder in the environment variable `$APEX_HOME`, or `~/.apex/service` when that variable is not set. If printing `$APEX_HOME` in your shell gives a folder, that is your services root; if it gives an empty line, the default `~/.apex/service` is used. If `apex runs list` prints no runs even though you have started some, you are most likely looking at the wrong services root. Runs started in another session, or with another `$APEX_HOME`, are catalogued elsewhere. Give that folder with `--root`:

   ```
   uv run apex runs list --root ~/.apex/service
   ```

   `apex runs list` also accepts `--annotation` with a `key=value` pair to show only runs with that annotation.

   To pause a running run, use that second terminal as well:

   ```
   uv run apex stop RUN_DIR
   ```

   The run stops at its next checkpoint, so it may continue briefly before stopping.

7. Continue a stopped or interrupted run from its last checkpoint:

   ```
   uv run apex resume RUN_DIR
   ```

   `apex resume` accepts `--max-steps` too:

   ```
   uv run apex resume RUN_DIR --max-steps 8
   ```

   The option stops the run after that many analysis steps. You do not need to work out whether the number counts all steps of the run or only the steps of this resume, and you do not need to know how many values one step adds. All you need is the length of the mismatch history, which the report shows. Run `apex report` before the resume and note how many values its mismatch history has. Run it again afterwards and compare the two counts. If the second count is larger, the resume added history. If it is the same, resume again with a larger limit.

8. Look at the result. `apex report` prints the mismatch history and the performance metrics of a run:

   ```
   uv run apex report RUN_DIR
   ```

   The output has two parts: the mismatch history, which is the list of data mismatch values of the run, and the performance metrics. Read the mismatch history. Its values are the ones you count and compare in this lesson, and the number of values is the length of the history. The sketch below uses invented values and a simplified layout to show what to look for; the exact wording and spacing in your output will differ:

   ```
   Data mismatch history        <- the part to read and count
     9.0  5.1  4.2  4.1  4.1  4.1

   Performance metrics          <- not part of the history
     ...
   ```

   Here the history holds six values. Count only the values of the mismatch history, never the numbers of the performance metrics.

   Add `--plots` to also write the result figures as PNG and PDF. They go to `RUN_DIR/report` unless you give another directory with `--output`. `--font-size` sets the font size in points (default 12.0):

   ```
   uv run apex report RUN_DIR --plots --output figures
   ```

9. To compare two plugins, make one configuration per plugin that differs only in the attribute. Start both runs the same way, with the same `--max-steps` value:

   ```
   uv run apex run config_rms.toml --max-steps 4
   uv run apex run config_max.toml --max-steps 4
   ```

   Run `apex report` on each run directory and count the values in each mismatch history. To bring both runs further, resume each with the same limit and count again:

   ```
   uv run apex resume RUN_DIR_RMS --max-steps 8
   uv run apex resume RUN_DIR_MAX --max-steps 8
   ```

   If the two reports list a different number of values, compare only the leading values both have. Never continue just one run and then compare the full histories.

   In each report, read the final mismatch and whether the history is still falling at the end or has flattened out. The following is a rule of thumb of this lesson, not a feature of APEX. It needs a history of at least four values. Compare the last value with the value three places earlier (so a four-value history compares the 4th with the 1st). Treat the history as flattened when it changed by less than 5% of the earlier value. With fewer than four values, continue the run first.

   `max`, `min`, `mean`, `rms` and `sum_negative` are different statistics of the same samples, so their mismatch values are not interchangeable. Compare the shape of the histories, not the raw values. `trace` returns samples and `time_shift` returns a time, so never compare their mismatch values with those of the amplitude attributes.

## Worked example

### Reading two histories

The numbers are invented to show the pattern. Suppose the mismatch histories of two runs hold these six values:

| Position | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| `rms` run | 9.0 | 5.1 | 4.2 | 4.1 | 4.1 | 4.1 |
| `max` run | 12.0 | 9.5 | 7.4 | 5.9 | 4.8 | 3.9 |

The last value is the 6th, so compare it with the 3rd:

- `rms`: (4.2 − 4.1) / 4.2, about 2.4%. Under 5%, so the history has flattened.
- `max`: (7.4 − 3.9) / 7.4, about 47%. The history is still falling.

Do not conclude that `max` is the better attribute because its final value is lower: the two values are different statistics. The only safe conclusion is that the `max` run has not flattened yet and the `rms` run has.

So continue the `max` run. Do it in three moves:

1. **Note the length before.** You already counted six values in the `max` history above. Write that number down.
2. **Resume.** The limit 10 is only an illustration, not a recommended value.

   ```
   uv run apex resume RUN_DIR_MAX --max-steps 10
   ```

3. **Count again.** Run the report and count the values in the mismatch history:

   ```
   uv run apex report RUN_DIR_MAX
   ```

   What you should see is a history longer than the six values you noted. If the count did not grow, the limit 10 did not take the run beyond what it had already done. Resume again with a larger limit, for example 20, and count once more. Repeat until the history has grown.

When the history has grown, apply the 5% rule again: if the last value changed by less than 5% compared with the one three places earlier, the history has flattened; if not, resume again. Because only the `max` run was continued, compare it with the `rms` run only over the values both have (here, the first six).

### Amplitude attributes by hand

Suppose the window (an illustration, as noted above) contains five samples:

```
0.2  -0.5  0.4  -0.1  0.6
```

- `max`: the largest value is **0.6**.
- `min`: the smallest value is **-0.5**.
- `mean`: (0.2 − 0.5 + 0.4 − 0.1 + 0.6) / 5 = 0.6 / 5 = **0.12**.
- `rms`: the squares are 0.04, 0.25, 0.16, 0.01 and 0.36, which sum to 0.82. The mean is 0.164 and its square root is about **0.405**.
- `sum_negative`: the negative samples are -0.5 and -0.1, so the sum is **-0.6**.

`mean` is small (0.12) even though the window contains large swings. `rms` (about 0.405) reflects their size, because squaring removes the sign.

### The `trace` plugin on a longer trace

`trace` keeps the samples in the window and sets the samples outside it to zero. Take a trace of nine samples and a window covering the 3rd to the 7th sample:

```
Input trace:   0.1  -0.3   0.2  -0.5   0.4  -0.1   0.6   0.3  -0.2
Window:                    [ 0.2  -0.5   0.4  -0.1   0.6 ]
Output (trace): 0    0     0.2  -0.5   0.4  -0.1   0.6    0     0
```

The five samples inside the window are kept unchanged. The four outside it become **0**.

### The `time_shift` plugin

For the model, the `time_shift` plugin returns the two-way time to the reservoir's base. The data mismatch is then formed by comparing this time with the corresponding time from the data, so it measures how far apart the two times are. The plugin returns a time, never an amplitude, so its mismatch is not comparable with that of the amplitude attributes.

The times below are invented. Suppose the model puts the base at 2.000 s and the data put it at 2.012 s. Comparing the two gives a time shift of about 0.012 s. The plugin says nothing about how strong the reflection is.

Choose it when your question is about *when* the reservoir's base appears, rather than *how strong* the amplitude is. "How deep in time is the base?" is a question for `time_shift`; "is the reflection stronger?" is a question for `max` or `rms`.

## Pitfalls

- **Expecting options.** These plugins have none, so there is no threshold, window or other parameter to set on them. Choose a different plugin to get different behaviour.
- **Trying to set the window on the plugin.** The window comes from your run's configuration, not from the plugin.
- **Taking the hand-example windows as real.** They are only illustrations.
- **Expecting `max` or `min` to tell you where a peak is.** They return the amplitude only, not the position of the peak or trough in the window.
- **Guessing how the attribute is written.** Start from a working configuration and replace only the plugin name in the value of the attribute line. If the configuration has none, it runs with `rms`; to choose another plugin, copy the form of an attribute line from a configuration that has one rather than inventing a key.
- **Changing more than the attribute when comparing.** Compare the two files to confirm nothing else differs.
- **Using `mean` to judge strength.** Positive and negative samples cancel in the mean. Use `rms` for overall energy.
- **Confusing `min` with `sum_negative`.** `min` is one value, the deepest trough. `sum_negative` adds up every negative sample.
- **Forgetting that `rms` is the default.** A configuration that names no attribute runs with `rms`. If you want a peak or trough, choose `max` or `min` explicitly.
- **Reading `trace` as a single number.** It returns samples: unchanged inside the window, zero outside it.
- **Mixing up `time_shift` with an amplitude attribute.** It returns a two-way time, so do not average it with, or plot it on the same scale as, amplitudes.
- **Comparing mismatch values across attributes.** Compare the shape of the histories, and never compare `trace` or `time_shift` runs with amplitude runs.
- **Comparing runs of different length.** Count the values in each report, resume both runs with the same limit, and compare only the values both have.
- **Trying to work out what `--max-steps` counts.** You do not need to. Count the values in the report before and after the resume, as in step 7 and the worked example. The limit 10 there is only an illustration.
- **Applying the flattening rule too early.** The rule of thumb needs at least four values in the history.
- **Letting two runs get mixed up.** Give each configuration its own name, and note the run directory right after you start each run.
- **Running `apex runs list` in the busy terminal.** While a run is in the foreground, open a second terminal for it, or wait until the run has ended.
- **Reading an empty `apex runs list` as "no runs exist".** It more likely means the wrong services root. Check the value of `$APEX_HOME` and, if needed, pass `--root`.
- **Treating `sum_negative` as proof.** It is an indicator of soft sand or gas, not a confirmation. Compare it with other evidence.
- **Picking a plugin from another registry.** `uv run apex plugins` lists plugins from every registry. For example, `run` in the `surrogate_designs` registry is not an AVO attribute. Only plugins in the `avo_attributes` registry belong where your configuration names the attribute.

## What to read next

- Try the comparison from step 9 on a small case of your own: start both configurations with `--max-steps 4`, read each with `uv run apex report RUN_DIR`, and compare the histories over the values both have.
- Use `uv run apex stop RUN_DIR` from a second terminal to pause a run at its next checkpoint when you want to look at a partial history, and `uv run apex resume RUN_DIR` to continue it.
