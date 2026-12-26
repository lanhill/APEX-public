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

`apex plugins` lists every plugin with its options. You type it as `uv run apex plugins` from the APEX folder. Plugins are grouped into **registries**: a registry is a named group of plugins of one kind. The `avo_attributes` registry holds seven plugins: `max`, `mean`, `min`, `rms`, `sum_negative`, `time_shift` and `trace`. Most of them reduce the samples of a trace inside a **window** to one amplitude attribute. The window is the contiguous range of samples the attribute looks at. Your run configuration sets it, not the plugin. `trace` returns the windowed trace itself. `time_shift` works with a **two-way time** instead of an amplitude. Two-way time is the time a wave takes to travel down to a reflector and back up.

Terms used below:

- The **reservoir's base** is the lower boundary of the reservoir layer.
- The **baseline** is the date of an earlier survey that later ones are compared with. A later survey is called a **vintage**.
- A **time shift** is the change of the two-way time to that base from the baseline to a vintage. With `time_shift`, both your data and the model's values are such changes, in seconds.
- An **analysis step** is one pass of the run's analysis, the unit that `--max-steps` counts. You do not need to know how many mismatch values one step adds to the history. You only compare the history lengths in the report.
- A **checkpoint** is a point where the run saves its state. `apex resume` continues from the last checkpoint, and `apex stop` takes effect at the next one.
- The **mismatch history** is the list of data mismatch values that `apex report` prints for a run.
- The **services root** is the folder where APEX records the runs it has started. `apex runs list` reads its list from there.

## Goal

By the end of this lesson you will be able to:

- say what each of the seven plugins computes;
- pick the right one for a question such as "how strong is the strongest positive peak?" or "is there a soft-sand or gas indication?";
- work out by hand what each amplitude attribute returns for a few samples, and what `trace` returns for a longer trace;
- tell when `time_shift` is the right choice, what kind of value it gives you and what else it needs;
- read the mismatch history that `apex report` prints, and compare two runs fairly.

Note that `max` returns the amplitude of the peak, not its position in time. None of the seven plugins reports where in the window a peak lies.

## Prerequisites

- A basic idea of amplitude versus offset (AVO) analysis, and of a seismic trace as a series of amplitude samples.
- An idea of the window: the contiguous range of samples an attribute looks at, for example "the 3rd to the 7th sample of the trace". The attributes work only on the samples inside it.
- Access to the `apex` command line from the APEX folder.
- For the steps that start runs: a working history-matching configuration for your case, which is the TOML file you pass to `apex run`, and which names an AVO attribute. Get it before you start. If you do not already have one, ask the person who set up your case or your APEX installation for the file and for the line in it that names the attribute. The names `config_max.toml` and `config_rms.toml` used below are names you give to your own copies of that file. You can read the plugin descriptions and do the hand examples without it.

### Where the window comes from

None of the seven plugins has an option, and that includes a window option. You cannot set a window on a plugin, and changing the plugin never changes the window. The window is part of the setup of your run, which is the configuration you pass to `apex run`. The plugin only receives it. `uv run apex plugins` does not show it, because it lists plugins and their options only.

The windows in the hand examples below (five samples, or the 3rd to the 7th sample of nine) are only illustrations chosen to keep the arithmetic short. They are not the window of any real run.

## The plugins

There is nothing to tune: you choose the behaviour by choosing the plugin. Five of them return an amplitude value, `trace` returns the windowed samples, and `time_shift` returns a time.

| Plugin | What it returns |
|---|---|
| `max` | The most positive amplitude over the window (a peak). |
| `min` | The most negative amplitude over the window (a trough). |
| `mean` | The mean amplitude over the window. |
| `rms` | The root mean square amplitude over the window, `sqrt(mean(s²))`. This is the default. |
| `sum_negative` | The sum of the negative amplitudes over the window (a soft-sand or gas indicator). |
| `time_shift` | The two-way time to the reservoir's base. The run compares its change from the baseline to each vintage with your data. It is a time, not an amplitude. |
| `trace` | The whole trace: the samples in the window, zero outside it. |

## Steps

1. Decide the question you are asking.
2. Pick the plugin:
   - Strongest positive reflection: `max`.
   - Strongest negative reflection: `min`.
   - Overall bias of the window: `mean`.
   - Overall energy, regardless of sign: `rms`, the default.
   - Evidence of soft sand or gas: `sum_negative`.
   - How the two-way time to the reservoir's base changed since the baseline: `time_shift`.
   - The samples themselves, not a single number: `trace`.
3. Check that the plugin is installed:

   ```
   uv run apex plugins
   ```

   The AVO attribute plugins are the ones in the `avo_attributes` registry. The name you picked should be there, with no options. If it is not listed, it is not available in your installation, so pick another. For the full descriptions as JSON, add `--json`:

   ```
   uv run apex plugins --json
   ```

4. Prepare the configuration. Copy your working configuration under a new name, such as `config_max.toml`. Keep the copy in the same folder as the original, in case the file refers to other files by relative path. Then change only the AVO attribute.

   **How to find the attribute line.** Search the copy for the seven plugin names in quotes, such as `"rms"`. The line you want has one of these names as its value, and its key, its section heading or a comment beside it should show that it chooses the AVO attribute. A matching word alone is not enough, since a value such as `"max"` or `"mean"` could mean something else. Replace only the value with the plugin you picked, written exactly as in the table above. Leave the key and the section untouched, and add no options.

   **Two plugins need more than this.** The other five are exchanged by changing the value alone.

   - `time_shift` also needs a `baseline` (an ISO date) and exactly one angle, such as `angles = [0]`, in the same section. Its data must be time shifts in seconds, not amplitudes. Without a baseline, or with several angles, the configuration is refused.
   - `trace` is not written as the attribute's value. Whole traces are chosen with `form = "traces"` in the same section, and the attribute line is then left out. The data must be traces too.

   **If you cannot tell which line it is, or find none.** Do not guess, and do not add a key or section. Ask the person who set up your case to point out the line, or to give you a configuration that has one. Until then you can run your unchanged configuration through steps 5 to 8, but skip the comparison in step 9.

   Before comparing two runs, check that the attribute is the only difference between the two files.

5. Start the run:

   ```
   uv run apex run config_max.toml
   ```

   Without `--max-steps` the command sets no step limit. To limit the number of analysis steps, for example to four:

   ```
   uv run apex run config_max.toml --max-steps 4
   ```

   Progress is shown on standard error. Use `--no-progress` to turn it off (`--progress` is the default; both `apex run` and `apex resume` accept it).

6. Find the run directory. `apex report`, `apex resume` and `apex stop` each take the directory of a run as their argument; below, `RUN_DIR` stands for it. To see the runs APEX has catalogued, oldest first:

   ```
   uv run apex runs list
   ```

   The run you started most recently is the last entry. Look at the list right after you start each run and write down its directory next to the configuration file name you used, so that runs and configurations stay paired. To do this while a run is still going, open a second terminal in the APEX folder.

   The list is read from the services root. By default that is the folder in the environment variable `$APEX_HOME`, or `~/.apex/service` when that variable is not set. If `apex runs list` prints no runs even though you have started some, you are most likely looking at the wrong services root. Runs started with another `$APEX_HOME` are catalogued elsewhere. Give that folder with `--root`:

   ```
   uv run apex runs list --root ~/.apex/service
   ```

   To pause a running run, use a second terminal:

   ```
   uv run apex stop RUN_DIR
   ```

   The run stops at its next checkpoint, so it may continue briefly before stopping.

7. Continue a stopped or interrupted run from its last checkpoint. A run that you limited with `--max-steps`, paused with `apex stop` or that was interrupted can be continued:

   ```
   uv run apex resume RUN_DIR
   ```

   `apex resume` accepts `--max-steps` too:

   ```
   uv run apex resume RUN_DIR --max-steps 8
   ```

   The option stops the run after that many analysis steps. To see whether a resume added anything, run `apex report` before it and note how many values the mismatch history has. Run it again afterwards and compare the two counts.

   **When to stop resuming.** If the count did not grow, the limit may have been too small. Resume once more without `--max-steps`, so that the command sets no limit, let it end by itself, and count again. If the history still has not grown, treat the run as finished: do not keep raising the limit, and work with the history you have. In the same way, a run that ended by itself, with no step limit, `apex stop` or interruption, has nothing to resume.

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

9. To compare two of the five amplitude plugins, make one configuration per plugin that differs only in the attribute. Start both runs the same way, with the same `--max-steps` value:

   ```
   uv run apex run config_rms.toml --max-steps 4
   uv run apex run config_max.toml --max-steps 4
   ```

   Run `apex report` on each run directory and count the values in each mismatch history. In each history, check whether it has flattened, using the rule below. What to resume depends on what you want to know:

   - **Has one run flattened?** You may resume that run alone. The rule looks only at its own history.
   - **How do the two runs compare over a longer history?** Resume both with the same limit:

     ```
     uv run apex resume RUN_DIR_RMS --max-steps 8
     uv run apex resume RUN_DIR_MAX --max-steps 8
     ```

   In either case, when two histories have a different number of values, compare them only over the leading values both have.

   **The flattening rule.** This is a rule of thumb of this lesson, not a feature of APEX. It needs a history of at least four values. Compare the last value with the value three places earlier (so a four-value history compares the 4th with the 1st). Treat the history as flattened when it changed by less than 5% of the earlier value. With fewer than four values, continue the run first.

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

The question now is whether the `max` run flattens, so resume that run alone:

1. **Note the length before.** The `max` history above has six values.
2. **Resume.** The limit 10 is only an illustration, not a recommended value.

   ```
   uv run apex resume RUN_DIR_MAX --max-steps 10
   ```

3. **Count again.** Run the report and count the values in the mismatch history:

   ```
   uv run apex report RUN_DIR_MAX
   ```

If the history is now longer than six values, apply the 5% rule again. If it has not flattened, you can resume again with a larger limit.

If the history still has six values, resume once without a limit and count again:

```
uv run apex resume RUN_DIR_MAX
```

If it still has six values, stop there. The run is to be treated as finished, and your conclusion is that its history was still falling when it ended.

However long the `max` history becomes, compare it with the `rms` run only over the values both have (here, the first six).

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

For the model, the `time_shift` plugin returns the two-way time to the reservoir's base. The run takes this time at the baseline and at each vintage, and compares the change between them with the time shifts in your data, so the mismatch measures how far apart the two changes are. The plugin returns a time, never an amplitude, so its mismatch is not comparable with that of the amplitude attributes.

The times below are invented. Suppose the model puts the base at 2.000 s at the baseline and at 2.012 s at the vintage. The model's time shift is then about 0.012 s. If your data say 0.010 s, the two differ by 0.002 s. The plugin says nothing about how strong the reflection is.

Choose it when your question is about how much earlier or later the reservoir's base appears since the baseline, rather than *how strong* the amplitude is. "Has the base moved in time?" is a question for `time_shift`; "is the reflection stronger?" is a question for `max` or `rms`.

## Pitfalls

- **Expecting options.** These plugins have none, so there is no threshold, window or other parameter to set on them. Choose a different plugin to get different behaviour.
- **Trying to set the window on the plugin.** The window comes from your run's configuration, not from the plugin.
- **Taking the hand-example windows as real.** They are only illustrations.
- **Expecting `max` or `min` to tell you where a peak is.** They return the amplitude only, not the position of the peak or trough in the window.
- **Guessing how the attribute is written.** Start from a working configuration that names an AVO attribute and replace only the plugin name in that line (`time_shift` and `trace` need more: see step 4). Do not invent a key or section.
- **Changing more than the attribute when comparing.** Compare the two files to confirm nothing else differs.
- **Using `mean` to judge strength.** Positive and negative samples cancel in the mean. Use `rms` for overall energy.
- **Confusing `min` with `sum_negative`.** `min` is one value, the deepest trough. `sum_negative` adds up every negative sample.
- **Forgetting that `rms` is the default.** If you want a peak or trough, choose `max` or `min` explicitly.
- **Reading `trace` as a single number.** It returns samples: unchanged inside the window, zero outside it.
- **Mixing up `time_shift` with an amplitude attribute.** It returns a two-way time, so do not average it with, or plot it on the same scale as, amplitudes.
- **Comparing mismatch values across attributes.** Compare the shape of the histories, and never compare `trace` or `time_shift` runs with amplitude runs.
- **Comparing histories of different length in full.** You may resume one run alone to see whether it flattens, but compare two runs only over the values both have. To compare them further, resume both with the same limit.
- **Raising the limit again and again.** If a resume without `--max-steps` adds no values, stop. The run has no more history to give you.
- **Applying the flattening rule too early.** The rule of thumb needs at least four values in the history.
- **Letting two runs get mixed up.** Give each configuration its own name, and note the run directory right after you start each run.
- **Reading an empty `apex runs list` as "no runs exist".** It more likely means the wrong services root. Check the value of `$APEX_HOME` and, if needed, pass `--root`.
- **Treating `sum_negative` as proof.** It is an indicator of soft sand or gas, not a confirmation. Compare it with other evidence.
- **Picking a plugin from another registry.** `uv run apex plugins` lists plugins from every registry. For example, `run` in the `surrogate_designs` registry is not an AVO attribute. Only plugins in the `avo_attributes` registry belong where your configuration names the attribute.

## What to read next

- Try the comparison from step 9 on a small case of your own: start both configurations with `--max-steps 4`, read each with `uv run apex report RUN_DIR`, and compare the histories over the values both have.
- Use `uv run apex stop RUN_DIR` from a second terminal to pause a run at its next checkpoint when you want to look at a partial history, and `uv run apex resume RUN_DIR` to continue it.
