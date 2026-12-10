# Design notes

## 1. What the program remembers, and what it recomputes

| Information | Saved or recomputed | Why |
| --- | --- | --- |
| Fee, seed, alpha, half-life, epsilon | Saved | They identify the run and give a resumed session the same settings. |
| Total days trained | Saved | `evaluate` reports it and each successful run adds its new days. |
| Q-values for legal orders | Saved | The next action and update need the learned estimates. |
| Visits to each legal state-action pair | Saved | The step size uses the previous visit count for that pair. |
| Current stock and day in the episode | Saved by `InventoryEnv.get_state()` | They determine the next observation and when to reset the shop. |
| Demand generator state | Saved by `InventoryEnv.get_state()` | Restoring it preserves the position in the demand stream. |
| Exploration generator state | Saved | Restoring it preserves the next random choice of the agent. |
| Shop parameters, legal mask and illegal table entries | Recomputed | The fee and the supplied defaults define the shop. The mask gives illegal orders Q-value `-inf` and zero visits. |
| Greedy policy, score, optimum, regret and Q-table hash | Recomputed | They follow from the saved Q-values, the shop model and the fixed discount factor. |

If a run has already trained for A days and needs B more, replaying it would take A + B shop
steps. Loading the checkpoint takes one read and B steps. Replaying also requires the original
random streams and the original learner. For example, a learner change that draws an extra random
number would change the replayed table.

## 2. Tools and storage

| Part | Choice and reason | Alternative considered |
| --- | --- | --- |
| Checkpoint | JSON is readable and stores the small tables, settings and NumPy generator state together. A format version and a SHA-256 checksum detect unsupported files and accidental changes. The constant half-life is stored as the string `inf`. A temporary file is written beside the destination and then replaces it atomically. | NumPy `.npz` would store arrays directly. JSON made the generator state and settings easy to inspect in the same file. |
| Command line | `argparse` provides subcommands, help and short argument errors using the standard library. | Click would provide subcommands too, with an extra dependency. |
| Tests | `unittest` runs both small learner checks and tests of the real CLI without another dependency. | `pytest` offers fixtures and concise assertions. The standard library covers these tests. |
| Dependencies | `requirements.txt` pins NumPy to an exact version that installs on Python 3.12 with `pip`. | `uv.lock` could also lock an environment. `pip` and `venv` are enough for one dependency. |
| Automation | GitHub Actions installs the pinned dependency and runs the same test command on every push. | Manual runs are useful during development. A push-triggered workflow checks the committed tree in a clean environment. |

## 3. Failure behaviour

| Failure | What the program does | Test |
| --- | --- | --- |
| Missing checkpoint | Reports which checkpoint is missing and exits with a nonzero status. | `test_checkpoint_read_errors`, `test_resume_mismatch_and_bad_files_leave_existing_out_untouched` |
| Truncated checkpoint or a changed saved value | Reports a damaged checkpoint. The output of a failed resume is untouched. | `test_checkpoint_read_errors`, `test_resume_mismatch_and_bad_files_leave_existing_out_untouched` |
| Unsupported version | Reports the version error before trying to restore the state. | `test_checkpoint_read_errors` |
| Missing or out-of-range argument | Reports the argument error and leaves the output absent. | `test_invalid_arguments_leave_out_absent` |
| Resume settings differ | Reports the first mismatched option and leaves the output untouched. | `test_resume_mismatch_and_bad_files_leave_existing_out_untouched` |

Two processes resuming into the same output at once can each produce a complete file. The last
successful write wins. To prevent a lost update, both processes would need to share a lock that
covers loading, training and saving the checkpoint.

## 4. AI-use declaration

I used ChatGPT (Codex) to locate my submitted Lab 07 notebook and transfer its three learner
functions. Codex produced the training loop, checkpoint code, command line, tests, dependency pin,
CI workflow, and drafts of this document and the README. It also ran the instructor's learner
checks and the repository tests. The three function bodies came from my Lab 07 submission
(commit `016caf2`). `lab08_core.py` came from the instructor's template.
