# ShopLearn

ShopLearn trains a Q-learning policy for a simulated shop. It saves the learner and shop in a
checkpoint so a new run can continue from the same day. All commands use Python 3.12 and run on a CPU.

## Install

Copy the HTTPS URL from **Code** on this repository's GitHub page and substitute it for
`REPOSITORY_URL` below.

```bash
git clone REPOSITORY_URL lab-08-AI-course
cd lab-08-AI-course
```

On Linux or macOS, create and activate a virtual environment.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

On Windows PowerShell, use these commands.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

From the repository root, install the pinned dependency.

```bash
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, use `.\.venv\Scripts\python.exe` in place of `python`
in the remaining commands.

## Train and continue

```bash
python -m shoplearn train --fee 200 --days 73 --seed 17 --out split.shop.json
python -m shoplearn train --fee 200 --days 128 --seed 17 --resume split.shop.json --out split.shop.json
python -m shoplearn evaluate split.shop.json
```

`--days` counts the days in the current command. The fee and seed must match the checkpoint when
continuing. The saved `--alpha`, `--half-life`, and `--epsilon` are used unless supplied explicitly,
in which case the supplied values must match too. `--out` can point to the same checkpoint as `--resume`.

| Training option | Accepted values | Default |
| --- | --- | --- |
| `--fee` | Non-negative integer delivery fee in tenge | Required |
| `--days` | Integer of at least 1 | Required |
| `--seed` | Non-negative integer | Required |
| `--alpha` | Greater than 0 and at most 1 | `0.5` |
| `--half-life` | Positive number or `inf` for a constant step size | `50` |
| `--epsilon` | Number from 0 to 1, inclusive | `0.2` |

`evaluate` prints one JSON object with the total days, fee, seed, policy, score, optimum, regret,
and `q_sha256`. The policy lists the order size for each stock level from 0 through 10. The score
is the exact expected discounted return from the shop's starting stock. Regret is the value-iteration
score minus the saved policy's score. The two sessions above should give the same `q_sha256` as:

```bash
python -m shoplearn train --fee 200 --days 201 --seed 17 --out full.shop.json
python -m shoplearn evaluate full.shop.json
```

## Compare the routes

```bash
python -m shoplearn compare --fee 200 --days 3000 --n-seeds 3
```

`compare` prints one JSON object with the optimum and a row for order-up-to sweep, value iteration,
and Q-learning. `--n-seeds` must be at least two. The sweep and Q-learning run once for each seed
from zero through `n_seeds - 1`. Each row includes its run count, mean regret and sample standard
deviation of the scores. All three routes use a discount factor of `0.95`.

Invalid inputs and checkpoint errors print a short message to standard error and exit with a
nonzero status. Training writes its output checkpoint after the run succeeds.

## Run the tests

```bash
python -m unittest discover -s tests -v
```

The tests run the instructor's learner checks, compare training against the supplied loop,
check a resumed run across an episode boundary, and exercise the command line.
