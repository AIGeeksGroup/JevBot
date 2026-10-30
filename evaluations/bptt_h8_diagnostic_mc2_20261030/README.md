# H8 sampling and BC-clone diagnostic on mc2

Date: 2026-10-30  
Task: `put_the_bowl_on_the_stove`  
Scope: single-task privileged-state pilot; this is not a full LIBERO-Pro score.

## Decision

The BC-clone diagnostic is now healthy after increasing the optimization budget and adding one-decision action memory. The H8 world-model gate still fails, so the planned 1,000-step BPTT policy optimization was not started.

The policy input that succeeded is 13-D world state plus the previous physical 7-D decision. The state-only heads did not clone the teacher reliably on the two-case smoke test. This result therefore does not establish that a memoryless 13-D state is sufficient, and it also does not justify declaring the 13-D state unusable.

## Fixed case split

- Calibration: init 0-9
- Dynamics and BC collection: init 10-29
- Development: init 30-39
- Still sealed: init 40-49

No sealed case was consumed.

## BC-clone results

All BC variants use episode-balanced sampling and the world model's fixed train/validation split.

| Variant | Validation physical action MAE | Closed-loop result |
|---|---:|---:|
| Original, 256 hidden, 100 epochs, state only | 0.1737 | 0/2 |
| 256 hidden, 1,000 epochs, state only | 0.0764 | 0/2 |
| 512 hidden, 1,000 epochs, state only | 0.0736 | 1/2 |
| 512 hidden, 1,000 epochs, state + previous action | **0.0487** | **10/10** |
| Visual VLM teacher, complete Decision checkpoint | n/a | **10/10** |

The successful history head completed init 30-39 in 14-16 decisions, with a mean of 15.0. The visual teacher also completed all ten cases, with a mean of 37.6 decisions. The teacher's longer runs on init 30 and 34 used 96 and 113 decisions respectively.

The original 100-epoch run performed only about 300 optimizer updates and its loss was still decreasing. Training to 1,000 epochs materially reduced the offline error. Adding the previous action reduced it further and removed the two-case closed-loop failure. This supports temporal aliasing and insufficient optimization as the immediate clone failures; it is not evidence of BPTT improvement.

## H8 world-model comparison

Errors are three-dimensional position RMS at the H8 endpoint in millimetres.

| Sampling | Window-weighted EEF / Object | Episode-equal RMS EEF / Object | Successful episodes | Failure episode |
|---|---:|---:|---:|---:|
| Transition-balanced | 131.4 / 117.6 | 70.1 / 72.4 | 18.1 / 45.4 | 136.6 / 121.7 |
| Episode-balanced | 173.4 / 112.5 | **90.9 / 60.0** | **13.2 / 15.4** | **180.3 / 116.9** |

Episode balancing improved the three successful trajectories, but it made the held-out failure trajectory's EEF prediction worse. Contact and moving-object episode-equal RMS for the episode-balanced model were 38.2 / 61.1 and 39.3 / 64.0 mm. The conservative engineering gate remains EEF below 30 mm and Object below 50 mm, including failure and contact behaviour. It does not pass.

`episode-equal RMS` means the square root of the equally weighted mean of each episode's mean squared error. The arithmetic mean of the four per-episode RMS values is a different statistic: 54.9 / 40.7 mm for the episode-balanced model. It is retained in `summary.json` but is not used as the gate metric.

## Verification and artifacts

- mc2 jobs: training `79972`, initial/resumed smoke `79973` and `79996`, convergence diagnostic `80032`, closed-loop comparison `80033`, history diagnostic `80034`, expansion `80035` and `80036`.
- CPU regressions: all five suites passed after the previous-action context change.
- Code commits: `d165991`, `8e52b5b`, `e3e207c`, `daaffd4`, `81b518e` on `codex/bptt-h8-diagnostic-20261029`.
- Machine-readable conclusion: `summary.json`.
- Raw JSON reports used for this audit are under `raw/`.

The next policy-optimization run should wait for a world model that passes H8 on episode-equal, failure, contact, and moving-object diagnostics. The current data contain only one long failure trajectory, so additional controlled failure and recovery collection is the most direct next experiment. Init 40-49 should remain sealed until the model and state contract are frozen.
