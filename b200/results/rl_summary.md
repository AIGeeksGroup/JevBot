| run | head | updates | rollouts | elapsed_h | balanced_first | balanced_last | balanced_max | evals | policy | lr | head_lr | readout_lr | sample_temperature | topk | ppo_epochs | minibatches | eps_low | eps_high | groups_per_rank | group_size | max_updates | hours | clip |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4004-kfgrpo-smoke | flat | 2 | 248 | 0.19 | 50.8 | 50.8 | 50.8 |  | 3998-kftrain-v3b200/final | 5e-06 | 5e-06 |  | 0.5 |  |  |  |  |  | 1 | 8 | 2 | 0.0 | 1.0 |
| 4009-kfgrpo-g1 | flat | 98 | 15712 | 10.04 | 52.1 | 55.1 | 56.8 | latest=53.8; u0020=55.1 | 4005-kftrain-v4b200/final | 5e-06 | 5e-06 |  | 0.5 |  |  |  |  |  | 2 | 8 | 100000 | 10.0 | 1.0 |
| 4022-kfgrpo-r2dapo | joint | 20 | 4416 | 4.69 | 39.1 | 39.1 | 41.1 | u0010=49.1; u0020=51.3 | 4020-kftrain-v6joint/final | 2e-05 | 0.0001 |  | 1.0 | 5 | 2 | 4 | 0.2 | 0.28 | 4 | 8 | 20 | 0.0 | 1.0 |
| 4025-kfgrpo-r1pear | joint | 20 | 4760 | 4.06 | 22.0 | 19.9 | 22.0 | u0010=51.1; u0020=49.1 | 4020-kftrain-v6joint/final | 5e-06 | 5e-06 |  | 1.0 | 0 | 1 | 1 | 0.2 | 0.28 | 4 | 8 | 20 | 0.0 | 1.0 |
| 4028-kfgrpo-r3dapoflat | flat | 20 | 4896 | 4.66 | 51.4 | 49.9 | 52.1 | u0010=55.8; u0020=57.8 | 4012-kftrain-v5b200/final | 2e-05 | 0.0001 |  | 1.0 | 5 | 2 | 4 | 0.2 | 0.28 | 4 | 8 | 20 | 0.0 | 1.0 |
| 4031-kfgrpo-r3b | flat | 20 | 4704 | 4.53 | 51.6 | 49.5 | 51.6 | u0010=56.9; u0020=58.7 | 4028-kfgrpo-r3dapoflat/u0020 | 2e-05 | 0.0001 |  | 1.0 | 5 | 2 | 4 | 0.2 | 0.28 | 4 | 8 | 20 | 0.0 | 1.0 |
