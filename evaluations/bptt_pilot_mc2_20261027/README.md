# BPTT single-task mc2 pilot (2026-10-27)

The pilot stopped at the world-model P1 gate. No BPTT policy was trained because
the held-out open-loop model was not accurate enough to provide trustworthy policy
gradients. This is a negative feasibility result for the 13-dimensional privileged
state, not a visual Decision VLM score.

## Data

- The tomato-sauce/basket task had 10/10 successful calibration episodes, but was
  rejected when the basket moved by more than 2 cm during dynamics collection.
- The fixed-target `put_the_bowl_on_the_stove` task had 9/10 successful calibration
  episodes and 9 official-success goal prototypes.
- Dynamics used init 10–29: 18/20 successes, 879 transitions, 20 distinct case UIDs.
- Init 40–49 remained untouched.

## Held-out open-loop endpoint error (mm)

| Model | H1 eef / obj | H8 eef / obj | H8 contact eef / obj | H32 eef / obj | P1 |
|---|---:|---:|---:|---:|---|
| One-step MLP | 24.9 / 18.6 | 198.1 / 109.3 | 61.5 / 115.9 | 932.9 / 416.3 | fail |
| H8 open-loop loss | 23.6 / 14.8 | 162.1 / 91.7 | 56.0 / 95.4 | 550.2 / 212.5 | fail |
| H8 + 10× position weight | 21.1 / 16.9 | 137.0 / 120.1 | 53.0 / 87.6 | 421.7 / 294.4 | fail |

The original held-out moving/contact diagnostic showed real action dependence:
22.35 mm object error for recorded actions versus 42.48 mm for shuffled actions
and 46.38 mm for persistence. Open-loop drift nevertheless exceeded the P1 limits
of eef <30 mm and object <50 mm. H32 coverage also came from only one independent
validation episode, below the required two.

The current state omits joint configuration/velocity, object velocity, and explicit
contact state. Extending those inputs and recollecting enough long independent
validation episodes is required before retrying the policy stage.

The complete 7.6 MB evidence archive, including data, model checkpoints, JSON
reports, hashes, logs, and launch scripts, was returned separately as
`JevBot_BPTT_pilot_mc2_20261027.tar.gz` with SHA-256
`8e9ee0783a30f10a6fe7e20e84ff14f0594ba769d16f87840040228367329f68`.
