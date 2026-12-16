# Belle II exact-cut LR sweep: 100 total epochs

- The 15 configurations matching the 60-epoch sweep restore each run's latest
  epoch-60 checkpoint, including model weights, optimizer moments, RNG state,
  and two fine-tune LR groups when present. They train epochs 61–100.
- The two new fine-tunes (`lr4e-5_factor7p5` and `lr5e-5_factor6`) start from
  the same pretrained checkpoint and run epochs 1–100.
- New checkpoints and histories go to the user's personal pscratch under
  `belle2_top_part_5_70_exact/lr_sweep_a_lite_100`. The 60-epoch results stay
  in `lr_sweep_a_lite`.
- The original 60-epoch cosine schedule reached LR zero. On resume, the local
  trainer sets the first continued LR to the epoch-60 value of a 100-epoch
  cosine schedule, then decays to zero at epoch 100. This changes the LR at the
  boundary; the resumed runs therefore have a different first-60-epoch LR
  history from the two new runs, despite having the same total epoch count.
- Training, evaluation, and plots are submitted by Slurm scripts in OmniBelle.
  No Belle-specific files are placed in OmniLearned or the group project.
