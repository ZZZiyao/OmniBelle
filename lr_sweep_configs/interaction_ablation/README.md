# Belle II interaction ablations

All ten new jobs use the exact-cut dataset, four GPUs, batch 32, 100 epochs,
1,000 training and 500 validation batches per epoch, scratch initialization,
seed 42, and LR 1e-4. Their code and configs stay in OmniBelle; checkpoints
and logs go to the user's personal pscratch.

- Lite `int_on_fresh100` and `int_off_fresh100` are a matched fresh-100-epoch
  control pair. The earlier best lite run used 60 epochs plus a 40-epoch resume
  with a cosine LR reset, so it has a different LR history.
- Small `int_off_k5` changes only global interaction from the queued small
  baseline (`interaction: true`, `local_interaction: true`, `K: 5`).
- Small `local_int_off_k5` changes only local pair features.
- Small `k1`, `k3`, `k8`, `k12`, `k16`, and `k24` keep both interactions on and
  compare to baseline `K: 5`. KNN excludes the center hit. With 17–41
  selected hits, every event has at least 16 valid neighbors and at most 40.
  K=24 has masked neighbor slots in events with fewer than 25 hits.
- K has no effect on the lite model in this setup because its local block is
  disabled and its global astro interaction does not use K.
