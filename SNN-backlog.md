# SNN library backlog

Items to consider for the `kdmd-snn` crate. Nothing here is scheduled
or authorized.

## 1. Inference efficiency of `Network::step`

**Added:** 2026-12-11 · **Status:** proposed, not started

### Summary

Stepping a single recurrent LIF layer through `Network::step` costs
more than applying the same arithmetic directly, and the crate offers
no single-precision path. Two improvements are proposed: remove the
per-step overhead (cheap), and offer f32 inference (larger).

### What was measured

Source: the `koopman-snn-lm` repository, `docs/22` (crate path) and
`docs/24` (lean paths in `src/fast.rs`). The model is one layer of LIF
blocks with trained time constants, dense recurrent weights, one-hot
input, batch 1, one thread. The lean path applies the same operator,
input, recurrence and reset, and matches the crate's test score to
within 0.0005 bits per character.

Speed on an M5 Max, characters per second (single runs):

| neurons | through the crate, f64 | lean f64 | lean f32 |
|---|---|---|---|
| 128 | 260,930 | 1,042,427 | 1,345,665 |
| 256 | 108,293 | 427,103 | 656,618 |
| 512 | 52,128 | 212,666 | 320,512 |
| 1024 | 24,925 | 105,982 | 161,872 |

Energy on a Raspberry Pi 5, net µJ per character (three runs each,
whole-board power; the crate column is from a session ten hours
earlier):

| neurons | through the crate, f64 | lean f64 | lean f32 |
|---|---|---|---|
| 128 | 11.61 | 8.44 | 5.47 |
| 256 | 33.18 | 23.32 | 12.30 |
| 512 | 86.55 | 64.72 | 30.99 |
| 1024 | 193.64 | 152.85 | 79.50 |

Reading:

- **Bypassing the crate, same precision:** about 4 times faster on the
  Mac; 21 to 30 percent less energy on the Pi.
- **f32 over lean f64:** 1.3 to 1.5 times faster on the Mac; 35 to 52
  percent less energy on the Pi.
- **Both together on the Pi:** 0.36 to 0.47 of the crate path's energy.

### Recommendation A — remove the per-step overhead

1. Profile `Network::step` on the 512-neuron model on both machines
   to find where the time goes. This has not been done; the cause of
   the overhead is not known.
2. Add a fast path for the common case (one layer or a simple stack,
   batch 1, per-neuron operator) that:
   - adds one contiguous weight column per presynaptic spike;
   - updates state in a branch-free loop and scans for threshold
     crossings in a second loop, so the compiler can vectorize the
     first;
   - allocates nothing per step.
3. Keep the general path as it is. Gate the fast path on identical
   spikes against the general path in tests.

**Justification.** The overhead buys nothing: same model, same
precision, same scores. Every user of the crate pays it on every step.
The lean path in `koopman-snn-lm/src/fast.rs` is about 60 lines and
shows the target.

**Expected gain.** Up to 4 times on a wide desktop core; 20 to 30
percent on a small ARM core. The Mac figure did not predict the Pi, so
any change should be measured on both.

### Recommendation B — single-precision inference

Two options, in order of cost:

1. **f32 inference export.** Train in f64 as now, then convert a
   trained `Network` to an f32 inference-only type. No change to the
   existing public API.
2. **Generic float type throughout.** The crate is f64 everywhere and
   its public API passes `Mat<f64>`, so this touches nearly everything
   and is a breaking change for the published crate.

Option 1 is recommended. Option 2 should be a separate decision.

**Justification.** On the Pi, f32 was the larger saving: it roughly
halved energy at 256 neurons and above. Converting trained f64 weights
to f32 changed the test score by at most 0.0005 bits per character.

### What this would not do

- It would not change the SNN-against-GRU comparison in
  `koopman-snn-lm`. The lean paths already show what an efficient
  implementation costs on the Pi, and a GRU given the same treatment
  gained as much.
- It would not speed up training in `koopman-snn-lm`, which uses that
  repository's own training loop.
- It would not fix the growth in cost per operation with layer size
  seen on the Pi (1.66 times from 128 to 1024 neurons in f32). That
  looks like memory traffic from the dense recurrent matrix and was
  not tested directly.

### What it would enable

`koopman-snn-lm` could report lean-path numbers from the crate itself.
At present its lean path does not step the crate, a departure recorded
in that repository's `docs/23`.

### Limits of the evidence

One model family (recurrent LIF with a per-neuron operator), batch 1,
one thread, two machines, compiler auto-vectorization only. Other
operator types, batched stepping and multi-layer networks were not
measured.
