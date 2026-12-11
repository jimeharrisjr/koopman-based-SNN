//! Tests of the per-step loss, carried state and checkpointing. They live
//! inside the crate because the finite-difference check perturbs the
//! trainer's readout directly.

use faer::Mat;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use super::{ReadoutMode, Targets, TrainConfig, Trainer};
use crate::error::SnnError;
use crate::layer::KoopmanLayer;
use crate::network::Network;
use crate::spikes::SpikeBatch;

const V: usize = 4;
const N: usize = 32;
const BATCH: usize = 4;
const T_LEN: usize = 16;
/// Each symbol twice in a row: the next symbol after `a` is `a` or `a + 1`
/// depending on the symbol before, so a model without memory cannot beat
/// ln 2 nats per step.
const PATTERN: [usize; 8] = [0, 0, 1, 1, 2, 2, 3, 3];

/// Time constants inside the learnable-τ clamp range, so the same network
/// serves the `learn_tau` checkpoint test.
fn build_net(seed: u64, batch: usize) -> Network {
    build_net_with(seed, batch, (5.0, 20.0), 2.5)
}

fn build_net_with(seed: u64, batch: usize, tau_m: (f64, f64), tau_s: f64) -> Network {
    let mut rng = StdRng::seed_from_u64(seed);
    let taus_m: Vec<f64> = (0..N).map(|_| rng.random_range(tau_m.0..tau_m.1)).collect();
    let taus_s = vec![tau_s; N];
    let w = Mat::from_fn(N, V, |_, _| rng.random_range(0.0..4.0));
    let w_rec = Mat::from_fn(N, N, |_, _| rng.random_range(-0.15..0.15));
    let layer = KoopmanLayer::lif_hetero(&taus_m, &taus_s, 1.0, 1.0, 1.0, w, batch)
        .unwrap()
        .with_recurrent(w_rec)
        .unwrap();
    Network::new(vec![layer], batch).unwrap()
}

fn cfg() -> TrainConfig {
    TrainConfig {
        readout_mode: ReadoutMode::PerStep,
        carry_state: true,
        ..TrainConfig::default()
    }
}

/// The window starting at stream position `pos` (column `b` is offset by
/// `b` symbols): one-hot inputs and next-symbol targets.
fn window(pos: usize, t_len: usize, batch: usize) -> (Vec<SpikeBatch>, Vec<Vec<usize>>) {
    let sym = |t: usize, b: usize| PATTERN[(pos + t + b) % PATTERN.len()];
    let inputs = (0..t_len)
        .map(|t| {
            let mut s = SpikeBatch::zeros(V, batch).unwrap();
            for b in 0..batch {
                s.as_mat_mut()[(sym(t, b), b)] = 1.0;
            }
            s
        })
        .collect();
    let targets = (0..t_len)
        .map(|t| (0..batch).map(|b| sym(t + 1, b)).collect())
        .collect();
    (inputs, targets)
}

fn bits_equal(a: &Mat<f64>, b: &Mat<f64>) -> bool {
    a.nrows() == b.nrows()
        && a.ncols() == b.ncols()
        && (0..a.ncols())
            .all(|c| (0..a.nrows()).all(|r| a[(r, c)].to_bits() == b[(r, c)].to_bits()))
}

fn max_abs_diff(a: &Mat<f64>, b: &Mat<f64>) -> f64 {
    let mut d = 0.0f64;
    for c in 0..a.ncols() {
        for r in 0..a.nrows() {
            d = d.max((a[(r, c)] - b[(r, c)]).abs());
        }
    }
    d
}

#[test]
fn per_step_readout_and_bias_gradients_match_finite_differences() {
    let mut net = build_net(1, BATCH);
    let mut trainer = Trainer::new(&net, V, cfg()).unwrap();
    // A non-trivial bias, so its gradient is not checked at a special point.
    for i in 0..V {
        trainer.r_bias.as_mut().unwrap()[(i, 0)] = 0.1 * i as f64 - 0.2;
    }
    let (inputs, targets) = window(0, T_LEN, BATCH);
    net.reset_state();
    let grads = trainer
        .forward_backward(&mut net, &inputs, Targets::PerStep(&targets), BATCH)
        .unwrap();
    // The spikes do not depend on the readout, so the loss is smooth in R
    // and b and central differences are exact to second order.
    let loss = |tr: &Trainer| {
        let mut net = build_net(1, BATCH);
        tr.loss_seq(&mut net, &inputs, &targets).unwrap().loss
    };
    let eps = 1e-5;
    let mut worst = 0.0f64;
    let mut checked = 0;
    for i in 0..V {
        for j in (0..N).step_by(3) {
            let mut hi = Trainer::new(&net, V, cfg()).unwrap();
            hi.r = trainer.r.clone();
            hi.r_bias = trainer.r_bias.clone();
            let mut lo = Trainer::new(&net, V, cfg()).unwrap();
            lo.r = trainer.r.clone();
            lo.r_bias = trainer.r_bias.clone();
            hi.r[(i, j)] += eps;
            lo.r[(i, j)] -= eps;
            let fd = (loss(&hi) - loss(&lo)) / (2.0 * eps);
            let an = grads.r[(i, j)];
            if fd.abs().max(an.abs()) > 1e-7 {
                worst = worst.max((fd - an).abs() / fd.abs().max(an.abs()));
                checked += 1;
            }
        }
        let mut hi = Trainer::new(&net, V, cfg()).unwrap();
        hi.r = trainer.r.clone();
        hi.r_bias = trainer.r_bias.clone();
        let mut lo = Trainer::new(&net, V, cfg()).unwrap();
        lo.r = trainer.r.clone();
        lo.r_bias = trainer.r_bias.clone();
        hi.r_bias.as_mut().unwrap()[(i, 0)] += eps;
        lo.r_bias.as_mut().unwrap()[(i, 0)] -= eps;
        let fd = (loss(&hi) - loss(&lo)) / (2.0 * eps);
        let an = grads.bias.as_ref().unwrap()[(i, 0)];
        worst = worst.max((fd - an).abs() / fd.abs().max(an.abs()));
    }
    assert!(
        checked > 10,
        "too few readout entries carried a gradient ({checked})"
    );
    assert!(worst < 1e-6, "per-step readout gradient off by {worst:.2e}");
}

#[test]
fn per_step_loss_learns_a_task_that_needs_memory() {
    // Fast neurons: membranes of a few steps suit a task with a two-step
    // dependency (the slow network of `build_net` learns it too, in about
    // five times as many windows).
    let mut net = build_net_with(2, BATCH, (1.2, 6.0), 0.5);
    let mut trainer = Trainer::new(&net, V, cfg()).unwrap();
    net.reset_state();
    let mut losses = Vec::new();
    for w in 0..400 {
        let (inputs, targets) = window(w * T_LEN, T_LEN, BATCH);
        let stats = trainer.train_step_seq(&mut net, &inputs, &targets).unwrap();
        assert!(stats.loss.is_finite(), "loss diverged at window {w}");
        losses.push(stats.loss);
    }
    let early: f64 = losses[..10].iter().sum::<f64>() / 10.0;
    let late: f64 = losses[losses.len() - 20..].iter().sum::<f64>() / 20.0;
    // ln 2 ≈ 0.693 is the best a memoryless model can do.
    assert!(
        late < 0.1 && late < 0.1 * early,
        "per-step training did not use memory: early {early:.4}, late {late:.4}"
    );
    // Held-out continuation of the stream, forward only.
    let (inputs, targets) = window(400 * T_LEN, 4 * T_LEN, BATCH);
    let stats = trainer.loss_seq(&mut net, &inputs, &targets).unwrap();
    assert!(stats.accuracy > 0.97, "accuracy {:.3}", stats.accuracy);
}

#[test]
fn carried_state_makes_two_windows_equal_one_long_window() {
    let net0 = build_net(3, BATCH);
    let trainer = Trainer::new(&net0, V, cfg()).unwrap();
    let (long_in, _) = window(0, 2 * T_LEN, BATCH);

    let mut net = net0.clone();
    net.reset_state();
    let whole = trainer.logits_seq(&mut net, &long_in).unwrap();

    let mut net = net0.clone();
    net.reset_state();
    let mut split = trainer.logits_seq(&mut net, &long_in[..T_LEN]).unwrap();
    split.extend(trainer.logits_seq(&mut net, &long_in[T_LEN..]).unwrap());
    assert_eq!(whole.len(), split.len());
    for (a, b) in whole.iter().zip(&split) {
        assert!(
            bits_equal(a, b),
            "carried windows diverge from the long window"
        );
    }

    // Without carry the second window restarts from zero state and differs.
    let fresh = Trainer::new(
        &net0,
        V,
        TrainConfig {
            carry_state: false,
            ..cfg()
        },
    )
    .unwrap();
    let mut net = net0.clone();
    let second = fresh.logits_seq(&mut net, &long_in[T_LEN..]).unwrap();
    let differs = second
        .iter()
        .zip(&whole[T_LEN..])
        .any(|(a, b)| !bits_equal(a, b));
    assert!(
        differs,
        "resetting the state changed nothing: the test is not sensitive"
    );
}

#[test]
fn threaded_per_step_matches_serial() {
    let run = |threads: usize| {
        let mut net = build_net(4, 8);
        let mut trainer = Trainer::new(
            &net,
            V,
            TrainConfig {
                carry_state: false,
                threads,
                ..cfg()
            },
        )
        .unwrap();
        let mut last = 0.0;
        for w in 0..3 {
            let (inputs, targets) = window(w * T_LEN, T_LEN, 8);
            last = trainer
                .train_step_seq(&mut net, &inputs, &targets)
                .unwrap()
                .loss;
        }
        (
            net.layer(0).weights().clone(),
            net.layer(0).recurrent_weights().unwrap().clone(),
            trainer.r.clone(),
            last,
        )
    };
    let (w1, rec1, r1, l1) = run(1);
    let (w4, rec4, r4, l4) = run(4);
    assert!((l1 - l4).abs() < 1e-12, "loss {l1} vs {l4}");
    for (a, b, what) in [(&w1, &w4, "W"), (&rec1, &rec4, "W_rec"), (&r1, &r4, "R")] {
        let d = max_abs_diff(a, b);
        assert!(
            d < 1e-9,
            "{what} differs by {d:.2e} between 1 and 4 threads"
        );
    }
}

#[test]
fn entry_points_reject_the_wrong_mode() {
    let mut net = build_net(5, BATCH);
    let (inputs, targets) = window(0, T_LEN, BATCH);
    let mut seq = Trainer::new(&net, V, cfg()).unwrap();
    assert!(matches!(
        seq.train_step(&mut net, &inputs, &targets[0]),
        Err(SnnError::InvalidParameter(_))
    ));
    assert!(seq.logits(&mut net, &inputs).is_err());
    let mut whole = Trainer::new(&net, V, TrainConfig::default()).unwrap();
    assert!(whole.train_step_seq(&mut net, &inputs, &targets).is_err());
    assert!(whole.logits_seq(&mut net, &inputs).is_err());
    // Wrong target shapes are errors, not panics.
    assert!(seq
        .train_step_seq(&mut net, &inputs, &targets[1..])
        .is_err());
    let mut ragged = targets.clone();
    ragged[3].pop();
    assert!(seq.train_step_seq(&mut net, &inputs, &ragged).is_err());
    // Carried state cannot be combined with the data-parallel path.
    assert!(Trainer::new(
        &net,
        V,
        TrainConfig {
            threads: 2,
            ..cfg()
        }
    )
    .is_err());
}

fn tmp_path(name: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!("kdmd-snn-{}-{name}.ckpt", std::process::id()))
}

#[test]
fn resuming_from_a_checkpoint_reproduces_the_uninterrupted_run() {
    let cfg = TrainConfig {
        learn_tau: true,
        ..cfg()
    };
    let path = tmp_path("resume");
    let train = |net: &mut Network, tr: &mut Trainer, from: usize, to: usize| {
        for w in from..to {
            if w == 6 {
                tr.set_learning_rate(1e-3);
            }
            let (inputs, targets) = window(w * T_LEN, T_LEN, BATCH);
            tr.train_step_seq(net, &inputs, &targets).unwrap();
        }
    };
    // Uninterrupted: 12 windows, checkpoint written after 8.
    let mut net_a = build_net(6, BATCH);
    let mut tr_a = Trainer::new(&net_a, V, cfg.clone()).unwrap();
    net_a.reset_state();
    train(&mut net_a, &mut tr_a, 0, 8);
    tr_a.save_checkpoint(&net_a, &path).unwrap();
    train(&mut net_a, &mut tr_a, 8, 12);

    // Resumed: a freshly built network and trainer, loaded, 4 more windows.
    let mut net_b = build_net(6, BATCH);
    let mut tr_b = Trainer::new(&net_b, V, cfg.clone()).unwrap();
    tr_b.load_checkpoint(&mut net_b, &path).unwrap();
    train(&mut net_b, &mut tr_b, 8, 12);
    std::fs::remove_file(&path).unwrap();

    let (la, lb) = (net_a.layer(0), net_b.layer(0));
    assert!(
        bits_equal(la.weights(), lb.weights()),
        "W differs after resume"
    );
    assert!(
        bits_equal(
            la.recurrent_weights().unwrap(),
            lb.recurrent_weights().unwrap()
        ),
        "W_rec differs after resume"
    );
    assert!(bits_equal(&tr_a.r, &tr_b.r), "readout differs after resume");
    assert!(
        bits_equal(tr_a.r_bias.as_ref().unwrap(), tr_b.r_bias.as_ref().unwrap()),
        "bias differs after resume"
    );
    let (ta, tb) = (la.lif_taus().unwrap(), lb.lif_taus().unwrap());
    assert_eq!(ta.taus_m, tb.taus_m, "tau_m differs after resume");
    assert_eq!(ta.taus_s, tb.taus_s, "tau_s differs after resume");
    assert!(
        bits_equal(
            &net_a.state(0).as_mat().to_owned(),
            &net_b.state(0).as_mat().to_owned()
        ),
        "network state differs after resume"
    );
    // The time constants did move, so the comparison above is not vacuous.
    let start = build_net(6, BATCH);
    assert_ne!(start.layer(0).lif_taus().unwrap().taus_m, ta.taus_m);
}

#[test]
fn checkpoints_roundtrip_whole_sequence_trainers_too() {
    let path = tmp_path("count");
    let cfg = TrainConfig {
        readout_mode: ReadoutMode::SpikeAttention,
        ..TrainConfig::default()
    };
    let (inputs, _) = window(0, T_LEN, BATCH);
    let targets = vec![0, 1, 2, 3];
    let mut net_a = build_net(7, BATCH);
    let mut tr_a = Trainer::new(&net_a, V, cfg.clone()).unwrap();
    for _ in 0..3 {
        tr_a.train_step(&mut net_a, &inputs, &targets).unwrap();
    }
    tr_a.save_checkpoint(&net_a, &path).unwrap();
    let mut net_b = build_net(7, BATCH);
    let mut tr_b = Trainer::new(&net_b, V, cfg).unwrap();
    tr_b.load_checkpoint(&mut net_b, &path).unwrap();
    std::fs::remove_file(&path).unwrap();
    for _ in 0..3 {
        tr_a.train_step(&mut net_a, &inputs, &targets).unwrap();
        tr_b.train_step(&mut net_b, &inputs, &targets).unwrap();
    }
    assert!(bits_equal(
        net_a.layer(0).weights(),
        net_b.layer(0).weights()
    ));
    assert!(bits_equal(&tr_a.r, &tr_b.r));
    assert!(bits_equal(
        tr_a.attn_u.as_ref().unwrap(),
        tr_b.attn_u.as_ref().unwrap()
    ));
}

#[test]
fn mismatched_or_damaged_checkpoints_are_rejected_without_side_effects() {
    let path = tmp_path("reject");
    let mut net = build_net(8, BATCH);
    let mut trainer = Trainer::new(&net, V, cfg()).unwrap();
    net.reset_state();
    let (inputs, targets) = window(0, T_LEN, BATCH);
    trainer.train_step_seq(&mut net, &inputs, &targets).unwrap();
    trainer.save_checkpoint(&net, &path).unwrap();

    let untouched = |net: &Network, reference: &Network| {
        bits_equal(net.layer(0).weights(), reference.layer(0).weights())
    };
    // A different batch.
    let mut other = build_net(9, BATCH + 1);
    let reference = other.clone();
    let mut tr = Trainer::new(&other, V, cfg()).unwrap();
    assert!(matches!(
        tr.load_checkpoint(&mut other, &path),
        Err(SnnError::Checkpoint(_))
    ));
    assert!(untouched(&other, &reference));
    // A different readout mode (no bias in the model).
    let mut other = build_net(9, BATCH);
    let reference = other.clone();
    let mut tr = Trainer::new(&other, V, TrainConfig::default()).unwrap();
    assert!(matches!(
        tr.load_checkpoint(&mut other, &path),
        Err(SnnError::Checkpoint(_))
    ));
    assert!(untouched(&other, &reference));
    // A different class count.
    let mut tr = Trainer::new(&other, V + 1, cfg()).unwrap();
    assert!(tr.load_checkpoint(&mut other, &path).is_err());
    assert!(untouched(&other, &reference));
    // Truncated, and not a checkpoint at all.
    let bytes = std::fs::read(&path).unwrap();
    std::fs::write(&path, &bytes[..bytes.len() - 5]).unwrap();
    let mut tr = Trainer::new(&other, V, cfg()).unwrap();
    assert!(tr.load_checkpoint(&mut other, &path).is_err());
    assert!(untouched(&other, &reference));
    std::fs::write(&path, b"not a checkpoint").unwrap();
    assert!(tr.load_checkpoint(&mut other, &path).is_err());
    std::fs::remove_file(&path).unwrap();
    assert!(
        tr.load_checkpoint(&mut other, &path).is_err(),
        "missing file"
    );
}
