//! Checkpoint and resume for a [`Trainer`] and the [`Network`] it trains.
//!
//! A checkpoint holds everything a run needs to continue exactly where it
//! stopped: every trained parameter (layer weights, recurrent and skip
//! weights, learnable time constants, the readout and its optional bias,
//! profile and attention query), every optimizer moment and step count, the
//! current learning rate, and the network's dynamical state (layer state and
//! previous-step spikes, which matter when
//! [`TrainConfig::carry_state`](super::TrainConfig::carry_state) is on).
//! Resuming from a checkpoint and continuing with the same data reproduces
//! the uninterrupted run bit for bit.
//!
//! It does **not** hold the architecture or the training configuration.
//! Rebuild the same network and trainer in code, then load: the file is
//! checked against their shapes and rejected on any mismatch, before
//! anything is modified.
//!
//! Format: little-endian, no dependencies. `b"KDMDSNN1"`, then a flat
//! sequence of tagged records in the fixed order written by
//! [`Trainer::save_checkpoint`].

use std::path::Path;

use faer::Mat;

use super::{Adam, OptimConfig, Trainer};
use crate::error::SnnError;
use crate::network::Network;

const MAGIC: &[u8; 8] = b"KDMDSNN1";

fn err(msg: impl Into<String>) -> SnnError {
    SnnError::Checkpoint(msg.into())
}

#[derive(Default)]
struct Writer(Vec<u8>);

impl Writer {
    fn u64(&mut self, x: u64) {
        self.0.extend_from_slice(&x.to_le_bytes());
    }
    fn f64(&mut self, x: f64) {
        self.0.extend_from_slice(&x.to_le_bytes());
    }
    fn mat(&mut self, m: faer::MatRef<'_, f64>) {
        self.u64(m.nrows() as u64);
        self.u64(m.ncols() as u64);
        for c in 0..m.ncols() {
            for r in 0..m.nrows() {
                self.f64(m[(r, c)]);
            }
        }
    }
    fn slice(&mut self, xs: &[f64]) {
        self.u64(1);
        self.u64(xs.len() as u64);
        for &x in xs {
            self.f64(x);
        }
    }
    fn adam(&mut self, a: &Adam) {
        let (m, v, t) = a.parts();
        self.mat(m.as_ref());
        self.mat(v.as_ref());
        self.u64(t);
    }
    /// Presence flag, so a load can tell "absent" from "wrong file".
    fn flag(&mut self, present: bool) {
        self.0.push(present as u8);
    }
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl Reader<'_> {
    fn take(&mut self, n: usize) -> Result<&[u8], SnnError> {
        let end = self.pos.checked_add(n).filter(|&e| e <= self.buf.len());
        let end = end.ok_or_else(|| err("file is truncated"))?;
        let out = &self.buf[self.pos..end];
        self.pos = end;
        Ok(out)
    }
    fn u64(&mut self) -> Result<u64, SnnError> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn f64(&mut self) -> Result<f64, SnnError> {
        Ok(f64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    /// A matrix that must have exactly the expected shape.
    fn mat(&mut self, rows: usize, cols: usize, what: &str) -> Result<Mat<f64>, SnnError> {
        let (r, c) = (self.u64()? as usize, self.u64()? as usize);
        if (r, c) != (rows, cols) {
            return Err(err(format!(
                "{what} is {r}×{c} in the file, {rows}×{cols} in the model"
            )));
        }
        let mut m = Mat::<f64>::zeros(rows, cols);
        for c in 0..cols {
            for r in 0..rows {
                m[(r, c)] = self.f64()?;
            }
        }
        Ok(m)
    }
    fn adam(&mut self, rows: usize, cols: usize, what: &str) -> Result<AdamParts, SnnError> {
        Ok((
            self.mat(rows, cols, what)?,
            self.mat(rows, cols, what)?,
            self.u64()?,
        ))
    }
    /// A presence flag that must agree with the model.
    fn flag(&mut self, expected: bool, what: &str) -> Result<(), SnnError> {
        let got = self.take(1)?[0] != 0;
        if got != expected {
            return Err(err(format!(
                "{what} is {} in the file and {} in the model",
                if got { "present" } else { "absent" },
                if expected { "present" } else { "absent" }
            )));
        }
        Ok(())
    }
}

type AdamParts = (Mat<f64>, Mat<f64>, u64);

fn restore(a: &mut Adam, p: AdamParts) {
    a.restore(p.0, p.1, p.2);
}

/// One parameter group with its optimizer state.
type Group = (Mat<f64>, AdamParts);

/// Everything read from one layer's records.
struct LayerRecord {
    w: Group,
    rec: Option<Group>,
    skip: Option<Group>,
    /// `(taus_m, taus_s)` of a layer with LIF-τ metadata.
    taus: Option<(Vec<f64>, Vec<f64>)>,
    tau_rho: Option<Group>,
    state: Mat<f64>,
    prev_spikes: Mat<f64>,
}

fn lr_of(cfg: &OptimConfig) -> f64 {
    match *cfg {
        OptimConfig::Sgd { lr, .. } | OptimConfig::Adam { lr, .. } => lr,
    }
}

impl Trainer {
    /// Write a checkpoint of this trainer and `net` to `path` (every
    /// trained parameter, optimizer moment, the learning rate and the
    /// network's dynamical state). The file is written to a
    /// temporary sibling and renamed into place, so an interrupted save
    /// never leaves a partial checkpoint under the final name.
    pub fn save_checkpoint(&self, net: &Network, path: &Path) -> Result<(), SnnError> {
        let mut w = Writer::default();
        w.0.extend_from_slice(MAGIC);
        w.u64(net.n_layers() as u64);
        w.u64(net.batch() as u64);
        w.f64(lr_of(&self.cfg.optim));
        for l in 0..net.n_layers() {
            let layer = net.layer(l);
            w.mat(layer.weights().as_ref());
            w.adam(&self.opt_w[l]);
            for (weights, opt) in [
                (layer.recurrent_weights(), self.opt_rec[l].as_ref()),
                (layer.skip_weights(), self.opt_skip[l].as_ref()),
            ] {
                w.flag(weights.is_some());
                if let (Some(weights), Some(opt)) = (weights, opt) {
                    w.mat(weights.as_ref());
                    w.adam(opt);
                }
            }
            let meta = layer.lif_taus();
            w.flag(meta.is_some());
            if let Some(meta) = meta {
                w.slice(&meta.taus_m);
                w.slice(&meta.taus_s);
            }
            w.flag(self.tau_rho[l].is_some());
            if let (Some(rho), Some(opt)) = (self.tau_rho[l].as_ref(), self.opt_tau[l].as_ref()) {
                w.mat(rho.as_ref());
                w.adam(opt);
            }
            w.mat(net.state(l).as_mat());
            w.mat(layer.prev_spikes().as_ref());
        }
        w.mat(self.r.as_ref());
        w.adam(&self.opt_r);
        for (param, opt) in [
            (self.r_bias.as_ref(), self.opt_bias.as_ref()),
            (self.w_prof.as_ref(), self.opt_prof.as_ref()),
            (self.attn_u.as_ref(), self.opt_attn.as_ref()),
        ] {
            w.flag(param.is_some());
            if let (Some(param), Some(opt)) = (param, opt) {
                w.mat(param.as_ref());
                w.adam(opt);
            }
        }

        let mut tmp = path.as_os_str().to_owned();
        tmp.push(".tmp");
        let tmp = std::path::PathBuf::from(tmp);
        std::fs::write(&tmp, &w.0).map_err(|e| err(format!("writing {}: {e}", tmp.display())))?;
        std::fs::rename(&tmp, path).map_err(|e| err(format!("renaming to {}: {e}", path.display())))
    }

    /// Restore this trainer and `net` from a checkpoint written by
    /// [`save_checkpoint`](Self::save_checkpoint). The network and trainer
    /// must have been built the same way as the ones saved (same layers,
    /// sizes, batch, readout mode and `learn_tau`); any difference is an
    /// error and leaves both untouched. The learning rate is restored;
    /// every other configuration value stays as constructed.
    pub fn load_checkpoint(&mut self, net: &mut Network, path: &Path) -> Result<(), SnnError> {
        let buf =
            std::fs::read(path).map_err(|e| err(format!("reading {}: {e}", path.display())))?;
        let mut r = Reader { buf: &buf, pos: 0 };
        if r.take(8)? != MAGIC {
            return Err(err("not a kdmd-snn checkpoint (bad magic)"));
        }
        let (n_layers, batch) = (r.u64()? as usize, r.u64()? as usize);
        if n_layers != net.n_layers() || batch != net.batch() {
            return Err(err(format!(
                "file has {n_layers} layers at batch {batch}; the network has {} at batch {}",
                net.n_layers(),
                net.batch()
            )));
        }
        let lr = r.f64()?;

        // Phase 1: read and validate everything. Nothing is modified yet.
        let mut layers = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            let layer = net.layer(l);
            let name = |what: &str| format!("layer {l} {what}");
            let group = |r: &mut Reader<'_>, m: &Mat<f64>, what: &str| -> Result<Group, SnnError> {
                let what = name(what);
                Ok((
                    r.mat(m.nrows(), m.ncols(), &what)?,
                    r.adam(m.nrows(), m.ncols(), &what)?,
                ))
            };
            let w = group(&mut r, layer.weights(), "weights")?;
            r.flag(
                layer.recurrent_weights().is_some(),
                &name("recurrent weights"),
            )?;
            let rec = match layer.recurrent_weights() {
                Some(m) => Some(group(&mut r, m, "recurrent weights")?),
                None => None,
            };
            r.flag(layer.skip_weights().is_some(), &name("skip weights"))?;
            let skip = match layer.skip_weights() {
                Some(m) => Some(group(&mut r, m, "skip weights")?),
                None => None,
            };
            r.flag(layer.lif_taus().is_some(), &name("time constants"))?;
            let taus = match layer.lif_taus() {
                Some(meta) => {
                    let n = meta.taus_m.len();
                    let tm = r.mat(1, n, &name("tau_m"))?;
                    let ts = r.mat(1, n, &name("tau_s"))?;
                    Some((
                        (0..n).map(|j| tm[(0, j)]).collect(),
                        (0..n).map(|j| ts[(0, j)]).collect(),
                    ))
                }
                None => None,
            };
            r.flag(self.tau_rho[l].is_some(), &name("trained time constants"))?;
            let tau_rho = match self.tau_rho[l].as_ref() {
                Some(m) => Some(group(&mut r, m, "trained time constants")?),
                None => None,
            };
            let st = net.state(l).as_mat();
            let state = r.mat(st.nrows(), st.ncols(), &name("state"))?;
            let ps = layer.prev_spikes();
            let prev_spikes = r.mat(ps.nrows(), ps.ncols(), &name("previous spikes"))?;
            layers.push(LayerRecord {
                w,
                rec,
                skip,
                taus,
                tau_rho,
                state,
                prev_spikes,
            });
        }
        let readout = (
            r.mat(self.r.nrows(), self.r.ncols(), "readout")?,
            r.adam(self.r.nrows(), self.r.ncols(), "readout")?,
        );
        let mut extras: Vec<Option<Group>> = Vec::with_capacity(3);
        for (param, what) in [
            (self.r_bias.as_ref(), "readout bias"),
            (self.w_prof.as_ref(), "temporal profile"),
            (self.attn_u.as_ref(), "attention query"),
        ] {
            r.flag(param.is_some(), what)?;
            extras.push(match param {
                Some(m) => Some((
                    r.mat(m.nrows(), m.ncols(), what)?,
                    r.adam(m.nrows(), m.ncols(), what)?,
                )),
                None => None,
            });
        }
        if r.pos != buf.len() {
            return Err(err("trailing bytes after the last record"));
        }
        // Time constants are validated by the layer before anything is
        // committed (a clone takes the trial write).
        for (l, rec) in layers.iter().enumerate() {
            if let Some((tm, ts)) = rec.taus.as_ref() {
                net.layer(l)
                    .clone()
                    .set_lif_taus(tm, ts)
                    .map_err(|e| err(format!("layer {l} time constants: {e}")))?;
            }
        }

        // Phase 2: commit.
        for (l, rec) in layers.into_iter().enumerate() {
            *net.layer_mut(l).weights_mut() = rec.w.0;
            restore(&mut self.opt_w[l], rec.w.1);
            if let (Some((m, a)), Some(opt)) = (rec.rec, self.opt_rec[l].as_mut()) {
                *net.layer_mut(l).recurrent_weights_mut().expect("validated") = m;
                restore(opt, a);
            }
            if let (Some((m, a)), Some(opt)) = (rec.skip, self.opt_skip[l].as_mut()) {
                *net.layer_mut(l).skip_weights_mut().expect("validated") = m;
                restore(opt, a);
            }
            if let Some((tm, ts)) = rec.taus {
                net.layer_mut(l).set_lif_taus(&tm, &ts).expect("validated");
            }
            if let (Some((m, a)), Some(opt)) = (rec.tau_rho, self.opt_tau[l].as_mut()) {
                self.tau_rho[l] = Some(m);
                restore(opt, a);
            }
            net.state_mut(l).as_mat_mut().copy_from(rec.state.as_ref());
            *net.layer_mut(l).prev_spikes_mut() = rec.prev_spikes;
        }
        self.r = readout.0;
        restore(&mut self.opt_r, readout.1);
        let mut extras = extras.into_iter();
        for (param, opt) in [
            (&mut self.r_bias, &mut self.opt_bias),
            (&mut self.w_prof, &mut self.opt_prof),
            (&mut self.attn_u, &mut self.opt_attn),
        ] {
            if let (Some((m, a)), Some(opt)) = (extras.next().expect("three slots"), opt.as_mut()) {
                *param = Some(m);
                restore(opt, a);
            }
        }
        self.set_learning_rate(lr);
        Ok(())
    }
}
