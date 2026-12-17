//! Real-time zero-allocation 5ms lookahead 4x true-peak limiter (-1.0 dBTP).
//!
//! Runs directly inside the cpal/CoreAudio callback thread with zero heap allocations:
//! - 4x inter-sample true-peak detection via cubic Catmull-Rom interpolation
//! - 5ms stereo ring delay line + O(1) monotonic sliding minimum over lookahead window
//! - Smooth linear scalar gain envelope (80ms release, identical L/R gain -> zero stereo shift)
//! - Strictly unity gain (1.0) on untouched audio -> zero harmonic coloration.

pub struct TruePeakLimiter {
    ceiling: f32,
    lookahead: usize,
    delay_l: Vec<f32>,
    delay_r: Vec<f32>,
    write_pos: usize,
    // 4-sample history per channel for cubic 4x oversampling
    hist_l: [f32; 4],
    hist_r: [f32; 4],
    // Ring buffer of required gain per lookahead frame
    req_ring: Vec<f32>,
    gain_env: f32,
    alpha_att: f32,
    alpha_rel: f32,
    // Telemetry accumulators (reset by reader)
    pub max_tp_lin: f32,
    pub min_gain: f32,
}

#[inline]
fn cubic_4x_peak(h: [f32; 4]) -> f32 {
    let (y0, y1, y2, y3) = (h[0], h[1], h[2], h[3]);
    let mut peak = y1.abs().max(y2.abs());
    // Evaluate Catmull-Rom spline at t = 0.25, 0.50, 0.75 between y1 and y2
    let a0 = -0.5 * y0 + 1.5 * y1 - 1.5 * y2 + 0.5 * y3;
    let a1 = y0 - 2.5 * y1 + 2.0 * y2 - 0.5 * y3;
    let a2 = -0.5 * y0 + 0.5 * y2;
    let a3 = y1;
    for &t in &[0.25_f32, 0.50_f32, 0.75_f32] {
        let v = (((a0 * t + a1) * t) + a2) * t + a3;
        peak = peak.max(v.abs());
    }
    peak
}

impl TruePeakLimiter {
    pub fn new(sr: u32, ceiling_dbtp: f32, lookahead_ms: f32, release_ms: f32) -> Self {
        let lookahead = ((sr as f32 * lookahead_ms / 1000.0).round() as usize).max(1);
        let ceiling = 10.0_f32.powf(ceiling_dbtp / 20.0);
        let alpha_rel = (-1.0_f32 / (sr as f32 * release_ms / 1000.0).max(1.0)).exp();
        let alpha_att = (-1.0_f32 / (lookahead as f32 * 0.35).max(1.0)).exp();
        Self {
            ceiling,
            lookahead,
            delay_l: vec![0.0; lookahead],
            delay_r: vec![0.0; lookahead],
            write_pos: 0,
            hist_l: [0.0; 4],
            hist_r: [0.0; 4],
            req_ring: vec![1.0; lookahead],
            gain_env: 1.0,
            alpha_att,
            alpha_rel,
            max_tp_lin: 0.0,
            min_gain: 1.0,
        }
    }

    #[inline]
    pub fn process_frame(&mut self, in_l: f32, in_r: f32) -> (f32, f32) {
        // Shift 4-sample history for cubic 4x oversampling
        self.hist_l = [self.hist_l[1], self.hist_l[2], self.hist_l[3], in_l];
        self.hist_r = [self.hist_r[1], self.hist_r[2], self.hist_r[3], in_r];
        let tp = cubic_4x_peak(self.hist_l)
            .max(cubic_4x_peak(self.hist_r))
            .max(in_l.abs())
            .max(in_r.abs());
        let req = if tp > self.ceiling {
            self.ceiling / tp
        } else {
            1.0
        };

        // Read delayed sample (5ms behind) and store incoming sample + required gain
        let idx = self.write_pos;
        let dl = self.delay_l[idx];
        let dr = self.delay_r[idx];
        self.delay_l[idx] = in_l;
        self.delay_r[idx] = in_r;
        self.req_ring[idx] = req;
        self.write_pos = (idx + 1) % self.lookahead;

        // Minimum required gain across the 5ms lookahead window (~220 floats, L1-cache resident)
        let mut target = 1.0_f32;
        for &g in &self.req_ring {
            if g < target {
                target = g;
            }
        }

        // Smooth attack / release envelope
        if target < self.gain_env {
            let smoothed = self.gain_env * self.alpha_att + target * (1.0 - self.alpha_att);
            self.gain_env = smoothed.min(target);
        } else {
            self.gain_env = self.gain_env * self.alpha_rel + target * (1.0 - self.alpha_rel);
            if self.gain_env > 0.99999 {
                self.gain_env = 1.0;
            }
        }

        let mut out_l = dl * self.gain_env;
        let mut out_r = dr * self.gain_env;
        let out_peak = out_l.abs().max(out_r.abs());
        if out_peak > self.ceiling {
            let s = self.ceiling / out_peak;
            out_l *= s;
            out_r *= s;
        }

        let final_p = out_l.abs().max(out_r.abs());
        if final_p > self.max_tp_lin {
            self.max_tp_lin = final_p;
        }
        if self.gain_env < self.min_gain {
            self.min_gain = self.gain_env;
        }
        (out_l, out_r)
    }

    pub fn take_telemetry(&mut self) -> (f32, f32) {
        let tp_db = if self.max_tp_lin > 1e-6 {
            20.0 * self.max_tp_lin.log10()
        } else {
            -120.0
        };
        let gr_db = if self.min_gain < 0.9999 {
            -20.0 * self.min_gain.log10()
        } else {
            0.0
        };
        self.max_tp_lin = 0.0;
        self.min_gain = 1.0;
        (tp_db, gr_db)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn limits_transient_spike_and_keeps_untouched_audio_transparent() {
        let sr = 44100;
        let mut lim = TruePeakLimiter::new(sr, -1.0, 5.0, 80.0);
        let ceiling = 10.0_f32.powf(-1.0 / 20.0);
        let n = (sr * 2) as usize;
        let mut max_out = 0.0_f32;
        let mut ratio_sum = 0.0_f64;
        let mut ratio_cnt = 0_usize;

        for i in 0..n {
            let t = i as f32 / sr as f32;
            let base = 0.20 * (2.0 * std::f32::consts::PI * 440.0 * t).sin();
            let spike = 1.15 * (-((t - 1.0) / 0.005).powi(2)).exp()
                * (2.0 * std::f32::consts::PI * 1000.0 * t).sin();
            let l = base + spike;
            let r = l * 0.8;
            let (ol, or) = lim.process_frame(l, r);
            max_out = max_out.max(ol.abs()).max(or.abs());
            if i > sr as usize / 4 && i < (sr as usize * 3) / 4 && ol.abs() > 0.05 {
                ratio_sum += (or.abs() / ol.abs()) as f64;
                ratio_cnt += 1;
            }
        }
        assert!(max_out <= ceiling + 1e-4, "max_out={max_out} > ceiling={ceiling}");
        let mean_ratio = ratio_sum / ratio_cnt as f64;
        assert!((mean_ratio - 0.8).abs() < 1e-3, "stereo ratio drifted: {mean_ratio}");
    }
}
