mod limiter;

use std::io::{self, Read, Write};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use serde::{Deserialize, Serialize};

use crate::limiter::TruePeakLimiter;

#[derive(Deserialize, Debug)]
struct CommandHeader {
    cmd: String,
    #[serde(default)]
    at_sample: u64,
    #[serde(default)]
    sample: u64,
    #[serde(default)]
    gain: f32,
    #[serde(default)]
    pcm_bytes: usize,
}

#[derive(Serialize)]
struct Telemetry {
    playing: bool,
    sample: u64,
    total_samples: u64,
    vu_l: f32,
    vu_r: f32,
    gr_db: f32,
    tp_db: f32,
}

/// Shared timeline audio buffer (interleaved stereo f32 frames).
/// `try_lock` inside the real-time audio callback guarantees zero priority inversion;
/// splices only happen once every ~60–120 seconds when a new transition is pre-rendered.
struct Timeline {
    /// Interleaved stereo samples: length = 2 * frame_count
    samples: Vec<f32>,
    /// Absolute frame index corresponding to `samples[0]`
    base_frame: u64,
}

impl Timeline {
    fn new() -> Self {
        Self {
            samples: Vec::new(),
            base_frame: 0,
        }
    }

    fn total_frames(&self) -> u64 {
        self.base_frame + (self.samples.len() / 2) as u64
    }

    /// Seamlessly replace the timeline from `at_frame` onward with new stereo PCM frames,
    /// while trimming audio far behind `playhead` to keep memory bounded on multi-hour sets.
    fn splice(&mut self, at_frame: u64, new_interleaved: &[f32], playhead: u64) {
        if at_frame == 0 {
            self.base_frame = 0;
            self.samples.clear();
            self.samples.extend_from_slice(new_interleaved);
            return;
        }
        // Trim played audio > 10 seconds behind playhead to keep RAM flat over 10-hour sessions
        let keep_from = playhead.saturating_sub(44100 * 10);
        if keep_from > self.base_frame {
            let drop_frames = (keep_from - self.base_frame).min((self.samples.len() / 2) as u64) as usize;
            if drop_frames > 0 {
                self.samples.drain(0..drop_frames * 2);
                self.base_frame += drop_frames as u64;
            }
        }
        if at_frame < self.base_frame {
            // Splice point already passed; ignore stale splice
            return;
        }
        let rel = (at_frame - self.base_frame) as usize;
        let cur_frames = self.samples.len() / 2;
        if rel < cur_frames {
            self.samples.truncate(rel * 2);
        } else if rel > cur_frames {
            self.samples.resize(rel * 2, 0.0);
        }
        self.samples.extend_from_slice(new_interleaved);
    }
}

struct SharedState {
    timeline: Mutex<Timeline>,
    playing: AtomicBool,
    quit: AtomicBool,
    playhead: AtomicU64,
    total_frames: AtomicU64,
    volume_bits: AtomicU32,
    vu_l_bits: AtomicU32,
    vu_r_bits: AtomicU32,
    tp_db_bits: AtomicU32,
    gr_db_bits: AtomicU32,
}

impl SharedState {
    fn new() -> Self {
        Self {
            timeline: Mutex::new(Timeline::new()),
            playing: AtomicBool::new(false),
            quit: AtomicBool::new(false),
            playhead: AtomicU64::new(0),
            total_frames: AtomicU64::new(0),
            volume_bits: AtomicU32::new(1.0_f32.to_bits()),
            vu_l_bits: AtomicU32::new((-60.0_f32).to_bits()),
            vu_r_bits: AtomicU32::new((-60.0_f32).to_bits()),
            tp_db_bits: AtomicU32::new((-60.0_f32).to_bits()),
            gr_db_bits: AtomicU32::new(0.0_f32.to_bits()),
        }
    }
}

fn rms_to_db(sum_sq: f64, count: usize) -> f32 {
    if count == 0 {
        return -60.0;
    }
    let rms = (sum_sq / count as f64).sqrt() as f32;
    if rms <= 1e-3 {
        -60.0
    } else {
        (20.0 * rms.log10()).max(-60.0)
    }
}

fn start_audio_stream(
    state: Arc<SharedState>,
    target_sr: u32,
) -> Result<cpal::Stream, Box<dyn std::error::Error>> {
    let host = cpal::default_host();
    let device = host
        .default_output_device()
        .ok_or("No default audio output device found")?;

    let mut supported = device.supported_output_configs()?;
    let chosen = supported
        .find(|c| {
            c.channels() >= 2
                && c.min_sample_rate().0 <= target_sr
                && c.max_sample_rate().0 >= target_sr
                && c.sample_format() == cpal::SampleFormat::F32
        })
        .map(|c| c.with_sample_rate(cpal::SampleRate(target_sr)))
        .or_else(|| device.default_output_config().ok())
        .ok_or("No compatible f32 stereo output config")?;

    let out_channels = chosen.channels() as usize;
    let out_sr = chosen.sample_rate().0;
    let mut limiter = TruePeakLimiter::new(out_sr, -1.0, 5.0, 80.0);
    let mut smoothed_vol = 1.0_f32;
    let mut tele_frames = 0_usize;
    let mut acc_l = 0.0_f64;
    let mut acc_r = 0.0_f64;

    let stream = device.build_output_stream(
        &chosen.into(),
        move |data: &mut [f32], _: &cpal::OutputCallbackInfo| {
            let frames = data.len() / out_channels;
            if !state.playing.load(Ordering::Relaxed) {
                data.fill(0.0);
                state.vu_l_bits.store((-60.0_f32).to_bits(), Ordering::Relaxed);
                state.vu_r_bits.store((-60.0_f32).to_bits(), Ordering::Relaxed);
                return;
            }
            let target_vol = f32::from_bits(state.volume_bits.load(Ordering::Relaxed));
            let mut pos = state.playhead.load(Ordering::Relaxed);

            if let Ok(tl) = state.timeline.try_lock() {
                let total = tl.total_frames();
                state.total_frames.store(total, Ordering::Relaxed);
                for f in 0..frames {
                    smoothed_vol += (target_vol - smoothed_vol) * 0.004;
                    let (mut in_l, mut in_r) = (0.0_f32, 0.0_f32);
                    if pos >= tl.base_frame && pos < total {
                        let idx = ((pos - tl.base_frame) as usize) * 2;
                        in_l = tl.samples[idx] * smoothed_vol;
                        in_r = tl.samples[idx + 1] * smoothed_vol;
                        pos += 1;
                    } else if pos >= total && total > 0 {
                        state.playing.store(false, Ordering::Relaxed);
                    }
                    let (ol, or) = limiter.process_frame(in_l, in_r);
                    let base_out = f * out_channels;
                    data[base_out] = ol;
                    if out_channels > 1 {
                        data[base_out + 1] = or;
                    }
                    for ch in 2..out_channels {
                        data[base_out + ch] = 0.0;
                    }
                    acc_l += (ol as f64) * (ol as f64);
                    acc_r += (or as f64) * (or as f64);
                    tele_frames += 1;
                }
                state.playhead.store(pos, Ordering::Relaxed);
            } else {
                // Rare splice lock contention: output clean silence for this single callback
                data.fill(0.0);
            }

            if tele_frames >= (out_sr as usize / 30).max(512) {
                let vu_l = rms_to_db(acc_l, tele_frames);
                let vu_r = rms_to_db(acc_r, tele_frames);
                let (tp_db, gr_db) = limiter.take_telemetry();
                state.vu_l_bits.store(vu_l.to_bits(), Ordering::Relaxed);
                state.vu_r_bits.store(vu_r.to_bits(), Ordering::Relaxed);
                state.tp_db_bits.store(tp_db.to_bits(), Ordering::Relaxed);
                state.gr_db_bits.store(gr_db.to_bits(), Ordering::Relaxed);
                acc_l = 0.0;
                acc_r = 0.0;
                tele_frames = 0;
            }
        },
        move |err| {
            let _ = writeln!(io::stderr(), "cpal stream error: {err}");
        },
        None,
    )?;
    stream.play()?;
    Ok(stream)
}

fn main() {
    let mut sr: u32 = 44100;
    let mut headless = false;
    let args: Vec<String> = std::env::args().collect();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--sr" if i + 1 < args.len() => {
                sr = args[i + 1].parse().unwrap_or(44100);
                i += 2;
            }
            "--headless" => {
                headless = true;
                i += 1;
            }
            _ => i += 1,
        }
    }

    let state = Arc::new(SharedState::new());
    let _stream = if headless {
        None
    } else {
        match start_audio_stream(state.clone(), sr) {
            Ok(s) => Some(s),
            Err(e) => {
                let _ = writeln!(io::stderr(), "Audio device unavailable ({e}), running headless");
                None
            }
        }
    };

    // 30Hz telemetry writer thread
    let tele_state = state.clone();
    let tele_handle = thread::spawn(move || {
        let stdout = io::stdout();
        let mut out = stdout.lock();
        while !tele_state.quit.load(Ordering::Relaxed) {
            let msg = Telemetry {
                playing: tele_state.playing.load(Ordering::Relaxed),
                sample: tele_state.playhead.load(Ordering::Relaxed),
                total_samples: tele_state.total_frames.load(Ordering::Relaxed),
                vu_l: f32::from_bits(tele_state.vu_l_bits.load(Ordering::Relaxed)),
                vu_r: f32::from_bits(tele_state.vu_r_bits.load(Ordering::Relaxed)),
                gr_db: f32::from_bits(tele_state.gr_db_bits.load(Ordering::Relaxed)),
                tp_db: f32::from_bits(tele_state.tp_db_bits.load(Ordering::Relaxed)),
            };
            if let Ok(line) = serde_json::to_string(&msg) {
                if writeln!(out, "{line}").is_err() || out.flush().is_err() {
                    break;
                }
            }
            thread::sleep(Duration::from_millis(33));
        }
    });

    // Stdin binary frame command loop
    let stdin = io::stdin();
    let mut reader = stdin.lock();
    let mut len_buf = [0u8; 4];
    while reader.read_exact(&mut len_buf).is_ok() {
        let h_len = u32::from_le_bytes(len_buf) as usize;
        if h_len == 0 || h_len > 1_048_576 {
            break;
        }
        let mut h_buf = vec![0u8; h_len];
        if reader.read_exact(&mut h_buf).is_err() {
            break;
        }
        let hdr: CommandHeader = match serde_json::from_slice(&h_buf) {
            Ok(h) => h,
            Err(_) => break,
        };
        let mut pcm_bytes = vec![0u8; hdr.pcm_bytes];
        if hdr.pcm_bytes > 0 && reader.read_exact(&mut pcm_bytes).is_err() {
            break;
        }
        match hdr.cmd.as_str() {
            "splice" => {
                let n_f32 = pcm_bytes.len() / 4;
                let mut pcm = Vec::with_capacity(n_f32);
                for chunk in pcm_bytes.chunks_exact(4) {
                    pcm.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                }
                let playhead = state.playhead.load(Ordering::Relaxed);
                if let Ok(mut tl) = state.timeline.lock() {
                    tl.splice(hdr.at_sample, &pcm, playhead);
                    state.total_frames.store(tl.total_frames(), Ordering::Relaxed);
                }
            }
            "play" => state.playing.store(true, Ordering::Relaxed),
            "pause" => state.playing.store(false, Ordering::Relaxed),
            "stop" => {
                state.playing.store(false, Ordering::Relaxed);
                state.playhead.store(0, Ordering::Relaxed);
                if let Ok(mut tl) = state.timeline.lock() {
                    tl.samples.clear();
                    tl.base_frame = 0;
                }
                state.total_frames.store(0, Ordering::Relaxed);
            }
            "seek" => {
                let total = state.total_frames.load(Ordering::Relaxed);
                state.playhead.store(hdr.sample.min(total), Ordering::Relaxed);
            }
            "volume" => {
                let g = hdr.gain.clamp(0.0, 2.0);
                state.volume_bits.store(g.to_bits(), Ordering::Relaxed);
            }
            "quit" => break,
            _ => {}
        }
    }

    state.playing.store(false, Ordering::Relaxed);
    state.quit.store(true, Ordering::Relaxed);
    let _ = tele_handle.join();
}
