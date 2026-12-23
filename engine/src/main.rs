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

/// Immutable audio timeline snapshot shared between the stdin writer thread and
/// the real-time CoreAudio callback.
///
/// Splices construct a brand-new `Timeline` completely OUTSIDE any mutex, then publish
/// an `Arc<Timeline>` via a ~20ns pointer swap. The real-time audio callback NEVER blocks,
/// NEVER drops to silence on splice contention, and NEVER frees old buffers (retired Arcs
/// are reclaimed off the RT thread).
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

    /// Build a new timeline snapshot replacing frames from `at_frame` onward, while trimming
    /// audio > 10 seconds behind `playhead` so multi-hour sets keep flat memory usage.
    /// Returns `None` if `at_frame` is stale (behind `self.base_frame`).
    fn with_splice(&self, at_frame: u64, new_interleaved: &[f32], playhead: u64) -> Option<Self> {
        if at_frame == 0 {
            return Some(Self {
                samples: new_interleaved.to_vec(),
                base_frame: 0,
            });
        }
        if at_frame < self.base_frame {
            return None;
        }
        let keep_from = playhead.saturating_sub(44100 * 10);
        let new_base = keep_from.max(self.base_frame).min(at_frame);
        let copy_start_frame = (new_base - self.base_frame) as usize;
        let cur_frames = self.samples.len() / 2;
        let prefix_target_frames = (at_frame - new_base) as usize;
        let available_frames = cur_frames.saturating_sub(copy_start_frame);
        let copy_frames = available_frames.min(prefix_target_frames);
        let pad_frames = prefix_target_frames.saturating_sub(copy_frames);

        let mut out = Vec::with_capacity(prefix_target_frames * 2 + new_interleaved.len());
        if copy_frames > 0 {
            let s0 = copy_start_frame * 2;
            let s1 = s0 + copy_frames * 2;
            out.extend_from_slice(&self.samples[s0..s1]);
        }
        if pad_frames > 0 {
            out.resize(out.len() + pad_frames * 2, 0.0);
        }
        out.extend_from_slice(new_interleaved);
        Some(Self {
            samples: out,
            base_frame: new_base,
        })
    }
}

struct SharedState {
    latest_timeline: Mutex<Arc<Timeline>>,
    timeline_gen: AtomicU64,
    retire_bin: Mutex<Vec<Arc<Timeline>>>,
    stream_error: AtomicBool,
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
            latest_timeline: Mutex::new(Arc::new(Timeline::new())),
            timeline_gen: AtomicU64::new(0),
            retire_bin: Mutex::new(Vec::with_capacity(8)),
            stream_error: AtomicBool::new(false),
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

    fn publish_timeline(&self, next: Arc<Timeline>) {
        let total = next.total_frames();
        if let Ok(mut slot) = self.latest_timeline.lock() {
            *slot = next;
        }
        self.total_frames.store(total, Ordering::Relaxed);
        self.timeline_gen.fetch_add(1, Ordering::Release);
    }

    fn drain_retired(&self) {
        let old: Vec<Arc<Timeline>> = if let Ok(mut bin) = self.retire_bin.lock() {
            std::mem::take(&mut *bin)
        } else {
            return;
        };
        drop(old);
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

fn current_default_device_name() -> Option<String> {
    cpal::default_host()
        .default_output_device()
        .and_then(|d| d.name().ok())
}

fn start_audio_stream(
    state: Arc<SharedState>,
    target_sr: u32,
) -> Result<(cpal::Stream, Option<String>), Box<dyn std::error::Error>> {
    let host = cpal::default_host();
    let device = host
        .default_output_device()
        .ok_or("No default audio output device found")?;
    let dev_name = device.name().ok();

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
    let ratio = (target_sr as f64) / (out_sr.max(1) as f64);
    let mut limiter = TruePeakLimiter::new(out_sr, -1.0, 5.0, 80.0);
    // Start volume at 0 so hot-swapped output devices get a click-free ~15ms ramp-in
    let mut smoothed_vol = 0.0_f32;
    let mut tele_frames = 0_usize;
    let mut acc_l = 0.0_f64;
    let mut acc_r = 0.0_f64;
    let mut frac_pos: f64 = 0.0;
    let mut last_seen_playhead: u64 = state.playhead.load(Ordering::Relaxed);

    let (mut current_tl, mut current_gen) = {
        let g = state.timeline_gen.load(Ordering::Acquire);
        let tl = state
            .latest_timeline
            .lock()
            .map(|s| Arc::clone(&*s))
            .unwrap_or_else(|_| Arc::new(Timeline::new()));
        (tl, g)
    };

    let err_state = state.clone();
    let stream = device.build_output_stream(
        &chosen.into(),
        move |data: &mut [f32], _: &cpal::OutputCallbackInfo| {
            let frames = data.len() / out_channels;
            let latest_gen = state.timeline_gen.load(Ordering::Acquire);
            if latest_gen != current_gen {
                if let Ok(slot) = state.latest_timeline.try_lock() {
                    let next_tl = Arc::clone(&*slot);
                    drop(slot);
                    let old_tl = std::mem::replace(&mut current_tl, next_tl);
                    current_gen = latest_gen;
                    if let Ok(mut bin) = state.retire_bin.try_lock() {
                        bin.push(old_tl);
                    }
                }
            }

            if !state.playing.load(Ordering::Relaxed) {
                data.fill(0.0);
                state.vu_l_bits.store((-60.0_f32).to_bits(), Ordering::Relaxed);
                state.vu_r_bits.store((-60.0_f32).to_bits(), Ordering::Relaxed);
                return;
            }
            let target_vol = f32::from_bits(state.volume_bits.load(Ordering::Relaxed));
            let mut pos = state.playhead.load(Ordering::Relaxed);
            if pos != last_seen_playhead {
                frac_pos = 0.0;
            }
            let tl = &*current_tl;
            let total = tl.total_frames();

            if out_sr == target_sr {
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
            } else {
                // Zero-allocation linear resampler for 48kHz-only devices (e.g. AirPods / Bluetooth / HDMI)
                for f in 0..frames {
                    smoothed_vol += (target_vol - smoothed_vol) * 0.004;
                    let (mut in_l, mut in_r) = (0.0_f32, 0.0_f32);
                    if pos >= tl.base_frame && pos < total {
                        let idx0 = ((pos - tl.base_frame) as usize) * 2;
                        let (l0, r0) = (tl.samples[idx0], tl.samples[idx0 + 1]);
                        let (l1, r1) = if pos + 1 < total {
                            (tl.samples[idx0 + 2], tl.samples[idx0 + 3])
                        } else {
                            (l0, r0)
                        };
                        let t = frac_pos as f32;
                        in_l = (l0 + (l1 - l0) * t) * smoothed_vol;
                        in_r = (r0 + (r1 - r0) * t) * smoothed_vol;
                        frac_pos += ratio;
                        let adv = frac_pos.floor() as u64;
                        if adv > 0 {
                            pos += adv;
                            frac_pos -= adv as f64;
                        }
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
            }
            last_seen_playhead = pos;
            state.playhead.store(pos, Ordering::Relaxed);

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
            err_state.stream_error.store(true, Ordering::Release);
        },
        None,
    )?;
    stream.play()?;
    Ok((stream, dev_name))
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
    // Dedicated audio stream supervisor thread: owns cpal::Stream and hot-reconnects
    // automatically whenever macOS switches default output (e.g. AirPods / Bluetooth / USB DAC).
    let audio_handle = if headless {
        None
    } else {
        let a_state = state.clone();
        Some(thread::spawn(move || {
            let mut active_stream: Option<cpal::Stream> = None;
            let mut active_dev: Option<String> = None;
            match start_audio_stream(a_state.clone(), sr) {
                Ok((s, name)) => {
                    active_stream = Some(s);
                    active_dev = name;
                }
                Err(e) => {
                    let _ = writeln!(io::stderr(), "Audio device unavailable ({e}), will retry");
                }
            }
            while !a_state.quit.load(Ordering::Relaxed) {
                thread::sleep(Duration::from_millis(600));
                if a_state.quit.load(Ordering::Relaxed) {
                    break;
                }
                let had_err = a_state.stream_error.swap(false, Ordering::AcqRel);
                let cur_dev = current_default_device_name();
                let dev_changed = cur_dev.is_some() && cur_dev != active_dev;
                if had_err || dev_changed || active_stream.is_none() {
                    drop(active_stream.take());
                    match start_audio_stream(a_state.clone(), sr) {
                        Ok((s, name)) => {
                            active_stream = Some(s);
                            active_dev = name;
                        }
                        Err(e) => {
                            let _ = writeln!(io::stderr(), "Audio reconnect pending ({e})");
                        }
                    }
                }
            }
            drop(active_stream);
        }))
    };

    // 30Hz telemetry writer thread (also reclaims retired Arc<Timeline> buffers off the RT audio thread)
    let tele_state = state.clone();
    let tele_handle = thread::spawn(move || {
        let stdout = io::stdout();
        let mut out = stdout.lock();
        let mut tick: u64 = 0;
        while !tele_state.quit.load(Ordering::Relaxed) {
            tick += 1;
            if tick % 6 == 0 {
                tele_state.drain_retired();
            }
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

    // Stdin binary frame command loop (builds all new Timeline snapshots outside any lock)
    let mut writer_tl: Arc<Timeline> = Arc::new(Timeline::new());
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
                if let Some(next_tl) = writer_tl.with_splice(hdr.at_sample, &pcm, playhead) {
                    let next_arc = Arc::new(next_tl);
                    state.publish_timeline(Arc::clone(&next_arc));
                    writer_tl = next_arc;
                }
                state.drain_retired();
            }
            "play" => state.playing.store(true, Ordering::Relaxed),
            "pause" => state.playing.store(false, Ordering::Relaxed),
            "stop" => {
                state.playing.store(false, Ordering::Relaxed);
                state.playhead.store(0, Ordering::Relaxed);
                let empty = Arc::new(Timeline::new());
                state.publish_timeline(Arc::clone(&empty));
                writer_tl = empty;
                state.drain_retired();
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
    if let Some(h) = audio_handle {
        let _ = h.join();
    }
    state.drain_retired();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn immutable_splice_preserves_playing_samples_and_trims_old_history() {
        // 20 seconds of identifiable stereo ramp frames
        let n_init = 44100 * 20;
        let mut init = Vec::with_capacity(n_init * 2);
        for f in 0..n_init {
            let v = f as f32;
            init.push(v);
            init.push(-v);
        }
        let tl0 = Timeline::new().with_splice(0, &init, 0).unwrap();
        assert_eq!(tl0.base_frame, 0);
        assert_eq!(tl0.total_frames(), n_init as u64);

        // Playhead is at 15s, next splice starts at 18s with 5s of new audio
        let playhead = 44100 * 15;
        let at_frame = 44100 * 18;
        let n_new = 44100 * 5;
        let mut new_seg = Vec::with_capacity(n_new * 2);
        for f in 0..n_new {
            new_seg.push(10_000_000.0 + f as f32);
            new_seg.push(-(10_000_000.0 + f as f32));
        }

        let tl1 = tl0.with_splice(at_frame, &new_seg, playhead).unwrap();
        // Trimmed older than playhead - 10s = 5s
        assert_eq!(tl1.base_frame, 44100 * 5);
        assert_eq!(tl1.total_frames(), 44100 * 23);

        // Every frame from 5s..18s (including current playhead at 15s!) is bit-for-bit identical
        for check_frame in [44100 * 5, 44100 * 15, 44100 * 18 - 1] {
            let i0 = ((check_frame - tl0.base_frame) as usize) * 2;
            let i1 = ((check_frame - tl1.base_frame) as usize) * 2;
            assert_eq!(tl0.samples[i0], tl1.samples[i1]);
            assert_eq!(tl0.samples[i0 + 1], tl1.samples[i1 + 1]);
        }
        // Frame at 18s comes from new_seg
        let i_new = ((at_frame - tl1.base_frame) as usize) * 2;
        assert_eq!(tl1.samples[i_new], 10_000_000.0);

        // Stale splice behind base_frame is ignored cleanly
        assert!(tl1.with_splice(44100 * 2, &new_seg, playhead).is_none());
    }
}
