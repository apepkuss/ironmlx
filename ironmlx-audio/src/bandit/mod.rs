//! Native 48 kHz source separation for wangzi6224/bandit-v2-multi-mlx.
//! The three masks share the band splitter and all sixteen bidirectional GRUs.
mod model;

use crate::{signal::resample_mono_with_limit, PcmBuffer, PcmFormat, SessionControl};
use anyhow::{ensure, Context, Result};
use mlx::{
    ops::{
        self,
        fft::{self, FftNorm},
    },
    Array, Dtype,
};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::{io::Read, path::Path};

const BANDS: usize = 64;
const FFT: usize = 2048;
const STRIDE: usize = 512;
const BINS: usize = FFT / 2 + 1;
pub const RATE: u32 = 48_000;
pub const MAX_SECONDS: u32 = 300;
const HOP: usize = 4 * RATE as usize;
const WINDOW: usize = 2 * HOP;
const FRAMES: usize = WINDOW / STRIDE + 1;
const BYTES: u64 = 148_327_072;
const SHA256: &str = "fd20ca0c9bb2d3358449a4027d2a4fdb1dea79252080673ff5d1eb4c17701c39";
const PROFILE: &str = include_str!("profile.json");

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stem {
    Speech,
    Music,
    Sfx,
}
impl Stem {
    pub const ALL: [Self; 3] = [Self::Speech, Self::Music, Self::Sfx];
    pub fn name(self) -> &'static str {
        match self {
            Self::Speech => "speech",
            Self::Music => "music",
            Self::Sfx => "sfx",
        }
    }
}
#[derive(Serialize)]
pub struct Metadata {
    pub model_type: &'static str,
    pub artifact_role: &'static str,
}

pub fn preflight_model_metadata(directory: &Path) -> Result<Metadata> {
    let config: serde_json::Value = serde_json::from_reader(
        std::fs::File::open(directory.join("config.json"))?.take(4 * 1024 * 1024),
    )?;
    let profile: serde_json::Value = serde_json::from_str(PROFILE)?;
    for (key, value) in profile.as_object().context("invalid Bandit profile")? {
        ensure!(
            config.get(key) == Some(value),
            "unsupported Bandit v2 Multi setting {key}"
        );
    }
    ensure!(
        config["quantization"].is_null() && config["quantization_config"].is_null(),
        "Bandit requires unquantized FP32 weights"
    );
    ensure!(
        config["_weights_sha256"].is_null() || config["_weights_sha256"] == SHA256,
        "unsupported Bandit checkpoint"
    );
    Ok(Metadata {
        model_type: "bandit_v2",
        artifact_role: "audio_separation",
    })
}

// Repeated reflection also handles audio shorter than a half-window.
fn reflect(index: isize, len: usize) -> usize {
    if len == 1 {
        return 0;
    }
    let period = 2 * (len - 1);
    let p = index.rem_euclid(period as isize) as usize;
    p.min(period - p)
}

pub struct Bandit {
    net: model::Network,
    analysis: Vec<f32>,
    synthesis: Vec<f32>,
    scale: f32,
    normalization: Vec<f32>,
    blend: Vec<f32>,
}

impl Bandit {
    pub fn load(directory: &Path) -> Result<Self> {
        preflight_model_metadata(directory)?;
        let file = std::fs::File::open(directory.join("model.safetensors"))?;
        ensure!(
            file.metadata()?.len() == BYTES,
            "invalid Bandit checkpoint size"
        );
        let mut bytes = Vec::with_capacity(BYTES as usize);
        file.take(BYTES + 1).read_to_end(&mut bytes)?;
        ensure!(
            format!("{:x}", Sha256::digest(&bytes)) == SHA256,
            "Bandit weights SHA-256 mismatch"
        );
        let profile: serde_json::Value = serde_json::from_str(PROFILE)?;
        let bands = serde_json::from_value::<Vec<[usize; 2]>>(profile["band_specs"].clone())?
            .try_into()
            .map_err(|_| anyhow::anyhow!("invalid band count"))?;
        let net = model::Network::new(&bytes, bands)?;
        let analysis = net.window("stft.window")?;
        let synthesis = net.window("istft.window")?;
        let scale = analysis.iter().map(|x| x * x).sum::<f32>().sqrt();
        let mut normalization = vec![0.; WINDOW + FFT];
        for frame in 0..FRAMES {
            for (i, &w) in synthesis.iter().enumerate() {
                normalization[frame * STRIDE + i] += w * w;
            }
        }
        let blend = (0..WINDOW)
            .map(|i| (0.5 - 0.5 * (std::f64::consts::TAU * i as f64 / WINDOW as f64).cos()) as f32)
            .collect();
        Ok(Self {
            net,
            analysis,
            synthesis,
            scale,
            normalization,
            blend,
        })
    }
    pub fn weight_bytes(&self) -> usize {
        self.net.weight_bytes()
    }

    fn spectrum(&self, channels: &[Vec<f32>], start: isize) -> Result<Array> {
        let mut frames = Vec::with_capacity(channels.len() * FRAMES * FFT);
        for samples in channels {
            let chunk: Vec<_> = (0..WINDOW)
                .map(|i| samples[reflect(start + i as isize, samples.len())])
                .collect();
            for frame in 0..FRAMES {
                let offset = (frame * STRIDE) as isize - (FFT / 2) as isize;
                for (i, w) in self.analysis.iter().enumerate() {
                    frames.push(chunk[reflect(offset + i as isize, WINDOW)] * w / self.scale);
                }
            }
        }
        let frames = Array::try_from((
            frames.as_slice(),
            [channels.len() as i32, FRAMES as i32, FFT as i32],
        ))?;
        Ok(fft::rfft(&frames, FFT as i32, -1, FftNorm::Backward)?.contiguous(false)?)
    }

    fn synthesize(
        &self,
        spectrum: &Array,
        mask: &Array,
        start: isize,
        output: &mut PcmBuffer,
    ) -> Result<()> {
        let frames = fft::irfft(
            &ops::multiply(spectrum, mask)?,
            FFT as i32,
            -1,
            FftNorm::Backward,
        )?
        .to_vec::<f32>()?;
        let channels = usize::from(output.format.channels);
        let len = output.samples.len() / channels;
        for (channel, frames) in frames.as_chunks::<{ FRAMES * FFT }>().0.iter().enumerate() {
            let mut chunk = vec![0.; WINDOW + FFT];
            for (i, frame) in frames.as_chunks::<FFT>().0.iter().enumerate() {
                for (j, &sample) in frame.iter().enumerate() {
                    chunk[i * STRIDE + j] += sample * self.scale * self.synthesis[j];
                }
            }
            let from = (-start).max(0) as usize;
            let to = WINDOW.min((len as isize - start) as usize);
            for i in from..to {
                let dst = (start + i as isize) as usize * channels + channel;
                let src = i + FFT / 2;
                output.samples[dst] += self.blend[i] * chunk[src] / self.normalization[src];
            }
        }
        Ok(())
    }

    pub fn separate(
        &self,
        pcm: &PcmBuffer,
        stems: &[Stem],
        control: &dyn SessionControl,
    ) -> Result<Vec<PcmBuffer>> {
        control.check()?;
        let frames = pcm.frames()?;
        let n = usize::from(pcm.format.channels);
        ensure!(
            n <= 2 && frames <= MAX_SECONDS as usize * pcm.format.sample_rate as usize,
            "expected mono/stereo audio up to {MAX_SECONDS} seconds"
        );
        ensure!(
            !stems.is_empty()
                && stems.len() <= 3
                && stems
                    .iter()
                    .enumerate()
                    .all(|(i, s)| !stems[..i].contains(s)),
            "expected unique requested stems"
        );
        let mut channels = Vec::with_capacity(n);
        for ch in 0..n {
            let samples: Vec<_> = pcm.samples.iter().skip(ch).step_by(n).copied().collect();
            channels.push(if pcm.format.sample_rate == RATE {
                samples
            } else {
                resample_mono_with_limit(
                    &samples,
                    pcm.format.sample_rate,
                    RATE,
                    MAX_SECONDS,
                    control,
                )?
            });
        }
        let len = channels[0].len();
        let mut outputs = vec![
            PcmBuffer {
                format: PcmFormat {
                    sample_rate: RATE,
                    channels: pcm.format.channels
                },
                samples: vec![0.; len * n]
            };
            stems.len()
        ];
        // A periodic Hann window sums to one at a 50% hop, including
        // both file edges thanks to the reflected half-window context.
        for offset in (0..len + HOP).step_by(HOP) {
            control.check()?;
            let start = offset as isize - HOP as isize;
            let spectrum = self.spectrum(&channels, start)?;
            spectrum.eval()?;
            // MLX complex64 stores contiguous (real, imaginary) FP32 pairs.
            let mut bytes = vec![0u8; spectrum.size() * 8];
            spectrum.read_bytes_into(0, &mut bytes)?;
            let data = Array::from_bytes(
                &bytes,
                &[n as i32, FRAMES as i32, (BINS * 2) as i32],
                Dtype::Float32,
            )?;
            let features = self.net.encode(&data, control)?;
            for (stem, output) in stems.iter().zip(&mut outputs) {
                control.check()?;
                self.synthesize(&spectrum, &self.net.mask(&features, *stem)?, start, output)?;
            }
        }
        for out in &outputs {
            out.validate()?;
        }
        Ok(outputs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn repeated_reflection() {
        assert_eq!(
            (-4..6).map(|i| reflect(i, 3)).collect::<Vec<_>>(),
            [0, 1, 2, 1, 0, 1, 2, 1, 0, 1]
        );
        assert_eq!(reflect(-1024, 1), 0);
    }
    #[test]
    fn rejects_wrong_architecture_and_weights() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let path = tmp.path().join("config.json");
        std::fs::write(&path, PROFILE)?;
        preflight_model_metadata(tmp.path())?;
        std::fs::write(tmp.path().join("model.safetensors"), b"broken")?;
        assert!(Bandit::load(tmp.path()).is_err());
        let mut cfg: serde_json::Value = serde_json::from_str(PROFILE)?;
        cfg["band_specs"][1][0] = 1000.into();
        std::fs::write(&path, cfg.to_string())?;
        assert!(preflight_model_metadata(tmp.path()).is_err());
        Ok(())
    }
}
