//! Join the audio of separately generated sentences. Only a 5 ms tail is held
//! back, and the audio within a sentence stays bit-exact.
use super::super::{model_error, write_pcm_s16le, ApiError, PcmBuffer, PcmFormat};

const QUIET: f32 = 0.005;

pub(super) struct Join {
    format: PcmFormat,
    tail: Vec<f32>,
    quiet: usize,
}

impl Join {
    pub fn new(format: PcmFormat) -> Self {
        Self {
            format,
            tail: Vec::new(),
            quiet: 0,
        }
    }

    fn samples(&self, ms: usize) -> usize {
        self.format.sample_rate as usize * ms / 1000
    }

    /// `pause` is the least silence before the first audio of a further
    /// sentence, in milliseconds.
    pub fn push(
        &mut self,
        mut pcm: PcmBuffer,
        pause: Option<u16>,
    ) -> Result<Vec<u8>, Box<ApiError>> {
        let edge = self.samples(5);
        let mut samples = std::mem::take(&mut self.tail);
        if let Some(ms) = pause {
            // Count the model's existing silence on both sides before
            // inserting a minimum pause. Never cut any model samples.
            let leading = pcm.samples.iter().take_while(|s| s.abs() < QUIET).count();
            let extra = self.samples(ms.into()).saturating_sub(self.quiet + leading);
            fade(edge, samples.iter_mut().rev());
            fade(edge, pcm.samples.iter_mut());
            samples.resize(samples.len() + extra, 0.);
        }
        self.quiet = pcm
            .samples
            .iter()
            .rev()
            .take_while(|s| s.abs() < QUIET)
            .count();
        samples.append(&mut pcm.samples);
        self.tail = samples.split_off(samples.len().saturating_sub(edge));
        self.encode(samples)
    }

    pub fn finish(&mut self) -> Result<Vec<u8>, Box<ApiError>> {
        let tail = std::mem::take(&mut self.tail);
        self.encode(tail)
    }

    fn encode(&self, samples: Vec<f32>) -> Result<Vec<u8>, Box<ApiError>> {
        let mut bytes = Vec::with_capacity(2 * samples.len());
        if !samples.is_empty() {
            let pcm = PcmBuffer {
                format: self.format,
                samples,
            };
            write_pcm_s16le(&pcm, &mut bytes).map_err(model_error)?;
        }
        Ok(bytes)
    }
}

fn fade<'a>(length: usize, edge: impl Iterator<Item = &'a mut f32>) {
    for (i, sample) in edge.take(length).enumerate() {
        *sample *= i as f32 / (length - 1) as f32;
    }
}
