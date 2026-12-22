//! Exclusive wall-clock intervals at the existing evaluation boundaries.
//! Do not insert GPU fences here: pending MLX work belongs to the interval
//! in which it is actually forced. Only emit complete, successful sessions.
use std::{collections::BTreeMap, time::Instant};

#[derive(Default, serde::Serialize)]
struct Stage {
    ns: u64,
    calls: u64,
}

pub(super) struct Profile {
    pub voice_hit: bool,
    pub prefill_hits: usize,
    pub depth_group: usize,
    pub depth_layer_evals: u64,
    start: Instant,
    last: Instant,
    stages: BTreeMap<&'static str, Stage>,
    first: Option<serde_json::Value>,
}

impl Profile {
    pub fn new() -> crate::Result<Self> {
        let start = Instant::now();
        Ok(Self {
            voice_hit: false,
            prefill_hits: 0,
            depth_group: depth_group()?,
            depth_layer_evals: 0,
            start,
            last: start,
            stages: BTreeMap::new(),
            first: None,
        })
    }

    pub fn mark(&mut self, name: &'static str) {
        let now = Instant::now();
        let stage = self.stages.entry(name).or_default();
        stage.ns += now.duration_since(self.last).as_nanos() as u64;
        stage.calls += 1;
        self.last = now;
    }

    pub fn first_pcm(&mut self) {
        if self.first.is_none() {
            self.first = Some(serde_json::json!(&self.stages));
        }
    }

    pub fn finish(&mut self, samples: u64) {
        self.mark("other");
        let record = serde_json::json!({
            "voice_hit": self.voice_hit,
            "prefill_hits": self.prefill_hits,
            "depth_group": self.depth_group,
            "depth_layer_evals": self.depth_layer_evals,
            "samples": samples,
            "total_ns": self.last.duration_since(self.start).as_nanos(),
            "first_pcm": self.first,
            "stages": self.stages,
        });
        eprintln!("BREEZE_PROFILE {record}");
    }
}

fn depth_group() -> crate::Result<usize> {
    const KEY: &str = "IRONMLX_BREEZE_DEPTH_GROUP";
    let Some(value) = std::env::var_os(KEY) else {
        return Ok(super::DEFAULT_DEPTH_GROUP);
    };
    match value.to_str().and_then(|s| s.parse().ok()) {
        Some(n @ (1 | 2 | 4 | 6 | 12)) => Ok(n),
        _ => Err(crate::error::invalid(KEY, "expected 1, 2, 4, 6 or 12")),
    }
}
