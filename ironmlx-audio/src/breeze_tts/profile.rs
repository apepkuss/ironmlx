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
    start: Instant,
    last: Instant,
    stages: BTreeMap<&'static str, Stage>,
    first: Option<serde_json::Value>,
}

impl Profile {
    pub fn new() -> Self {
        let start = Instant::now();
        Self {
            start,
            last: start,
            stages: BTreeMap::new(),
            first: None,
        }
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
            "samples": samples,
            "total_ns": self.last.duration_since(self.start).as_nanos(),
            "first_pcm": self.first,
            "stages": self.stages,
        });
        eprintln!("BREEZE_PROFILE {record}");
    }
}
