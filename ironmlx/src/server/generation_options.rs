//! Shared causal generation controls. Keep the wire fields explicit so request
//! diagnostics can distinguish known fields from ignored client extensions.
use ironmlx_core::sampler::Sampler;
use ironmlx_runtime::core::{generation_types::RequestPriority, runtime_config::SamplingDefaults};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct IronMlxOptions {
    pub priority: Option<Priority>,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Priority {
    Foreground,
    Background,
}

impl IronMlxOptions {
    pub fn priority(self, tier: Option<&str>) -> RequestPriority {
        match self.priority {
            Some(Priority::Background) => RequestPriority::Background,
            Some(Priority::Foreground) => RequestPriority::Foreground,
            None if tier == Some("flex") => RequestPriority::Background,
            None => RequestPriority::Foreground,
        }
    }

    pub fn validate_tier(self, tier: Option<&str>) -> anyhow::Result<()> {
        anyhow::ensure!(
            matches!(tier, None | Some("auto" | "default" | "flex")),
            "service_tier must be `auto`, `default`, or `flex`"
        );
        anyhow::ensure!(
            !matches!(
                (tier, self.priority),
                (Some("flex"), Some(Priority::Foreground))
                    | (Some("default"), Some(Priority::Background))
            ),
            "ironmlx.priority conflicts with service_tier"
        );
        Ok(())
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(untagged)]
pub enum Stop {
    One(String),
    Many(Vec<String>),
}
impl Stop {
    pub fn as_slice(&self) -> &[String] {
        match self {
            Self::One(s) => std::slice::from_ref(s),
            Self::Many(v) => v,
        }
    }
}

pub fn validate_stop(stops: &[String], structured: bool) -> anyhow::Result<()> {
    anyhow::ensure!(
        stops.is_empty() || !structured,
        "stop sequences cannot be combined with structured output"
    );
    anyhow::ensure!(
        stops.len() <= 16 && stops.iter().all(|s| !s.is_empty() && s.len() <= 1024),
        "expected up to 16 non-empty stop sequences of at most 1024 bytes each"
    );
    Ok(())
}

pub struct Sampling {
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<i32>,
    min_p: Option<f32>,
    repetition_penalty: Option<f32>,
    frequency_penalty: Option<f32>,
    presence_penalty: Option<f32>,
    seed: Option<u64>,
}
impl Sampling {
    pub fn validate(&self, max_temperature: f32) -> anyhow::Result<()> {
        if let Some(t) = self.temperature {
            anyhow::ensure!(
                t.is_finite() && (0.0..=max_temperature).contains(&t),
                "temperature must be finite and between 0 and {max_temperature}"
            );
        }
        if let Some(p) = self.top_p {
            anyhow::ensure!(p > 0.0 && p <= 1.0, "top_p must be finite and in (0, 1]");
        }
        if let Some(p) = self.min_p {
            anyhow::ensure!(
                (0.0..=1.0).contains(&p),
                "min_p must be finite and in [0, 1]"
            );
        }
        if let Some(k) = self.top_k {
            anyhow::ensure!(k > 0, "top_k must be greater than zero");
        }
        if let Some(p) = self.repetition_penalty {
            anyhow::ensure!(
                p.is_finite() && p > 0.0,
                "repetition_penalty must be finite and greater than zero"
            );
        }
        for (name, value) in [
            ("frequency_penalty", self.frequency_penalty),
            ("presence_penalty", self.presence_penalty),
        ] {
            if let Some(value) = value {
                anyhow::ensure!(
                    value.is_finite() && (-2.0..=2.0).contains(&value),
                    "{name} must be finite and between -2 and 2"
                );
            }
        }
        Ok(())
    }
    pub fn build(&self, defaults: SamplingDefaults) -> Sampler {
        let mut s = Sampler::greedy();
        if let Some(t) = self.temperature.or(defaults.temperature) {
            if t > 0.0 {
                s = s.with_temperature(t);
            }
        }
        if let Some(p) = self.top_p.or(defaults.top_p) {
            if p > 0.0 && p <= 1.0 {
                s = s.with_top_p(p);
            }
        }
        if let Some(k) = self.top_k.or(defaults.top_k) {
            if k > 0 {
                s = s.with_top_k(k);
            }
        }
        if let Some(penalty) = self.repetition_penalty.or(defaults.repetition_penalty) {
            if penalty > 0.0 && penalty != 1.0 {
                s = s.with_repetition_penalty(penalty);
            }
        }
        if let Some(p) = self.min_p.filter(|p| *p > 0.0) {
            s = s.with_min_p(p);
        }
        s = match self.seed {
            Some(seed) => s.with_seed(seed),
            None => s.with_fresh_seed(super::openai::fresh_request_seed()),
        };
        // Keep explicit zero equivalent to omission, including fast-path eligibility.
        if let Some(penalty) = self.frequency_penalty.filter(|value| *value != 0.0) {
            s = s.with_frequency_penalty(penalty);
        }
        if let Some(penalty) = self.presence_penalty.filter(|value| *value != 0.0) {
            s = s.with_presence_penalty(penalty);
        }
        s
    }
}
impl From<&super::openai::ChatRequest> for Sampling {
    fn from(req: &super::openai::ChatRequest) -> Self {
        Self {
            temperature: req.temperature,
            top_p: req.top_p,
            top_k: req.top_k,
            min_p: req.min_p,
            repetition_penalty: req.repetition_penalty,
            frequency_penalty: req.frequency_penalty,
            presence_penalty: req.presence_penalty,
            seed: req.seed,
        }
    }
}
impl From<&super::anthropic::MessagesRequest> for Sampling {
    fn from(req: &super::anthropic::MessagesRequest) -> Self {
        Self {
            temperature: req.temperature,
            top_p: req.top_p,
            top_k: req.top_k,
            min_p: req.min_p,
            repetition_penalty: req.repetition_penalty,
            frequency_penalty: req.frequency_penalty,
            presence_penalty: req.presence_penalty,
            seed: req.seed,
        }
    }
}
impl From<&super::responses::ResponsesRequest> for Sampling {
    fn from(req: &super::responses::ResponsesRequest) -> Self {
        Self {
            temperature: req.temperature,
            top_p: req.top_p,
            top_k: req.top_k,
            min_p: req.min_p,
            repetition_penalty: req.repetition_penalty,
            frequency_penalty: req.frequency_penalty,
            presence_penalty: req.presence_penalty,
            seed: req.seed,
        }
    }
}

#[derive(Debug, Default)]
pub struct OutputConfig {
    pub native: Option<ironmlx_lm::core::native_output::NativeOutputDecoderConfig>,
    pub stop: Vec<String>,
}
impl OutputConfig {
    pub fn new(
        native: Option<ironmlx_lm::core::native_output::NativeOutputDecoderConfig>,
        stop: Option<Stop>,
    ) -> Self {
        Self {
            native,
            stop: match stop {
                None => Vec::new(),
                Some(Stop::One(s)) => vec![s],
                Some(Stop::Many(v)) => v,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::{
        anthropic::MessagesRequest,
        openai::{build_sampler, ChatRequest},
        responses::ResponsesRequest,
    };
    use serde_json::json;

    #[test]
    fn causal_protocols_resolve_the_same_sampler_priority_and_stop() {
        let mut body = json!({"model":"local", "messages":[{"role":"user","content":"Hi"}],
            "temperature":0.7, "top_p":0.8,"top_k":11,"min_p":0.05,"repetition_penalty":1.2,
            "presence_penalty":-0.3,"frequency_penalty":0.4,"seed":7,
            "ironmlx":{"priority":"background"},"stop":"结束"});
        let chat: ChatRequest = serde_json::from_value(body.clone()).unwrap();
        body["input"] = json!("Hi");
        let responses: ResponsesRequest = serde_json::from_value(body.clone()).unwrap();
        body["stop_sequences"] = json!(["结束"]);
        body["service_tier"] = json!("standard_only");
        let messages: MessagesRequest = serde_json::from_value(body).unwrap();
        for req in [
            chat,
            responses.normalize().unwrap().chat,
            messages.into_chat_request().unwrap(),
        ] {
            req.validate_sampling().unwrap();
            let sampler = build_sampler(
                &req,
                SamplingDefaults {
                    top_k: Some(20),
                    ..Default::default()
                },
            );
            assert_eq!(sampler.temperature, 0.7);
            assert_eq!(sampler.top_p, Some(0.8));
            assert_eq!(sampler.top_k, Some(11));
            assert_eq!(sampler.min_p, Some(0.05));
            assert_eq!(sampler.repetition_penalty, Some(1.2));
            assert_eq!(sampler.frequency_penalty, Some(0.4));
            assert_eq!(sampler.presence_penalty, Some(-0.3));
            assert_eq!(sampler.seed, 7);
            assert_eq!(req.request_priority(), RequestPriority::Background);
            assert_eq!(req.stop.unwrap().as_slice(), ["结束"]);
        }
    }

    #[test]
    fn reject_invalid_controls_before_scheduling() {
        for extra in [
            json!({"top_k":0}),
            json!({"min_p":1.01}),
            json!({"repetition_penalty":0}),
            json!({"frequency_penalty":2.1}),
            json!({"presence_penalty":-2.1}),
            json!({"ironmlx":{"priority":"foreground"},"service_tier":"flex"}),
            json!({"stop":[""],"stop_sequences":[""]}),
        ] {
            let mut body = json!({"messages":[{"role":"user","content":"Hi"}],"input":"Hi"});
            body.as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            assert!(serde_json::from_value::<ChatRequest>(body.clone())
                .unwrap()
                .validate_sampling()
                .is_err());
            assert!(serde_json::from_value::<ResponsesRequest>(body.clone())
                .unwrap()
                .validate_topology_contract()
                .is_err());
            assert!(serde_json::from_value::<MessagesRequest>(body)
                .unwrap()
                .validate_topology_contract()
                .is_err());
        }
    }
}
