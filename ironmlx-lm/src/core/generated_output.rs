//! Protocol-neutral typed output events and committed-token decoding.
//!
//! Generation engines remain responsible for sampling and committing token
//! ids. This module starts only after that commit boundary, so speculative
//! drafts, rollbacks, and diffusion-canvas intermediate states can never leak
//! into API-visible output events.

use anyhow::anyhow;

use crate::core::native_output::{NativeOutputDecoderConfig, NativeOutputParser};
use crate::core::tokenizer::{DecodeStream, Tokenizer};
use crate::core::tool_calling::{ToolCall, ToolCallParser, ToolDefinition, ToolDialect};
use crate::Result;

/// Whether a capability is backed by a native model/runtime contract.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CapabilitySupport {
    Unsupported,
    Native,
}

impl CapabilitySupport {
    pub fn is_supported(self) -> bool {
        matches!(self, Self::Native)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InputCapabilityProfile {
    pub text: CapabilitySupport,
    pub image: CapabilitySupport,
    pub audio: CapabilitySupport,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OutputCapabilityProfile {
    pub text: CapabilitySupport,
    pub reasoning: CapabilitySupport,
    pub reasoning_summary: CapabilitySupport,
    pub refusal: CapabilitySupport,
    pub audio: CapabilitySupport,
    pub image: CapabilitySupport,
}

/// Capabilities derived from loaded components and exact template contracts.
///
/// Optional typed channels default to unsupported. Model-specific tasks must
/// explicitly opt in only after their native channel and round-trip semantics
/// have been implemented and validated.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelCapabilityProfile {
    pub input: InputCapabilityProfile,
    pub output: OutputCapabilityProfile,
    pub function_tools: CapabilitySupport,
    pub structured_output: CapabilitySupport,
}

impl ModelCapabilityProfile {
    pub fn from_loaded_contract(
        supports_image_input: bool,
        tool_dialect: Option<ToolDialect>,
        supports_structured_output: bool,
        supports_reasoning: bool,
    ) -> Self {
        Self {
            input: InputCapabilityProfile {
                text: CapabilitySupport::Native,
                image: if supports_image_input {
                    CapabilitySupport::Native
                } else {
                    CapabilitySupport::Unsupported
                },
                audio: CapabilitySupport::Unsupported,
            },
            output: OutputCapabilityProfile {
                text: CapabilitySupport::Native,
                reasoning: if supports_reasoning {
                    CapabilitySupport::Native
                } else {
                    CapabilitySupport::Unsupported
                },
                reasoning_summary: CapabilitySupport::Unsupported,
                refusal: CapabilitySupport::Unsupported,
                audio: CapabilitySupport::Unsupported,
                image: CapabilitySupport::Unsupported,
            },
            function_tools: if tool_dialect.is_some() {
                CapabilitySupport::Native
            } else {
                CapabilitySupport::Unsupported
            },
            structured_output: if supports_structured_output {
                CapabilitySupport::Native
            } else {
                CapabilitySupport::Unsupported
            },
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AudioChunk {
    pub data: Vec<u8>,
    pub mime_type: String,
    pub sample_rate_hz: Option<u32>,
    pub channels: Option<u16>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImageArtifact {
    pub data: Vec<u8>,
    pub mime_type: String,
    pub width: Option<u32>,
    pub height: Option<u32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GeneratedFinishReason {
    Stop,
    Length,
    ToolCalls,
}

impl GeneratedFinishReason {
    pub fn from_generation(reason: &'static str, saw_tool_call: bool) -> Result<Self> {
        if saw_tool_call {
            return Ok(Self::ToolCalls);
        }
        match reason {
            "stop" => Ok(Self::Stop),
            "length" => Ok(Self::Length),
            other => Err(anyhow!("unsupported generation finish reason `{other}`")),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Stop => "stop",
            Self::Length => "length",
            Self::ToolCalls => "tool_calls",
        }
    }
}

/// Protocol-neutral output emitted after committed tokens are decoded.
#[derive(Debug, Clone, PartialEq)]
pub enum GeneratedOutputEvent {
    TextDelta(String),
    ReasoningDelta(String),
    ReasoningSummaryDelta(String),
    RefusalDelta(String),
    ToolCall(ToolCall),
    AudioDelta(AudioChunk),
    ImageOutput(ImageArtifact),
    Finished(GeneratedFinishReason),
}

impl GeneratedOutputEvent {
    pub fn kind(&self) -> &'static str {
        match self {
            Self::TextDelta(_) => "text",
            Self::ReasoningDelta(_) => "reasoning",
            Self::ReasoningSummaryDelta(_) => "reasoning_summary",
            Self::RefusalDelta(_) => "refusal",
            Self::ToolCall(_) => "tool_call",
            Self::AudioDelta(_) => "audio",
            Self::ImageOutput(_) => "image",
            Self::Finished(_) => "finished",
        }
    }
}

/// Request-local accumulation of every protocol-neutral output channel.
///
/// Protocol adapters may project this value into their own wire format, but
/// must explicitly reject channels that the protocol or endpoint cannot
/// represent. No typed output is silently folded into visible text.
#[derive(Debug, Default)]
pub struct CollectedGeneratedOutput {
    pub text: String,
    pub reasoning: String,
    pub reasoning_summary: String,
    pub refusal: String,
    pub tool_calls: Vec<ToolCall>,
    pub audio: Vec<AudioChunk>,
    pub images: Vec<ImageArtifact>,
    pub finish_reason: Option<GeneratedFinishReason>,
}

impl CollectedGeneratedOutput {
    pub fn push(&mut self, events: impl IntoIterator<Item = GeneratedOutputEvent>) -> Result<()> {
        for event in events {
            match event {
                GeneratedOutputEvent::TextDelta(delta) => self.text.push_str(&delta),
                GeneratedOutputEvent::ReasoningDelta(delta) => self.reasoning.push_str(&delta),
                GeneratedOutputEvent::ReasoningSummaryDelta(delta) => {
                    self.reasoning_summary.push_str(&delta);
                }
                GeneratedOutputEvent::RefusalDelta(delta) => self.refusal.push_str(&delta),
                GeneratedOutputEvent::ToolCall(call) => self.tool_calls.push(call),
                GeneratedOutputEvent::AudioDelta(chunk) => self.audio.push(chunk),
                GeneratedOutputEvent::ImageOutput(image) => self.images.push(image),
                GeneratedOutputEvent::Finished(reason) => {
                    anyhow::ensure!(
                        self.finish_reason.replace(reason).is_none(),
                        "generated output emitted more than one terminal event"
                    );
                }
            }
        }
        Ok(())
    }

    pub fn ensure_text_and_tools_only(&self, protocol: &str) -> Result<()> {
        anyhow::ensure!(
            self.reasoning.is_empty(),
            "{protocol} cannot represent reasoning output"
        );
        anyhow::ensure!(
            self.reasoning_summary.is_empty(),
            "{protocol} cannot represent reasoning summary output"
        );
        anyhow::ensure!(
            self.refusal.is_empty(),
            "{protocol} cannot represent refusal output"
        );
        anyhow::ensure!(
            self.audio.is_empty(),
            "{protocol} cannot represent audio output"
        );
        anyhow::ensure!(
            self.images.is_empty(),
            "{protocol} cannot represent image output"
        );
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct ToolOutputDecoderConfig {
    pub dialect: ToolDialect,
    pub response_id: String,
    pub definitions: Vec<ToolDefinition>,
    pub output_schema: Option<serde_json::Value>,
}

fn hides_reasoning(native: Option<NativeOutputDecoderConfig>) -> bool {
    native.is_some_and(|config| {
        !config.reasoning_enabled && config.dialect.hides_disabled_reasoning()
    })
}

/// Match only visible assistant text, retaining the longest possible marker
/// prefix across token boundaries. Each pattern has a KMP failure table.
struct StopPattern {
    text: String,
    failure: Vec<usize>,
    matched: usize,
}

impl StopPattern {
    fn new(text: String) -> Self {
        let mut pattern = Self {
            failure: vec![0; text.len()],
            text,
            matched: 0,
        };
        for i in 1..pattern.text.len() {
            pattern.advance(pattern.text.as_bytes()[i]);
            pattern.failure[i] = pattern.matched;
        }
        pattern.matched = 0;
        pattern
    }

    fn advance(&mut self, byte: u8) {
        let bytes = self.text.as_bytes();
        while self.matched > 0 && bytes[self.matched] != byte {
            self.matched = self.failure[self.matched - 1];
        }
        if bytes[self.matched] == byte {
            self.matched += 1;
        }
    }
}

#[derive(Default)]
struct StopMatcher {
    patterns: Vec<StopPattern>,
    pending: String,
    matched: Option<usize>,
}

impl StopMatcher {
    fn filter(
        &mut self,
        events: Vec<GeneratedOutputEvent>,
        eof: bool,
    ) -> Vec<GeneratedOutputEvent> {
        if self.patterns.is_empty() {
            return events;
        }
        let mut output = Vec::new();
        for event in events {
            if self.matched.is_some() {
                break;
            }
            let GeneratedOutputEvent::TextDelta(text) = event else {
                self.flush(&mut output);
                output.push(event);
                continue;
            };
            let offset = self.pending.len();
            self.pending.push_str(&text);
            for (i, byte) in text.bytes().enumerate() {
                let mut longest = 0;
                for (index, pattern) in self.patterns.iter_mut().enumerate() {
                    pattern.advance(byte);
                    if pattern.matched == pattern.text.len() && pattern.matched > longest {
                        self.matched = Some(index);
                        longest = pattern.matched;
                    }
                }
                if self.matched.is_some() {
                    self.pending.truncate(offset + i + 1 - longest);
                    self.flush(&mut output);
                    return output;
                }
            }
            let keep = self.patterns.iter().map(|p| p.matched).max().unwrap_or(0);
            let end = self.pending.len() - keep;
            if end > 0 {
                output.push(GeneratedOutputEvent::TextDelta(
                    self.pending.drain(..end).collect(),
                ));
            }
        }
        if eof {
            self.flush(&mut output);
        }
        output
    }

    fn flush(&mut self, output: &mut Vec<GeneratedOutputEvent>) {
        if !self.pending.is_empty() {
            output.push(GeneratedOutputEvent::TextDelta(std::mem::take(
                &mut self.pending,
            )));
        }
        for pattern in &mut self.patterns {
            pattern.matched = 0;
        }
    }
}

/// Converts committed token ids into protocol-neutral typed output events.
///
/// The decoder owns request-local detokenization and optional native tool
/// parsing. Future reasoning/refusal dialects plug in at this same boundary;
/// low-level generation events do not change.
pub struct GeneratedOutputDecoder<'a> {
    stop: StopMatcher,
    detok: Option<DecodeStream<'a>>,
    native_parser: Option<NativeOutputParser>,
    tool_parser: Option<ToolCallParser>,
    /// Drop reasoning text the model produced although the request disabled
    /// it; token accounting still sees it as reasoning.
    hide_reasoning: bool,
    saw_tool_call: bool,
    last_token_was_reasoning: bool,
    reasoning_incomplete: bool,
    finished: bool,
}

impl<'a> GeneratedOutputDecoder<'a> {
    pub fn with_stop_sequences(mut self, sequences: Vec<String>) -> Self {
        self.stop.patterns = sequences
            .into_iter()
            .filter(|s| !s.is_empty())
            .map(StopPattern::new)
            .collect();
        self
    }

    pub fn matched_stop(&self) -> Option<&str> {
        self.stop
            .matched
            .map(|i| self.stop.patterns[i].text.as_str())
    }

    pub fn finish_reason(&self, model: Option<&'static str>) -> Option<&'static str> {
        self.matched_stop().map(|_| "stop").or(model)
    }

    pub fn new(tokenizer: &'a Tokenizer, tool: Option<ToolOutputDecoderConfig>) -> Result<Self> {
        Self::new_with_native(tokenizer, tool, None)
    }

    pub fn new_with_native(
        tokenizer: &'a Tokenizer,
        tool: Option<ToolOutputDecoderConfig>,
        native: Option<NativeOutputDecoderConfig>,
    ) -> Result<Self> {
        let skip_special = tool
            .as_ref()
            .map(|config| config.dialect.skip_special_tokens())
            .unwrap_or(true)
            && native
                .map(|config| config.dialect.skip_special_tokens())
                .unwrap_or(true);
        let tool_parser = Self::build_tool_parser(tool)?;
        Ok(Self {
            detok: Some(tokenizer.decode_stream(skip_special)),
            native_parser: native.map(NativeOutputParser::new),
            tool_parser,
            stop: StopMatcher::default(),
            hide_reasoning: hides_reasoning(native),
            saw_tool_call: false,
            last_token_was_reasoning: false,
            reasoning_incomplete: false,
            finished: false,
        })
    }

    /// Construct a decoder for an execution path that already exposes only
    /// committed, incrementally decoded text (for example block diffusion).
    pub fn from_decoded(tool: Option<ToolOutputDecoderConfig>) -> Result<Self> {
        Self::from_decoded_with_native(tool, None)
    }

    pub fn from_decoded_with_native(
        tool: Option<ToolOutputDecoderConfig>,
        native: Option<NativeOutputDecoderConfig>,
    ) -> Result<Self> {
        let tool_parser = Self::build_tool_parser(tool)?;
        Ok(Self {
            detok: None,
            native_parser: native.map(NativeOutputParser::new),
            tool_parser,
            stop: StopMatcher::default(),
            hide_reasoning: hides_reasoning(native),
            saw_tool_call: false,
            last_token_was_reasoning: false,
            reasoning_incomplete: false,
            finished: false,
        })
    }

    fn build_tool_parser(tool: Option<ToolOutputDecoderConfig>) -> Result<Option<ToolCallParser>> {
        tool.map(|config| {
            ToolCallParser::new_with_output_schema(
                config.dialect,
                config.response_id,
                &config.definitions,
                config.output_schema,
            )
        })
        .transpose()
    }

    /// Decode one token that has already been committed by the execution path.
    pub fn push_token(&mut self, token: u32) -> Result<Vec<GeneratedOutputEvent>> {
        anyhow::ensure!(
            !self.finished,
            "generated output decoder is already finished"
        );
        let detok = self.detok.as_mut().ok_or_else(|| {
            anyhow!("generated output decoder was constructed for decoded text input")
        })?;
        let reasoning_before = self
            .native_parser
            .as_ref()
            .is_some_and(NativeOutputParser::is_reasoning);
        let Some(delta) = detok.step(token)? else {
            self.last_token_was_reasoning = reasoning_before;
            return Ok(Vec::new());
        };
        let events = self.push_text_delta(&delta)?;
        self.last_token_was_reasoning |= reasoning_before;
        Ok(events)
    }

    /// Feed already-decoded committed text. Primarily useful for deterministic
    /// parser tests and execution paths that own equivalent detokenization.
    pub fn push_text_delta(&mut self, delta: &str) -> Result<Vec<GeneratedOutputEvent>> {
        anyhow::ensure!(
            !self.finished,
            "generated output decoder is already finished"
        );
        if delta.is_empty() {
            self.last_token_was_reasoning = false;
            return Ok(Vec::new());
        }
        self.last_token_was_reasoning = false;
        let native_events = match self.native_parser.as_mut() {
            Some(parser) => parser.push(delta)?,
            None => vec![GeneratedOutputEvent::TextDelta(delta.to_owned())],
        };
        let events = self.route_native_events(native_events)?;
        self.last_token_was_reasoning |= self
            .native_parser
            .as_ref()
            .is_some_and(NativeOutputParser::is_reasoning)
            || events
                .iter()
                .any(|event| matches!(event, GeneratedOutputEvent::ReasoningDelta(_)));
        let events = self.stop.filter(events, false);
        self.record_tool_calls(&events);
        Ok(events)
    }

    /// Flush parser state and emit one typed terminal event.
    pub fn finish(&mut self, reason: &'static str) -> Result<Vec<GeneratedOutputEvent>> {
        anyhow::ensure!(
            !self.finished,
            "generated output decoder is already finished"
        );
        self.finished = true;
        if self.matched_stop().is_some() {
            return Ok(vec![GeneratedOutputEvent::Finished(
                GeneratedFinishReason::Stop,
            )]);
        }
        self.reasoning_incomplete = reason == "length"
            && self
                .native_parser
                .as_ref()
                .is_some_and(NativeOutputParser::is_reasoning);
        // The limit can also land in the header of the next message, before
        // any parser knows whether another call was coming.
        let cut_message = reason == "length"
            && self
                .native_parser
                .as_ref()
                .is_some_and(NativeOutputParser::cut_inside_message_header);
        let native_events = match self.native_parser.take() {
            Some(parser) => parser.finish(reason)?,
            None => Vec::new(),
        };
        let mut events = self.route_native_events(native_events)?;
        let mut dropped_call = false;
        events.extend(match self.tool_parser.take() {
            // The token limit can end output inside a call: report the cut
            // as `length` with what completed, not as a failed response.
            Some(parser) if reason == "length" => {
                let (events, saw_tool_call, dropped) = parser.finish_truncated()?;
                self.saw_tool_call |= saw_tool_call;
                dropped_call = dropped;
                events
            }
            Some(parser) => {
                let (events, saw_tool_call) = parser.finish()?;
                self.saw_tool_call |= saw_tool_call;
                events
            }
            None => Vec::new(),
        });
        let mut events = self.stop.filter(events, true);
        self.record_tool_calls(&events);
        events.push(GeneratedOutputEvent::Finished(
            if self.matched_stop().is_some() {
                GeneratedFinishReason::Stop
            } else if dropped_call || cut_message {
                GeneratedFinishReason::Length
            } else {
                GeneratedFinishReason::from_generation(reason, self.saw_tool_call)?
            },
        ));
        Ok(events)
    }

    pub fn saw_tool_call(&self) -> bool {
        self.saw_tool_call
    }

    pub fn last_token_was_reasoning(&self) -> bool {
        self.last_token_was_reasoning
    }

    /// After `finish`, whether the output limit interrupted an open reasoning
    /// channel. A consumed closing marker counts as complete even without text.
    pub fn reasoning_incomplete(&self) -> bool {
        self.reasoning_incomplete
    }

    fn record_tool_calls(&mut self, events: &[GeneratedOutputEvent]) {
        self.saw_tool_call |= events
            .iter()
            .any(|event| matches!(event, GeneratedOutputEvent::ToolCall(_)));
    }

    fn route_native_events(
        &mut self,
        native_events: Vec<GeneratedOutputEvent>,
    ) -> Result<Vec<GeneratedOutputEvent>> {
        let mut output = Vec::new();
        for event in native_events {
            match event {
                GeneratedOutputEvent::TextDelta(text) => match self.tool_parser.as_mut() {
                    Some(parser) => output.extend(parser.push(&text)?),
                    None => output.push(GeneratedOutputEvent::TextDelta(text)),
                },
                GeneratedOutputEvent::ReasoningDelta(_) if self.hide_reasoning => {}
                other => output.push(other),
            }
        }
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn weather_tool() -> ToolDefinition {
        ToolDefinition {
            name: "get_weather".to_owned(),
            description: None,
            parameters: serde_json::json!({
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "days": {"type": "integer"}
                },
                "required": ["city", "days"],
                "additionalProperties": false
            }),
            strict: Some(true),
        }
    }

    #[test]
    fn optional_output_capabilities_fail_closed() {
        let profile = ModelCapabilityProfile::from_loaded_contract(
            true,
            Some(ToolDialect::Qwen35),
            true,
            false,
        );
        assert!(profile.input.text.is_supported());
        assert!(profile.input.image.is_supported());
        assert!(!profile.input.audio.is_supported());
        assert!(profile.output.text.is_supported());
        assert!(!profile.output.reasoning.is_supported());
        assert!(!profile.output.reasoning_summary.is_supported());
        assert!(!profile.output.refusal.is_supported());
        assert!(!profile.output.audio.is_supported());
        assert!(!profile.output.image.is_supported());
        assert!(profile.function_tools.is_supported());
        assert!(profile.structured_output.is_supported());
    }

    #[test]
    fn finish_reason_becomes_tool_calls_when_a_call_was_seen() {
        assert_eq!(
            GeneratedFinishReason::from_generation("stop", true).unwrap(),
            GeneratedFinishReason::ToolCalls
        );
        assert_eq!(
            GeneratedFinishReason::from_generation("length", false).unwrap(),
            GeneratedFinishReason::Length
        );
        assert!(GeneratedFinishReason::from_generation("unknown", false).is_err());
    }

    #[test]
    fn stops_across_chunks_without_leaking_prefixes_or_dropping_unmatched_text() {
        let mut decoder = GeneratedOutputDecoder::from_decoded(None)
            .unwrap()
            .with_stop_sequences(vec!["哈哈哈完".into(), "哈完".into()]);
        assert_eq!(
            decoder.push_text_delta("好哈哈").unwrap(),
            vec![GeneratedOutputEvent::TextDelta("好".into())]
        );
        assert_eq!(
            decoder.push_text_delta("哈哈").unwrap(),
            vec![GeneratedOutputEvent::TextDelta("哈".into())]
        );
        assert!(decoder.push_text_delta("完extra").unwrap().is_empty());
        assert_eq!(decoder.matched_stop(), Some("哈哈哈完"));
        assert_eq!(decoder.finish_reason(Some("length")), Some("stop"));
        assert_eq!(
            decoder.finish("stop").unwrap(),
            vec![GeneratedOutputEvent::Finished(GeneratedFinishReason::Stop)]
        );
        let mut decoder = GeneratedOutputDecoder::from_decoded(None)
            .unwrap()
            .with_stop_sequences(vec!["END".into()]);
        assert!(decoder.push_text_delta("EN").unwrap().is_empty());
        assert_eq!(
            decoder.finish("length").unwrap(),
            vec![
                GeneratedOutputEvent::TextDelta("EN".into()),
                GeneratedOutputEvent::Finished(GeneratedFinishReason::Length)
            ]
        );
    }

    #[test]
    fn qwen4_disabled_reasoning_never_reaches_visible_stops() {
        let config = NativeOutputDecoderConfig {
            dialect: crate::core::native_output::NativeOutputDialect::Qwen4,
            reasoning_enabled: false,
        };
        for (source, expected) in [
            ("思考过程：\nThe user asks STOP</think>答复STOP后文", "答复"),
            ("<think>STOP</think>答复STOP", "答复"),
            ("思考过程：\n中文STOP</think>答复STOP", "答复"),
            ("思考过程：\n示例STOP", "思考过程：\n示例"),
        ] {
            let mut decoder = GeneratedOutputDecoder::from_decoded_with_native(None, Some(config))
                .unwrap()
                .with_stop_sequences(vec!["STOP".into()]);
            let mut content = String::new();
            for ch in source.chars() {
                for event in decoder.push_text_delta(&ch.to_string()).unwrap() {
                    let GeneratedOutputEvent::TextDelta(text) = event else {
                        panic!("private channel escaped")
                    };
                    content.push_str(&text);
                }
                if decoder.matched_stop().is_some() {
                    break;
                }
            }
            for event in decoder.finish("stop").unwrap() {
                if let GeneratedOutputEvent::TextDelta(text) = event {
                    content.push_str(&text);
                }
            }
            assert_eq!(content, expected);
            assert_eq!(decoder.matched_stop(), Some("STOP"));
        }
    }

    #[test]
    fn decoded_text_emits_one_terminal_event_and_rejects_late_input() {
        let mut decoder = GeneratedOutputDecoder::from_decoded(None).unwrap();
        assert_eq!(
            decoder.push_text_delta("hello").unwrap(),
            vec![GeneratedOutputEvent::TextDelta("hello".to_owned())]
        );
        assert_eq!(
            decoder.finish("stop").unwrap(),
            vec![GeneratedOutputEvent::Finished(GeneratedFinishReason::Stop)]
        );
        assert!(decoder.push_text_delta("late").is_err());
        assert!(decoder.finish("stop").is_err());
    }

    #[test]
    fn decoded_qwen_call_is_typed_before_terminal_event() {
        let mut decoder = GeneratedOutputDecoder::from_decoded(Some(ToolOutputDecoderConfig {
            dialect: ToolDialect::Qwen35,
            response_id: "response".to_owned(),
            definitions: vec![weather_tool()],
            output_schema: None,
        }))
        .unwrap();
        let chunks = [
            "<tool_call><function=get_weather><parameter=city>Tokyo</parameter>",
            "<parameter=days>2</parameter></function></tool_call>",
        ];
        let mut events = Vec::new();
        for chunk in chunks {
            events.extend(decoder.push_text_delta(chunk).unwrap());
        }
        events.extend(decoder.finish("stop").unwrap());
        assert_eq!(
            events,
            vec![
                GeneratedOutputEvent::ToolCall(ToolCall {
                    id: "call_response_0".to_owned(),
                    name: "get_weather".to_owned(),
                    arguments: serde_json::json!({"city": "Tokyo", "days": 2}),
                }),
                GeneratedOutputEvent::Finished(GeneratedFinishReason::ToolCalls),
            ]
        );
    }

    #[test]
    fn a_call_cut_off_by_the_token_limit_ends_the_reply_as_length() {
        for dialect in [ToolDialect::Qwen35, ToolDialect::Glm, ToolDialect::Llama] {
            let mut decoder = GeneratedOutputDecoder::from_decoded(Some(ToolOutputDecoderConfig {
                dialect,
                response_id: "response".to_owned(),
                definitions: vec![weather_tool()],
                output_schema: None,
            }))
            .unwrap();
            let cut = match dialect {
                ToolDialect::Qwen35 => "<tool_call><function=get_weather><parameter=city>Tok",
                ToolDialect::Glm => "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Tok",
                _ => "{\"name\":\"get_weather\",\"parameters\":{\"city\":\"Tok",
            };
            let mut events = decoder.push_text_delta(cut).unwrap();
            events.extend(decoder.finish("length").unwrap());
            assert_eq!(
                events,
                vec![GeneratedOutputEvent::Finished(
                    GeneratedFinishReason::Length
                )],
                "{dialect:?}"
            );
        }
        // Without the limit the same cut stays an error.
        let mut decoder = GeneratedOutputDecoder::from_decoded(Some(ToolOutputDecoderConfig {
            dialect: ToolDialect::Qwen35,
            response_id: "response".to_owned(),
            definitions: vec![weather_tool()],
            output_schema: None,
        }))
        .unwrap();
        decoder
            .push_text_delta("<tool_call><function=get_weather><parameter=city>Tok")
            .unwrap();
        assert!(decoder.finish("stop").is_err());
    }

    #[test]
    fn a_limit_inside_the_next_inkling_message_header_ends_the_reply_as_length() {
        let call = "<|message_model|><|content_invoke_tool_json|>\
            {\"name\":\"get_weather\",\"args\":{\"city\":\"Tokyo\",\"days\":2}}<|end_message|>";
        for (tail, expected) in [
            ("", GeneratedFinishReason::ToolCalls),
            ("<|content_model_end_", GeneratedFinishReason::ToolCalls),
            ("<|message_model|>", GeneratedFinishReason::Length),
            (
                "<|message_model|><|content_invoke_",
                GeneratedFinishReason::Length,
            ),
        ] {
            let mut decoder = GeneratedOutputDecoder::from_decoded_with_native(
                Some(ToolOutputDecoderConfig {
                    dialect: ToolDialect::Inkling2,
                    response_id: "response".to_owned(),
                    definitions: vec![weather_tool()],
                    output_schema: None,
                }),
                Some(NativeOutputDecoderConfig {
                    dialect: crate::core::native_output::NativeOutputDialect::Inkling2,
                    reasoning_enabled: false,
                }),
            )
            .unwrap();
            let mut events = decoder.push_text_delta(call).unwrap();
            events.extend(decoder.push_text_delta(tail).unwrap());
            events.extend(decoder.finish("length").unwrap());
            assert_eq!(
                events,
                vec![
                    GeneratedOutputEvent::ToolCall(ToolCall {
                        id: "call_response_0".to_owned(),
                        name: "get_weather".to_owned(),
                        arguments: serde_json::json!({"city": "Tokyo", "days": 2}),
                    }),
                    GeneratedOutputEvent::Finished(expected),
                ],
                "{tail:?}"
            );
        }
    }

    #[test]
    fn inkling_reasoning_is_hidden_only_when_the_request_disabled_it() {
        let call = "<|message_model|><|content_thinking|>Need the weather tool.<|end_message|>\
                    <|message_model|>get_weather<|content_invoke_tool_json|>\
                    {\"name\":\"get_weather\",\"args\":{\"city\":\"Tokyo\",\"days\":2}}<|end_message|>";
        for reasoning_enabled in [false, true] {
            let mut decoder = GeneratedOutputDecoder::from_decoded_with_native(
                Some(ToolOutputDecoderConfig {
                    dialect: ToolDialect::Inkling2,
                    response_id: "response".to_owned(),
                    definitions: vec![weather_tool()],
                    output_schema: None,
                }),
                Some(NativeOutputDecoderConfig {
                    dialect: crate::core::native_output::NativeOutputDialect::Inkling2,
                    reasoning_enabled,
                }),
            )
            .unwrap();
            let mut events = decoder.push_text_delta(call).unwrap();
            events.extend(decoder.finish("stop").unwrap());
            let reasoning = events
                .iter()
                .any(|event| matches!(event, GeneratedOutputEvent::ReasoningDelta(_)));
            assert_eq!(reasoning, reasoning_enabled);
            assert!(events
                .iter()
                .any(|event| matches!(event, GeneratedOutputEvent::ToolCall(_))));
        }
    }

    #[test]
    fn collector_preserves_channels_and_rejects_duplicate_terminal_events() {
        let mut output = CollectedGeneratedOutput::default();
        output
            .push([
                GeneratedOutputEvent::TextDelta("answer".to_owned()),
                GeneratedOutputEvent::ReasoningDelta("reason".to_owned()),
                GeneratedOutputEvent::ReasoningSummaryDelta("summary".to_owned()),
                GeneratedOutputEvent::RefusalDelta("refusal".to_owned()),
                GeneratedOutputEvent::AudioDelta(AudioChunk {
                    data: vec![1, 2],
                    mime_type: "audio/pcm".to_owned(),
                    sample_rate_hz: Some(24_000),
                    channels: Some(1),
                }),
                GeneratedOutputEvent::ImageOutput(ImageArtifact {
                    data: vec![3, 4],
                    mime_type: "image/png".to_owned(),
                    width: Some(1),
                    height: Some(1),
                }),
                GeneratedOutputEvent::Finished(GeneratedFinishReason::Stop),
            ])
            .unwrap();
        assert_eq!(output.text, "answer");
        assert_eq!(output.reasoning, "reason");
        assert_eq!(output.reasoning_summary, "summary");
        assert_eq!(output.refusal, "refusal");
        assert_eq!(output.audio.len(), 1);
        assert_eq!(output.images.len(), 1);
        assert_eq!(output.finish_reason, Some(GeneratedFinishReason::Stop));
        assert!(output.ensure_text_and_tools_only("test protocol").is_err());
        assert!(output
            .push([GeneratedOutputEvent::Finished(GeneratedFinishReason::Stop)])
            .is_err());
    }

    #[test]
    fn decoded_mode_rejects_token_input() {
        let mut decoder = GeneratedOutputDecoder::from_decoded(None).unwrap();
        assert!(decoder.push_token(1).is_err());
    }
}
