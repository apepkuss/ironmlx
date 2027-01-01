//! Native model output-channel detection and incremental decoding.
//!
//! These parsers operate only on text decoded from committed tokens. They
//! split model-native reasoning channels from visible assistant text without
//! guessing from natural-language content.

use anyhow::bail;

use crate::core::generated_output::GeneratedOutputEvent;
use crate::core::tool_calling::{MUSE_GLIMMER_CALL_CLOSE, MUSE_GLIMMER_CALL_OPEN};
use crate::Result;

const THINK_OPEN: &str = "<think>";
const QWEN4_PREAMBLE: &str = "思考过程：\n";
const THINK_CLOSE: &str = "</think>";
const GEMMA_THOUGHT_OPEN: &str = "<|channel>thought\n";
const GEMMA_CHANNEL_CLOSE: &str = "<channel|>";
const MAX_PENDING_BYTES: usize = 1 << 20;

/// Exact native reasoning syntax exposed by a supported chat template.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NativeOutputDialect {
    Qwen35,
    Qwen36,
    Qwen38,
    Qwen4,
    Glm,
    MiniCpmV46,
    MiniCpm5,
    Gemma,
    Inkling2,
    MuseGlimmer,
}

impl NativeOutputDialect {
    /// Reasoning effort levels the chat template understands natively, as
    /// clients send them in `reasoning_effort`, so every entry is a value
    /// the API accepts. Empty when the model only supports thinking on/off.
    /// Qwen4's template level `off` is not one: a client turns thinking off.
    pub fn native_efforts(self) -> &'static [&'static str] {
        match self {
            Self::Inkling2 => &["none", "minimal", "low", "medium", "high", "xhigh", "max"],
            Self::Qwen38 => &["low", "medium", "xhigh"],
            Self::Qwen4 => &["low", "high", "xhigh"],
            Self::MuseGlimmer => &["low", "medium", "high", "xhigh"],
            Self::Qwen35
            | Self::Qwen36
            | Self::Glm
            | Self::MiniCpmV46
            | Self::MiniCpm5
            | Self::Gemma => &[],
        }
    }

    /// Reasoning effort a request gets when it names none. Inkling's template
    /// falls back to 0.9 ("high"); at "medium" (0.7) it reasons about a
    /// quarter less with no answers lost on GSM8K, HumanEval and
    /// LiveCodeBench samples, which keeps more agent turns inside a client's
    /// output limit.
    pub fn default_reasoning_effort(self) -> Option<&'static str> {
        match self {
            Self::Inkling2 => Some("medium"),
            Self::Qwen4 => Some("high"),
            _ => None,
        }
    }

    /// The template's own level for an API reasoning effort (the OpenAI and
    /// Anthropic vocabulary: `none`, `minimal`, `low`, `medium`, `high`,
    /// `xhigh`, `max`), or `None` when this dialect keeps the protocol's own
    /// translation. Qwen4 has `off`, `low`, `high` and `xhigh`: `medium`, the
    /// APIs' default, takes the template's default `high`.
    pub fn template_effort(self, requested: &str) -> Option<&'static str> {
        match self {
            Self::Qwen4 => match requested {
                "none" => Some("off"),
                "minimal" | "low" => Some("low"),
                "medium" | "high" => Some("high"),
                "xhigh" | "max" => Some("xhigh"),
                _ => None,
            },
            Self::MuseGlimmer => match requested {
                "none" => Some("off"),
                "minimal" | "low" => Some("low"),
                "medium" => Some("medium"),
                "high" => Some("high"),
                "xhigh" | "max" => Some("xhigh"),
                _ => None,
            },
            _ => None,
        }
    }

    /// `kwargs` with [`Self::default_reasoning_effort`] filled in when the
    /// request leaves `reasoning_effort` out; `None` when nothing changes.
    pub fn with_default_reasoning_effort(
        self,
        kwargs: Option<&serde_json::Value>,
    ) -> Option<serde_json::Value> {
        let effort = self.default_reasoning_effort()?;
        let mut object = match kwargs {
            None => serde_json::Map::new(),
            Some(serde_json::Value::Object(object)) => {
                if object
                    .get("reasoning_effort")
                    .is_some_and(|value| !value.is_null())
                {
                    return None;
                }
                object.clone()
            }
            // Rendering reports the malformed value.
            Some(_) => return None,
        };
        object.insert("reasoning_effort".to_owned(), effort.into());
        Some(serde_json::Value::Object(object))
    }

    /// Detect a native output contract from the model type and exact template
    /// markers. Similar-looking templates are deliberately not enabled.
    pub fn detect(model_type: &str, template: &str) -> Option<Self> {
        if matches!(model_type, "inkling2" | "inkling2_loop")
            && [
                "<|message_model|>",
                "<|content_thinking|>",
                "<|content_text|>",
                "<|end_message|>",
                "reasoning_effort",
            ]
            .iter()
            .all(|marker| template.contains(marker))
        {
            return Some(Self::Inkling2);
        }
        if model_type == "muse_glimmer"
            && [
                "to=self<|message|>",
                "to=commentary<|message|>",
                "<|eom|>",
                "reasoning_effort_map",
            ]
            .iter()
            .all(|marker| template.contains(marker))
        {
            return Some(Self::MuseGlimmer);
        }
        if matches!(model_type, "qwen3_5" | "qwen3_5_moe" | "qwen4_exp") {
            let qwen38 = [
                "message.reasoning_content is string",
                "reasoning_effort|default('xhigh')",
                "resolved_reasoning_effort not in ('xhigh', 'medium', 'low')",
                "preserve_thinking is undefined or preserve_thinking is true",
                "'<think>\\n'",
                "'<think>\\n\\n</think>\\n\\n'",
            ];
            if qwen38.iter().all(|needle| template.contains(needle)) {
                return Some(Self::Qwen38);
            }
            let common = [
                "message.reasoning_content is string",
                "content.split('</think>')",
                "'<think>\\n'",
                "'<think>\\n\\n</think>\\n\\n'",
            ];
            if common.iter().all(|needle| template.contains(needle)) {
                return Some(if template.contains("preserve_thinking is defined") {
                    Self::Qwen36
                } else {
                    Self::Qwen35
                });
            }
        }
        if model_type == "glm4_moe_lite" {
            let required = [
                "m.reasoning_content is string",
                "content.split('</think>')",
                "'<think>' + reasoning_content.strip()",
                "enable_thinking is defined and not enable_thinking",
            ];
            if required.iter().all(|needle| template.contains(needle)) {
                return Some(Self::Glm);
            }
        }
        if model_type == "minicpmv4_6" {
            let required = [
                "set enable_thinking = false",
                "message.reasoning_content is string",
                "content.split('</think>')",
                "'<think>\\n'",
            ];
            if required.iter().all(|needle| template.contains(needle)) {
                return Some(Self::MiniCpmV46);
            }
        }
        if model_type == "llama" {
            let required = [
                "message.reasoning_content is string",
                "content.split('</think>')",
                "if enable_thinking is defined",
                "'<think>\\n'",
            ];
            if required.iter().all(|needle| template.contains(needle)) {
                return Some(Self::MiniCpm5);
            }
        }
        if matches!(model_type, "gemma4" | "gemma4_unified" | "diffusion_gemma") {
            let required = [
                "message.get('reasoning') or message.get('reasoning_content')",
                "'<|channel>thought\\n'",
                "'<|think|>\\n'",
                "enable_thinking is defined and enable_thinking",
            ];
            if required.iter().all(|needle| template.contains(needle)) {
                return Some(Self::Gemma);
            }
        }
        None
    }

    /// Whether the template opens its native reasoning channel when callers
    /// do not explicitly supply `enable_thinking`.
    pub fn default_reasoning_enabled(self) -> bool {
        matches!(
            self,
            Self::Qwen36
                | Self::Qwen38
                | Self::Qwen4
                | Self::Glm
                | Self::Inkling2
                | Self::MuseGlimmer
        )
    }

    /// Resolve the template's effective reasoning mode from request kwargs.
    pub fn reasoning_enabled(self, kwargs: Option<&serde_json::Value>) -> Result<bool> {
        let Some(kwargs) = kwargs else {
            return Ok(self.default_reasoning_enabled());
        };
        let object = kwargs
            .as_object()
            .ok_or_else(|| anyhow::anyhow!("chat_template_kwargs must be a JSON object"))?;
        if self == Self::Qwen4
            && object
                .get("reasoning_effort")
                .and_then(serde_json::Value::as_str)
                == Some("off")
        {
            return Ok(false);
        }
        if self == Self::Inkling2
            && object.get("reasoning_effort").is_some_and(|effort| {
                effort.as_str() == Some("none") || effort.as_f64() == Some(0.0)
            })
        {
            return Ok(false);
        }
        if self == Self::MuseGlimmer
            && matches!(
                object
                    .get("reasoning_effort")
                    .and_then(serde_json::Value::as_str),
                Some("off" | "none")
            )
        {
            return Ok(false);
        }
        match object.get("enable_thinking") {
            None | Some(serde_json::Value::Null) => Ok(self.default_reasoning_enabled()),
            Some(serde_json::Value::Bool(enabled)) => Ok(*enabled),
            Some(_) => bail!("chat_template_kwargs.enable_thinking must be a boolean"),
        }
    }

    /// Text appended to a rendered free-form prompt when reasoning is off, so
    /// generation starts in the visible answer channel.
    ///
    /// Inkling's template only states a thinking effort; at effort 0 the
    /// model still opens `<|content_thinking|>` on its own. Starting the
    /// assistant message in `<|content_text|>` matches how the next turn
    /// renders the reply, so the whole prompt stays a reusable prefix. Muse
    /// Glimmer's template likewise only states a strength; addressing the
    /// message to the user skips its message to itself.
    /// Constrained tool and schema grammars choose the channel themselves and
    /// must not receive this suffix.
    pub fn reasoning_off_prompt_suffix(self) -> Option<&'static str> {
        match self {
            Self::Inkling2 => Some("<|message_model|><|content_text|>"),
            Self::MuseGlimmer => Some(" to=user<|message|>"),
            _ => None,
        }
    }

    /// Whether tool grammars must keep this dialect's reasoning even when the
    /// request disabled it, with the reasoning text left out of the response.
    ///
    /// Inkling reasons before deciding on a tool call at every effort level,
    /// including 0, and an empty reasoning message only makes it reason again.
    /// Its reasoning message opens with a special token that no text or call
    /// rule can produce, so a grammar without an explicit reasoning rule masks
    /// the model's first choice and it answers in text instead of calling.
    ///
    /// Muse Glimmer has no level without reasoning either. With its `self`
    /// messages masked, half of 36 requests that needed a tool announced the
    /// call and ended the turn; with them hidden instead, all 36 called.
    pub fn tool_grammar_keeps_reasoning(self) -> bool {
        matches!(self, Self::Inkling2 | Self::MuseGlimmer)
    }

    /// Whether an automatic tool choice parses enabled reasoning as its own
    /// section. Qwen4's constraint vocabulary spells `<tool_call>` as text,
    /// so reasoning that mentions a call would otherwise open the lazy call
    /// grammar inside the reasoning and never reach `</think>`.
    pub fn auto_tool_grammar_wraps_reasoning(self) -> bool {
        matches!(self, Self::Inkling2 | Self::Qwen4 | Self::MuseGlimmer)
    }

    /// Whether a response hides reasoning this dialect produced although the
    /// request disabled it (see [`Self::tool_grammar_keeps_reasoning`]).
    pub fn hides_disabled_reasoning(self) -> bool {
        matches!(self, Self::Inkling2 | Self::Qwen4 | Self::MuseGlimmer)
    }

    /// Gemma, GLM, Inkling, Qwen4 and Muse Glimmer use special reasoning
    /// delimiter tokens and must remain visible to the parser. The remaining tagged
    /// reasoning dialects encode their markers as ordinary text.
    pub fn skip_special_tokens(self) -> bool {
        !matches!(
            self,
            Self::Gemma | Self::Glm | Self::Inkling2 | Self::Qwen4 | Self::MuseGlimmer
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NativeOutputDecoderConfig {
    pub dialect: NativeOutputDialect,
    pub reasoning_enabled: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ChannelState {
    Text,
    Reasoning,
}

/// Where a Muse Glimmer reply stands in its sequence of messages.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MuseGlimmerMessage {
    /// Nothing decided yet: the prompt may already have opened the answer.
    Start,
    Header,
    Body {
        tool: bool,
    },
}

/// Incrementally splits native reasoning from visible text.
#[derive(Clone)]
pub struct NativeOutputParser {
    dialect: NativeOutputDialect,
    state: ChannelState,
    pending: String,
    trim_reasoning_prefix: bool,
    trim_text_prefix: bool,
    saw_reasoning: bool,
    probe_qwen4_preamble: bool,
    inkling_header: bool,
    inkling_tool: bool,
    muse_glimmer: MuseGlimmerMessage,
    /// A visible Muse Glimmer message ended; the next one starts a paragraph.
    muse_glimmer_break: bool,
    saw_text: bool,
}

impl NativeOutputParser {
    /// Remaining bytes of the native closing marker at the current boundary.
    /// `advance` retains only a partial marker in `pending`; completing that
    /// suffix avoids duplicating a marker which the model already started.
    pub(crate) fn reasoning_close_suffix(&self) -> Option<&'static str> {
        if !matches!(self.state, ChannelState::Reasoning) {
            return None;
        }
        let close = match self.dialect {
            NativeOutputDialect::Gemma => GEMMA_CHANNEL_CLOSE,
            NativeOutputDialect::Inkling2 => "<|end_message|>",
            NativeOutputDialect::MuseGlimmer => "<|eom|>",
            _ => THINK_CLOSE,
        };
        Some(if close.starts_with(&self.pending) {
            &close[self.pending.len()..]
        } else {
            close
        })
    }

    /// True when output stopped inside the header of a new Inkling or Muse
    /// Glimmer message. A partial end-of-sampling marker is not a new message;
    /// Muse Glimmer's `<|eom|>` always announces one.
    pub(crate) fn cut_inside_message_header(&self) -> bool {
        if self.dialect == NativeOutputDialect::MuseGlimmer {
            return self.muse_glimmer == MuseGlimmerMessage::Header;
        }
        self.dialect == NativeOutputDialect::Inkling2
            && self.inkling_header
            && !self.pending.is_empty()
            && !"<|content_model_end_sampling|>".starts_with(self.pending.as_str())
    }

    pub fn new(config: NativeOutputDecoderConfig) -> Self {
        let state = if config.reasoning_enabled
            && !matches!(
                config.dialect,
                NativeOutputDialect::Gemma
                    | NativeOutputDialect::Inkling2
                    | NativeOutputDialect::MuseGlimmer
            ) {
            ChannelState::Reasoning
        } else {
            ChannelState::Text
        };
        Self {
            dialect: config.dialect,
            state,
            pending: String::new(),
            trim_reasoning_prefix: false,
            trim_text_prefix: false,
            saw_reasoning: matches!(state, ChannelState::Reasoning),
            probe_qwen4_preamble: config.dialect == NativeOutputDialect::Qwen4
                && !config.reasoning_enabled,
            inkling_header: true,
            inkling_tool: false,
            muse_glimmer: MuseGlimmerMessage::Start,
            muse_glimmer_break: false,
            saw_text: false,
        }
    }

    pub fn push(&mut self, delta: &str) -> Result<Vec<GeneratedOutputEvent>> {
        self.pending.push_str(delta);
        anyhow::ensure!(
            self.pending.len() <= MAX_PENDING_BYTES,
            "native output parser pending buffer exceeds {MAX_PENDING_BYTES} bytes"
        );
        // Some disabled Qwen4 image replies omit <think>. A leading heading
        // alone is ambiguous. Delay just these replies until a delimiter
        // confirms the channel, or a clean end confirms ordinary text.
        if self.probe_qwen4_preamble {
            // Others close the channel that the prompt already closed.
            if let Some(reply) = self.pending.strip_prefix(THINK_CLOSE) {
                self.pending = reply.to_owned();
                self.trim_text_prefix = true;
                self.probe_qwen4_preamble = false;
                return self.advance(false);
            }
            if QWEN4_PREAMBLE.starts_with(&self.pending) || THINK_CLOSE.starts_with(&self.pending) {
                return Ok(Vec::new());
            }
            if self.pending.starts_with(QWEN4_PREAMBLE) {
                let start = self
                    .pending
                    .len()
                    .saturating_sub(delta.len() + THINK_CLOSE.len());
                let tail = &self.pending[self.pending.ceil_char_boundary(start)..];
                match (tail.find(THINK_OPEN), tail.find(THINK_CLOSE)) {
                    (None, None) => return Ok(Vec::new()),
                    (open, Some(close)) if open.is_none_or(|pos| close < pos) => {
                        self.state = ChannelState::Reasoning;
                        self.saw_reasoning = true;
                    }
                    _ => {}
                }
            }
            self.probe_qwen4_preamble = false;
        }
        self.advance(false)
    }

    pub fn finish(mut self, finish_reason: &'static str) -> Result<Vec<GeneratedOutputEvent>> {
        if self.probe_qwen4_preamble
            && self.pending.starts_with(QWEN4_PREAMBLE)
            && finish_reason == "length"
        {
            return Ok(Vec::new());
        }
        if self.dialect == NativeOutputDialect::Inkling2 && finish_reason == "length" {
            // A token budget may end inside a channel header or delimiter.
            // Emit only completed payload and keep partial control tokens private.
            let events = self.advance(false)?;
            self.pending.clear();
            return Ok(events);
        }
        let cut_first_header = self.dialect == NativeOutputDialect::MuseGlimmer
            && self.muse_glimmer == MuseGlimmerMessage::Start
            && finish_reason == "length"
            && (self.pending.starts_with(" to=") || " to=".starts_with(&self.pending));
        if cut_first_header || self.muse_glimmer == MuseGlimmerMessage::Header {
            // The turn ended, or the limit cut it, before the next message
            // had a recipient: there is nothing to show.
            return Ok(Vec::new());
        }
        let events = self.advance(true)?;
        if matches!(self.state, ChannelState::Reasoning) && finish_reason != "length" {
            bail!("unterminated native reasoning channel")
        }
        Ok(events)
    }

    fn advance(&mut self, eof: bool) -> Result<Vec<GeneratedOutputEvent>> {
        match self.dialect {
            NativeOutputDialect::Gemma => self.advance_gemma(eof),
            NativeOutputDialect::Inkling2 => self.advance_inkling(eof),
            NativeOutputDialect::MuseGlimmer => self.advance_muse_glimmer(eof),
            _ => self.advance_tagged(eof),
        }
    }

    fn advance_inkling(&mut self, eof: bool) -> Result<Vec<GeneratedOutputEvent>> {
        const END: &str = "<|end_message|>";
        const STOP: &str = "<|content_model_end_sampling|>";
        let mut events = Vec::new();
        loop {
            if self.pending.is_empty() {
                break;
            }
            if self.inkling_header {
                if self.pending.starts_with(STOP) {
                    self.pending.drain(..STOP.len());
                    continue;
                }
                if STOP.starts_with(&self.pending) && !eof {
                    break;
                }
                // Standalone constrained JSON, and a reply whose prompt already
                // opened the text channel, start at the payload without model
                // framing; that payload may itself begin with `<`.
                let header_start = ["<|message_model|>", "<|content_"].iter().any(|marker| {
                    self.pending.starts_with(marker) || (!eof && marker.starts_with(&self.pending))
                });
                if !header_start {
                    self.inkling_header = false;
                    self.state = ChannelState::Text;
                    continue;
                }
                if let Some(start) = self.pending.find("<|content_") {
                    let Some(end) = self.pending[start..].find("|>").map(|n| start + n + 2) else {
                        if eof {
                            bail!("incomplete Inkling channel header");
                        }
                        break;
                    };
                    let channel = self.pending[start..end].to_owned();
                    let prefix = &self.pending[..start];
                    anyhow::ensure!(
                        prefix.is_empty() || prefix.starts_with("<|message_model|>"),
                        "invalid Inkling assistant header"
                    );
                    self.pending.drain(..end);
                    self.inkling_tool = channel == "<|content_invoke_tool_json|>";
                    self.state = match channel.as_str() {
                        "<|content_thinking|>" => {
                            self.saw_reasoning = true;
                            ChannelState::Reasoning
                        }
                        "<|content_text|>"
                        | "<|content_tool_error|>"
                        | "<|content_invoke_tool_text|>"
                        | "<|content_invoke_tool_json|>" => ChannelState::Text,
                        _ => bail!("unsupported Inkling output channel {channel}"),
                    };
                    if self.inkling_tool {
                        events.push(GeneratedOutputEvent::TextDelta(channel));
                    }
                    self.inkling_header = false;
                    continue;
                }
                if eof {
                    bail!("incomplete Inkling assistant header");
                }
                break;
            }
            if let Some(end) = self.pending.find(END) {
                let body = self.pending[..end].to_owned();
                self.emit_current(&mut events, body);
                self.pending.drain(..end + END.len());
                if self.inkling_tool {
                    events.push(GeneratedOutputEvent::TextDelta(END.to_owned()));
                }
                self.state = ChannelState::Text;
                self.inkling_header = true;
                self.inkling_tool = false;
                continue;
            }
            let keep = if eof {
                0
            } else {
                (1..END.len())
                    .rev()
                    .find(|n| self.pending.ends_with(&END[..*n]))
                    .unwrap_or(0)
            };
            let end = self.pending.len() - keep;
            let text = self.pending[..end].to_owned();
            self.pending.drain(..end);
            self.emit_current(&mut events, text);
            break;
        }
        Ok(events)
    }

    /// A Muse Glimmer turn is a sequence of messages, each addressed in its
    /// header: `self` (reasoning), `commentary` (progress notes) and `user`
    /// (the answer) or a tool. The prompt ends in `<|start|>assistant`, or
    /// inside the answer when reasoning is off.
    fn advance_muse_glimmer(&mut self, eof: bool) -> Result<Vec<GeneratedOutputEvent>> {
        const RECIPIENT: &str = " to=";
        const OPEN: &str = "<|message|>";
        const END: &str = "<|eom|>";
        let mut events = Vec::new();
        loop {
            match self.muse_glimmer {
                MuseGlimmerMessage::Start | MuseGlimmerMessage::Header => {
                    let first = self.muse_glimmer == MuseGlimmerMessage::Start;
                    if first {
                        if self.pending.is_empty() {
                            break;
                        }
                        // ` to=name`, then the marker, is a header; anything
                        // else is an answer the prompt already opened.
                        let name = self.pending.strip_prefix(RECIPIENT).map(|rest| {
                            let end = rest.find("<|").unwrap_or(rest.len());
                            (&rest[..end], &rest[end..])
                        });
                        let header = match name {
                            Some((name, marker)) => {
                                !name.contains(char::is_whitespace)
                                    && (marker.starts_with(OPEN)
                                        || (!eof && OPEN.starts_with(marker)))
                            }
                            None => {
                                self.pending.starts_with(OPEN)
                                    || (!eof
                                        && (RECIPIENT.starts_with(&self.pending)
                                            || OPEN.starts_with(&self.pending)))
                            }
                        };
                        if !header {
                            self.muse_glimmer = MuseGlimmerMessage::Body { tool: false };
                            continue;
                        }
                    }
                    let Some(end) = self.pending.find(OPEN) else {
                        break;
                    };
                    let header = self.pending[..end].to_owned();
                    self.pending.drain(..end + OPEN.len());
                    let address = if first {
                        header.as_str()
                    } else {
                        header
                            .strip_prefix("<|start|>assistant")
                            .ok_or_else(|| anyhow::anyhow!("invalid Muse Glimmer message header"))?
                    };
                    let recipient = address.trim().strip_prefix("to=").unwrap_or("user");
                    self.state = ChannelState::Text;
                    let mut tool = false;
                    match recipient {
                        "self" => {
                            self.state = ChannelState::Reasoning;
                            self.saw_reasoning = true;
                        }
                        "user" | "commentary" => self.muse_glimmer_break = self.saw_text,
                        _ => {
                            tool = true;
                            events.push(GeneratedOutputEvent::TextDelta(
                                MUSE_GLIMMER_CALL_OPEN.to_owned(),
                            ));
                        }
                    }
                    self.muse_glimmer = MuseGlimmerMessage::Body { tool };
                }
                MuseGlimmerMessage::Body { tool } => {
                    let close = self.pending.find(END);
                    let end = close.unwrap_or_else(|| {
                        let keep = if eof {
                            0
                        } else {
                            partial_marker_suffix_len(&self.pending, END)
                        };
                        self.pending.len() - keep
                    });
                    let body: String = self.pending.drain(..end).collect();
                    if !tool && !body.is_empty() && self.state == ChannelState::Text {
                        if std::mem::take(&mut self.muse_glimmer_break) {
                            events.push(GeneratedOutputEvent::TextDelta("\n\n".to_owned()));
                        }
                        self.saw_text = true;
                    }
                    self.emit_current(&mut events, body);
                    if close.is_none() {
                        break;
                    }
                    self.pending.drain(..END.len());
                    if tool {
                        events.push(GeneratedOutputEvent::TextDelta(
                            MUSE_GLIMMER_CALL_CLOSE.to_owned(),
                        ));
                    }
                    self.state = ChannelState::Text;
                    self.muse_glimmer = MuseGlimmerMessage::Header;
                }
            }
        }
        Ok(events)
    }

    fn advance_tagged(&mut self, eof: bool) -> Result<Vec<GeneratedOutputEvent>> {
        let mut events = Vec::new();
        loop {
            let marker = match self.state {
                ChannelState::Text => THINK_OPEN,
                ChannelState::Reasoning => THINK_CLOSE,
            };
            if let Some(position) = self.pending.find(marker) {
                let prefix = self.pending[..position].to_owned();
                self.emit_current(&mut events, prefix);
                self.pending.drain(..position + marker.len());
                match self.state {
                    ChannelState::Text => {
                        self.state = ChannelState::Reasoning;
                        self.saw_reasoning = true;
                        self.trim_reasoning_prefix = true;
                    }
                    ChannelState::Reasoning => {
                        self.state = ChannelState::Text;
                        self.trim_text_prefix = true;
                    }
                }
                continue;
            }
            if eof {
                let pending = std::mem::take(&mut self.pending);
                self.emit_current(&mut events, pending);
            } else {
                let keep = partial_marker_suffix_len(&self.pending, marker);
                let emit_len = self.pending.len().saturating_sub(keep);
                if emit_len > 0 {
                    let prefix = self.pending[..emit_len].to_owned();
                    self.pending.drain(..emit_len);
                    self.emit_current(&mut events, prefix);
                }
            }
            break;
        }
        Ok(events)
    }

    fn advance_gemma(&mut self, eof: bool) -> Result<Vec<GeneratedOutputEvent>> {
        let mut events = Vec::new();
        loop {
            let marker = match self.state {
                ChannelState::Text => GEMMA_THOUGHT_OPEN,
                ChannelState::Reasoning => GEMMA_CHANNEL_CLOSE,
            };
            if let Some(position) = self.pending.find(marker) {
                let prefix = self.pending[..position].to_owned();
                self.emit_current(&mut events, prefix);
                self.pending.drain(..position + marker.len());
                match self.state {
                    ChannelState::Text => {
                        self.state = ChannelState::Reasoning;
                        self.saw_reasoning = true;
                    }
                    ChannelState::Reasoning => {
                        self.state = ChannelState::Text;
                        self.trim_text_prefix = true;
                    }
                }
                continue;
            }
            if eof {
                let pending = std::mem::take(&mut self.pending);
                self.emit_current(&mut events, pending);
            } else {
                let keep = partial_marker_suffix_len(&self.pending, marker);
                let emit_len = self.pending.len().saturating_sub(keep);
                if emit_len > 0 {
                    let prefix = self.pending[..emit_len].to_owned();
                    self.pending.drain(..emit_len);
                    self.emit_current(&mut events, prefix);
                }
            }
            break;
        }
        Ok(events)
    }

    fn emit_current(&mut self, events: &mut Vec<GeneratedOutputEvent>, mut value: String) {
        if matches!(self.dialect, NativeOutputDialect::Glm) {
            value = sanitize_glm_controls(&value);
        }
        match self.state {
            ChannelState::Text => {
                if matches!(self.dialect, NativeOutputDialect::Gemma) {
                    value = sanitize_gemma_controls(&value);
                }
                if self.trim_text_prefix {
                    value = value.trim_start_matches(['\r', '\n']).to_owned();
                    if !value.is_empty() {
                        self.trim_text_prefix = false;
                    }
                }
                if !value.is_empty() {
                    events.push(GeneratedOutputEvent::TextDelta(value));
                }
            }
            ChannelState::Reasoning => {
                if self.trim_reasoning_prefix {
                    value = value.trim_start_matches(['\r', '\n']).to_owned();
                    if !value.is_empty() {
                        self.trim_reasoning_prefix = false;
                    }
                }
                if !value.is_empty() {
                    events.push(GeneratedOutputEvent::ReasoningDelta(value));
                }
            }
        }
    }

    pub fn saw_reasoning(&self) -> bool {
        self.saw_reasoning
    }

    pub fn is_reasoning(&self) -> bool {
        matches!(self.state, ChannelState::Reasoning)
            || (self.probe_qwen4_preamble && self.pending.starts_with(QWEN4_PREAMBLE))
    }
}

fn sanitize_glm_controls(value: &str) -> String {
    [
        "<|endoftext|>",
        "<|system|>",
        "<|user|>",
        "<|assistant|>",
        "<|observation|>",
        "<sop>",
        "<eop>",
    ]
    .into_iter()
    .fold(value.to_owned(), |text, marker| text.replace(marker, ""))
}

fn sanitize_gemma_controls(value: &str) -> String {
    [
        "<|turn>model\n",
        "<|turn>",
        "<turn|>",
        "<|think|>",
        "<eos>",
        "<bos>",
    ]
    .into_iter()
    .fold(value.to_owned(), |text, marker| text.replace(marker, ""))
}

fn partial_marker_suffix_len(value: &str, marker: &str) -> usize {
    let max = value.len().min(marker.len().saturating_sub(1));
    (1..=max)
        .rev()
        .find(|length| {
            value.is_char_boundary(value.len() - length)
                && marker.starts_with(&value[value.len() - length..])
        })
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen4_reasoning_matches_its_native_opening() {
        let dialect = NativeOutputDialect::Qwen4;
        assert!(dialect.reasoning_enabled(None).unwrap());
        assert!(!dialect
            .reasoning_enabled(Some(&serde_json::json!({"enable_thinking": false})))
            .unwrap());
        assert!(!dialect
            .reasoning_enabled(Some(&serde_json::json!({"reasoning_effort": "off"})))
            .unwrap());
    }

    #[test]
    fn disabled_qwen4_reply_drops_a_repeated_close() {
        let text = |deltas: &[&str]| {
            let mut decoder = NativeOutputParser::new(NativeOutputDecoderConfig {
                dialect: NativeOutputDialect::Qwen4,
                reasoning_enabled: false,
            });
            let mut events = Vec::new();
            for delta in deltas {
                events.extend(decoder.push(delta).unwrap());
            }
            events.extend(decoder.finish("stop").unwrap());
            events
                .into_iter()
                .map(|event| match event {
                    GeneratedOutputEvent::TextDelta(text) => text,
                    other => panic!("unexpected {other:?}"),
                })
                .collect::<String>()
        };
        assert_eq!(text(&["</think>", "\n\nTwo", " cats"]), "Two cats");
        assert_eq!(text(&["</th", "ink>Two cats"]), "Two cats");
        assert_eq!(text(&["</think>"]), "");
        assert_eq!(text(&["<", "/b> closes bold"]), "</b> closes bold");
        assert_eq!(text(&["<"]), "<");
        assert_eq!(text(&["Two </think> cats"]), "Two </think> cats");
    }

    #[test]
    fn qwen4_maps_api_efforts_onto_template_levels() {
        let dialect = NativeOutputDialect::Qwen4;
        for (requested, level) in [
            ("none", "off"),
            ("minimal", "low"),
            ("low", "low"),
            ("medium", "high"),
            ("high", "high"),
            ("xhigh", "xhigh"),
            ("max", "xhigh"),
        ] {
            assert_eq!(
                dialect.template_effort(requested),
                Some(level),
                "{requested}"
            );
        }
        assert_eq!(dialect.template_effort("bogus"), None);
        assert_eq!(NativeOutputDialect::Qwen38.template_effort("medium"), None);
    }

    #[test]
    fn qwen4_native_efforts_are_request_values() {
        // A client offers these as `reasoning_effort` choices, so each one
        // must reach a template level of its own name.
        for effort in NativeOutputDialect::Qwen4.native_efforts() {
            assert_eq!(
                NativeOutputDialect::Qwen4.template_effort(effort),
                Some(*effort)
            );
        }
    }

    #[test]
    fn native_efforts_only_for_qwen38() {
        assert_eq!(
            NativeOutputDialect::Qwen38.native_efforts(),
            &["low", "medium", "xhigh"]
        );
        for dialect in [
            NativeOutputDialect::Qwen35,
            NativeOutputDialect::Qwen36,
            NativeOutputDialect::Glm,
            NativeOutputDialect::MiniCpmV46,
            NativeOutputDialect::MiniCpm5,
            NativeOutputDialect::Gemma,
        ] {
            assert!(dialect.native_efforts().is_empty());
        }
    }

    #[test]
    fn detects_exact_reasoning_contracts() {
        let qwen35 = "message.reasoning_content is string content.split('</think>') '<think>\\n' '<think>\\n\\n</think>\\n\\n'";
        let qwen36 = format!("{qwen35} preserve_thinking is defined");
        let qwen38 = "message.reasoning_content is string reasoning_effort|default('xhigh') resolved_reasoning_effort not in ('xhigh', 'medium', 'low') preserve_thinking is undefined or preserve_thinking is true '<think>\\n' '<think>\\n\\n</think>\\n\\n'";
        assert_eq!(
            NativeOutputDialect::detect("qwen3_5", qwen35),
            Some(NativeOutputDialect::Qwen35)
        );
        assert_eq!(
            NativeOutputDialect::detect("qwen3_5", &qwen36),
            Some(NativeOutputDialect::Qwen36)
        );
        assert_eq!(
            NativeOutputDialect::detect("qwen3_5", qwen38),
            Some(NativeOutputDialect::Qwen38)
        );
        assert_eq!(NativeOutputDialect::detect("llama", qwen35), None);
    }

    #[test]
    fn qwen38_reasoning_is_enabled_by_default_and_honors_explicit_disable() {
        let dialect = NativeOutputDialect::Qwen38;
        assert!(dialect.reasoning_enabled(None).unwrap());
        assert!(dialect
            .reasoning_enabled(Some(&serde_json::json!({"reasoning_effort": "low"})))
            .unwrap());
        assert!(!dialect
            .reasoning_enabled(Some(&serde_json::json!({"enable_thinking": false})))
            .unwrap());
    }

    #[test]
    fn tagged_reasoning_is_split_across_fragmented_markers() {
        let mut parser = NativeOutputParser::new(NativeOutputDecoderConfig {
            dialect: NativeOutputDialect::Qwen35,
            reasoning_enabled: true,
        });
        let mut events = Vec::new();
        for chunk in ["first", " step</thi", "nk>\n\nfinal"] {
            events.extend(parser.push(chunk).unwrap());
        }
        events.extend(parser.finish("stop").unwrap());
        assert_eq!(
            events,
            vec![
                GeneratedOutputEvent::ReasoningDelta("first".into()),
                GeneratedOutputEvent::ReasoningDelta(" step".into()),
                GeneratedOutputEvent::TextDelta("final".into()),
            ]
        );
    }

    #[test]
    fn glm_terminal_role_token_is_not_visible_text() {
        let mut parser = NativeOutputParser::new(NativeOutputDecoderConfig {
            dialect: NativeOutputDialect::Glm,
            reasoning_enabled: true,
        });
        let mut events = parser
            .push("brief</think>\n\nTokyo is clear.<|user|>")
            .unwrap();
        events.extend(parser.finish("stop").unwrap());
        assert_eq!(
            events,
            vec![
                GeneratedOutputEvent::ReasoningDelta("brief".to_owned()),
                GeneratedOutputEvent::TextDelta("Tokyo is clear.".to_owned()),
            ]
        );
    }

    #[test]
    fn explicit_think_open_is_recognized_when_prompt_did_not_open_it() {
        let mut parser = NativeOutputParser::new(NativeOutputDecoderConfig {
            dialect: NativeOutputDialect::MiniCpm5,
            reasoning_enabled: false,
        });
        let events = parser.push("<think>\nplan</think>\nanswer").unwrap();
        assert_eq!(
            events,
            vec![
                GeneratedOutputEvent::ReasoningDelta("plan".into()),
                GeneratedOutputEvent::TextDelta("answer".into()),
            ]
        );
        assert!(parser.finish("stop").unwrap().is_empty());
    }

    #[test]
    fn gemma_thought_channel_is_split_and_controls_are_removed() {
        let mut parser = NativeOutputParser::new(NativeOutputDecoderConfig {
            dialect: NativeOutputDialect::Gemma,
            reasoning_enabled: true,
        });
        let mut events = Vec::new();
        for chunk in [
            "<|turn>model\n<|channel>th",
            "ought\ncheck weather<channel|>",
            "<|tool_call>call:get_weather{}<tool_call|>",
        ] {
            events.extend(parser.push(chunk).unwrap());
        }
        events.extend(parser.finish("stop").unwrap());
        assert_eq!(
            events,
            vec![
                GeneratedOutputEvent::ReasoningDelta("check weather".into()),
                GeneratedOutputEvent::TextDelta(
                    "<|tool_call>call:get_weather{}<tool_call|>".into()
                ),
            ]
        );
    }

    #[test]
    fn inkling_requests_without_an_effort_reason_at_medium() {
        let dialect = NativeOutputDialect::Inkling2;
        use serde_json::json;
        assert_eq!(
            dialect.with_default_reasoning_effort(None),
            Some(json!({"reasoning_effort": "medium"}))
        );
        assert_eq!(
            dialect.with_default_reasoning_effort(Some(&json!({"enable_thinking": false}))),
            Some(json!({"enable_thinking": false, "reasoning_effort": "medium"}))
        );
        assert_eq!(
            dialect.with_default_reasoning_effort(Some(&json!({"reasoning_effort": null}))),
            Some(json!({"reasoning_effort": "medium"}))
        );
        // A named effort, numeric or not, stays as it is.
        for effort in [json!("high"), json!("none"), json!(0.9)] {
            let kwargs = json!({ "reasoning_effort": effort });
            assert_eq!(dialect.with_default_reasoning_effort(Some(&kwargs)), None);
        }
        // Other dialects keep their templates' own defaults.
        assert_eq!(
            NativeOutputDialect::Qwen38.with_default_reasoning_effort(None),
            None
        );
    }

    #[test]
    fn inkling_reply_opened_by_the_prompt_starts_at_its_payload() {
        let dialect = NativeOutputDialect::Inkling2;
        assert!(!dialect
            .reasoning_enabled(Some(&serde_json::json!({"reasoning_effort": "none"})))
            .unwrap());
        assert_eq!(
            dialect.reasoning_off_prompt_suffix(),
            Some("<|message_model|><|content_text|>")
        );
        let mut parser = NativeOutputParser::new(NativeOutputDecoderConfig {
            dialect,
            reasoning_enabled: false,
        });
        let mut events = Vec::new();
        for chunk in [
            "<",
            "b>391</b><|end_",
            "message|><|content_model_end_sampling|>",
        ] {
            events.extend(parser.push(chunk).unwrap());
        }
        events.extend(parser.finish("stop").unwrap());
        assert_eq!(
            events,
            vec![GeneratedOutputEvent::TextDelta("<b>391</b>".into())]
        );
    }

    #[test]
    fn unclosed_reasoning_is_only_valid_for_length_termination() {
        let config = NativeOutputDecoderConfig {
            dialect: NativeOutputDialect::Glm,
            reasoning_enabled: true,
        };
        let mut stopped = NativeOutputParser::new(config);
        assert_eq!(
            stopped.push("unfinished").unwrap(),
            vec![GeneratedOutputEvent::ReasoningDelta("unfinished".into())]
        );
        assert!(stopped.finish("stop").is_err());

        let mut limited = NativeOutputParser::new(config);
        assert_eq!(
            limited.push("unfinished").unwrap(),
            vec![GeneratedOutputEvent::ReasoningDelta("unfinished".into())]
        );
        assert!(limited.finish("length").unwrap().is_empty());
    }
}
