//! Qwen4's tiktoken vocabulary and segmented chat protocol. Render conversation
//! data separately from control tokens, as specified by Qwen4's tokenizer.
use anyhow::{ensure, Context, Result};
use base64::{engine::general_purpose::STANDARD, Engine};
use serde_json::{json, Value};
use std::{collections::HashMap, path::Path};
use tiktoken_rs::CoreBPE;

const BASE_VOCAB: u32 = 248_044;
const VOCAB: u32 = 248_320;
const PATTERN: &str = concat!(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}",
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
);

pub(crate) struct Qwen4Tokenizer {
    bpe: CoreBPE,
    special_ids: HashMap<String, u32>,
}

impl Qwen4Tokenizer {
    pub(crate) fn load(path: &Path) -> Result<(Self, Vec<Vec<u8>>, [u8; 32])> {
        use sha2::{Digest, Sha256};
        let native = path.join("tiktoken.model");
        let json_vocab = !native.exists()
            && crate::models::qwen4_moe::config::uniform_affine4(&serde_json::from_reader(
                std::fs::File::open(path.join("config.json"))?,
            )?);
        let ranks = std::fs::read(if json_vocab {
            path.join("tokenizer.json")
        } else {
            native
        })
        .context("reading Qwen4 vocabulary")?;
        let config = std::fs::read(path.join("tokenizer_config.json"))?;
        let json: Value = serde_json::from_slice(&config)?;
        let specials = json["added_tokens_decoder"]
            .as_object()
            .context("Qwen4 tokenizer_config.json has no added_tokens_decoder")?;
        let mut identity = Sha256::new();
        identity.update(&ranks);
        identity.update(&config);
        let mut encoder = HashMap::with_capacity(BASE_VOCAB as usize);
        let mut token_bytes = vec![Vec::new(); VOCAB as usize];
        let mut insert = |bytes: Vec<u8>, id: u32| -> Result<()> {
            ensure!(
                id < BASE_VOCAB && !bytes.is_empty(),
                "invalid Qwen4 BPE entry"
            );
            ensure!(
                token_bytes[id as usize].is_empty() && encoder.insert(bytes.clone(), id).is_none(),
                "duplicate Qwen4 BPE entry"
            );
            token_bytes[id as usize] = bytes;
            Ok(())
        };
        if json_vocab {
            // HF ByteLevel maps the bytes outside its printable set to
            // consecutive Unicode scalars starting at U+0100.
            #[derive(serde::Deserialize)]
            struct File {
                model: Bpe,
            }
            #[derive(serde::Deserialize)]
            struct Bpe {
                vocab: HashMap<String, u32>,
            }
            let mut next = 256;
            let mut byte_map = HashMap::new();
            for byte in 0u8..=255 {
                let code = match byte {
                    33..=126 | 161..=172 | 174..=255 => u32::from(byte),
                    _ => {
                        next += 1;
                        next - 1
                    }
                };
                byte_map.insert(char::from_u32(code).unwrap(), byte);
            }
            let vocab: File = serde_json::from_slice(&ranks)?;
            for (token, id) in vocab.model.vocab {
                let bytes = token
                    .chars()
                    .map(|c| byte_map.get(&c).copied())
                    .collect::<Option<Vec<_>>>()
                    .context("invalid Qwen4 ByteLevel token")?;
                insert(bytes, id)?;
            }
        } else {
            for line in std::str::from_utf8(&ranks)?.lines() {
                let (bytes, rank) = line.split_once(' ').context("malformed Qwen4 BPE rank")?;
                let id: u32 = rank.parse()?;
                let bytes = STANDARD.decode(bytes)?;
                insert(bytes, id)?;
            }
        }
        ensure!(
            encoder.len() == BASE_VOCAB as usize
                && (0..=255).all(|byte| encoder.contains_key([byte].as_slice())),
            "incomplete Qwen4 vocabulary"
        );
        let mut special_ids = HashMap::new();
        for id in BASE_VOCAB..VOCAB {
            let content = specials
                .get(&id.to_string())
                .and_then(|entry| entry["content"].as_str())
                .map_or_else(|| format!("<|reserved_token_{id}|>"), str::to_owned);
            ensure!(
                !content.is_empty() && special_ids.insert(content.clone(), id).is_none(),
                "invalid Qwen4 special token {id}"
            );
            let bytes = &mut token_bytes[id as usize];
            // These three delimiters are visible to the normal output constraints.
            if !matches!(
                content.as_str(),
                "</think>" | "<tool_call>" | "</tool_call>"
            ) {
                bytes.push(llguidance::toktrie::TokTrie::SPECIAL_TOKEN_MARKER);
            }
            bytes.extend_from_slice(content.as_bytes());
        }
        for (token, id) in [
            ("<|endoftext|>", 248044),
            ("<|im_start|>", 248045),
            ("<|im_end|>", 248046),
            ("<|vision_start|>", 248053),
            ("<|vision_end|>", 248054),
            ("<|image_pad|>", 248056),
            ("<think>", 248068),
            ("</think>", 248069),
        ] {
            ensure!(
                special_ids.get(token) == Some(&id),
                "unexpected Qwen4 control token {token}"
            );
        }
        let bpe = CoreBPE::new(
            encoder.into_iter().collect(),
            special_ids.clone().into_iter().collect(),
            PATTERN,
        )?;
        Ok((
            Self { bpe, special_ids },
            token_bytes,
            identity.finalize().into(),
        ))
    }

    pub(crate) fn encode(&self, text: &str) -> Vec<u32> {
        self.bpe.encode_with_special_tokens(text)
    }

    pub(crate) fn token_to_id(&self, text: &str) -> Option<u32> {
        self.special_ids.get(text).copied().or_else(|| {
            let ids = self.bpe.encode_ordinary(text);
            (ids.len() == 1).then(|| ids[0])
        })
    }

    pub(crate) fn decode(&self, ids: &[u32], skip_special: bool) -> Result<String> {
        let filtered;
        let ids = if skip_special {
            filtered = ids
                .iter()
                .copied()
                .filter(|id| *id < BASE_VOCAB)
                .collect::<Vec<_>>();
            &filtered
        } else {
            ids
        };
        Ok(String::from_utf8_lossy(&self.bpe.decode_bytes(ids)?).into_owned())
    }

    pub(crate) fn render(
        &self,
        messages: Vec<Value>,
        generate: bool,
        kwargs: Option<&Value>,
    ) -> Result<Prompt> {
        let null = Value::Null;
        let kwargs = kwargs.unwrap_or(&null);
        ensure!(
            kwargs.is_null() || kwargs.is_object(),
            "chat_template_kwargs must be a JSON object"
        );
        let thinking = optional_flag(&kwargs["enable_thinking"], "enable_thinking")?;
        let effort = match kwargs["reasoning_effort"].as_str() {
            Some(effort @ ("off" | "low" | "high" | "xhigh")) => effort,
            None if kwargs["reasoning_effort"].is_null() => {
                if thinking == Some(false) {
                    "off"
                } else {
                    "high"
                }
            }
            _ => anyhow::bail!("Qwen4 reasoning effort must be off, low, high, or xhigh"),
        };
        ensure!(
            thinking.is_none_or(|enabled| enabled == (effort != "off")),
            "Qwen4 thinking and reasoning effort settings conflict"
        );
        let preserve =
            optional_flag(&kwargs["preserve_thinking"], "preserve_thinking")?.unwrap_or(true);
        let mut messages = messages;
        reorder_tools(&mut messages);
        let last_user = messages.iter().rposition(|m| m["role"] == "user");
        let mut prompt = Prompt::default();
        prompt.control("<|im_start|>system\n");
        prompt.data(format!("Reasoning effort is set to {effort}."));
        if let Some(tools) = kwargs["tools"].as_array().filter(|t| !t.is_empty()) {
            prompt.control("\n\n");
            prompt.tools(tools)?;
        }
        prompt.control("<|im_end|>\n");
        for (index, message) in messages.iter().enumerate() {
            let role = match message["role"].as_str() {
                Some("developer" | "system") => "system",
                Some(role @ ("assistant" | "user" | "tool")) => role,
                _ => anyhow::bail!("unsupported Qwen4 message role"),
            };
            prompt.control(format!("<|im_start|>{role}\n"));
            if role == "assistant" {
                prompt.control("<think>");
                if preserve || last_user.is_none_or(|last| index >= last) {
                    let reasoning = message
                        .get("reasoning_content")
                        .or_else(|| message.get("reasoning"));
                    if let Some(reasoning) = reasoning {
                        prompt.data(reasoning_text(reasoning)?.trim());
                    }
                }
                prompt.control("</think>");
            }
            prompt.content(&message["content"], role == "assistant")?;
            if role == "assistant" {
                if let Some(calls) = message["tool_calls"].as_array() {
                    for call in calls {
                        prompt.tool_call(call)?;
                    }
                }
            }
            if role == "tool" {
                prompt.control("\n<|im_end|>\n");
            } else {
                prompt.control("<|im_end|>\n");
            }
        }
        if generate {
            prompt.control("<|im_start|>assistant\n");
            prompt.control("<think>");
            if effort == "off" {
                prompt.control("</think>");
            }
        }
        Ok(prompt)
    }

    pub(crate) fn encode_prompt(&self, prompt: Prompt) -> Vec<u32> {
        prompt
            .segments
            .into_iter()
            .flat_map(|(text, control)| {
                if control {
                    self.encode(&text)
                } else {
                    self.bpe.encode_ordinary(&text)
                }
            })
            .collect()
    }
}

fn optional_flag(value: &Value, key: &str) -> Result<Option<bool>> {
    if value.is_null() {
        Ok(None)
    } else {
        value
            .as_bool()
            .map(Some)
            .with_context(|| format!("{key} must be a boolean"))
    }
}

fn reorder_tools(messages: &mut [Value]) {
    let mut before = 0;
    while before < messages.len() {
        if messages[before]["role"] != "assistant" {
            before += 1;
            continue;
        }
        let after = messages[before + 1..]
            .iter()
            .take_while(|m| m["role"] == "tool")
            .count()
            + before
            + 1;
        let call_order: HashMap<_, _> = messages[before]["tool_calls"]
            .as_array()
            .into_iter()
            .flatten()
            .enumerate()
            .filter_map(|(position, call)| Some((call["id"].as_str()?.to_owned(), position)))
            .collect();
        let results = &mut messages[before + 1..after];
        // Vision preprocessing keeps tensors in message order. Moving a
        // result with media here would attach its placeholders to another image.
        let text_only = results.iter().all(|result| {
            result["content"]
                .as_array()
                .into_iter()
                .flatten()
                .all(|part| !matches!(part["type"].as_str(), Some("image" | "image_url")))
        });
        if text_only
            && results.iter().all(|result| {
                result["tool_call_id"]
                    .as_str()
                    .is_some_and(|id| call_order.contains_key(id))
            })
        {
            results.sort_by_key(|result| call_order[result["tool_call_id"].as_str().unwrap()]);
        }
        before = after;
    }
}

#[derive(Default)]
pub(crate) struct Prompt {
    segments: Vec<(String, bool)>,
}

impl Prompt {
    pub(crate) fn text(self) -> String {
        self.segments.into_iter().map(|(text, _)| text).collect()
    }

    fn control(&mut self, text: impl Into<String>) {
        self.segments.push((text.into(), true));
    }

    fn data(&mut self, text: impl Into<String>) {
        self.segments.push((text.into(), false));
    }

    fn content(&mut self, content: &Value, assistant: bool) -> Result<()> {
        match content {
            Value::Null => {}
            Value::String(text) => self.data(if assistant { text.trim() } else { text }),
            Value::Array(parts) => {
                let first = self.segments.len();
                for part in parts {
                    if let Some(text) = part.as_str() {
                        self.data(text);
                        continue;
                    }
                    match part["type"].as_str() {
                        Some("text") => self.data(part["text"].as_str().unwrap_or_default()),
                        Some("image" | "image_url") => {
                            let count = part["image_token_count"].as_u64().unwrap_or(1);
                            ensure!(
                                (1..=1_048_576).contains(&count),
                                "invalid Qwen4 image token count"
                            );
                            self.control(format!(
                                "<|vision_start|>{}<|vision_end|>",
                                "<|image_pad|>".repeat(count as usize)
                            ));
                        }
                        _ => anyhow::bail!("unsupported Qwen4 content part"),
                    }
                }
                if assistant {
                    for (text, control) in &mut self.segments[first..] {
                        if *control {
                            break;
                        }
                        *text = text.trim_start().into();
                        if !text.is_empty() {
                            break;
                        }
                    }
                    for (text, control) in self.segments[first..].iter_mut().rev() {
                        if *control {
                            break;
                        }
                        *text = text.trim_end().into();
                        if !text.is_empty() {
                            break;
                        }
                    }
                }
            }
            other => self.data(json_text(other)?),
        }
        Ok(())
    }

    fn tools(&mut self, tools: &[Value]) -> Result<()> {
        self.control(concat!(
            "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n",
            "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
        ));
        for tool in tools {
            ensure!(tool.is_object(), "invalid Qwen4 tool definition");
            let normalized = if tool["type"] == "function" && tool.get("function").is_some() {
                tool.clone()
            } else {
                json!({"type": "function", "function": tool.get("function").unwrap_or(tool)})
            };
            self.data(json_text(&normalized)?);
            self.control("\n");
        }
        self.control("</tools>\n\nIf you choose to call a function, use exactly this format:\n");
        self.control("<tool_call>\n");
        self.data("<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n");
        self.control("</tool_call>");
        Ok(())
    }

    fn tool_call(&mut self, call: &Value) -> Result<()> {
        use std::fmt::Write;
        let call = call.get("function").unwrap_or(call);
        let name = call["name"].as_str().context("missing Qwen4 tool name")?;
        let arguments = &call["arguments"];
        let parsed;
        let arguments = if let Some(text) = arguments.as_str() {
            parsed = if text.trim().is_empty() {
                Value::Null
            } else {
                serde_json::from_str(text)?
            };
            &parsed
        } else {
            arguments
        };
        let mut body = format!("<function={name}>\n");
        let objects = match arguments {
            Value::Null => &[][..],
            Value::Array(objects) => objects.as_slice(),
            object => std::slice::from_ref(object),
        };
        for object in objects {
            for (key, value) in object
                .as_object()
                .context("Qwen4 tool arguments must be objects")?
            {
                let value = match value.as_str() {
                    Some(text) => text.to_owned(),
                    None => json_text(value)?,
                };
                writeln!(body, "<parameter={key}>\n{value}\n</parameter>")?;
            }
        }
        body.push_str("</function>\n");
        self.control("<tool_call>\n");
        self.data(body);
        self.control("</tool_call>");
        Ok(())
    }
}

/// The think-block text of `reasoning_content`: a string as is, a list of
/// parts with its strings and text parts (`type` absent or `"text"`)
/// concatenated and any other part as JSON text, nothing for `null`.
fn reasoning_text(reasoning: &Value) -> Result<String> {
    Ok(match reasoning {
        Value::Null => String::new(),
        Value::String(text) => text.clone(),
        Value::Array(parts) => {
            let mut out = String::new();
            for part in parts {
                match part {
                    Value::String(text) => out.push_str(text),
                    Value::Object(fields)
                        if fields
                            .get("type")
                            .is_none_or(|kind| kind.is_null() || kind == "text") =>
                    {
                        match fields.get("text") {
                            None => {}
                            Some(Value::String(text)) => out.push_str(text),
                            Some(other) => out.push_str(&json_text(other)?),
                        }
                    }
                    other => out.push_str(&json_text(other)?),
                }
            }
            out
        }
        other => json_text(other)?,
    })
}

fn json_text(value: &Value) -> Result<String> {
    struct Formatter;
    impl serde_json::ser::Formatter for Formatter {
        fn begin_object_key<W: ?Sized + std::io::Write>(
            &mut self,
            writer: &mut W,
            first: bool,
        ) -> std::io::Result<()> {
            if first {
                Ok(())
            } else {
                writer.write_all(b", ")
            }
        }
        fn begin_object_value<W: ?Sized + std::io::Write>(
            &mut self,
            writer: &mut W,
        ) -> std::io::Result<()> {
            writer.write_all(b": ")
        }
        fn begin_array_value<W: ?Sized + std::io::Write>(
            &mut self,
            writer: &mut W,
            first: bool,
        ) -> std::io::Result<()> {
            if first {
                Ok(())
            } else {
                writer.write_all(b", ")
            }
        }
    }
    let mut buf = Vec::new();
    serde::Serialize::serialize(
        value,
        &mut serde_json::Serializer::with_formatter(&mut buf, Formatter),
    )?;
    Ok(String::from_utf8(buf)?)
}

#[cfg(test)]
mod tests {
    use crate::core::tokenizer::Tokenizer;
    use serde_json::json;

    #[test]
    fn qwen4_tool_results_keep_preprocessed_image_order() {
        let assistant = json!({"role":"assistant","tool_calls":[{"id":"first"},{"id":"second"}]});
        let mut text = [
            assistant.clone(),
            json!({"role":"tool","tool_call_id":"second","content":"two"}),
            json!({"role":"tool","tool_call_id":"first","content":"one"}),
        ];
        super::reorder_tools(&mut text);
        assert_eq!(text[1]["tool_call_id"], "first");

        let mut images = [
            assistant,
            json!({"role":"tool","tool_call_id":"second","content":[{"type":"image","image_token_count":2}]}),
            json!({"role":"tool","tool_call_id":"first","content":[{"type":"image","image_token_count":3}]}),
        ];
        super::reorder_tools(&mut images);
        assert_eq!(images[1]["tool_call_id"], "second");
    }

    #[test]
    fn qwen4_reasoning_parts_render_like_the_reference() {
        let text = |value| super::reasoning_text(&value).unwrap();
        assert_eq!(text(json!(null)), "");
        assert_eq!(text(json!("plan")), "plan");
        assert_eq!(text(json!([{"type": "text", "text": "plan"}])), "plan");
        assert_eq!(
            text(json!(["a", {"text": "b"}, {"type": "text"}, {"type": "image", "x": 1}])),
            r#"ab{"type": "image", "x": 1}"#
        );
    }

    #[test]
    #[ignore = "requires the released Qwen4 MLX snapshot via IRONMLX_QWEN4_CHECKPOINT"]
    fn qwen4_checkpoint_matches_the_reference_segment_encoding() {
        let checkpoint = std::env::var_os("IRONMLX_QWEN4_CHECKPOINT").expect("checkpoint path");
        let tokenizer = Tokenizer::from_model_dir(checkpoint.as_ref()).unwrap();
        // Qwen's README-tokenizer.md publishes this input and its reference IDs.
        let messages = [json!({
            "role": "user",
            "content": "Write a Python function to merge two sorted linked lists. <think>"
        })];
        let ids = tokenizer
            .render_and_encode_generation_prompt(&messages, None)
            .unwrap();
        assert_eq!(
            ids,
            [
                248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198, 248045,
                846, 198, 7734, 264, 12654, 709, 310, 10562, 1330, 10300, 10278, 11140, 13, 361,
                26003, 29, 248046, 198, 248045, 74455, 198, 248068,
            ],
        );
    }
}
