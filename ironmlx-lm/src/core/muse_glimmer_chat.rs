//! Muse Glimmer's chat template: what it needs from the renderer beyond the
//! shared environment, and the message shapes it takes.
//!
//! The template neutralises `<|` in every caller-supplied string, so an image
//! must reach it as a structured part. It writes one `<|patch|>` per image,
//! which is widened to the image's patch count after rendering.

use std::ffi::CString;
use std::sync::Arc;

use minijinja::value::{Enumerator, Kwargs, Object, ObjectRepr};
use minijinja::{Environment, ErrorKind, Template, Value};
use serde::Serialize;
use serde_json::ser::Formatter;

use crate::Result;

const IMAGE: &str = "<|patch|>";

pub(super) fn is_template(source: &str) -> bool {
    [
        "<atem:function_calls>",
        "to=self<|message|>",
        "reasoning_effort_map",
        "render_valid_recipients",
    ]
    .iter()
    .all(|marker| source.contains(marker))
}

/// The template without its training-span annotations, whose left trim stays,
/// and with the one keyword argument minijinja needs parenthesised.
pub(super) fn source(source: &str) -> String {
    source
        .replace("{%- generation %}", "{#- #}")
        .replace("{%- endgeneration %}", "{#- #}")
        .replace("name=tcid if tcid else ''", "name=(tcid if tcid else '')")
}

/// Adds what Transformers offers this template: `tojson` with Python's
/// separators, and today's date.
pub(super) fn configure(env: &mut Environment<'static>) {
    env.add_filter("tojson", to_json);
    env.add_function("strftime_now", |format: String| {
        local_time(&format).ok_or_else(|| {
            minijinja::Error::new(ErrorKind::InvalidOperation, "strftime_now failed")
        })
    });
}

pub(super) fn render(template: &Template, mut context: serde_json::Value) -> Result<String> {
    let disabled = context["enable_thinking"].as_bool() == Some(false)
        || matches!(context["reasoning_effort"].as_str(), Some("none" | "off"));
    if disabled {
        // The template has no level for it: ask for the least, and let the
        // prompt open the answer (`reasoning_off_prompt_suffix`).
        context["reasoning_effort"] = "low".into();
    }
    let mut counts = Vec::new();
    for message in context["messages"].as_array_mut().into_iter().flatten() {
        for call in message
            .get_mut("tool_calls")
            .and_then(serde_json::Value::as_array_mut)
            .into_iter()
            .flatten()
        {
            // The wire format carries arguments as JSON text; the template
            // takes an object.
            if let Some(text) = call["function"]["arguments"].as_str() {
                call["function"]["arguments"] = serde_json::from_str(text)?;
            }
        }
        for part in message["content"].as_array().into_iter().flatten() {
            if let Some(count) = part["image_token_count"].as_u64() {
                counts.push(usize::try_from(count)?);
            }
        }
    }
    let rendered = template
        .render(ordered(context))
        .map_err(|error| anyhow::anyhow!("render chat template: {error}"))?;
    if counts.is_empty() {
        return Ok(rendered);
    }
    let mut parts = rendered.split(IMAGE);
    let mut expanded = parts.next().unwrap_or_default().to_owned();
    let parts: Vec<&str> = parts.collect();
    anyhow::ensure!(
        parts.len() == counts.len(),
        "Muse Glimmer rendered {} images for {} inputs",
        parts.len(),
        counts.len()
    );
    for (count, part) in counts.into_iter().zip(parts) {
        expanded.push_str("<|image_start|>");
        expanded.push_str(&IMAGE.repeat(count));
        expanded.push_str("<|image_end|>");
        expanded.push_str(part);
    }
    Ok(expanded)
}

/// A JSON object that keeps its key order: the template prints tool schemas
/// and arguments as the caller wrote them.
#[derive(Debug)]
struct OrderedMap(Vec<(Arc<str>, Value)>);

impl Object for OrderedMap {
    fn repr(self: &Arc<Self>) -> ObjectRepr {
        ObjectRepr::Map
    }

    fn get_value(self: &Arc<Self>, key: &Value) -> Option<Value> {
        let key = key.as_str()?;
        self.0
            .iter()
            .find(|(name, _)| &**name == key)
            .map(|(_, value)| value.clone())
    }

    fn enumerate(self: &Arc<Self>) -> Enumerator {
        Enumerator::Values(
            self.0
                .iter()
                .map(|(name, _)| Value::from(name.clone()))
                .collect(),
        )
    }
}

fn ordered(value: serde_json::Value) -> Value {
    match value {
        serde_json::Value::Array(items) => {
            Value::from(items.into_iter().map(ordered).collect::<Vec<_>>())
        }
        serde_json::Value::Object(fields) => Value::from_object(OrderedMap(
            fields
                .into_iter()
                .map(|(name, value)| (name.into(), ordered(value)))
                .collect(),
        )),
        scalar => Value::from_serialize(scalar),
    }
}

/// `json.dumps(value, ensure_ascii=False)`.
fn to_json(value: Value, kwargs: Kwargs) -> std::result::Result<String, minijinja::Error> {
    struct Spaced;
    impl Formatter for Spaced {
        fn begin_array_value<W: ?Sized + std::io::Write>(
            &mut self,
            writer: &mut W,
            first: bool,
        ) -> std::io::Result<()> {
            writer.write_all(if first { b"" } else { b", " })
        }

        fn begin_object_key<W: ?Sized + std::io::Write>(
            &mut self,
            writer: &mut W,
            first: bool,
        ) -> std::io::Result<()> {
            writer.write_all(if first { b"" } else { b", " })
        }

        fn begin_object_value<W: ?Sized + std::io::Write>(
            &mut self,
            writer: &mut W,
        ) -> std::io::Result<()> {
            writer.write_all(b": ")
        }
    }
    kwargs.assert_all_used()?;
    let failed = |error: String| {
        minijinja::Error::new(
            ErrorKind::InvalidOperation,
            format!("tojson serialization failed: {error}"),
        )
    };
    let mut output = Vec::new();
    value
        .serialize(&mut serde_json::Serializer::with_formatter(
            &mut output,
            Spaced,
        ))
        .map_err(|error| failed(error.to_string()))?;
    String::from_utf8(output).map_err(|error| failed(error.to_string()))
}

fn local_time(format: &str) -> Option<String> {
    let format = CString::new(format).ok()?;
    let mut buffer = [0_u8; 128];
    // SAFETY: every pointer refers to a live local, and `strftime` writes at
    // most `buffer.len()` bytes and returns how many precede the terminator.
    let written = unsafe {
        let now = libc::time(std::ptr::null_mut());
        let mut parts: libc::tm = std::mem::zeroed();
        if libc::localtime_r(&now, &mut parts).is_null() {
            return None;
        }
        libc::strftime(
            buffer.as_mut_ptr().cast(),
            buffer.len(),
            format.as_ptr(),
            &parts,
        )
    };
    String::from_utf8(buffer[..written].to_vec()).ok()
}
