use anyhow::Result;
use ironmlx_lm::core::{
    generated_output::{
        GeneratedFinishReason, GeneratedOutputDecoder, GeneratedOutputEvent as Event,
        ToolOutputDecoderConfig,
    },
    native_output::{NativeOutputDecoderConfig, NativeOutputDialect},
    tool_calling::{ToolDefinition, ToolDialect},
};
use serde_json::{json, Value};

#[derive(Debug, Default, PartialEq)]
struct Reply {
    reasoning: String,
    text: String,
    calls: Vec<(String, Value)>,
    finish: Option<GeneratedFinishReason>,
}

fn reply(
    pieces: &[&str],
    finish: &'static str,
    reasoning_enabled: bool,
    tools: bool,
) -> Result<Reply> {
    let tool = ToolDefinition {
        name: "weather".into(),
        description: None,
        parameters: json!({"type":"object","properties":{
            "city":{"type":"string"},"days":{"type":"integer"},"tags":{"type":"array","items":{"type":"string"}}
        },"required":["city"],"additionalProperties":false}),
        strict: None,
    };
    let mut decoder = GeneratedOutputDecoder::from_decoded_with_native(
        tools.then(|| ToolOutputDecoderConfig {
            dialect: ToolDialect::MuseGlimmer,
            response_id: "test".into(),
            definitions: vec![tool],
            output_schema: None,
        }),
        Some(NativeOutputDecoderConfig {
            dialect: NativeOutputDialect::MuseGlimmer,
            reasoning_enabled,
        }),
    )?;
    let mut events = Vec::new();
    for piece in pieces {
        events.extend(decoder.push_text_delta(piece)?);
    }
    events.extend(decoder.finish(finish)?);
    let mut reply = Reply::default();
    for event in events {
        match event {
            Event::ReasoningDelta(delta) => reply.reasoning.push_str(&delta),
            Event::TextDelta(delta) => reply.text.push_str(&delta),
            Event::ToolCall(call) => reply.calls.push((call.name, call.arguments)),
            Event::Finished(reason) => reply.finish = Some(reason),
            other => panic!("unexpected {other:?}"),
        }
    }
    Ok(reply)
}

const CALL: &str = concat!(
    " to=weather<|message|><atem:function_calls>\n<atem:invoke name=\"weather\">\n",
    "<atem:parameter name=\"city\"> 东京 </atem:function_calls>\n</atem:parameter>\n",
    "<atem:parameter name=\"days\">2</atem:parameter>\n",
    "<atem:parameter name=\"tags\">[\"a\", \"b\"]</atem:parameter>\n",
    "</atem:invoke>\n</atem:function_calls>"
);

#[test]
fn channels_and_calls_survive_every_utf8_split() -> Result<()> {
    let wire = format!(
        " to=self<|message|>查天气。<|eom|><|start|>assistant to=commentary<|message|>Checking.<|eom|>\
         <|start|>assistant{CALL}<|eom|><|start|>assistant{CALL}"
    );
    let arguments = json!({"city":" 东京 </atem:function_calls>\n","days":2,"tags":["a","b"]});
    for split in (0..=wire.len()).filter(|n| wire.is_char_boundary(*n)) {
        let got = reply(&[&wire[..split], &wire[split..]], "stop", true, true)?;
        assert_eq!(
            got,
            Reply {
                reasoning: "查天气。".into(),
                text: "Checking.".into(),
                calls: vec![("weather".into(), arguments.clone()); 2],
                finish: Some(GeneratedFinishReason::ToolCalls),
            },
            "split {split}"
        );
    }
    Ok(())
}

#[test]
fn visible_messages_are_separate_paragraphs_and_disabled_reasoning_is_hidden() -> Result<()> {
    let wire =
        " to=self<|message|>hm<|eom|><|start|>assistant to=commentary<|message|>First.<|eom|>\
                <|start|>assistant to=user<|message|>Second.";
    for enabled in [true, false] {
        let got = reply(&[wire], "stop", enabled, false)?;
        assert_eq!(got.text, "First.\n\nSecond.");
        assert_eq!(got.reasoning, if enabled { "hm" } else { "" });
    }
    Ok(())
}

#[test]
fn an_answer_the_prompt_opened_is_text_from_its_first_byte() -> Result<()> {
    for answer in [
        "Hi",
        "{\"a\": 1}",
        " to be",
        " to=x is an assignment",
        "<|",
        " ",
    ] {
        let pieces: Vec<String> = answer.chars().map(String::from).collect();
        let pieces: Vec<&str> = pieces.iter().map(String::as_str).collect();
        assert_eq!(reply(&pieces, "stop", false, false)?.text, answer);
    }
    // Quoting the call syntax in an answer calls nothing.
    let quoted = format!(" to=user<|message|>Write {}", &CALL[24..]);
    let got = reply(&[&quoted], "stop", true, true)?;
    assert!(got.calls.is_empty() && got.text.starts_with("Write "));
    Ok(())
}

#[test]
fn a_limit_keeps_what_completed_and_hides_unfinished_framing() -> Result<()> {
    let length = Some(GeneratedFinishReason::Length);
    for wire in ["", " to", " to=sel", " to=self<|message|>"] {
        let got = reply(&[wire], "length", true, false)?;
        assert_eq!((got.text.as_str(), got.finish), ("", length), "{wire:?}");
    }
    for (tail, calls, finish) in [
        ("", 1, Some(GeneratedFinishReason::ToolCalls)),
        ("<|eom|>", 1, length),
        ("<|eom|><|start|>assistant to=wea", 1, length),
        (
            "<|eom|><|start|>assistant to=weather<|message|><atem:function_calls>\n",
            1,
            length,
        ),
    ] {
        let got = reply(&[&format!("{CALL}{tail}")], "length", true, true)?;
        assert_eq!((got.calls.len(), got.finish), (calls, finish), "{tail:?}");
        assert_eq!(got.text, "");
    }
    assert!(reply(&[&CALL[..CALL.len() - 30]], "stop", true, true).is_err());
    Ok(())
}
