//! Token-level constrained decoding plans and request-local matcher state.

use std::collections::HashSet;
use std::fmt;
use std::sync::Arc;

use anyhow::{anyhow, bail, Context};
use llguidance::api::TopLevelGrammar;
pub use llguidance::toktrie::SimpleVob;
use llguidance::toktrie::{ApproximateTokEnv, TokEnv, TokRxInfo, TokTrie};
use llguidance::{token_bytes_from_tokenizer_json, Matcher, ParserFactory};
use serde_json::{Map, Value};

use mlx::Array;

use crate::core::json_schema::SchemaValidator;
use crate::core::native_output::NativeOutputDecoderConfig;
use crate::core::native_output::NativeOutputDialect;
use crate::core::reasoning_budget::{ReasoningBudget, ReasoningBudgetPlan, ReasoningBudgetSession};
use crate::core::semantic_constraint::{SemanticContract, SemanticState};
use crate::core::tool_calling::ToolDialect;
use crate::core::tool_calling::{ToolDefinition, GEMMA_STRING_DELIMITER};
use crate::Result;

const MAX_SCHEMA_DEPTH: usize = 8;
const MAX_SCHEMA_NODES: usize = 256;
const MAX_TOP_LEVEL_PARAMETERS: usize = 64;
const MAX_SCHEMA_LENGTH_BOUND: u64 = 1_048_576;

/// Request-level tool selection semantics compiled into one grammar plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolChoiceConstraint {
    Auto,
    Required,
    Function(String),
}

/// Controls whether plain text and multiple calls are legal for one request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolConstraintOptions {
    pub choice: ToolChoiceConstraint,
    pub allow_parallel_calls: bool,
}

fn requires_accepting_state_at_length(options: &ToolConstraintOptions) -> bool {
    !matches!(&options.choice, ToolChoiceConstraint::Auto)
}

impl Default for ToolConstraintOptions {
    fn default() -> Self {
        Self {
            choice: ToolChoiceConstraint::Auto,
            allow_parallel_calls: true,
        }
    }
}

#[cfg(test)]
pub(crate) const INKLING_TEST_MARKERS: [&str; 5] = [
    "<|message_model|>",
    "<|content_text|>",
    "<|content_thinking|>",
    "<|content_invoke_tool_json|>",
    "<|end_message|>",
];

/// Tokenizer-level state shared by every constrained request for one model.
pub struct ConstraintTokenizer {
    factory: Arc<ParserFactory>,
    vocab_size: usize,
    eos_token_ids: Arc<[u32]>,
}

impl fmt::Debug for ConstraintTokenizer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ConstraintTokenizer")
            .field("vocab_size", &self.vocab_size)
            .finish_non_exhaustive()
    }
}

impl ConstraintTokenizer {
    /// Intersect a reasoning budget with existing tool/JSON constraints. Plain
    /// responses use the budget as their only constraint. Existing generation
    /// paths then enforce it for target sampling, drafts, forks and rollback.
    pub fn with_reasoning_budget(
        &self,
        plan: Option<ConstraintPlan>,
        dialect: NativeOutputDialect,
        budget: ReasoningBudget,
    ) -> Result<ConstraintPlan> {
        let budget = ReasoningBudgetPlan::new(Arc::clone(&self.factory), dialect, budget)?;
        if let Some(mut plan) = plan {
            plan.budget_plan = Some(budget);
            Ok(plan)
        } else {
            let plain = "start: /(?s:.*)/";
            Ok(ConstraintPlan {
                factory: Arc::clone(&self.factory),
                grammar: TopLevelGrammar::from_lark(plain.to_owned()),
                grammar_source: Arc::from(plain),
                vocab_size: self.vocab_size,
                eos_token_ids: Arc::clone(&self.eos_token_ids),
                require_accepting_state_at_length: false,
                budget_plan: Some(budget),
                semantic: None,
            })
        }
    }

    pub fn from_tokenizer_json(
        tokenizer_json: &Value,
        eos_token_ids: &[u32],
        ordinary_special_tokens: &[&str],
    ) -> Result<Self> {
        let mut token_bytes = token_bytes_from_tokenizer_json(tokenizer_json)
            .context("build constrained-decoding token byte table")?;
        for token in ordinary_special_tokens {
            let matches = tokenizer_json["added_tokens"]
                .as_array()
                .into_iter()
                .flatten()
                .filter(|entry| {
                    entry.get("content").and_then(Value::as_str) == Some(*token)
                        && entry.get("special").and_then(Value::as_bool) == Some(true)
                })
                .collect::<Vec<_>>();
            anyhow::ensure!(
                matches.len() == 1,
                "constraint token `{token}` must resolve to exactly one special added token"
            );
            let token_id = matches[0]
                .get("id")
                .and_then(Value::as_u64)
                .and_then(|id| usize::try_from(id).ok())
                .ok_or_else(|| anyhow!("constraint token `{token}` has an invalid token id"))?;
            let bytes = token_bytes.get_mut(token_id).ok_or_else(|| {
                anyhow!("constraint token `{token}` is outside tokenizer vocabulary")
            })?;
            anyhow::ensure!(
                bytes.first() == Some(&llguidance::toktrie::TokTrie::SPECIAL_TOKEN_MARKER),
                "constraint token `{token}` is not encoded as a special token"
            );
            *bytes = token.as_bytes().to_vec();
        }
        Self::from_token_bytes(token_bytes, eos_token_ids)
    }

    pub(crate) fn from_token_bytes(
        token_bytes: Vec<Vec<u8>>,
        eos_token_ids: &[u32],
    ) -> Result<Self> {
        let eos = eos_token_ids
            .first()
            .copied()
            .ok_or_else(|| anyhow!("constrained decoding requires at least one EOS token id"))?;
        anyhow::ensure!(
            (eos as usize) < token_bytes.len(),
            "EOS token {eos} is outside tokenizer vocabulary {}",
            token_bytes.len()
        );
        let info = TokRxInfo::new(token_bytes.len() as u32, eos);
        let trie = TokTrie::from(&info, &token_bytes).with_eos_tokens(eos_token_ids);
        let tok_env: TokEnv = Arc::new(ApproximateTokEnv::new(trie));
        let mut factory = ParserFactory::new_simple(&tok_env)
            .context("initialize constrained-decoding parser factory")?;
        factory.quiet();
        Ok(Self {
            factory: Arc::new(factory),
            vocab_size: token_bytes.len(),
            eos_token_ids: Arc::from(eos_token_ids),
        })
    }

    #[cfg(any(test, feature = "test-support"))]
    pub(crate) fn byte_level() -> Result<Self> {
        let mut token_bytes = (0_u16..=255)
            .map(|byte| vec![byte as u8])
            .collect::<Vec<_>>();
        token_bytes.push(b"\xFF<eos>".to_vec());
        let eos = 256_u32;
        let info = TokRxInfo::new(token_bytes.len() as u32, eos);
        let trie = TokTrie::from(&info, &token_bytes);
        let tok_env: TokEnv = Arc::new(ApproximateTokEnv::new(trie));
        let mut factory = ParserFactory::new_simple(&tok_env)?;
        factory.quiet();
        Ok(Self {
            factory: Arc::new(factory),
            vocab_size: token_bytes.len(),
            eos_token_ids: Arc::from([eos]),
        })
    }

    /// Byte tokens plus a dialect's channel `markers` as special tokens, ids
    /// 256.. in their order, then EOS.
    #[cfg(test)]
    pub(crate) fn byte_level_with_markers(markers: &[&str]) -> Result<Self> {
        let mut token_bytes = (0_u16..=255)
            .map(|byte| vec![byte as u8])
            .collect::<Vec<_>>();
        for marker in markers {
            let mut bytes = vec![llguidance::toktrie::TokTrie::SPECIAL_TOKEN_MARKER];
            bytes.extend_from_slice(marker.as_bytes());
            token_bytes.push(bytes);
        }
        token_bytes.push(b"\xFF<eos>".to_vec());
        let eos = (token_bytes.len() - 1) as u32;
        let info = TokRxInfo::new(token_bytes.len() as u32, eos);
        let trie = TokTrie::from(&info, &token_bytes).with_eos_tokens(&[eos]);
        let tok_env: TokEnv = Arc::new(ApproximateTokEnv::new(trie));
        let mut factory = ParserFactory::new_simple(&tok_env)?;
        factory.quiet();
        Ok(Self {
            factory: Arc::new(factory),
            vocab_size: token_bytes.len(),
            eos_token_ids: Arc::from([eos]),
        })
    }

    #[cfg(test)]
    pub(crate) fn byte_level_gemma() -> Result<Self> {
        let mut token_bytes = (0_u16..=255)
            .map(|byte| vec![byte as u8])
            .collect::<Vec<_>>();
        token_bytes.push(b"<|tool_call>".to_vec());
        token_bytes.push(b"<tool_call|>".to_vec());
        token_bytes.push(GEMMA_STRING_DELIMITER.as_bytes().to_vec());
        token_bytes.push(b"<|channel>".to_vec());
        token_bytes.push(b"<channel|>".to_vec());
        token_bytes.push(b"\xFF<eos>".to_vec());
        let eos = 261_u32;
        let info = TokRxInfo::new(token_bytes.len() as u32, eos);
        let trie = TokTrie::from(&info, &token_bytes).with_eos_tokens(&[eos]);
        let tok_env: TokEnv = Arc::new(ApproximateTokEnv::new(trie));
        let mut factory = ParserFactory::new_simple(&tok_env)?;
        factory.quiet();
        Ok(Self {
            factory: Arc::new(factory),
            vocab_size: token_bytes.len(),
            eos_token_ids: Arc::from([eos]),
        })
    }

    pub fn compile_qwen_tools(
        &self,
        tools: &[ToolDefinition],
        options: &ToolConstraintOptions,
    ) -> Result<ConstraintPlan> {
        self.compile_qwen_tools_with_output(tools, options, None)
    }

    pub fn compile_qwen_tools_with_output(
        &self,
        tools: &[ToolDefinition],
        options: &ToolConstraintOptions,
        output_schema: Option<&Value>,
    ) -> Result<ConstraintPlan> {
        self.compile_qwen_dialect_tools(ToolDialect::Qwen35, tools, options, output_schema)
    }

    /// The Qwen XML call grammar for `dialect` (Qwen3.x or Qwen4).
    pub fn compile_qwen_dialect_tools(
        &self,
        dialect: ToolDialect,
        tools: &[ToolDefinition],
        options: &ToolConstraintOptions,
        output_schema: Option<&Value>,
    ) -> Result<ConstraintPlan> {
        validate_tool_schemas(tools)?;
        if let Some(schema) = output_schema {
            validate_constraint_output_schema(schema)?;
        }
        let grammar_source = build_qwen_tool_grammar(tools, options, output_schema, dialect)?;
        let grammar = TopLevelGrammar::from_lark(grammar_source.clone());
        let matcher = Matcher::new(self.factory.create_parser(grammar.clone()));
        if matcher.is_error() {
            bail!(
                "compile constrained tool grammar: {}",
                matcher
                    .get_error()
                    .unwrap_or_else(|| "unknown parser error".to_string())
            );
        }
        Ok(ConstraintPlan {
            factory: Arc::clone(&self.factory),
            grammar,
            grammar_source: Arc::from(grammar_source),
            vocab_size: self.vocab_size,
            eos_token_ids: Arc::clone(&self.eos_token_ids),
            require_accepting_state_at_length: requires_accepting_state_at_length(options),
            budget_plan: None,
            semantic: None,
        })
        .and_then(|plan| plan.guard_tool_schemas(dialect, tools, output_schema, None))
    }

    pub fn compile_gemma_tools(
        &self,
        tools: &[ToolDefinition],
        options: &ToolConstraintOptions,
    ) -> Result<ConstraintPlan> {
        self.compile_gemma_tools_with_output(tools, options, None)
    }

    pub fn compile_gemma_tools_with_output(
        &self,
        tools: &[ToolDefinition],
        options: &ToolConstraintOptions,
        output_schema: Option<&Value>,
    ) -> Result<ConstraintPlan> {
        validate_gemma_model_tool_schemas(tools)?;
        if let Some(schema) = output_schema {
            validate_constraint_output_schema(schema)?;
        }
        let grammar_source = build_gemma_tool_grammar(tools, options, output_schema)?;
        let grammar = TopLevelGrammar::from_lark(grammar_source.clone());
        let matcher = Matcher::new(self.factory.create_parser(grammar.clone()));
        if matcher.is_error() {
            bail!(
                "compile constrained Gemma tool grammar: {}",
                matcher
                    .get_error()
                    .unwrap_or_else(|| "unknown parser error".to_string())
            );
        }
        Ok(ConstraintPlan {
            factory: Arc::clone(&self.factory),
            grammar,
            grammar_source: Arc::from(grammar_source),
            vocab_size: self.vocab_size,
            eos_token_ids: Arc::clone(&self.eos_token_ids),
            require_accepting_state_at_length: requires_accepting_state_at_length(options),
            budget_plan: None,
            semantic: None,
        })
        .and_then(|plan| plan.guard_tool_schemas(ToolDialect::Gemma, tools, output_schema, None))
    }

    pub fn compile_glm_tools(
        &self,
        tools: &[ToolDefinition],
        options: &ToolConstraintOptions,
    ) -> Result<ConstraintPlan> {
        self.compile_glm_tools_with_output(tools, options, None)
    }

    pub fn compile_glm_tools_with_output(
        &self,
        tools: &[ToolDefinition],
        options: &ToolConstraintOptions,
        output_schema: Option<&Value>,
    ) -> Result<ConstraintPlan> {
        validate_tool_schemas(tools)?;
        if let Some(schema) = output_schema {
            validate_constraint_output_schema(schema)?;
        }
        let grammar_source = build_glm_tool_grammar(tools, options, output_schema)?;
        let grammar = TopLevelGrammar::from_lark(grammar_source.clone());
        let matcher = Matcher::new(self.factory.create_parser(grammar.clone()));
        if matcher.is_error() {
            bail!(
                "compile constrained GLM tool grammar: {}",
                matcher
                    .get_error()
                    .unwrap_or_else(|| "unknown parser error".to_string())
            );
        }
        Ok(ConstraintPlan {
            factory: Arc::clone(&self.factory),
            grammar,
            grammar_source: Arc::from(grammar_source),
            vocab_size: self.vocab_size,
            eos_token_ids: Arc::clone(&self.eos_token_ids),
            require_accepting_state_at_length: requires_accepting_state_at_length(options),
            budget_plan: None,
            semantic: None,
        })
        .and_then(|plan| plan.guard_tool_schemas(ToolDialect::Glm, tools, output_schema, None))
    }

    pub fn compile_llama_tools(
        &self,
        tools: &[ToolDefinition],
        options: &ToolConstraintOptions,
    ) -> Result<ConstraintPlan> {
        self.compile_llama_tools_with_output(tools, options, None)
    }

    pub fn compile_llama_tools_with_output(
        &self,
        tools: &[ToolDefinition],
        options: &ToolConstraintOptions,
        output_schema: Option<&Value>,
    ) -> Result<ConstraintPlan> {
        validate_tool_schemas(tools)?;
        if let Some(schema) = output_schema {
            validate_constraint_output_schema(schema)?;
        }
        let grammar_source = build_llama_tool_grammar(tools, options, output_schema)?;
        let grammar = TopLevelGrammar::from_lark(grammar_source.clone());
        let matcher = Matcher::new(self.factory.create_parser(grammar.clone()));
        if matcher.is_error() {
            bail!(
                "compile constrained Llama tool grammar: {}",
                matcher
                    .get_error()
                    .unwrap_or_else(|| "unknown parser error".to_string())
            );
        }
        Ok(ConstraintPlan {
            factory: Arc::clone(&self.factory),
            grammar,
            grammar_source: Arc::from(grammar_source),
            vocab_size: self.vocab_size,
            eos_token_ids: Arc::clone(&self.eos_token_ids),
            require_accepting_state_at_length: requires_accepting_state_at_length(options),
            budget_plan: None,
            semantic: None,
        })
        .and_then(|plan| plan.guard_tool_schemas(ToolDialect::Llama, tools, output_schema, None))
    }

    pub fn compile_inkling_tools(
        &self,
        tools: &[ToolDefinition],
        options: &ToolConstraintOptions,
    ) -> Result<ConstraintPlan> {
        self.compile_inkling_tools_with_output(tools, options, None)
    }

    pub fn compile_inkling_tools_with_output(
        &self,
        tools: &[ToolDefinition],
        options: &ToolConstraintOptions,
        output_schema: Option<&Value>,
    ) -> Result<ConstraintPlan> {
        validate_tool_schemas(tools)?;
        if let Some(schema) = output_schema {
            validate_constraint_output_schema(schema)?;
        }
        let grammar_source = build_inkling_tool_grammar(tools, options, output_schema)?;
        let grammar = TopLevelGrammar::from_lark(grammar_source.clone());
        let matcher = Matcher::new(self.factory.create_parser(grammar.clone()));
        if matcher.is_error() {
            bail!(
                "compile constrained Inkling2 tool grammar: {}",
                matcher
                    .get_error()
                    .unwrap_or_else(|| "unknown parser error".to_string())
            );
        }
        Ok(ConstraintPlan {
            factory: Arc::clone(&self.factory),
            grammar,
            grammar_source: Arc::from(grammar_source),
            vocab_size: self.vocab_size,
            eos_token_ids: Arc::clone(&self.eos_token_ids),
            require_accepting_state_at_length: requires_accepting_state_at_length(options),
            budget_plan: None,
            semantic: None,
        })
        .and_then(|plan| {
            plan.guard_tool_schemas(
                ToolDialect::Inkling2,
                tools,
                output_schema,
                Some(NativeOutputDecoderConfig {
                    dialect: NativeOutputDialect::Inkling2,
                    reasoning_enabled: false,
                }),
            )
        })
    }

    /// Muse Glimmer's calls, or an answer in its own message, as the turn's
    /// messages after `<|start|>assistant`.
    pub fn compile_muse_glimmer_tools(
        &self,
        tools: &[ToolDefinition],
        options: &ToolConstraintOptions,
        output_schema: Option<&Value>,
    ) -> Result<ConstraintPlan> {
        validate_tool_schemas(tools)?;
        if let Some(schema) = output_schema {
            validate_constraint_output_schema(schema)?;
        }
        let grammar_source = build_muse_glimmer_tool_grammar(tools, options, output_schema, false)?;
        let grammar = TopLevelGrammar::from_lark(grammar_source.clone());
        let matcher = Matcher::new(self.factory.create_parser(grammar.clone()));
        if matcher.is_error() {
            bail!(
                "compile constrained Muse Glimmer tool grammar: {}",
                matcher
                    .get_error()
                    .unwrap_or_else(|| "unknown parser error".to_string())
            );
        }
        ConstraintPlan {
            factory: Arc::clone(&self.factory),
            grammar,
            grammar_source: Arc::from(grammar_source),
            vocab_size: self.vocab_size,
            eos_token_ids: Arc::clone(&self.eos_token_ids),
            require_accepting_state_at_length: requires_accepting_state_at_length(options),
            budget_plan: None,
            semantic: None,
        }
        .guard_tool_schemas(
            ToolDialect::MuseGlimmer,
            tools,
            output_schema,
            Some(NativeOutputDecoderConfig {
                dialect: NativeOutputDialect::MuseGlimmer,
                reasoning_enabled: false,
            }),
        )
    }

    pub fn compile_minicpm5_tools(
        &self,
        tools: &[ToolDefinition],
        options: &ToolConstraintOptions,
    ) -> Result<ConstraintPlan> {
        self.compile_minicpm5_tools_with_output(tools, options, None)
    }

    pub fn compile_minicpm5_tools_with_output(
        &self,
        tools: &[ToolDefinition],
        options: &ToolConstraintOptions,
        output_schema: Option<&Value>,
    ) -> Result<ConstraintPlan> {
        validate_tool_schemas(tools)?;
        if let Some(schema) = output_schema {
            validate_constraint_output_schema(schema)?;
        }
        let grammar_source = build_minicpm5_tool_grammar(tools, options, output_schema)?;
        let grammar = TopLevelGrammar::from_lark(grammar_source.clone());
        let matcher = Matcher::new(self.factory.create_parser(grammar.clone()));
        if matcher.is_error() {
            bail!(
                "compile constrained MiniCPM5 tool grammar: {}",
                matcher
                    .get_error()
                    .unwrap_or_else(|| "unknown parser error".to_string())
            );
        }
        Ok(ConstraintPlan {
            factory: Arc::clone(&self.factory),
            grammar,
            grammar_source: Arc::from(grammar_source),
            vocab_size: self.vocab_size,
            eos_token_ids: Arc::clone(&self.eos_token_ids),
            require_accepting_state_at_length: requires_accepting_state_at_length(options),
            budget_plan: None,
            semantic: None,
        })
        .and_then(|plan| plan.guard_tool_schemas(ToolDialect::MiniCpm5, tools, output_schema, None))
    }

    /// Compile a standalone JSON output constraint for Responses structured
    /// output. Native lowering is optional; the complete semantic validator
    /// remains attached to the generation plan.
    pub fn compile_json_output(&self, schema: &Value) -> Result<ConstraintPlan> {
        let validator = crate::core::json_schema::validator(schema)?;
        let projected = decoding_json_schema(schema)?;
        let grammar = TopLevelGrammar::from_json_schema(projected.clone());
        let matcher = Matcher::new(self.factory.create_parser(grammar.clone()));
        if matcher.is_error() {
            bail!(
                "compile constrained JSON output: {}",
                matcher
                    .get_error()
                    .unwrap_or_else(|| "unknown parser error".into())
            );
        }
        Ok(ConstraintPlan {
            factory: Arc::clone(&self.factory),
            grammar,
            grammar_source: Arc::from(serde_json::to_string(&projected)?),
            vocab_size: self.vocab_size,
            eos_token_ids: Arc::clone(&self.eos_token_ids),
            require_accepting_state_at_length: false,
            budget_plan: None,
            semantic: None,
        }
        .with_json_schema_validator(validator, None))
    }

    /// Compile one grammar whose native reasoning section remains
    /// unconstrained while the final direct output must match `schema`.
    ///
    /// Tagged dialects begin generation inside the reasoning channel and must
    /// emit `</think>` before the final answer. Gemma opens an explicit thought
    /// channel and may skip it, so its reasoning prefix is optional.
    pub fn compile_json_output_with_reasoning(
        &self,
        schema: &Value,
        reasoning_dialect: NativeOutputDialect,
    ) -> Result<ConstraintPlan> {
        validate_constraint_output_schema(schema)?;
        let mut grammar_source = build_json_output_grammar(schema)?;
        if reasoning_dialect == NativeOutputDialect::MuseGlimmer {
            // Its answer is a message of its own, with a header.
            grammar_source =
                grammar_source.replacen("start: ", "start: \" to=user\" <|message|> ", 1);
        }
        Ok(self
            .compile_reasoning_wrapped_lark(grammar_source, reasoning_dialect, false)?
            .with_json_schema_validator(
                crate::core::json_schema::validator(schema)?,
                Some(NativeOutputDecoderConfig {
                    dialect: reasoning_dialect,
                    reasoning_enabled: true,
                }),
            ))
    }

    /// Compile the `tool_choice=auto` grammar used when a request enables
    /// native reasoning, client tools, and a structured final answer together.
    pub fn compile_tools_with_output_and_reasoning(
        &self,
        tool_dialect: ToolDialect,
        reasoning_dialect: NativeOutputDialect,
        tools: &[ToolDefinition],
        options: &ToolConstraintOptions,
        output_schema: Option<&Value>,
    ) -> Result<ConstraintPlan> {
        validate_tool_schemas(tools)?;
        if let Some(schema) = output_schema {
            validate_constraint_output_schema(schema)?;
        }
        let grammar_source = match tool_dialect {
            ToolDialect::Qwen35 | ToolDialect::Qwen4 | ToolDialect::MiniCpmV46 => {
                build_qwen_tool_grammar(tools, options, output_schema, tool_dialect)?
            }
            ToolDialect::Gemma => build_gemma_tool_grammar(tools, options, output_schema)?,
            ToolDialect::Glm => build_glm_tool_grammar(tools, options, output_schema)?,
            ToolDialect::Llama => build_llama_tool_grammar(tools, options, output_schema)?,
            ToolDialect::Inkling2 => build_inkling_tool_grammar(tools, options, output_schema)?,
            ToolDialect::MuseGlimmer => {
                build_muse_glimmer_tool_grammar(tools, options, output_schema, true)?
            }
            ToolDialect::MiniCpm5 => build_minicpm5_tool_grammar(tools, options, output_schema)?,
        };
        self.compile_reasoning_wrapped_lark(
            grammar_source,
            reasoning_dialect,
            requires_accepting_state_at_length(options),
        )?
        .guard_tool_schemas(
            tool_dialect,
            tools,
            output_schema,
            Some(NativeOutputDecoderConfig {
                dialect: reasoning_dialect,
                reasoning_enabled: true,
            }),
        )
    }

    fn compile_reasoning_wrapped_lark(
        &self,
        grammar_source: String,
        reasoning_dialect: NativeOutputDialect,
        require_accepting_state_at_length: bool,
    ) -> Result<ConstraintPlan> {
        let grammar_source = wrap_with_native_reasoning(grammar_source, reasoning_dialect)?;
        let grammar = TopLevelGrammar::from_lark(grammar_source.clone());
        let matcher = Matcher::new(self.factory.create_parser(grammar.clone()));
        if matcher.is_error() {
            bail!(
                "compile reasoning-aware output grammar: {}",
                matcher
                    .get_error()
                    .unwrap_or_else(|| "unknown parser error".to_string())
            );
        }
        Ok(ConstraintPlan {
            factory: Arc::clone(&self.factory),
            grammar,
            grammar_source: Arc::from(grammar_source),
            vocab_size: self.vocab_size,
            eos_token_ids: Arc::clone(&self.eos_token_ids),
            require_accepting_state_at_length,
            budget_plan: None,
            semantic: None,
        })
    }
}

/// Immutable grammar plan carried by a generation request.
#[derive(Clone)]
pub struct ConstraintPlan {
    factory: Arc<ParserFactory>,
    grammar: TopLevelGrammar,
    grammar_source: Arc<str>,
    vocab_size: usize,
    eos_token_ids: Arc<[u32]>,
    require_accepting_state_at_length: bool,
    budget_plan: Option<Arc<ReasoningBudgetPlan>>,
    semantic: Option<Arc<SemanticContract>>,
}

impl fmt::Debug for ConstraintPlan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ConstraintPlan")
            .field("vocab_size", &self.vocab_size)
            .field("grammar_bytes", &self.grammar_source.len())
            .finish_non_exhaustive()
    }
}

impl ConstraintPlan {
    /// Let a caller's output decoder handle an unfinished result at the token limit.
    pub fn allow_length_truncation(mut self) -> Self {
        self.require_accepting_state_at_length = false;
        self
    }

    fn guard_tool_schemas(
        self,
        dialect: ToolDialect,
        definitions: &[ToolDefinition],
        output: Option<&Value>,
        native: Option<NativeOutputDecoderConfig>,
    ) -> Result<Self> {
        if crate::core::tool_calling::tool_schemas_need_envelope(definitions) || output.is_some() {
            self.with_tool_schema_validator(dialect, definitions, output, native)
        } else {
            Ok(self)
        }
    }

    pub fn with_json_schema_validator(
        mut self,
        validator: SchemaValidator,
        native: Option<NativeOutputDecoderConfig>,
    ) -> Self {
        self.semantic = Some(Arc::new(SemanticContract::json(validator, native)));
        self
    }

    pub fn with_tool_schema_validator(
        mut self,
        dialect: ToolDialect,
        definitions: &[ToolDefinition],
        output: Option<&Value>,
        native: Option<NativeOutputDecoderConfig>,
    ) -> Result<Self> {
        let output = output
            .map(|schema| {
                Ok::<_, anyhow::Error>((
                    schema.clone(),
                    crate::core::json_schema::validator(schema)?,
                ))
            })
            .transpose()?;
        self.semantic = Some(Arc::new(SemanticContract::tools(
            dialect,
            definitions.to_vec(),
            output,
            native,
        )));
        Ok(self)
    }

    pub fn start_session(&self) -> Result<ConstraintSession> {
        let matcher = Matcher::new(self.factory.create_parser(self.grammar.clone()));
        if matcher.is_error() {
            bail!(
                "start constrained-decoding matcher: {}",
                matcher
                    .get_error()
                    .unwrap_or_else(|| "unknown parser error".to_string())
            );
        }
        Ok(ConstraintSession {
            matcher,
            budget_matcher: self
                .budget_plan
                .as_ref()
                .map(|plan| plan.start_session())
                .transpose()?,
            vocab_size: self.vocab_size,
            committed_tokens: 0,
            semantic: self
                .semantic
                .as_ref()
                .map(|contract| SemanticState::new(Arc::clone(contract))),
            eos_token_ids: Arc::clone(&self.eos_token_ids),
            require_accepting_state_at_length: self.require_accepting_state_at_length,
        })
    }

    #[cfg(test)]
    fn grammar_source(&self) -> &str {
        &self.grammar_source
    }
}

/// Mutable grammar state owned by one generation request.
pub struct ConstraintSession {
    matcher: Matcher,
    budget_matcher: Option<ReasoningBudgetSession>,
    vocab_size: usize,
    committed_tokens: usize,
    semantic: Option<SemanticState>,
    eos_token_ids: Arc<[u32]>,
    require_accepting_state_at_length: bool,
}

impl Clone for ConstraintSession {
    fn clone(&self) -> Self {
        Self {
            matcher: self.matcher.deep_clone(),
            budget_matcher: self.budget_matcher.clone(),
            vocab_size: self.vocab_size,
            committed_tokens: self.committed_tokens,
            semantic: self.semantic.clone(),
            eos_token_ids: Arc::clone(&self.eos_token_ids),
            require_accepting_state_at_length: self.require_accepting_state_at_length,
        }
    }
}

impl fmt::Debug for ConstraintSession {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ConstraintSession")
            .field("vocab_size", &self.vocab_size)
            .field("committed_tokens", &self.committed_tokens)
            .field("stopped", &self.matcher.is_stopped())
            .finish()
    }
}

impl ConstraintSession {
    pub fn fork(&self) -> Self {
        self.clone()
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub fn eos_token_ids(&self) -> &[u32] {
        &self.eos_token_ids
    }

    pub fn requires_accepting_state_at_length(&self) -> bool {
        self.require_accepting_state_at_length
    }

    pub fn compute_mask(&mut self) -> Result<SimpleVob> {
        let mut mask = self
            .matcher
            .compute_mask_or_eos()
            .context("compute constrained token mask")?;
        if let Some(budget) = &mut self.budget_matcher {
            mask.and(
                &budget
                    .compute_mask()
                    .context("compute reasoning budget mask")?,
            );
        }
        if let Some(semantic) = &self.semantic {
            let env = self.matcher.tok_env()?;
            let trie = env.tok_trie();
            let semantic = semantic.prepared();
            let mut rejected = Vec::new();
            mask.iter_set_entries(|token| {
                let bytes = trie.token(token as u32);
                let bytes = bytes.strip_prefix(&[0xFF]).unwrap_or(bytes);
                if semantic.rejects(bytes, self.eos_token_ids.contains(&(token as u32))) {
                    rejected.push(token);
                }
            });
            for token in rejected {
                mask.set(token, false);
            }
        }
        anyhow::ensure!(
            mask.num_set() > 0,
            "constrained decoding reached a state with no valid next token"
        );
        Ok(mask)
    }

    /// Whether [`Self::compute_mask`] allows `token`, without building the
    /// mask where the grammar can answer for one token: a window checks the
    /// few tokens its rows may take and builds a mask only for a row one of
    /// them is refused at. An end token the output may stop at takes the mask.
    pub fn allows(&mut self, token: u32) -> Result<bool> {
        if (token as usize) >= self.vocab_size {
            return Ok(false);
        }
        if self.eos_token_ids.contains(&token) {
            // A stopped grammar answers end tokens by its mask alone.
            let open = self.matcher.is_stopped() || self.validates(token)?;
            return Ok(open && self.compute_mask()?.is_allowed(token));
        }
        if let Some(semantic) = &self.semantic {
            let env = self.matcher.tok_env()?;
            let bytes = env.tok_trie().token(token);
            let bytes = bytes.strip_prefix(&[0xFF]).unwrap_or(bytes);
            if semantic.rejects(bytes, false) {
                return Ok(false);
            }
        }
        if let Some(budget) = &mut self.budget_matcher {
            if !budget
                .allows(token)
                .context("check one token against the reasoning budget")?
            {
                return Ok(false);
            }
        }
        self.validates(token)
    }

    /// Whether the output grammar itself can take `token` next.
    fn validates(&mut self, token: u32) -> Result<bool> {
        Ok(self
            .matcher
            .validate_tokens(&[token])
            .context("validate one constrained token")?
            == 1)
    }

    /// Compute target masks for positions conditioned on a speculative draft
    /// prefix. An invalid draft token is never advanced; later masks remain at
    /// the mismatch state because those target positions cannot be committed.
    pub fn speculative_masks(&self, draft_tokens: &[u32]) -> Result<Vec<SimpleVob>> {
        let mut scratch = self.fork();
        let mut masks = Vec::with_capacity(draft_tokens.len() + 1);
        let mut mismatched = false;
        for token in draft_tokens {
            let mask = scratch.compute_mask()?;
            let allowed = mask.is_allowed(*token);
            masks.push(mask);
            if !mismatched && allowed {
                scratch.commit_token(*token)?;
            } else {
                mismatched = true;
            }
        }
        masks.push(scratch.compute_mask()?);
        Ok(masks)
    }

    pub fn commit_token(&mut self, token: u32) -> Result<()> {
        anyhow::ensure!(
            (token as usize) < self.vocab_size,
            "constraint token {token} is outside vocabulary {}",
            self.vocab_size
        );
        if self.eos_token_ids.contains(&token) {
            anyhow::ensure!(
                self.is_accepting()?,
                "cannot commit EOS token {token} before constrained output is complete"
            );
            return Ok(());
        }
        let token_bytes = if let Some(semantic) = &self.semantic {
            let env = self.matcher.tok_env()?;
            let bytes = env.tok_trie().token(token);
            let bytes = bytes.strip_prefix(&[0xFF]).unwrap_or(bytes).to_vec();
            anyhow::ensure!(
                !semantic.rejects(&bytes, false),
                "token would complete an output that violates its JSON Schema"
            );
            Some(bytes)
        } else {
            None
        };
        self.matcher
            .consume_token(token)
            .with_context(|| format!("commit constrained token {token}"))?;
        if let Some(budget) = &mut self.budget_matcher {
            budget
                .commit_token(token)
                .context("commit reasoning budget token")?;
        }
        if let (Some(semantic), Some(bytes)) = (&mut self.semantic, token_bytes) {
            semantic.push(&bytes);
        }
        self.committed_tokens = self.committed_tokens.saturating_add(1);
        Ok(())
    }

    pub fn is_accepting(&mut self) -> Result<bool> {
        if self
            .semantic
            .as_ref()
            .is_some_and(|semantic| !semantic.accepting())
        {
            return Ok(false);
        }
        if let Some(budget) = &mut self.budget_matcher {
            if !budget
                .is_accepting()
                .context("query reasoning budget accepting state")?
            {
                return Ok(false);
            }
        }
        self.matcher
            .is_accepting()
            .context("query constrained-decoding accepting state")
    }

    pub fn validate_tokens(&self, tokens: &[u32]) -> Result<usize> {
        let mut scratch = self.fork();
        for (index, token) in tokens.iter().copied().enumerate() {
            let mask = scratch.compute_mask()?;
            if !mask.is_allowed(token) {
                return Ok(index);
            }
            scratch
                .commit_token(token)
                .context("validate speculative token against constraint")?;
            if scratch.eos_token_ids.contains(&token) {
                return Ok(index + 1);
            }
        }
        Ok(tokens.len())
    }

    /// Keep a speculative resolution constraint-safe before it enters a pending queue.
    /// Draft tokens are masked individually, so only the final target correction or bonus
    /// may be invalid when an earlier token completes the grammar.
    pub fn truncate_invalid_speculative_bonus(&self, tokens: &mut Vec<u32>) -> Result<()> {
        if tokens.is_empty() {
            return Ok(());
        }
        let valid_prefix = self.validate_tokens(tokens)?;
        anyhow::ensure!(
            valid_prefix >= tokens.len().saturating_sub(1),
            "speculative resolution violates the decoding constraint before its final token"
        );
        tokens.truncate(valid_prefix);
        anyhow::ensure!(
            !tokens.is_empty(),
            "speculative resolution contains no constraint-valid token"
        );
        Ok(())
    }

    /// [`Self::truncate_invalid_speculative_bonus`] for a window whose
    /// `masks` ([`Self::speculative_masks`] of its draft) shaped the verified
    /// logits: `tokens` (the accepted draft prefix and the target's token
    /// after it) are checked against the mask of their position, without
    /// walking the grammar again.
    pub fn truncate_invalid_speculative_bonus_with_masks(
        masks: &[SimpleVob],
        tokens: &mut Vec<u32>,
    ) -> Result<()> {
        if tokens.is_empty() {
            return Ok(());
        }
        let valid_prefix = speculative_valid_prefix(masks, tokens);
        anyhow::ensure!(
            valid_prefix >= tokens.len().saturating_sub(1),
            "speculative resolution violates the decoding constraint before its final token"
        );
        tokens.truncate(valid_prefix);
        anyhow::ensure!(
            !tokens.is_empty(),
            "speculative resolution contains no constraint-valid token"
        );
        Ok(())
    }

    pub fn commit_tokens(&mut self, tokens: &[u32]) -> Result<()> {
        for token in tokens {
            self.commit_token(*token)
                .context("commit constrained token sequence")?;
        }
        Ok(())
    }

    pub fn rollback(&mut self, tokens: usize) -> Result<()> {
        anyhow::ensure!(
            tokens <= self.committed_tokens,
            "cannot roll constraint back by {tokens} after {} committed tokens",
            self.committed_tokens
        );
        self.matcher
            .rollback(tokens)
            .context("roll back constrained-decoding matcher")?;
        if let Some(budget) = &mut self.budget_matcher {
            budget
                .rollback(tokens)
                .context("roll back reasoning budget")?;
        }
        if let Some(semantic) = &mut self.semantic {
            semantic.rollback(tokens);
        }
        self.committed_tokens -= tokens;
        Ok(())
    }
}

/// Number of leading `tokens` allowed by the mask of their position (a
/// token past the masks is not allowed).
pub fn speculative_valid_prefix(masks: &[SimpleVob], tokens: &[u32]) -> usize {
    tokens
        .iter()
        .zip(masks)
        .take_while(|(token, mask)| mask.is_allowed(**token))
        .count()
}

/// Apply a request-local token mask to one vocabulary logit vector.
pub fn apply_token_mask(logits: &Array, mask: &SimpleVob) -> Result<Array> {
    let shape = logits.shape();
    anyhow::ensure!(
        shape.as_slice().len() == 1,
        "constraint logits must be 1-D [vocab], got {:?}",
        shape.as_slice()
    );
    let vocab = shape.as_slice()[0] as usize;
    anyhow::ensure!(
        mask.len() <= vocab,
        "constraint mask vocabulary {} exceeds logits vocabulary {vocab}",
        mask.len()
    );
    let mut additive = vec![f32::NEG_INFINITY; vocab];
    for (token, value) in additive.iter_mut().enumerate().take(mask.len()) {
        if mask.is_allowed(token as u32) {
            *value = 0.0;
        }
    }
    let additive: Array = (&additive[..], &[vocab as i32][..]).try_into()?;
    let additive = mlx::ops::cast::astype(&additive, logits.dtype())?;
    mlx::ops::binary::add(logits, &additive).map_err(anyhow::Error::from)
}

/// Apply independent token masks to a compact `[B, vocab]` logit batch.
pub fn apply_batch_token_masks(logits: &Array, masks: &[Option<SimpleVob>]) -> Result<Array> {
    let shape = logits.shape();
    anyhow::ensure!(
        shape.as_slice().len() == 2,
        "constraint batch logits must be 2-D [B, vocab], got {:?}",
        shape.as_slice()
    );
    let batch = shape.as_slice()[0] as usize;
    let vocab = shape.as_slice()[1] as usize;
    anyhow::ensure!(
        masks.len() == batch,
        "constraint mask count {} does not match batch {batch}",
        masks.len()
    );
    if masks.iter().all(Option::is_none) {
        return Ok(logits.clone());
    }
    let mut additive = vec![0.0_f32; batch * vocab];
    for (row, mask) in masks.iter().enumerate() {
        let Some(mask) = mask else {
            continue;
        };
        anyhow::ensure!(
            mask.len() <= vocab,
            "row {row} constraint mask vocabulary {} exceeds logits vocabulary {vocab}",
            mask.len()
        );
        for token in 0..mask.len() {
            if !mask.is_allowed(token as u32) {
                additive[row * vocab + token] = f32::NEG_INFINITY;
            }
        }
        for token in mask.len()..vocab {
            additive[row * vocab + token] = f32::NEG_INFINITY;
        }
    }
    let additive: Array = (&additive[..], &[batch as i32, vocab as i32][..]).try_into()?;
    let additive = mlx::ops::cast::astype(&additive, logits.dtype())?;
    mlx::ops::binary::add(logits, &additive).map_err(anyhow::Error::from)
}

/// Apply per-row, per-position speculative target masks to `[B, S, vocab]`.
pub fn apply_speculative_token_masks(
    logits: &Array,
    masks: &[Option<Vec<SimpleVob>>],
) -> Result<Array> {
    let shape = logits.shape();
    anyhow::ensure!(
        shape.as_slice().len() == 3,
        "speculative logits must be 3-D [B, S, vocab], got {:?}",
        shape.as_slice()
    );
    let batch = shape.as_slice()[0] as usize;
    let steps = shape.as_slice()[1] as usize;
    let vocab = shape.as_slice()[2] as usize;
    anyhow::ensure!(masks.len() == batch, "speculative mask batch mismatch");
    if masks.iter().all(Option::is_none) {
        return Ok(logits.clone());
    }
    // The disallowed entries alone, as indices into the flattened logits:
    // a mask shorter than the vocabulary disallows the tail. Their logits
    // become -inf (as adding -inf would make them); every other logit is
    // untouched. A grammar's masks disallow a few hundred tokens of a
    // vocabulary of hundreds of thousands, so this is far cheaper than a
    // dense additive mask over every row and step.
    let mut disallowed: Vec<u32> = Vec::new();
    for (row, row_masks) in masks.iter().enumerate() {
        let Some(row_masks) = row_masks else {
            continue;
        };
        anyhow::ensure!(
            row_masks.len() <= steps,
            "row {row} has {} speculative masks for {steps} steps",
            row_masks.len()
        );
        for (step, mask) in row_masks.iter().enumerate() {
            anyhow::ensure!(
                mask.len() <= vocab,
                "row {row} step {step} constraint mask vocabulary {} exceeds logits vocabulary {vocab}",
                mask.len()
            );
            let base = u32::try_from((row * steps + step) * vocab)?;
            mask.iter_unset_entries(|token| disallowed.push(base + token as u32));
            disallowed.extend((mask.len()..vocab).map(|token| base + token as u32));
        }
    }
    if disallowed.is_empty() {
        return Ok(logits.clone());
    }
    let flat = mlx::ops::shape::reshape(logits, &[-1][..])?;
    let indices: Array = (&disallowed[..], &[disallowed.len() as i32][..]).try_into()?;
    let values = vec![f32::NEG_INFINITY; disallowed.len()];
    let values: Array = (&values[..], &[disallowed.len() as i32][..]).try_into()?;
    let values = mlx::ops::cast::astype(&values, logits.dtype())?;
    let masked = mlx::ops::indexing::put_along_axis(&flat, &indices, &values, 0)?;
    mlx::ops::shape::reshape(&masked, shape.as_slice()).map_err(anyhow::Error::from)
}

/// Apply prefix-conditioned masks for one block-diffusion canvas.
///
/// Unlike speculative masks, every position is present and belongs to one
/// request. The caller must derive the masks sequentially from a fork of the
/// committed grammar state; this function only transfers that legal path to
/// the device-resident `[1, L, vocab]` logits.
pub fn apply_diffusion_token_masks(logits: &Array, masks: &[SimpleVob]) -> Result<Array> {
    let shape = logits.shape();
    anyhow::ensure!(
        shape.as_slice().len() == 3 && shape.as_slice()[0] == 1,
        "diffusion constraint logits must be [1, L, vocab], got {:?}",
        shape.as_slice()
    );
    let steps = shape.as_slice()[1] as usize;
    let vocab = shape.as_slice()[2] as usize;
    anyhow::ensure!(
        masks.len() == steps,
        "diffusion constraint mask count {} does not match canvas length {steps}",
        masks.len()
    );
    let mut additive = vec![f32::NEG_INFINITY; steps * vocab];
    for (step, mask) in masks.iter().enumerate() {
        anyhow::ensure!(
            mask.len() <= vocab,
            "diffusion step {step} mask vocabulary {} exceeds logits vocabulary {vocab}",
            mask.len()
        );
        for token in 0..mask.len() {
            if mask.is_allowed(token as u32) {
                additive[step * vocab + token] = 0.0;
            }
        }
    }
    let additive: Array = (&additive[..], &[1_i32, steps as i32, vocab as i32][..]).try_into()?;
    let additive = mlx::ops::cast::astype(&additive, logits.dtype())?;
    mlx::ops::binary::add(logits, &additive).map_err(anyhow::Error::from)
}

/// Validate complete semantics, then optionally lower document-local definitions
/// and reducible intersections to the faster native grammar representation.
pub fn normalize_json_schema(schema: &Value) -> Result<Value> {
    crate::core::json_schema::validator(schema)?;
    if let Ok(normalized) =
        crate::core::json_schema::normalize(schema, MAX_SCHEMA_DEPTH, MAX_SCHEMA_NODES)
    {
        if validate_schema_node(&normalized, 0, &mut 0).is_ok() {
            return Ok(normalized);
        }
    }
    Ok(schema.clone())
}

pub(crate) fn native_tool_schema_supported(schema: &Value) -> bool {
    let Ok(normalized) =
        crate::core::json_schema::normalize(schema, MAX_SCHEMA_DEPTH, MAX_SCHEMA_NODES)
    else {
        return false;
    };
    normalized.get("type").and_then(Value::as_str) == Some("object")
        && normalized
            .get("properties")
            .and_then(Value::as_object)
            .is_some_and(|properties| properties.len() <= MAX_TOP_LEVEL_PARAMETERS)
        && validate_schema_node(&normalized, 0, &mut 0).is_ok()
}

pub fn normalize_tool_schemas(tools: &[ToolDefinition]) -> Result<Vec<ToolDefinition>> {
    normalize_tool_schemas_with_limits(tools, MAX_SCHEMA_DEPTH, MAX_SCHEMA_NODES)
}

fn normalize_tool_schemas_with_limits(
    tools: &[ToolDefinition],
    max_depth: usize,
    max_nodes: usize,
) -> Result<Vec<ToolDefinition>> {
    tools
        .iter()
        .map(|tool| {
            let mut tool = tool.clone();
            crate::core::json_schema::validator(&tool.parameters)
                .with_context(|| format!("invalid schema for tool `{}`", tool.name))?;
            if let Ok(normalized) =
                crate::core::json_schema::normalize(&tool.parameters, max_depth, max_nodes)
            {
                if validate_schema_node_with_limits(&normalized, 0, &mut 0, max_depth, max_nodes)
                    .is_ok()
                {
                    tool.parameters = normalized;
                }
            }
            Ok(tool)
        })
        .collect()
}

pub fn validate_tool_schemas(tools: &[ToolDefinition]) -> Result<()> {
    validate_tool_schemas_with_limits(tools, MAX_SCHEMA_DEPTH, MAX_SCHEMA_NODES)
}

/// Validate the deterministic Gemma-facing projection of tool schemas.
///
/// Callers must validate the original client schemas first. The projection
/// replaces open objects with arrays of key/value entries, which adds bounded
/// implementation-only nodes and depth without widening the public schema
/// contract.
pub(crate) fn validate_gemma_model_tool_schemas(tools: &[ToolDefinition]) -> Result<()> {
    validate_tool_schemas_with_limits(
        tools,
        MAX_SCHEMA_DEPTH.saturating_mul(3).saturating_add(2),
        MAX_SCHEMA_NODES.saturating_mul(4),
    )
}

fn validate_tool_schemas_with_limits(
    tools: &[ToolDefinition],
    max_depth: usize,
    max_nodes: usize,
) -> Result<()> {
    let normalized = normalize_tool_schemas_with_limits(tools, max_depth, max_nodes)?;
    for tool in &normalized {
        let root = tool
            .parameters
            .as_object()
            .ok_or_else(|| anyhow!("parameters must be a JSON object schema"))?;
        if let Some(kind) = root.get("type") {
            anyhow::ensure!(
                type_contains(Some(kind), "object"),
                "parameters.type must include `object`"
            );
        }
    }
    Ok(())
}

/// Validate one object-oriented structured-output contract. Strict mode adds
/// the recursive object-closure rules used by strict function tools.
pub fn validate_json_output_schema(schema: &Value, strict: bool) -> Result<()> {
    let normalized = normalize_json_schema(schema)?;
    crate::core::json_schema::validate_api_profile(&normalized, strict, "$structured_output")
}

fn validate_constraint_output_schema(schema: &Value) -> Result<()> {
    crate::core::json_schema::validator(schema).map(|_| ())
}

/// Validate the additional JSON Schema rules required by OpenAI strict mode.
pub fn validate_strict_tool_schema(tool: &ToolDefinition) -> Result<()> {
    let schema = normalize_json_schema(&tool.parameters)?;
    crate::core::json_schema::validate_api_profile(&schema, true, "$").map_err(|error| {
        anyhow!(
            "strict schema for tool `{}` is invalid: {error:#}",
            tool.name
        )
    })
}

fn validate_schema_node(schema: &Value, depth: usize, nodes: &mut usize) -> Result<()> {
    validate_schema_node_with_limits(schema, depth, nodes, MAX_SCHEMA_DEPTH, MAX_SCHEMA_NODES)
}

fn validate_schema_node_with_limits(
    schema: &Value,
    depth: usize,
    nodes: &mut usize,
    max_depth: usize,
    max_nodes: usize,
) -> Result<()> {
    anyhow::ensure!(
        depth <= max_depth,
        "schema nesting exceeds {max_depth} levels"
    );
    *nodes = nodes.saturating_add(1);
    anyhow::ensure!(*nodes <= max_nodes, "schema exceeds {max_nodes} nodes");
    let object = schema
        .as_object()
        .ok_or_else(|| anyhow!("schema node must be an object"))?;
    const ALLOWED: &[&str] = &[
        "$schema",
        "$comment",
        "deprecated",
        "readOnly",
        "writeOnly",
        "type",
        "properties",
        "required",
        "additionalProperties",
        "items",
        "minItems",
        "maxItems",
        "minLength",
        "maxLength",
        "pattern",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "enum",
        "const",
        "anyOf",
        "oneOf",
        "description",
        "title",
        "default",
        "examples",
    ];
    for key in object.keys() {
        if !ALLOWED.contains(&key.as_str()) {
            bail!("unsupported JSON Schema keyword `{key}`");
        }
    }
    if let Some(declaration) = object.get("$schema") {
        anyhow::ensure!(depth == 0, "$schema must appear at the schema root");
        let uri = declaration
            .as_str()
            .ok_or_else(|| anyhow!("$schema must be a standard dialect URI string"))?;
        let uri = uri.strip_suffix('#').unwrap_or(uri);
        let dialect = uri
            .strip_prefix("https://")
            .or_else(|| uri.strip_prefix("http://"));
        anyhow::ensure!(
            matches!(
                dialect,
                Some(
                    "json-schema.org/draft-07/schema"
                        | "json-schema.org/draft/2019-09/schema"
                        | "json-schema.org/draft/2020-12/schema"
                )
            ),
            "unsupported $schema dialect `{uri}`"
        );
    }
    if let Some(kind) = object.get("type") {
        validate_type_keyword(kind)?;
    }
    for keyword in ["anyOf", "oneOf"] {
        if let Some(union) = object.get(keyword) {
            let branches = union
                .as_array()
                .ok_or_else(|| anyhow!("{keyword} must be an array"))?;
            anyhow::ensure!(!branches.is_empty(), "{keyword} must not be empty");
            for branch in branches {
                validate_schema_node_with_limits(branch, depth + 1, nodes, max_depth, max_nodes)?;
            }
            if keyword == "oneOf" {
                validate_disjoint_one_of(object, branches)?;
            }
        }
    }
    if let Some(properties) = object.get("properties") {
        let properties = properties
            .as_object()
            .ok_or_else(|| anyhow!("properties must be an object"))?;
        for (name, property) in properties {
            validate_parameter_name(name)?;
            validate_schema_node_with_limits(property, depth + 1, nodes, max_depth, max_nodes)?;
        }
        validate_required(object, properties)?;
    } else if object.contains_key("required") {
        bail!("required requires properties");
    }
    if let Some(additional) = object.get("additionalProperties") {
        match additional {
            Value::Bool(false) => {}
            Value::Bool(true) => {
                anyhow::ensure!(depth > 0, "top-level additionalProperties must be false")
            }
            Value::Object(_) => {
                anyhow::ensure!(depth > 0, "top-level additionalProperties must be false");
                validate_schema_node_with_limits(
                    additional,
                    depth + 1,
                    nodes,
                    max_depth,
                    max_nodes,
                )?;
            }
            _ => bail!("additionalProperties must be a boolean or schema object"),
        }
    }
    if let Some(items) = object.get("items") {
        validate_schema_node_with_limits(items, depth + 1, nodes, max_depth, max_nodes)?;
    }
    if type_contains(object.get("type"), "array") && !object.contains_key("items") {
        bail!("array schemas require items");
    }
    if type_contains(object.get("type"), "object")
        && !object.contains_key("properties")
        && !matches!(
            object.get("additionalProperties"),
            Some(Value::Bool(true) | Value::Object(_))
        )
    {
        bail!("object schemas require properties or open additionalProperties");
    }
    if let Some(values) = object.get("enum") {
        let values = values
            .as_array()
            .ok_or_else(|| anyhow!("enum must be an array"))?;
        anyhow::ensure!(!values.is_empty(), "enum must not be empty");
    }
    if !object.contains_key("type")
        && !object.contains_key("anyOf")
        && !object.contains_key("oneOf")
        && !object.contains_key("enum")
        && !object.contains_key("const")
    {
        bail!("schema node requires type, anyOf, oneOf, enum, or const");
    }
    validate_length_bounds(object, "minLength", "maxLength", "string")?;
    if let Some(pattern) = object.get("pattern") {
        anyhow::ensure!(
            type_contains(object.get("type"), "string") && schema_union_branches(object).is_none(),
            "pattern requires an explicit string type without union branches"
        );
        compile_string_pattern(pattern)?;
    }
    validate_length_bounds(object, "minItems", "maxItems", "array")?;
    validate_numeric_bounds(object)?;
    Ok(())
}

/// Keep native raw-string grammars and JSON grammars on the same bounded
/// regular-expression subset. Native terminals match whole values; a pattern
/// with only a start anchor needs an explicit arbitrary suffix to preserve
/// JSON Schema's prefix-match semantics (for example OpenCode's `^ses`).
fn string_pattern_body(pattern: &Value) -> Result<String> {
    let pattern = pattern
        .as_str()
        .ok_or_else(|| anyhow!("pattern must be a string"))?;
    anyhow::ensure!(pattern.len() <= 4096, "pattern exceeds 4096 bytes");
    anyhow::ensure!(
        pattern.starts_with('^'),
        "pattern requires a ^ start anchor"
    );
    let anchored_end = pattern.ends_with('$')
        && pattern[..pattern.len() - 1]
            .chars()
            .rev()
            .take_while(|c| *c == '\\')
            .count()
            % 2
            == 0;
    // Match the JSON compiler's ASCII semantics for JavaScript digit/word classes
    // and escape Lark delimiters before inserting the expression into a terminal.
    let end = pattern.len() - usize::from(anchored_end);
    let body = llguidance::regex_to_lark(&pattern[1..end], "dw");
    let end_anchor = if anchored_end { "$" } else { "" };
    let full = regex_syntax::Parser::new()
        .parse(&format!("^{body}{end_anchor}"))
        .context("unsupported string pattern")?;
    let inner = regex_syntax::Parser::new()
        .parse(&body)
        .context("unsupported string pattern")?;
    anyhow::ensure!(
        full.properties()
            .look_set_prefix()
            .contains(regex_syntax::hir::Look::Start)
            && (!anchored_end
                || full
                    .properties()
                    .look_set_suffix()
                    .contains(regex_syntax::hir::Look::End))
            && inner.properties().look_set().is_empty(),
        "pattern requires shared outer anchors and no internal assertions"
    );
    Ok(if anchored_end {
        body
    } else {
        format!("(?:{body})(.|\\n)*")
    })
}

fn compile_string_pattern(pattern: &Value) -> Result<regex::Regex> {
    let body = string_pattern_body(pattern)?;
    regex::RegexBuilder::new(&format!(r"\A(?:{body})\z"))
        .size_limit(1_048_576)
        .build()
        .context("unsupported string pattern")
}

/// Union branches in an already validated schema. oneOf is limited to disjoint
/// explicit JSON types, so its branches also form an exact grammar union.
pub(crate) fn schema_union_branches(object: &Map<String, Value>) -> Option<&Vec<Value>> {
    object
        .get("anyOf")
        .or_else(|| object.get("oneOf"))
        .and_then(Value::as_array)
}

fn validate_disjoint_one_of(object: &Map<String, Value>, branches: &[Value]) -> Result<()> {
    anyhow::ensure!(
        object.keys().all(|key| matches!(
            key.as_str(),
            "oneOf"
                | "$schema"
                | "$comment"
                | "deprecated"
                | "readOnly"
                | "writeOnly"
                | "description"
                | "title"
                | "default"
                | "examples"
        )),
        "oneOf supports only annotation siblings"
    );
    let mut seen = HashSet::new();
    for branch in branches {
        let kinds = match branch.get("type") {
            Some(Value::String(kind)) => vec![kind.as_str()],
            Some(Value::Array(kinds)) => kinds.iter().filter_map(Value::as_str).collect(),
            _ => bail!("oneOf branches require explicit, disjoint types"),
        };
        // JSON Schema integers overlap numbers; both occupy the numeric domain.
        let domains = kinds
            .into_iter()
            .map(|kind| match kind {
                "integer" => "number",
                other => other,
            })
            .collect::<HashSet<_>>();
        for domain in domains {
            anyhow::ensure!(seen.insert(domain), "oneOf branch types must be disjoint");
        }
    }
    Ok(())
}

/// llguidance does not implement exclusive oneOf. Our validated, type-disjoint
/// subset is equivalent to anyOf. Visit schema positions only: literal object
/// values in const/enum/default/examples may themselves contain a `oneOf` key.
fn grammar_schema(schema: &Value) -> Value {
    let mut object = schema.as_object().expect("schema validated").clone();
    // The native-lowering subset is checked before lowering. Do not let a declaration
    // switch the grammar compiler's dialect or trigger meta-schema resolution.
    for key in ["$schema", "$comment", "deprecated", "readOnly", "writeOnly"] {
        object.remove(key);
    }
    if let Some(branches) = object.remove("oneOf") {
        object.insert("anyOf".to_owned(), branches);
    }
    if let Some(properties) = object.get_mut("properties").and_then(Value::as_object_mut) {
        for child in properties.values_mut() {
            *child = grammar_schema(child);
        }
    }
    for keyword in ["items", "additionalProperties"] {
        if let Some(child) = object.get_mut(keyword).filter(|child| child.is_object()) {
            *child = grammar_schema(child);
        }
    }
    if let Some(branches) = object.get_mut("anyOf").and_then(Value::as_array_mut) {
        for branch in branches {
            *branch = grammar_schema(branch);
        }
    }
    Value::Object(object)
}

fn validate_length_bounds(
    object: &Map<String, Value>,
    minimum_name: &str,
    maximum_name: &str,
    expected_type: &str,
) -> Result<()> {
    let minimum = schema_non_negative_integer(object, minimum_name)?;
    let maximum = schema_non_negative_integer(object, maximum_name)?;
    if minimum.is_some() || maximum.is_some() {
        anyhow::ensure!(
            type_contains(object.get("type"), expected_type),
            "{minimum_name}/{maximum_name} require type `{expected_type}`"
        );
    }
    if let (Some(minimum), Some(maximum)) = (minimum, maximum) {
        anyhow::ensure!(
            minimum <= maximum,
            "{minimum_name} must not exceed {maximum_name}"
        );
    }
    Ok(())
}

fn schema_non_negative_integer(object: &Map<String, Value>, name: &str) -> Result<Option<u64>> {
    let Some(value) = object.get(name) else {
        return Ok(None);
    };
    let value = value
        .as_u64()
        .ok_or_else(|| anyhow!("{name} must be a non-negative integer"))?;
    anyhow::ensure!(
        value <= MAX_SCHEMA_LENGTH_BOUND,
        "{name} exceeds {MAX_SCHEMA_LENGTH_BOUND}"
    );
    Ok(Some(value))
}

fn validate_numeric_bounds(object: &Map<String, Value>) -> Result<()> {
    const BOUNDS: &[&str] = &["minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"];
    let has_bound = BOUNDS.iter().any(|name| object.contains_key(*name));
    if !has_bound {
        return Ok(());
    }
    anyhow::ensure!(
        type_contains(object.get("type"), "number") || type_contains(object.get("type"), "integer"),
        "numeric bounds require type `number` or `integer`"
    );
    for name in BOUNDS {
        if let Some(value) = object.get(*name) {
            anyhow::ensure!(value.is_number(), "{name} must be a number");
        }
    }
    anyhow::ensure!(
        !(object.contains_key("minimum") && object.contains_key("exclusiveMinimum")),
        "minimum and exclusiveMinimum cannot both be set"
    );
    anyhow::ensure!(
        !(object.contains_key("maximum") && object.contains_key("exclusiveMaximum")),
        "maximum and exclusiveMaximum cannot both be set"
    );
    let lower = object
        .get("minimum")
        .or_else(|| object.get("exclusiveMinimum"))
        .and_then(Value::as_f64);
    let upper = object
        .get("maximum")
        .or_else(|| object.get("exclusiveMaximum"))
        .and_then(Value::as_f64);
    if let (Some(lower), Some(upper)) = (lower, upper) {
        anyhow::ensure!(lower <= upper, "minimum must not exceed maximum");
    }
    Ok(())
}

fn validate_type_keyword(kind: &Value) -> Result<()> {
    let mut kinds = Vec::new();
    match kind {
        Value::String(kind) => kinds.push(kind.as_str()),
        Value::Array(values) => {
            anyhow::ensure!(!values.is_empty(), "type array must not be empty");
            for value in values {
                kinds.push(
                    value
                        .as_str()
                        .ok_or_else(|| anyhow!("type array entries must be strings"))?,
                );
            }
        }
        _ => bail!("type must be a string or string array"),
    }
    let mut seen = HashSet::new();
    for kind in kinds {
        anyhow::ensure!(
            matches!(
                kind,
                "string" | "integer" | "number" | "boolean" | "object" | "array" | "null"
            ),
            "unsupported schema type `{kind}`"
        );
        anyhow::ensure!(seen.insert(kind), "duplicate schema type `{kind}`");
    }
    Ok(())
}

fn validate_required(object: &Map<String, Value>, properties: &Map<String, Value>) -> Result<()> {
    let Some(required) = object.get("required") else {
        return Ok(());
    };
    let required = required
        .as_array()
        .ok_or_else(|| anyhow!("required must be an array"))?;
    let mut seen = HashSet::new();
    for value in required {
        let name = value
            .as_str()
            .ok_or_else(|| anyhow!("required entries must be strings"))?;
        anyhow::ensure!(
            properties.contains_key(name),
            "required property `{name}` is not declared"
        );
        anyhow::ensure!(seen.insert(name), "duplicate required property `{name}`");
    }
    Ok(())
}

fn validate_parameter_name(name: &str) -> Result<()> {
    anyhow::ensure!(
        !name.is_empty() && name.len() <= 256 && !name.chars().any(char::is_control),
        "invalid parameter name"
    );
    Ok(())
}

fn type_contains(kind: Option<&Value>, expected: &str) -> bool {
    match kind {
        Some(Value::String(kind)) => kind == expected,
        Some(Value::Array(kinds)) => kinds.iter().any(|kind| kind.as_str() == Some(expected)),
        _ => false,
    }
}

fn decoding_json_schema(schema: &Value) -> Result<Value> {
    crate::core::json_schema::validator(schema)?;
    if let Ok(normalized) =
        crate::core::json_schema::normalize(schema, MAX_SCHEMA_DEPTH, MAX_SCHEMA_NODES)
    {
        if validate_schema_node(&normalized, 0, &mut 0).is_ok() {
            return Ok(grammar_schema(&normalized));
        }
    }
    Ok(serde_json::json!({}))
}

fn build_json_output_grammar(schema: &Value) -> Result<String> {
    Ok(format!(
        "start: structured_output\nstructured_output: %json {}\nws: WS?\nWS: /[ \\t\\r\\n]+/\n",
        serde_json::to_string(&decoding_json_schema(schema)?)?
    ))
}

fn wrap_with_native_reasoning(
    grammar_source: String,
    dialect: NativeOutputDialect,
) -> Result<String> {
    let grammar_source = grammar_source
        .strip_prefix("start:")
        .ok_or_else(|| anyhow!("reasoning-aware output grammar must begin with a start rule"))?;
    let output_grammar = format!("native_output:{grammar_source}");
    let prefix = match dialect {
        NativeOutputDialect::Inkling2 => concat!(
            "start: native_reasoning? ws native_output\n",
            // Inkling's channel markers are special tokens: no text can
            // spell them, so reasoning ends exactly at the model's marker.
            "native_reasoning: <|message_model|> <|content_thinking|> REASONING_TEXT <|end_message|>\n",
        ),
        NativeOutputDialect::MuseGlimmer => concat!(
            "start: native_reasoning* native_output\n",
            "native_reasoning: \" to=self\" <|message|> REASONING_TEXT <|eom|> <|start|> \"assistant\"\n",
        ),
        NativeOutputDialect::Gemma => concat!(
            "start: native_reasoning? ws native_output\n",
            "native_reasoning[lazy]: \"<|channel>thought\\n\" REASONING_TEXT \"<channel|>\"\n",
        ),
        NativeOutputDialect::Qwen35
        | NativeOutputDialect::Qwen36
        | NativeOutputDialect::Qwen38
        | NativeOutputDialect::Qwen4
        | NativeOutputDialect::Glm
        | NativeOutputDialect::MiniCpmV46
        | NativeOutputDialect::MiniCpm5 => concat!(
            "start: native_reasoning ws native_output\n",
            "native_reasoning[lazy]: REASONING_TEXT \"</think>\"\n",
        ),
    };
    Ok(format!(
        "{prefix}{output_grammar}REASONING_TEXT: /(.|\\n)*/\n"
    ))
}

fn build_qwen_tool_grammar(
    tools: &[ToolDefinition],
    options: &ToolConstraintOptions,
    output_schema: Option<&Value>,
    dialect: ToolDialect,
) -> Result<String> {
    let parameter_close = crate::core::tool_calling::qwen_parameter_close(dialect);
    let normalized = crate::core::tool_calling::lower_tool_definitions(tools)?;
    let tools = normalized.as_slice();
    let selected_indexes = match &options.choice {
        ToolChoiceConstraint::Function(name) => vec![tools
            .iter()
            .position(|tool| tool.name == *name)
            .ok_or_else(|| anyhow!("tool_choice references unknown function `{name}`"))?],
        ToolChoiceConstraint::Auto | ToolChoiceConstraint::Required => (0..tools.len()).collect(),
    };
    let allows_multiple = options.allow_parallel_calls
        && !matches!(&options.choice, ToolChoiceConstraint::Function(_));

    let mut grammar = String::new();
    match (&options.choice, output_schema) {
        (ToolChoiceConstraint::Auto, Some(_)) => {
            grammar.push_str("start: structured_output | first_call more_calls ws\n")
        }
        (ToolChoiceConstraint::Auto, None) => {
            grammar.push_str("start: first_call more_calls ws | TEXT\n")
        }
        (ToolChoiceConstraint::Required | ToolChoiceConstraint::Function(_), _) => {
            grammar.push_str("start: first_call more_calls ws\n");
        }
    }
    append_structured_output_rule(&mut grammar, output_schema)?;
    let forced = !matches!(options.choice, ToolChoiceConstraint::Auto);
    let first_head = if forced {
        "first_head"
    } else {
        "first_head[lazy]"
    };
    let first_text = if forced {
        "\"\""
    } else if output_schema.is_some() {
        "WS?"
    } else {
        "TEXT"
    };
    grammar.push_str(&format!(
        "first_call: first_head function_dispatch\n{first_head}: {first_text} \"<tool_call>\"\n"
    ));
    if allows_multiple {
        grammar.push_str(
            "more_calls: next_call*\n\
             next_call: ws \"<tool_call>\" function_dispatch\n",
        );
    } else {
        grammar.push_str("more_calls: \"\"\n");
    }
    grammar.push_str("function_dispatch: ");
    for (position, index) in selected_indexes.into_iter().enumerate() {
        if position > 0 {
            grammar.push_str(" | ");
        }
        grammar.push_str(&format!("ws function_{index}"));
    }
    grammar.push('\n');

    let mut next_tagged_rule = 0_usize;
    for (tool_index, tool) in tools.iter().enumerate() {
        let root = tool.parameters.as_object().expect("schema validated");
        let properties = root["properties"].as_object().expect("schema validated");
        if properties.is_empty() {
            let function_open = lark_literal(&format!("<function={}>", tool.name))?;
            grammar.push_str(&format!(
                "function_{tool_index}: {function_open} ws \"</function>\" ws \"</tool_call>\"\n"
            ));
            continue;
        }
        let required = root
            .get("required")
            .and_then(Value::as_array)
            .map(|values| {
                values
                    .iter()
                    .map(|value| value.as_str().expect("schema validated"))
                    .collect::<HashSet<_>>()
            })
            .unwrap_or_default();
        let function_open = lark_literal(&format!("<function={}>", tool.name))?;
        grammar.push_str(&format!(
            "function_{tool_index}: {function_open} params_{tool_index}::0x0 ws \"</function>\" ws \"</tool_call>\"\n"
        ));
        grammar.push_str(&format!("params_{tool_index}::_ : "));
        if required.is_empty() {
            grammar.push_str("\"\"");
        } else {
            let mut condition = required
                .iter()
                .map(|name| {
                    let bit = properties
                        .keys()
                        .position(|candidate| candidate == *name)
                        .expect("required property exists");
                    format!("bit_set({bit})")
                })
                .collect::<Vec<_>>();
            condition.sort();
            grammar.push_str(&format!("\"\" %if {}", and_condition(&condition)));
        }
        grammar.push('\n');
        let mut value_rules = Vec::with_capacity(properties.len());
        for (parameter_index, (name, schema)) in properties.iter().enumerate() {
            let open = lark_literal(&format!("<parameter={name}>"))?;
            let value_rule = format!("value_{tool_index}_{parameter_index}");
            grammar.push_str(&format!(
                "    | ws {open} {value_rule} params_{tool_index}::set_bit({parameter_index}) %if bit_clear({parameter_index})\n"
            ));
            value_rules.push((value_rule, schema));
        }
        for (value_rule, schema) in value_rules {
            append_tagged_value_rule(
                &mut grammar,
                &value_rule,
                schema,
                parameter_close,
                true,
                &mut next_tagged_rule,
            )?;
        }
    }
    grammar.push_str(
        "native_line: \"\\r\\n\" | \"\\n\"\n\
         ws: WS?\nWS: /[ \\t\\r\\n]+/\nTEXT: /(.|\\n)*/\n",
    );
    Ok(grammar)
}

fn build_gemma_tool_grammar(
    tools: &[ToolDefinition],
    options: &ToolConstraintOptions,
    output_schema: Option<&Value>,
) -> Result<String> {
    let normalized = if tools.iter().all(|tool| {
        validate_schema_node_with_limits(
            &tool.parameters,
            0,
            &mut 0,
            MAX_SCHEMA_DEPTH.saturating_mul(3).saturating_add(2),
            MAX_SCHEMA_NODES.saturating_mul(4),
        )
        .is_ok()
    }) {
        tools.to_vec()
    } else {
        crate::core::tool_calling::lower_tool_definitions(tools)?
    };
    let tools = normalized.as_slice();
    let selected_indexes = selected_tool_indexes(tools, options)?;
    let allows_multiple = options.allow_parallel_calls
        && !matches!(&options.choice, ToolChoiceConstraint::Function(_));
    let mut grammar = String::new();
    match (&options.choice, output_schema) {
        (ToolChoiceConstraint::Auto, Some(_)) => {
            grammar.push_str("start: structured_output | first_call more_calls ws\n")
        }
        (ToolChoiceConstraint::Auto, None) => {
            grammar.push_str("start: first_call more_calls ws | TEXT\n")
        }
        (ToolChoiceConstraint::Required | ToolChoiceConstraint::Function(_), _) => {
            grammar.push_str("start: first_call more_calls ws\n");
        }
    }
    append_structured_output_rule(&mut grammar, output_schema)?;
    let forced = !matches!(options.choice, ToolChoiceConstraint::Auto);
    let first_head = if forced {
        "first_head"
    } else {
        "first_head[lazy]"
    };
    let first_text = if forced {
        "\"\""
    } else if output_schema.is_some() {
        "WS?"
    } else {
        "TEXT"
    };
    grammar.push_str(&format!(
        "first_call: first_head function_dispatch\n{first_head}: {first_text} \"<|tool_call>\"\n"
    ));
    if allows_multiple {
        grammar.push_str(
            "more_calls: next_call*\n\
             next_call: ws \"<|tool_call>\" function_dispatch\n",
        );
    } else {
        grammar.push_str("more_calls: \"\"\n");
    }
    grammar.push_str("function_dispatch: ");
    for (position, index) in selected_indexes.into_iter().enumerate() {
        if position > 0 {
            grammar.push_str(" | ");
        }
        grammar.push_str(&format!("ws function_{index}"));
    }
    grammar.push('\n');

    let mut next_rule = 0_usize;
    for (tool_index, tool) in tools.iter().enumerate() {
        let arguments_rule = format!("gemma_args_{tool_index}");
        grammar.push_str(&format!(
            "function_{tool_index}: {} {arguments_rule} ws \"<tool_call|>\"\n",
            lark_literal(&format!("call:{}", tool.name))?
        ));
        append_gemma_schema_rule(
            &mut grammar,
            &arguments_rule,
            &tool.parameters,
            &mut next_rule,
        )?;
    }
    grammar.push_str("ws: WS?\nWS: /[ \\t\\r\\n]+/\nTEXT: /(.|\\n)*/\n");
    Ok(grammar)
}

fn build_glm_tool_grammar(
    tools: &[ToolDefinition],
    options: &ToolConstraintOptions,
    output_schema: Option<&Value>,
) -> Result<String> {
    let normalized = crate::core::tool_calling::lower_tool_definitions(tools)?;
    let tools = normalized.as_slice();
    let selected_indexes = selected_tool_indexes(tools, options)?;
    let allows_multiple = options.allow_parallel_calls
        && !matches!(&options.choice, ToolChoiceConstraint::Function(_));
    let mut grammar = String::new();
    match (&options.choice, output_schema) {
        (ToolChoiceConstraint::Auto, Some(_)) => {
            grammar.push_str("start: structured_output | first_call more_calls\n")
        }
        (ToolChoiceConstraint::Auto, None) => {
            grammar.push_str("start: first_call more_calls | TEXT\n")
        }
        (ToolChoiceConstraint::Required | ToolChoiceConstraint::Function(_), _) => {
            grammar.push_str("start: first_call more_calls\n");
        }
    }
    append_structured_output_rule(&mut grammar, output_schema)?;
    let forced = !matches!(options.choice, ToolChoiceConstraint::Auto);
    let first_head = if forced {
        "first_head"
    } else {
        "first_head[lazy]"
    };
    let first_text = if forced {
        "\"\""
    } else if output_schema.is_some() {
        "WS?"
    } else {
        "TEXT"
    };
    grammar.push_str(&format!(
        "first_call: first_head function_dispatch\n{first_head}: {first_text} \"<tool_call>\"\n"
    ));
    if allows_multiple {
        grammar.push_str(
            "more_calls: next_call*\n\
             next_call: \"<tool_call>\" function_dispatch\n",
        );
    } else {
        grammar.push_str("more_calls: \"\"\n");
    }
    grammar.push_str("function_dispatch: ");
    for (position, index) in selected_indexes.into_iter().enumerate() {
        if position > 0 {
            grammar.push_str(" | ");
        }
        grammar.push_str(&format!("function_{index}"));
    }
    grammar.push('\n');

    let mut next_tagged_rule = 0_usize;
    for (tool_index, tool) in tools.iter().enumerate() {
        let root = tool.parameters.as_object().expect("schema validated");
        let properties = root["properties"].as_object().expect("schema validated");
        let required = root
            .get("required")
            .and_then(Value::as_array)
            .map(|values| {
                values
                    .iter()
                    .map(|value| value.as_str().expect("schema validated"))
                    .collect::<HashSet<_>>()
            })
            .unwrap_or_default();
        grammar.push_str(&format!(
            "function_{tool_index}: {} glm_params_{tool_index}::0x0 \"</tool_call>\"\n",
            lark_literal(&tool.name)?
        ));
        grammar.push_str(&format!("glm_params_{tool_index}::_ : "));
        if required.is_empty() {
            grammar.push_str("\"\"");
        } else {
            let mut conditions = required
                .iter()
                .map(|name| {
                    let bit = properties
                        .keys()
                        .position(|candidate| candidate == *name)
                        .expect("required property exists");
                    format!("bit_set({bit})")
                })
                .collect::<Vec<_>>();
            conditions.sort();
            grammar.push_str(&format!("\"\" %if {}", and_condition(&conditions)));
        }
        grammar.push('\n');

        let mut value_rules = Vec::with_capacity(properties.len());
        for (argument_index, (name, schema)) in properties.iter().enumerate() {
            let key = lark_literal(&format!("<arg_key>{name}</arg_key>"))?;
            let value_rule = format!("glm_value_{tool_index}_{argument_index}");
            grammar.push_str(&format!(
                "    | {key} \"<arg_value>\" {value_rule} glm_params_{tool_index}::set_bit({argument_index}) %if bit_clear({argument_index})\n"
            ));
            value_rules.push((value_rule, schema));
        }
        for (value_rule, schema) in value_rules {
            append_tagged_value_rule(
                &mut grammar,
                &value_rule,
                schema,
                "</arg_value>",
                false,
                &mut next_tagged_rule,
            )?;
        }
    }
    grammar.push_str("ws: WS?\nWS: /[ \\t\\r\\n]+/\nTEXT: /(.|\\n)*/\n");
    Ok(grammar)
}

fn build_llama_tool_grammar(
    tools: &[ToolDefinition],
    options: &ToolConstraintOptions,
    output_schema: Option<&Value>,
) -> Result<String> {
    let normalized = crate::core::tool_calling::lower_tool_definitions(tools)?;
    let tools = normalized.as_slice();
    let selected_indexes = selected_tool_indexes(tools, options)?;
    let mut grammar = String::new();
    match (&options.choice, output_schema) {
        (ToolChoiceConstraint::Auto, Some(_)) => {
            grammar.push_str("start: structured_output | ws function_dispatch ws\n")
        }
        (ToolChoiceConstraint::Auto, None) => {
            grammar.push_str("start: ws function_dispatch ws | PLAIN_TEXT\n")
        }
        (ToolChoiceConstraint::Required | ToolChoiceConstraint::Function(_), _) => {
            grammar.push_str("start: ws function_dispatch ws\n")
        }
    }
    append_structured_output_rule(&mut grammar, output_schema)?;
    grammar.push_str("function_dispatch: ");
    for (position, index) in selected_indexes.into_iter().enumerate() {
        if position > 0 {
            grammar.push_str(" | ");
        }
        grammar.push_str(&format!("function_{index}"));
    }
    grammar.push('\n');

    for (index, tool) in tools.iter().enumerate() {
        let schema = serde_json::json!({
            "type": "object",
            "properties": {
                "name": {"const": tool.name},
                "parameters": tool.parameters,
            },
            "required": ["name", "parameters"],
            "additionalProperties": false,
        });
        grammar.push_str(&format!(
            "function_{index}: %json {}\n",
            serde_json::to_string(&grammar_schema(&schema))?
        ));
    }
    grammar.push_str(
        "ws: WS?\n\
         WS: /[ \\t\\r\\n]+/\n\
         PLAIN_TEXT: /[ \\t\\r\\n]*([^{ \\t\\r\\n](.|\\n)*)?/\n",
    );
    Ok(grammar)
}

fn build_inkling_tool_grammar(
    tools: &[ToolDefinition],
    options: &ToolConstraintOptions,
    output_schema: Option<&Value>,
) -> Result<String> {
    let tools = crate::core::tool_calling::lower_tool_definitions(tools)?;
    let indexes = selected_tool_indexes(&tools, options)?;
    let multiple = options.allow_parallel_calls
        && !matches!(options.choice, ToolChoiceConstraint::Function(_));
    let mut grammar = String::from("start: calls");
    if matches!(options.choice, ToolChoiceConstraint::Auto) {
        grammar.push_str(if output_schema.is_some() {
            " | text_header structured_output message_end"
        } else {
            // A reply's text precedes its calls, as the chat template renders
            // an assistant message.
            " | text_message calls?"
        });
    }
    grammar.push_str("\ncalls: function_dispatch");
    if multiple {
        grammar.push_str(" (function_dispatch)*");
    }
    grammar.push_str("\nfunction_dispatch: ");
    grammar.push_str(
        &indexes
            .iter()
            .map(|i| format!("function_{i}"))
            .collect::<Vec<_>>()
            .join(" | "),
    );
    grammar.push('\n');
    append_structured_output_rule(&mut grammar, output_schema)?;
    for (index, tool) in tools.iter().enumerate() {
        let schema = serde_json::json!({"type":"object","properties":{"name":{"const":tool.name},"args":tool.parameters},"required":["name","args"],"additionalProperties":false});
        let name = serde_json::to_string(&tool.name)?;
        grammar.push_str(&format!(
            "function_{index}: <|message_model|> {name} <|content_invoke_tool_json|> call_{index} message_end\ncall_{index}: %json {}\n",
            serde_json::to_string(&grammar_schema(&schema))?
        ));
    }
    // The channel markers are special tokens, not text: TEXT and the JSON
    // strings cannot contain one, so a message ends exactly at the model's
    // `<|end_message|>`.
    grammar.push_str("text_header: <|message_model|> <|content_text|>\nmessage_end: <|end_message|>\ntext_message: text_header TEXT message_end\nTEXT: /(.|\\n)*/\nws: WS?\nWS: /[ \\t\\r\\n]+/\n");
    Ok(grammar)
}

/// Muse Glimmer writes one message per call, each addressed to its tool, and
/// may address progress notes to `commentary` before a call. With `reasoning`,
/// messages to `self` (the wrapper's `native_reasoning`) may come between them.
fn build_muse_glimmer_tool_grammar(
    tools: &[ToolDefinition],
    options: &ToolConstraintOptions,
    output_schema: Option<&Value>,
    reasoning: bool,
) -> Result<String> {
    let tools = crate::core::tool_calling::lower_tool_definitions(tools)?;
    if let Some(tool) = tools
        .iter()
        .find(|tool| matches!(tool.name.as_str(), "user" | "self" | "commentary"))
    {
        bail!(
            "Muse Glimmer reserves the name `{}` for its own messages; rename the tool",
            tool.name
        );
    }
    let indexes = selected_tool_indexes(&tools, options)?;
    let multiple = options.allow_parallel_calls
        && !matches!(options.choice, ToolChoiceConstraint::Function(_));
    let mut grammar = String::from(match (&options.choice, output_schema) {
        (ToolChoiceConstraint::Auto, Some(_)) => "start: calls | answer structured_output\n",
        (ToolChoiceConstraint::Auto, None) => "start: note* (calls | answer TEXT)\n",
        _ => "start: calls\n",
    });
    append_structured_output_rule(&mut grammar, output_schema)?;
    grammar.push_str("calls: call");
    if multiple {
        grammar.push_str(if output_schema.is_some() {
            " (next call)*"
        } else {
            " (next note* call)*"
        });
    }
    grammar.push_str("\ncall: ");
    grammar.push_str(
        &indexes
            .iter()
            .map(|index| format!("function_{index}"))
            .collect::<Vec<_>>()
            .join(" | "),
    );
    grammar.push('\n');

    let mut next_tagged_rule = 0_usize;
    for (tool_index, tool) in tools.iter().enumerate() {
        let root = tool.parameters.as_object().expect("schema validated");
        let properties = root["properties"].as_object().expect("schema validated");
        let mut required = root
            .get("required")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .map(|name| {
                let bit = properties
                    .keys()
                    .position(|candidate| Some(candidate.as_str()) == name.as_str())
                    .expect("required property exists");
                format!("bit_set({bit})")
            })
            .collect::<Vec<_>>();
        required.sort();
        required.dedup();
        grammar.push_str(&format!(
            "function_{tool_index}: {} <|message|> {} muse_params_{tool_index}::0x0 {}\n",
            lark_literal(&format!(" to={}", tool.name))?,
            lark_literal(&format!(
                "<atem:function_calls>\n<atem:invoke name=\"{}\">\n",
                tool.name
            ))?,
            lark_literal("</atem:invoke>\n</atem:function_calls>")?,
        ));
        grammar.push_str(&format!("muse_params_{tool_index}::_ : \"\""));
        if !required.is_empty() {
            grammar.push_str(&format!(" %if {}", and_condition(&required)));
        }
        grammar.push('\n');
        for (index, name) in properties.keys().enumerate() {
            let open = lark_literal(&format!(
                "<atem:parameter name=\"{}\">",
                crate::core::tool_calling::escape_muse_glimmer_attribute(name)
            ))?;
            grammar.push_str(&format!(
                "    | {open} muse_value_{tool_index}_{index} \"\\n\" muse_params_{tool_index}::set_bit({index}) %if bit_clear({index})\n"
            ));
        }
        for (index, schema) in properties.values().enumerate() {
            append_tagged_value_rule(
                &mut grammar,
                &format!("muse_value_{tool_index}_{index}"),
                schema,
                "</atem:parameter>",
                false,
                &mut next_tagged_rule,
            )?;
        }
    }
    // The message markers are special tokens: no text or value can hold one.
    grammar.push_str("answer: \" to=user\" <|message|>\n");
    grammar.push_str("note: \" to=commentary\" <|message|> TEXT next\n");
    grammar.push_str("next: <|eom|> <|start|> \"assistant\"");
    grammar.push_str(if reasoning {
        " native_reasoning*\n"
    } else {
        "\n"
    });
    grammar.push_str("TEXT: /(.|\\n)*/\n");
    Ok(grammar)
}

fn build_minicpm5_tool_grammar(
    tools: &[ToolDefinition],
    options: &ToolConstraintOptions,
    output_schema: Option<&Value>,
) -> Result<String> {
    let normalized = crate::core::tool_calling::lower_tool_definitions(tools)?;
    let tools = normalized.as_slice();
    let selected_indexes = selected_tool_indexes(tools, options)?;
    let allows_multiple = options.allow_parallel_calls
        && !matches!(&options.choice, ToolChoiceConstraint::Function(_));
    let mut grammar = String::new();
    match (&options.choice, output_schema) {
        (ToolChoiceConstraint::Auto, Some(_)) => {
            grammar.push_str("start: structured_output | first_call more_calls ws\n")
        }
        (ToolChoiceConstraint::Auto, None) => {
            grammar.push_str("start: first_call more_calls ws | TEXT\n")
        }
        (ToolChoiceConstraint::Required | ToolChoiceConstraint::Function(_), _) => {
            grammar.push_str("start: first_call more_calls ws\n");
        }
    }
    append_structured_output_rule(&mut grammar, output_schema)?;
    let forced = !matches!(options.choice, ToolChoiceConstraint::Auto);
    let first_head = if forced {
        "first_head"
    } else {
        "first_head[lazy]"
    };
    let first_text = if forced {
        "\"\""
    } else if output_schema.is_some() {
        "WS?"
    } else {
        "TEXT"
    };
    grammar.push_str(&format!(
        "first_call: first_head function_dispatch\n{first_head}: {first_text} "
    ));
    grammar.push_str(&lark_literal("<function name=\"")?);
    grammar.push('\n');
    if allows_multiple {
        grammar.push_str("more_calls: next_call*\nnext_call: ws ");
        grammar.push_str(&lark_literal("<function name=\"")?);
        grammar.push_str(" function_dispatch\n");
    } else {
        grammar.push_str("more_calls: \"\"\n");
    }
    grammar.push_str("function_dispatch: ");
    for (position, index) in selected_indexes.into_iter().enumerate() {
        if position > 0 {
            grammar.push_str(" | ");
        }
        grammar.push_str(&format!("function_{index}"));
    }
    grammar.push('\n');

    let mut next_tagged_rule = 0_usize;
    for (tool_index, tool) in tools.iter().enumerate() {
        let root = tool.parameters.as_object().expect("schema validated");
        let properties = root["properties"].as_object().expect("schema validated");
        if properties.is_empty() {
            grammar.push_str(&format!(
                "function_{tool_index}: {} ws \"</function>\"\n",
                lark_literal(&format!("{}\">", tool.name))?
            ));
            continue;
        }
        let required = root
            .get("required")
            .and_then(Value::as_array)
            .map(|values| {
                values
                    .iter()
                    .map(|value| value.as_str().expect("schema validated"))
                    .collect::<HashSet<_>>()
            })
            .unwrap_or_default();
        grammar.push_str(&format!(
            "function_{tool_index}: {} minicpm5_params_{tool_index}::0x0 ws \"</function>\"\n",
            lark_literal(&format!("{}\">", tool.name))?
        ));
        grammar.push_str(&format!("minicpm5_params_{tool_index}::_ : "));
        if required.is_empty() {
            grammar.push_str("\"\"");
        } else {
            let mut conditions = required
                .iter()
                .map(|name| {
                    let bit = properties
                        .keys()
                        .position(|candidate| candidate == *name)
                        .expect("required property exists");
                    format!("bit_set({bit})")
                })
                .collect::<Vec<_>>();
            conditions.sort();
            grammar.push_str(&format!("\"\" %if {}", and_condition(&conditions)));
        }
        grammar.push('\n');

        let mut value_rules = Vec::with_capacity(properties.len());
        for (parameter_index, (name, schema)) in properties.iter().enumerate() {
            let open = lark_literal(&format!("<param name=\"{name}\">"))?;
            let value_rule = format!("minicpm5_value_{tool_index}_{parameter_index}");
            grammar.push_str(&format!(
                "    | ws {open} {value_rule} minicpm5_params_{tool_index}::set_bit({parameter_index}) %if bit_clear({parameter_index})\n"
            ));
            value_rules.push((value_rule, schema));
        }
        for (value_rule, schema) in value_rules {
            append_minicpm5_value_rule(&mut grammar, &value_rule, schema, &mut next_tagged_rule)?;
        }
    }
    grammar.push_str("ws: WS?\nWS: /[ \\t\\r\\n]+/\nTEXT: /(.|\\n)*/\n");
    Ok(grammar)
}

fn selected_tool_indexes(
    tools: &[ToolDefinition],
    options: &ToolConstraintOptions,
) -> Result<Vec<usize>> {
    match &options.choice {
        ToolChoiceConstraint::Function(name) => Ok(vec![tools
            .iter()
            .position(|tool| tool.name == *name)
            .ok_or_else(|| anyhow!("tool_choice references unknown function `{name}`"))?]),
        ToolChoiceConstraint::Auto | ToolChoiceConstraint::Required => {
            Ok((0..tools.len()).collect())
        }
    }
}

fn append_structured_output_rule(
    grammar: &mut String,
    output_schema: Option<&Value>,
) -> Result<()> {
    if let Some(schema) = output_schema {
        grammar.push_str(&format!(
            "structured_output: %json {}\n",
            serde_json::to_string(&decoding_json_schema(schema)?)?
        ));
    }
    Ok(())
}

fn append_gemma_schema_rule(
    grammar: &mut String,
    rule: &str,
    schema: &Value,
    next_rule: &mut usize,
) -> Result<()> {
    let object = schema.as_object().expect("schema validated");
    if let Some(branches) = schema_union_branches(object) {
        let mut child_rules = Vec::with_capacity(branches.len());
        for branch in branches {
            let child = fresh_gemma_rule(next_rule);
            append_gemma_schema_rule(grammar, &child, branch, next_rule)?;
            child_rules.push(child);
        }
        grammar.push_str(&format!("{rule}: {}\n", child_rules.join(" | ")));
        return Ok(());
    }
    if object.contains_key("pattern") && schema_is_string_only(schema) {
        let terminal = append_pattern_terminal(grammar, rule, schema)?;
        let delimiter = lark_literal(GEMMA_STRING_DELIMITER)?;
        grammar.push_str(&format!(
            "{rule}[lazy]: {delimiter} {terminal} {delimiter}\n"
        ));
        return Ok(());
    }
    if let Some(values) = object.get("enum").and_then(Value::as_array) {
        append_gemma_constants(grammar, rule, values)?;
        return Ok(());
    }
    if let Some(value) = object.get("const") {
        append_gemma_constants(grammar, rule, std::slice::from_ref(value))?;
        return Ok(());
    }

    let kinds = match object.get("type") {
        Some(Value::String(kind)) => vec![kind.as_str()],
        Some(Value::Array(kinds)) => kinds
            .iter()
            .map(|kind| kind.as_str().expect("schema validated"))
            .collect(),
        _ => unreachable!("schema validated"),
    };
    if kinds.len() > 1 {
        let mut child_rules = Vec::with_capacity(kinds.len());
        for kind in kinds {
            let child = fresh_gemma_rule(next_rule);
            let mut branch = object.clone();
            branch.insert("type".to_owned(), Value::String(kind.to_owned()));
            append_gemma_schema_rule(grammar, &child, &Value::Object(branch), next_rule)?;
            child_rules.push(child);
        }
        grammar.push_str(&format!("{rule}: {}\n", child_rules.join(" | ")));
        return Ok(());
    }

    if schema_requires_json_value_grammar(object) {
        grammar.push_str(&format!(
            "{rule}: %json {}\n",
            serde_json::to_string(&grammar_schema(schema))?
        ));
        return Ok(());
    }

    match kinds[0] {
        "string" => {
            let body_rule = fresh_gemma_rule(next_rule);
            let delimiter = lark_literal(GEMMA_STRING_DELIMITER)?;
            grammar.push_str(&format!(
                "{rule}: {delimiter} {body_rule}\n{body_rule}[lazy]: /(.|\\n)*/ {delimiter}\n"
            ));
        }
        "integer" => grammar.push_str(&format!("{rule}: /-?(0|[1-9][0-9]*)/\n")),
        "number" => grammar.push_str(&format!(
            "{rule}: /-?(0|[1-9][0-9]*)(\\.[0-9]+)?([eE][+-]?[0-9]+)?/\n"
        )),
        "boolean" => grammar.push_str(&format!("{rule}: \"true\" | \"false\"\n")),
        "null" => grammar.push_str(&format!("{rule}: \"null\"\n")),
        "array" => {
            let item_rule = fresh_gemma_rule(next_rule);
            append_gemma_schema_rule(
                grammar,
                &item_rule,
                object.get("items").expect("schema validated"),
                next_rule,
            )?;
            grammar.push_str(&format!(
                "{rule}: \"[\" ws ({item_rule} (ws \",\" ws {item_rule})*)? ws \"]\"\n"
            ));
        }
        "object" => append_gemma_object_rule(grammar, rule, object, next_rule)?,
        _ => unreachable!("schema validated"),
    }
    Ok(())
}

fn append_gemma_constants(grammar: &mut String, rule: &str, values: &[Value]) -> Result<()> {
    grammar.push_str(&format!("{rule}: "));
    for (index, value) in values.iter().enumerate() {
        if index > 0 {
            grammar.push_str(" | ");
        }
        match value {
            Value::String(value) => grammar.push_str(&format!(
                "{} {} {}",
                lark_literal(GEMMA_STRING_DELIMITER)?,
                lark_literal(value)?,
                lark_literal(GEMMA_STRING_DELIMITER)?
            )),
            _ => grammar.push_str(&lark_literal(&serde_json::to_string(value)?)?),
        }
    }
    grammar.push('\n');
    Ok(())
}

fn append_gemma_object_rule(
    grammar: &mut String,
    rule: &str,
    schema: &Map<String, Value>,
    next_rule: &mut usize,
) -> Result<()> {
    let properties = schema["properties"].as_object().expect("schema validated");
    if properties.is_empty() {
        grammar.push_str(&format!("{rule}: \"{{\" ws \"}}\"\n"));
        return Ok(());
    }
    let required = schema
        .get("required")
        .and_then(Value::as_array)
        .map(|values| {
            values
                .iter()
                .map(|value| value.as_str().expect("schema validated"))
                .collect::<HashSet<_>>()
        })
        .unwrap_or_default();
    let first_rule = fresh_gemma_rule(next_rule);
    let tail_rule = fresh_gemma_rule(next_rule);
    grammar.push_str(&format!(
        "{rule}: \"{{\" ws {first_rule}::0x0 ws \"}}\"\n{first_rule}::_ : "
    ));
    if required.is_empty() {
        grammar.push_str("\"\"");
    }
    let mut value_rules = Vec::with_capacity(properties.len());
    for (index, (name, child_schema)) in properties.iter().enumerate() {
        if required.is_empty() || index > 0 {
            grammar.push_str(" | ");
        }
        let value_rule = fresh_gemma_rule(next_rule);
        grammar.push_str(&format!(
            "{} ws {value_rule} {tail_rule}::set_bit({index})",
            lark_literal(&format!("{name}:"))?
        ));
        value_rules.push((value_rule, child_schema));
    }
    grammar.push('\n');
    let conditions = required
        .iter()
        .map(|name| {
            let bit = properties
                .keys()
                .position(|candidate| candidate == *name)
                .expect("required property exists");
            format!("bit_set({bit})")
        })
        .collect::<Vec<_>>();
    grammar.push_str(&format!(
        "{tail_rule}::_ : \"\" %if {}\n",
        and_condition(&conditions)
    ));
    for (index, (name, _)) in properties.iter().enumerate() {
        grammar.push_str(&format!(
            "    | ws \",\" ws {} ws {} {tail_rule}::set_bit({index}) %if bit_clear({index})\n",
            lark_literal(&format!("{name}:"))?,
            value_rules[index].0,
        ));
    }
    for (value_rule, child_schema) in value_rules {
        append_gemma_schema_rule(grammar, &value_rule, child_schema, next_rule)?;
    }
    Ok(())
}

fn fresh_gemma_rule(next_rule: &mut usize) -> String {
    let rule = format!("gemma_value_{}", *next_rule);
    *next_rule += 1;
    rule
}

fn and_condition(conditions: &[String]) -> String {
    match conditions {
        [only] => only.clone(),
        [first, rest @ ..] => format!("and({first}, {})", and_condition(rest)),
        [] => "true".to_string(),
    }
}

fn append_tagged_value_rule(
    grammar: &mut String,
    rule: &str,
    schema: &Value,
    close_marker: &str,
    allow_native_line_padding: bool,
    next_rule: &mut usize,
) -> Result<()> {
    let object = schema.as_object().expect("schema validated");
    if let Some(branches) = schema_union_branches(object) {
        let mut child_rules = Vec::with_capacity(branches.len());
        for branch in branches {
            let child = fresh_tagged_rule(next_rule);
            append_tagged_value_rule(
                grammar,
                &child,
                branch,
                close_marker,
                allow_native_line_padding,
                next_rule,
            )?;
            child_rules.push(child);
        }
        grammar.push_str(&format!("{rule}: {}\n", child_rules.join(" | ")));
        return Ok(());
    }
    if let Some(kinds) = object.get("type").and_then(Value::as_array) {
        if kinds.len() > 1 {
            let mut child_rules = Vec::with_capacity(kinds.len());
            for kind in kinds {
                let child = fresh_tagged_rule(next_rule);
                let mut branch = object.clone();
                branch.insert("type".to_owned(), kind.clone());
                append_tagged_value_rule(
                    grammar,
                    &child,
                    &Value::Object(branch),
                    close_marker,
                    allow_native_line_padding,
                    next_rule,
                )?;
                child_rules.push(child);
            }
            grammar.push_str(&format!("{rule}: {}\n", child_rules.join(" | ")));
            return Ok(());
        }
    }
    let close = lark_literal(close_marker)?;
    // A newline-led close is itself the line break before the tag.
    let trailing = if close_marker.starts_with('\n') {
        ""
    } else {
        "native_line? "
    };
    if schema_is_string_only(schema) {
        if object.contains_key("pattern") {
            let terminal = append_pattern_terminal(grammar, rule, schema)?;
            grammar.push_str(&format!("{rule}[lazy]: {terminal} {close}\n"));
            return Ok(());
        }
        if let Some(values) = raw_string_constants(schema)? {
            grammar.push_str(&format!("{rule}: "));
            for (index, value) in values.iter().enumerate() {
                if index > 0 {
                    grammar.push_str(" | ");
                }
                if allow_native_line_padding {
                    grammar.push_str(&format!(
                        "native_line? {} {trailing}{close}",
                        lark_literal(value)?
                    ));
                } else {
                    grammar.push_str(&format!("{} {close}", lark_literal(value)?));
                }
            }
            grammar.push('\n');
        } else {
            let repetition = schema_length_repetition(object, "minLength", "maxLength")?;
            grammar.push_str(&format!("{rule}[lazy]: /(.|\\n){repetition}/ {close}\n"));
        }
    } else {
        if allow_native_line_padding {
            grammar.push_str(&format!(
                "{rule}: native_line? %json {} {trailing}{close}\n",
                serde_json::to_string(&grammar_schema(schema))?
            ));
        } else {
            grammar.push_str(&format!(
                "{rule}: %json {} {close}\n",
                serde_json::to_string(&grammar_schema(schema))?
            ));
        }
    }
    Ok(())
}

fn append_minicpm5_value_rule(
    grammar: &mut String,
    rule: &str,
    schema: &Value,
    next_rule: &mut usize,
) -> Result<()> {
    let object = schema.as_object().expect("schema validated");
    if let Some(branches) = schema_union_branches(object) {
        let mut child_rules = Vec::with_capacity(branches.len());
        for branch in branches {
            let child = fresh_tagged_rule(next_rule);
            append_minicpm5_value_rule(grammar, &child, branch, next_rule)?;
            child_rules.push(child);
        }
        grammar.push_str(&format!("{rule}: {}\n", child_rules.join(" | ")));
        return Ok(());
    }
    if let Some(kinds) = object.get("type").and_then(Value::as_array) {
        if kinds.len() > 1 {
            let mut child_rules = Vec::with_capacity(kinds.len());
            for kind in kinds {
                let child = fresh_tagged_rule(next_rule);
                let mut branch = object.clone();
                branch.insert("type".to_owned(), kind.clone());
                append_minicpm5_value_rule(grammar, &child, &Value::Object(branch), next_rule)?;
                child_rules.push(child);
            }
            grammar.push_str(&format!("{rule}: {}\n", child_rules.join(" | ")));
            return Ok(());
        }
    }

    let close = lark_literal("</param>")?;
    if schema_is_string_only(schema) {
        if object.contains_key("pattern") {
            let terminal = append_pattern_terminal(grammar, rule, schema)?;
            let raw_terminal = format!("{terminal}_RAW");
            grammar.push_str(&format!(
                "{raw_terminal}: {terminal} & /[^<\\r\\n&]*/\n\
                 {rule}: {raw_terminal} {close} | \"<![CDATA[\" {terminal} \"]]>\" {close}\n"
            ));
            return Ok(());
        }
        if let Some(values) = raw_string_constants(schema)? {
            grammar.push_str(&format!("{rule}: "));
            for (index, value) in values.iter().enumerate() {
                if index > 0 {
                    grammar.push_str(" | ");
                }
                let encoded = if value
                    .chars()
                    .any(|character| matches!(character, '<' | '&' | '\r' | '\n'))
                {
                    anyhow::ensure!(
                        !value.contains("]]>"),
                        "MiniCPM5 string constant contains the CDATA terminator"
                    );
                    format!("<![CDATA[{value}]]>")
                } else {
                    value.clone()
                };
                grammar.push_str(&format!("{} {close}", lark_literal(&encoded)?));
            }
            grammar.push('\n');
        } else {
            let cdata_rule = fresh_tagged_rule(next_rule);
            let repetition = schema_length_repetition(object, "minLength", "maxLength")?;
            grammar.push_str(&format!(
                "{rule}: /[^<\\r\\n&]{repetition}/ {close} | \"<![CDATA[\" {cdata_rule}\n\
                 {cdata_rule}[lazy]: /(.|\\n){repetition}/ \"]]>\" {close}\n"
            ));
        }
    } else {
        grammar.push_str(&format!(
            "{rule}: %json {} {close}\n",
            serde_json::to_string(&grammar_schema(schema))?
        ));
    }
    Ok(())
}

fn fresh_tagged_rule(next_rule: &mut usize) -> String {
    let rule = format!("tagged_value_{}", *next_rule);
    *next_rule += 1;
    rule
}

fn append_pattern_terminal(grammar: &mut String, rule: &str, schema: &Value) -> Result<String> {
    let object = schema.as_object().expect("schema validated");
    let pattern = string_pattern_body(&object["pattern"])?;
    let repetition = schema_length_repetition(object, "minLength", "maxLength")?;
    let terminal = format!("{}_PATTERN", rule.to_uppercase());
    grammar.push_str(&format!("{terminal}: /{pattern}/ & /(.|\\n){repetition}/"));
    if let Some(values) = raw_string_constants(schema)? {
        anyhow::ensure!(!values.is_empty(), "string enum must not be empty");
        let literals = values
            .iter()
            .map(|value| lark_literal(value))
            .collect::<Result<Vec<_>>>()?;
        grammar.push_str(&format!(" & ({})", literals.join(" | ")));
    }
    grammar.push('\n');
    Ok(terminal)
}

fn schema_requires_json_value_grammar(schema: &Map<String, Value>) -> bool {
    matches!(
        schema.get("additionalProperties"),
        Some(Value::Bool(true) | Value::Object(_))
    ) || [
        "minItems",
        "maxItems",
        "minLength",
        "maxLength",
        "pattern",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
    ]
    .iter()
    .any(|name| schema.contains_key(*name))
}

fn schema_length_repetition(
    schema: &Map<String, Value>,
    minimum_name: &str,
    maximum_name: &str,
) -> Result<String> {
    let minimum = schema
        .get(minimum_name)
        .map(|value| {
            value
                .as_u64()
                .ok_or_else(|| anyhow!("{minimum_name} must be a non-negative integer"))
        })
        .transpose()?
        .unwrap_or(0);
    let maximum = schema
        .get(maximum_name)
        .map(|value| {
            value
                .as_u64()
                .ok_or_else(|| anyhow!("{maximum_name} must be a non-negative integer"))
        })
        .transpose()?;
    Ok(match maximum {
        Some(maximum) if minimum == maximum => format!("{{{minimum}}}"),
        Some(maximum) => format!("{{{minimum},{maximum}}}"),
        None if minimum == 0 => "*".to_owned(),
        None => format!("{{{minimum},}}"),
    })
}

pub fn schema_is_string_only(schema: &Value) -> bool {
    let Some(object) = schema.as_object() else {
        return false;
    };
    if let Some(any_of) = schema_union_branches(object) {
        return !any_of.is_empty() && any_of.iter().all(schema_is_string_only);
    }
    if let Some(values) = object.get("enum").and_then(Value::as_array) {
        return !values.is_empty() && values.iter().all(Value::is_string);
    }
    if let Some(value) = object.get("const") {
        return value.is_string();
    }
    matches!(object.get("type"), Some(Value::String(kind)) if kind == "string")
        || matches!(object.get("type"), Some(Value::Array(kinds)) if !kinds.is_empty() && kinds.iter().all(|kind| kind.as_str() == Some("string")))
}

pub fn schema_accepts_string(schema: &Value) -> bool {
    let Some(object) = schema.as_object() else {
        return false;
    };
    if let Some(any_of) = schema_union_branches(object) {
        return any_of.iter().any(schema_accepts_string);
    }
    if let Some(values) = object.get("enum").and_then(Value::as_array) {
        return values.iter().any(Value::is_string);
    }
    if let Some(value) = object.get("const") {
        return value.is_string();
    }
    matches!(object.get("type"), Some(Value::String(kind)) if kind == "string")
        || matches!(object.get("type"), Some(Value::Array(kinds)) if kinds.iter().any(|kind| kind.as_str() == Some("string")))
}

fn raw_string_constants(schema: &Value) -> Result<Option<Vec<String>>> {
    let Some(mut values) = raw_string_constant_candidates(schema)? else {
        return Ok(None);
    };
    // Native string terminals must honor every conjunct just like the JSON
    // compiler, including bounds/const introduced by reference or allOf lowering.
    values.retain(|text| {
        validate_normalized_schema_value(schema, &Value::String(text.clone())).is_ok()
    });
    anyhow::ensure!(
        !values.is_empty(),
        "string constants cannot satisfy all schema constraints"
    );
    Ok(Some(values))
}

fn raw_string_constant_candidates(schema: &Value) -> Result<Option<Vec<String>>> {
    let object = schema.as_object().expect("schema validated");
    if let Some(any_of) = schema_union_branches(object) {
        let mut result = Vec::new();
        for branch in any_of {
            let Some(values) = raw_string_constants(branch)? else {
                return Ok(None);
            };
            result.extend(values);
        }
        result.sort();
        result.dedup();
        return Ok(Some(result));
    }
    if let Some(values) = object.get("enum").and_then(Value::as_array) {
        return Ok(Some(
            values
                .iter()
                .map(|value| {
                    value
                        .as_str()
                        .map(str::to_owned)
                        .ok_or_else(|| anyhow!("string enum contains non-string value"))
                })
                .collect::<Result<Vec<_>>>()?,
        ));
    }
    if let Some(value) = object.get("const") {
        return Ok(Some(vec![value
            .as_str()
            .ok_or_else(|| anyhow!("string const contains non-string value"))?
            .to_owned()]));
    }
    Ok(None)
}

fn lark_literal(value: &str) -> Result<String> {
    serde_json::to_string(value).context("escape Lark string literal")
}

/// Validate a generated value using the complete standard semantics.
pub fn validate_schema_value(schema: &Value, value: &Value) -> Result<()> {
    crate::core::json_schema::validator(schema)?.validate(value)
}

fn validate_normalized_schema_value(schema: &Value, value: &Value) -> Result<()> {
    validate_schema_value(schema, value)
}

pub fn schema_uses_raw_string(schema: &Value) -> bool {
    schema_is_string_only(schema)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn weather_tool() -> ToolDefinition {
        serde_json::from_value(serde_json::json!({
            "name": "get_weather",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "days": {"type": "integer"}
                },
                "required": ["city"],
                "additionalProperties": false
            }
        }))
        .unwrap()
    }

    fn forecast_tool() -> ToolDefinition {
        serde_json::from_value(serde_json::json!({
            "name": "get_forecast",
            "parameters": {
                "type": "object",
                "properties": {
                    "coordinates": {
                        "type": "array",
                        "items": {"type": "number"}
                    },
                    "options": {
                        "type": "object",
                        "properties": {
                            "units": {"type": "string", "enum": ["metric", "imperial"]}
                        },
                        "required": ["units"],
                        "additionalProperties": false
                    }
                },
                "required": ["coordinates", "options"],
                "additionalProperties": false
            }
        }))
        .unwrap()
    }

    fn ping_tool() -> ToolDefinition {
        serde_json::from_value(serde_json::json!({
            "name": "ping",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": false
            }
        }))
        .unwrap()
    }

    fn omp_bash_tool() -> ToolDefinition {
        serde_json::from_value(serde_json::json!({
            "name": "bash",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "env": {
                        "type": "object",
                        "additionalProperties": {"type": "string"}
                    }
                },
                "required": ["command"],
                "additionalProperties": false
            }
        }))
        .unwrap()
    }

    fn omp_hub_tool() -> ToolDefinition {
        serde_json::from_value(serde_json::json!({
            "name": "hub",
            "parameters": {
                "type": "object",
                "properties": {
                    "op": {"type": "string", "enum": ["start", "stop"]},
                    "name": {"type": "string", "maxLength": 48},
                    "application": {"type": "string", "minLength": 1},
                    "timeout": {"type": "number", "exclusiveMinimum": 0},
                    "env": {
                        "type": "object",
                        "additionalProperties": {"type": "string"}
                    }
                },
                "required": ["op"],
                "additionalProperties": false
            }
        }))
        .unwrap()
    }

    fn omp_ask_tool() -> ToolDefinition {
        serde_json::from_value(serde_json::json!({
            "name": "ask",
            "strict": true,
            "parameters": {
                "type": "object",
                "properties": {
                    "questions": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "options": {
                                    "type": "array",
                                    "items": {
                                        "type": "object",
                                        "properties": {
                                            "label": {"type": "string"},
                                            "description": {
                                                "anyOf": [
                                                    {"type": "string"},
                                                    {"type": "null"}
                                                ]
                                            }
                                        },
                                        "required": ["label", "description"],
                                        "additionalProperties": false
                                    }
                                }
                            },
                            "required": ["options"],
                            "additionalProperties": false
                        }
                    }
                },
                "required": ["questions"],
                "additionalProperties": false
            }
        }))
        .unwrap()
    }

    fn consume_bytes(session: &mut ConstraintSession, bytes: &[u8]) -> Result<()> {
        for (index, &byte) in bytes.iter().enumerate() {
            let mask = session.compute_mask()?;
            anyhow::ensure!(
                mask.is_allowed(u32::from(byte)),
                "byte {byte:#x} at offset {index} is masked"
            );
            session.commit_token(u32::from(byte))?;
        }
        Ok(())
    }

    fn gemma_tokens(value: &str) -> Vec<u32> {
        const SPECIALS: [(&str, u32); 5] = [
            ("<|tool_call>", 256),
            ("<tool_call|>", 257),
            ("<|\"|>", 258),
            ("<|channel>", 259),
            ("<channel|>", 260),
        ];
        let mut tokens = Vec::new();
        let mut remaining = value;
        while !remaining.is_empty() {
            if let Some((marker, token)) = SPECIALS
                .iter()
                .find(|(marker, _)| remaining.starts_with(marker))
            {
                tokens.push(*token);
                remaining = &remaining[marker.len()..];
            } else {
                let ch = remaining.chars().next().expect("remaining non-empty");
                assert!(ch.is_ascii(), "test helper only supports ASCII text");
                tokens.push(u32::from(ch as u8));
                remaining = &remaining[ch.len_utf8()..];
            }
        }
        tokens
    }

    #[test]
    fn qwen_grammar_accepts_text_and_valid_required_tool_call() {
        let tokenizer = ConstraintTokenizer::byte_level().unwrap();
        let plan = tokenizer
            .compile_qwen_tools(&[weather_tool()], &ToolConstraintOptions::default())
            .unwrap();
        let mut text = plan.start_session().unwrap();
        consume_bytes(&mut text, b"ordinary answer").unwrap();
        assert!(text.is_accepting().unwrap());

        let mut tool = plan.start_session().unwrap();
        consume_bytes(
            &mut tool,
            b"thinking\n<tool_call>\n<function=get_weather>\n<parameter=days>2</parameter>\n<parameter=city>Tokyo</parameter>\n</function>\n</tool_call>",
        )
        .unwrap();
        assert!(tool.is_accepting().unwrap());
    }

    #[test]
    fn forced_tool_masks_plain_text_independently_of_strict_schema_mode() {
        let tokenizer = ConstraintTokenizer::byte_level().unwrap();
        for strict in [None, Some(false), Some(true)] {
            let mut tool = weather_tool();
            tool.strict = strict;
            for choice in [
                ToolChoiceConstraint::Required,
                ToolChoiceConstraint::Function("get_weather".into()),
            ] {
                let options = ToolConstraintOptions {
                    choice,
                    allow_parallel_calls: false,
                };
                let plan = tokenizer
                    .compile_qwen_tools(&[tool.clone()], &options)
                    .unwrap();
                let mut session = plan.start_session().unwrap();
                let mask = session.compute_mask().unwrap();
                assert!(!mask.is_allowed(u32::from(b'7')));
                assert!(!mask.is_allowed(u32::from(b'o')));
                consume_bytes(&mut session, b"<tool_call><function=get_weather><parameter=city>Tokyo</parameter></function></tool_call>").unwrap();
                assert!(session.is_accepting().unwrap());
                let reasoning = tokenizer
                    .compile_tools_with_output_and_reasoning(
                        ToolDialect::Qwen35,
                        NativeOutputDialect::Qwen36,
                        &[tool.clone()],
                        &options,
                        None,
                    )
                    .unwrap();
                let mut session = reasoning.start_session().unwrap();
                consume_bytes(&mut session, b"inspect the weather</think>").unwrap();
                let mask = session.compute_mask().unwrap();
                assert!(!mask.is_allowed(u32::from(b'7')));
                consume_bytes(&mut session, b"<tool_call><function=get_weather><parameter=city>Tokyo</parameter></function></tool_call>").unwrap();
                assert!(session.is_accepting().unwrap());
            }
        }
    }

    #[test]
    fn required_choice_rejects_plain_text_and_accepts_one_or_more_calls() {
        let tokenizer = ConstraintTokenizer::byte_level().unwrap();
        let options = ToolConstraintOptions {
            choice: ToolChoiceConstraint::Required,
            allow_parallel_calls: true,
        };
        let plan = tokenizer
            .compile_qwen_tools(&[weather_tool()], &options)
            .unwrap();

        let mut text = plan.start_session().unwrap();
        assert!(consume_bytes(&mut text, b"ordinary answer").is_err());
        assert!(!text.is_accepting().unwrap());

        let call = b"<tool_call><function=get_weather><parameter=city>Tokyo</parameter></function></tool_call>";
        let mut one = plan.start_session().unwrap();
        consume_bytes(&mut one, call).unwrap();
        assert!(one.is_accepting().unwrap());

        let mut two = plan.start_session().unwrap();
        consume_bytes(&mut two, call).unwrap();
        consume_bytes(&mut two, call).unwrap();
        assert!(two.is_accepting().unwrap());
    }

    #[test]
    fn length_completion_policy_only_requires_tool_only_outputs_to_finish() {
        let tokenizer = ConstraintTokenizer::byte_level().unwrap();
        let auto = tokenizer
            .compile_qwen_tools(&[weather_tool()], &ToolConstraintOptions::default())
            .unwrap();
        assert!(!auto
            .start_session()
            .unwrap()
            .requires_accepting_state_at_length());

        for choice in [
            ToolChoiceConstraint::Required,
            ToolChoiceConstraint::Function("get_weather".into()),
        ] {
            let tool_only = tokenizer
                .compile_qwen_tools(
                    &[weather_tool()],
                    &ToolConstraintOptions {
                        choice,
                        allow_parallel_calls: false,
                    },
                )
                .unwrap();
            assert!(tool_only
                .start_session()
                .unwrap()
                .requires_accepting_state_at_length());
            let mut truncated = tool_only.allow_length_truncation().start_session().unwrap();
            assert!(!truncated.requires_accepting_state_at_length());
            assert!(!truncated.is_accepting().unwrap());
        }

        let structured_output = tokenizer
            .compile_json_output(&serde_json::json!({
                "type": "object",
                "properties": {"answer": {"type": "string"}},
                "required": ["answer"],
                "additionalProperties": false
            }))
            .unwrap();
        assert!(!structured_output
            .start_session()
            .unwrap()
            .requires_accepting_state_at_length());
    }

    #[test]
    fn disabled_parallel_calls_allows_zero_or_one_call() {
        let tokenizer = ConstraintTokenizer::byte_level().unwrap();
        let options = ToolConstraintOptions {
            choice: ToolChoiceConstraint::Auto,
            allow_parallel_calls: false,
        };
        let plan = tokenizer
            .compile_qwen_tools(&[weather_tool()], &options)
            .unwrap();
        let call = b"<tool_call><function=get_weather><parameter=city>Tokyo</parameter></function></tool_call>";

        let mut text = plan.start_session().unwrap();
        consume_bytes(&mut text, b"ordinary answer").unwrap();
        assert!(text.is_accepting().unwrap());

        let mut one = plan.start_session().unwrap();
        consume_bytes(&mut one, call).unwrap();
        assert!(one.is_accepting().unwrap());
        let accepted = one
            .validate_tokens(&call.iter().map(|byte| u32::from(*byte)).collect::<Vec<_>>())
            .unwrap();
        assert!(accepted < call.len());
    }

    #[test]
    fn forced_function_allows_exactly_one_selected_call() {
        let tokenizer = ConstraintTokenizer::byte_level().unwrap();
        let options = ToolConstraintOptions {
            choice: ToolChoiceConstraint::Function("get_forecast".into()),
            allow_parallel_calls: true,
        };
        let plan = tokenizer
            .compile_qwen_tools(&[weather_tool(), forecast_tool()], &options)
            .unwrap();
        let weather = b"<tool_call><function=get_weather>";
        let session = plan.start_session().unwrap();
        assert!(
            session
                .validate_tokens(
                    &weather
                        .iter()
                        .map(|byte| u32::from(*byte))
                        .collect::<Vec<_>>()
                )
                .unwrap()
                < weather.len()
        );

        let forecast = b"<tool_call><function=get_forecast><parameter=coordinates>[35.6,139.7]</parameter><parameter=options>{\"units\":\"metric\"}</parameter></function></tool_call>";
        let mut selected = plan.start_session().unwrap();
        consume_bytes(&mut selected, forecast).unwrap();
        assert!(selected.is_accepting().unwrap());
        let accepted = selected
            .validate_tokens(
                &forecast
                    .iter()
                    .map(|byte| u32::from(*byte))
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        assert!(accepted < forecast.len());
    }

    #[test]
    fn qwen_grammar_masks_unknown_function_and_required_close() {
        let tokenizer = ConstraintTokenizer::byte_level().unwrap();
        let plan = tokenizer
            .compile_qwen_tools(&[weather_tool()], &ToolConstraintOptions::default())
            .unwrap();
        let mut session = plan.start_session().unwrap();
        consume_bytes(&mut session, b"<tool_call><function=").unwrap();
        let mask = session.compute_mask().unwrap();
        assert!(mask.is_allowed(u32::from(b'g')));
        assert!(!mask.is_allowed(u32::from(b'x')));

        let mut missing = plan.start_session().unwrap();
        consume_bytes(&mut missing, b"<tool_call><function=get_weather>").unwrap();
        let accepted = missing
            .validate_tokens(
                b"</function>"
                    .iter()
                    .map(|b| u32::from(*b))
                    .collect::<Vec<_>>()
                    .as_slice(),
            )
            .unwrap();
        assert!(accepted < "</function>".len());
    }

    #[test]
    fn llama_grammar_discriminates_text_and_enforces_single_json_call() {
        let tokenizer = ConstraintTokenizer::byte_level().unwrap();
        let auto = tokenizer
            .compile_llama_tools(&[weather_tool()], &ToolConstraintOptions::default())
            .unwrap();
        let mut text = auto.start_session().unwrap();
        consume_bytes(&mut text, b"  ordinary answer").unwrap();
        assert!(text.is_accepting().unwrap());

        let valid = br#" {"name":"get_weather","parameters":{"city":"Tokyo","days":2}} "#;
        let mut call = auto.start_session().unwrap();
        consume_bytes(&mut call, valid).unwrap();
        assert!(call.is_accepting().unwrap());

        let malformed_text = b"  {not a tool call";
        let malformed_tokens = malformed_text
            .iter()
            .copied()
            .map(u32::from)
            .collect::<Vec<_>>();
        let session = auto.start_session().unwrap();
        assert!(session.validate_tokens(&malformed_tokens).unwrap() < malformed_tokens.len());

        let missing_required = br#"{"name":"get_weather","parameters":{"days":2}}"#;
        let missing_tokens = missing_required
            .iter()
            .copied()
            .map(u32::from)
            .collect::<Vec<_>>();
        let session = auto.start_session().unwrap();
        assert!(session.validate_tokens(&missing_tokens).unwrap() < missing_tokens.len());

        let required = tokenizer
            .compile_llama_tools(
                &[weather_tool()],
                &ToolConstraintOptions {
                    choice: ToolChoiceConstraint::Required,
                    allow_parallel_calls: true,
                },
            )
            .unwrap();
        let plain_tokens = b"ordinary answer"
            .iter()
            .copied()
            .map(u32::from)
            .collect::<Vec<_>>();
        let session = required.start_session().unwrap();
        assert_eq!(session.validate_tokens(&plain_tokens).unwrap(), 0);

        let twice = [valid.as_slice(), valid.as_slice()].concat();
        let twice_tokens = twice.iter().copied().map(u32::from).collect::<Vec<_>>();
        let session = required.start_session().unwrap();
        assert!(session.validate_tokens(&twice_tokens).unwrap() < twice_tokens.len());
    }

    #[test]
    fn llama_grammar_forces_function_and_nested_parameter_schema() {
        let tokenizer = ConstraintTokenizer::byte_level().unwrap();
        let forced = tokenizer
            .compile_llama_tools(
                &[weather_tool(), forecast_tool()],
                &ToolConstraintOptions {
                    choice: ToolChoiceConstraint::Function("get_forecast".into()),
                    allow_parallel_calls: true,
                },
            )
            .unwrap();
        let valid = br#"{"name":"get_forecast","parameters":{"coordinates":[35.6,139.7],"options":{"units":"metric"}}}"#;
        let mut session = forced.start_session().unwrap();
        consume_bytes(&mut session, valid).unwrap();
        assert!(session.is_accepting().unwrap());

        let invalid = br#"{"name":"get_forecast","parameters":{"coordinates":[35.6,139.7],"options":{"units":"kelvin"}}}"#;
        let tokens = invalid.iter().copied().map(u32::from).collect::<Vec<_>>();
        let session = forced.start_session().unwrap();
        assert!(session.validate_tokens(&tokens).unwrap() < tokens.len());

        let weather = br#"{"name":"get_weather","parameters":{"city":"Tokyo"}}"#;
        let tokens = weather.iter().copied().map(u32::from).collect::<Vec<_>>();
        let session = forced.start_session().unwrap();
        assert!(session.validate_tokens(&tokens).unwrap() < tokens.len());
    }

    #[test]
    fn minicpm5_grammar_accepts_plain_cdata_and_typed_arguments() {
        let tokenizer = ConstraintTokenizer::byte_level().unwrap();
        let auto = tokenizer
            .compile_minicpm5_tools(&[weather_tool()], &ToolConstraintOptions::default())
            .unwrap();

        let mut text = auto.start_session().unwrap();
        consume_bytes(&mut text, b"ordinary answer").unwrap();
        assert!(text.is_accepting().unwrap());

        let mut direct = auto.start_session().unwrap();
        consume_bytes(
            &mut direct,
            b"<function name=\"get_weather\"><param name=\"days\">2</param><param name=\"city\">Tokyo</param></function>",
        )
        .unwrap();
        assert!(direct.is_accepting().unwrap());

        let mut cdata = auto.start_session().unwrap();
        consume_bytes(
            &mut cdata,
            b"<function name=\"get_weather\"><param name=\"city\"><![CDATA[Tokyo\n<&]]></param></function>",
        )
        .unwrap();
        assert!(cdata.is_accepting().unwrap());
    }

    #[test]
    fn minicpm5_grammar_enforces_required_parallel_and_forced_function_semantics() {
        let tokenizer = ConstraintTokenizer::byte_level().unwrap();
        let required = tokenizer
            .compile_minicpm5_tools(
                &[weather_tool()],
                &ToolConstraintOptions {
                    choice: ToolChoiceConstraint::Required,
                    allow_parallel_calls: true,
                },
            )
            .unwrap();
        let mut plain = required.start_session().unwrap();
        assert!(consume_bytes(&mut plain, b"ordinary answer").is_err());
        assert!(!plain.is_accepting().unwrap());

        let call = b"<function name=\"get_weather\"><param name=\"city\">Tokyo</param></function>";
        let mut parallel = required.start_session().unwrap();
        consume_bytes(&mut parallel, call).unwrap();
        consume_bytes(&mut parallel, b"\n").unwrap();
        consume_bytes(&mut parallel, call).unwrap();
        assert!(parallel.is_accepting().unwrap());

        let serial = tokenizer
            .compile_minicpm5_tools(
                &[weather_tool()],
                &ToolConstraintOptions {
                    choice: ToolChoiceConstraint::Required,
                    allow_parallel_calls: false,
                },
            )
            .unwrap();
        let mut one = serial.start_session().unwrap();
        consume_bytes(&mut one, call).unwrap();
        assert!(one.is_accepting().unwrap());
        let second = call.iter().copied().map(u32::from).collect::<Vec<_>>();
        assert!(one.validate_tokens(&second).unwrap() < second.len());

        let forced = tokenizer
            .compile_minicpm5_tools(
                &[weather_tool(), forecast_tool()],
                &ToolConstraintOptions {
                    choice: ToolChoiceConstraint::Function("get_forecast".into()),
                    allow_parallel_calls: true,
                },
            )
            .unwrap();
        let valid = b"<function name=\"get_forecast\"><param name=\"coordinates\">[35.6,139.7]</param><param name=\"options\">{\"units\":\"metric\"}</param></function>";
        let mut selected = forced.start_session().unwrap();
        consume_bytes(&mut selected, valid).unwrap();
        assert!(selected.is_accepting().unwrap());

        let weather = call.iter().copied().map(u32::from).collect::<Vec<_>>();
        assert!(
            forced
                .start_session()
                .unwrap()
                .validate_tokens(&weather)
                .unwrap()
                < weather.len()
        );
    }

    #[test]
    fn tagged_grammars_accept_parameterless_functions_without_parametric_state() {
        let tokenizer = ConstraintTokenizer::byte_level().unwrap();
        let options = ToolConstraintOptions {
            choice: ToolChoiceConstraint::Required,
            allow_parallel_calls: false,
        };

        let qwen = tokenizer
            .compile_qwen_tools(&[ping_tool()], &options)
            .unwrap();
        let mut qwen_session = qwen.start_session().unwrap();
        consume_bytes(
            &mut qwen_session,
            b"<tool_call><function=ping></function></tool_call>",
        )
        .unwrap();
        assert!(qwen_session.is_accepting().unwrap());

        let minicpm5 = tokenizer
            .compile_minicpm5_tools(&[ping_tool()], &options)
            .unwrap();
        let mut minicpm5_session = minicpm5.start_session().unwrap();
        consume_bytes(
            &mut minicpm5_session,
            b"<function name=\"ping\"></function>",
        )
        .unwrap();
        assert!(minicpm5_session.is_accepting().unwrap());
    }

    #[test]
    fn root_schema_dialect_declarations_preserve_tool_and_output_constraints() {
        let tokenizer = ConstraintTokenizer::byte_level().unwrap();
        for dialect in [
            "http://json-schema.org/draft-07/schema#",
            "https://json-schema.org/draft-07/schema",
            "https://json-schema.org/draft/2019-09/schema",
            "https://json-schema.org/draft/2020-12/schema#",
        ] {
            // A synthetic call-graph tool, not a captured aft_callgraph definition.
            let tool = ToolDefinition {
                name: "aft_callgraph".into(),
                description: None,
                strict: Some(true),
                parameters: serde_json::json!({
                    "$schema": dialect,
                    "type": "object",
                    "properties": {
                        "symbol": {"type":"string", "pattern":"^fn_", "minLength":4},
                        "depth": {"type":"integer", "minimum":1, "maximum":3}
                    },
                    "required": ["symbol", "depth"],
                    "additionalProperties": false
                }),
            };
            validate_tool_schemas(std::slice::from_ref(&tool)).unwrap();
            validate_strict_tool_schema(&tool).unwrap();
            validate_json_output_schema(&tool.parameters, true).unwrap();
            let valid = serde_json::json!({"symbol":"fn_main", "depth":2});
            validate_schema_value(&tool.parameters, &valid).unwrap();
            let plan = tokenizer.compile_json_output(&tool.parameters).unwrap();
            let mut session = plan.start_session().unwrap();
            consume_bytes(&mut session, valid.to_string().as_bytes()).unwrap();
            assert!(session.is_accepting().unwrap());
            tokenizer
                .compile_qwen_tools(
                    std::slice::from_ref(&tool),
                    &ToolConstraintOptions::default(),
                )
                .unwrap();
            for invalid in [
                serde_json::json!({"symbol":"other", "depth":2}),
                serde_json::json!({"symbol":"fn_main", "depth":0}),
                serde_json::json!({"symbol":"fn_main", "depth":4}),
                serde_json::json!({"symbol":"fn_main", "depth":2, "extra":true}),
            ] {
                assert!(validate_schema_value(&tool.parameters, &invalid).is_err());
                let mut session = plan.start_session().unwrap();
                assert!(
                    consume_bytes(&mut session, invalid.to_string().as_bytes()).is_err()
                        || !session.is_accepting().unwrap()
                );
            }
        }
    }

    #[test]
    fn aft_opencode_callgraph_schema_preserves_real_argument_constraints() {
        // @cortexkit/aft-opencode 0.63.5, gitHead 8c774d6de0f3f72c1074c0679aa1f8dea15f7b81;
        // generated from src/tools/navigation.ts with its bundled Zod 4.1.8.
        let schema: Value = serde_json::from_str(include_str!(
            "../../../ironmlx/tests/fixtures/api_contract_sdk/aft_opencode_callgraph_schema.json"
        ))
        .unwrap();
        let tool = ToolDefinition {
            name: "aft_callgraph".into(),
            description: None,
            parameters: schema.clone(),
            strict: None,
        };
        validate_tool_schemas(std::slice::from_ref(&tool)).unwrap();
        let tokenizer = ConstraintTokenizer::byte_level().unwrap();
        tokenizer
            .compile_qwen_tools(
                std::slice::from_ref(&tool),
                &ToolConstraintOptions::default(),
            )
            .unwrap();
        let plan = tokenizer.compile_json_output(&schema).unwrap();
        let valid =
            serde_json::json!({"op":"callers", "path":"src/main.rs", "symbol":"main", "depth":2});
        validate_schema_value(&schema, &valid).unwrap();
        let mut session = plan.start_session().unwrap();
        consume_bytes(&mut session, valid.to_string().as_bytes()).unwrap();
        assert!(session.is_accepting().unwrap());
        for (field, value) in [
            ("op", serde_json::json!("delete")),
            ("depth", serde_json::json!(0)),
            ("depth", serde_json::json!(1.5)),
            ("includeTests", serde_json::json!("yes")),
        ] {
            let mut invalid = valid.clone();
            invalid[field] = value;
            assert!(validate_schema_value(&schema, &invalid).is_err());
        }
    }

    #[test]
    fn strict_mode_checks_objects_behind_complex_local_references() {
        let schema = serde_json::json!({
            "$defs":{"child":{"type":"object","properties":{"value":{"type":"string"}}}},
            "type":"object","properties":{"child":{"$ref":"#/$defs/child"}},
            "required":["child"],"additionalProperties":false,
            "if":{"required":["child"]},"then":{"required":["child"]}
        });
        validate_json_output_schema(&schema, false).unwrap();
        let error = validate_json_output_schema(&schema, true).unwrap_err();
        assert!(error.to_string().contains("additionalProperties=false"));
    }

    #[test]
    fn schema_dialect_declarations_reject_invalid_or_unsupported_semantics() {
        let schema = serde_json::json!({
            "type":"object", "properties":{}, "additionalProperties":false
        });
        for declaration in [
            Value::Null,
            serde_json::json!(true),
            serde_json::json!(7),
            serde_json::json!(""),
            serde_json::json!("https://example.com/custom-schema"),
        ] {
            let mut invalid = schema.clone();
            invalid["$schema"] = declaration.clone();
            assert!(
                validate_json_output_schema(&invalid, false).is_err(),
                "{declaration}"
            );
        }
        let mut nested = schema.clone();
        nested["properties"]["child"] = serde_json::json!({
            "$schema":"https://json-schema.org/draft/2020-12/schema", "type":"string"
        });
        assert!(validate_json_output_schema(&nested, false).is_ok());
        let mut invalid = schema.clone();
        invalid["$dynamicRef"] = serde_json::json!(false);
        assert!(validate_json_output_schema(&invalid, false).is_err());
        let mut supported = schema.clone();
        supported["unevaluatedProperties"] = serde_json::json!(false);
        validate_json_output_schema(&supported, false).unwrap();
    }

    fn referenced_count_schema() -> Value {
        serde_json::json!({
            "$schema":"https://json-schema.org/draft/2020-12/schema",
            "$defs": {
                "count": {"type":"integer", "allOf":[{"minimum":1},{"maximum":3}]},
                "input": {"type":"object", "properties":{"count":{"$ref":"#/$defs/count"}},
                    "required":["count"], "additionalProperties":false}
            },
            "$ref":"#/$defs/input",
            "$comment":"Shared arguments from a plugin converter"
        })
    }

    #[test]
    fn draft2020_reference_and_intersection_constraints_survive_decoding_and_validation() {
        let schema = referenced_count_schema();
        validate_json_output_schema(&schema, true).unwrap();
        let normalized = normalize_json_schema(&schema).unwrap();
        assert_eq!(normalized["properties"]["count"]["minimum"], 1);
        assert_eq!(normalized["properties"]["count"]["maximum"], 3);
        let tokenizer = ConstraintTokenizer::byte_level().unwrap();
        let plan = tokenizer.compile_json_output(&schema).unwrap();
        for (text, valid) in [
            (r#"{"count":2}"#, true),
            (r#"{"count":0}"#, false),
            (r#"{"count":4}"#, false),
            (r#"{"count":"2"}"#, false),
            (r#"{}"#, false),
            (r#"{"count":2,"extra":1}"#, false),
        ] {
            let value: Value = serde_json::from_str(text).unwrap();
            assert_eq!(
                validate_schema_value(&schema, &value).is_ok(),
                valid,
                "{text}"
            );
            let mut session = plan.start_session().unwrap();
            let accepted = consume_bytes(&mut session, text.as_bytes()).is_ok()
                && session.is_accepting().unwrap();
            assert_eq!(accepted, valid, "{text}");
        }
    }

    #[test]
    fn draft2020_local_references_work_in_every_native_tool_dialect() {
        use crate::core::tool_calling::ToolCallParser;
        let tool = ToolDefinition {
            name: "count".into(),
            description: None,
            parameters: referenced_count_schema(),
            strict: Some(true),
        };
        let tools = std::slice::from_ref(&tool);
        validate_tool_schemas(tools).unwrap();
        validate_strict_tool_schema(&tool).unwrap();
        let options = ToolConstraintOptions {
            choice: ToolChoiceConstraint::Required,
            allow_parallel_calls: false,
        };
        let tokenizer = ConstraintTokenizer::byte_level().unwrap();
        for dialect in [
            ToolDialect::Qwen35,
            ToolDialect::Qwen4,
            ToolDialect::Glm,
            ToolDialect::Llama,
            ToolDialect::MiniCpmV46,
            ToolDialect::MiniCpm5,
            ToolDialect::Gemma,
        ] {
            let make_output = |count| {
                match dialect {
                ToolDialect::Qwen35 | ToolDialect::MiniCpmV46 => format!("<tool_call><function=count><parameter=count>{count}</parameter></function></tool_call>"),
                ToolDialect::Qwen4 => format!("<tool_call>\n<function=count>\n<parameter=count>\n{count}\n</parameter>\n</function>\n</tool_call>"),
                ToolDialect::Glm => format!("<tool_call>count<arg_key>count</arg_key><arg_value>{count}</arg_value></tool_call>"),
                ToolDialect::Llama => format!("{{\"name\":\"count\",\"parameters\":{{\"count\":{count}}}}}"),
                ToolDialect::MuseGlimmer => unreachable!("not in this matrix"),
                ToolDialect::Inkling2 => format!("<|message_model|>count<|content_invoke_tool_json|>{{\"name\":\"count\",\"args\":{{\"count\":{count}}}}}<|end_message|>"),
                ToolDialect::MiniCpm5 => format!("<function name=\"count\"><param name=\"count\">{count}</param></function>"),
                ToolDialect::Gemma => format!("<|tool_call>call:count{{count:{count}}}<tool_call|>"),
            }
            };
            let plan = match dialect {
                ToolDialect::Qwen35 | ToolDialect::MiniCpmV46 => {
                    tokenizer.compile_qwen_tools(tools, &options)
                }
                ToolDialect::Qwen4 => {
                    tokenizer.compile_qwen_dialect_tools(dialect, tools, &options, None)
                }
                ToolDialect::Glm => tokenizer.compile_glm_tools(tools, &options),
                ToolDialect::Llama => tokenizer.compile_llama_tools(tools, &options),
                ToolDialect::Inkling2 => tokenizer.compile_inkling_tools(tools, &options),
                ToolDialect::MuseGlimmer => {
                    tokenizer.compile_muse_glimmer_tools(tools, &options, None)
                }
                ToolDialect::MiniCpm5 => tokenizer.compile_minicpm5_tools(tools, &options),
                ToolDialect::Gemma => ConstraintTokenizer::byte_level_gemma()
                    .unwrap()
                    .compile_gemma_tools(tools, &options),
            }
            .unwrap();
            for (count, valid) in [(2, true), (0, false), (4, false)] {
                let text = make_output(count);
                let mut session = plan.start_session().unwrap();
                let tokens = if dialect == ToolDialect::Gemma {
                    gemma_tokens(&text)
                } else {
                    text.bytes().map(u32::from).collect()
                };
                let accepted =
                    session.commit_tokens(&tokens).is_ok() && session.is_accepting().unwrap();
                assert_eq!(accepted, valid, "{dialect:?}: {text}");
                let mut parser = ToolCallParser::new(dialect, "schema-test", tools).unwrap();
                let parsed = parser.push(&text).and_then(|_| parser.finish());
                assert_eq!(parsed.is_ok(), valid, "parser {dialect:?}: {text}");
            }
        }
    }

    /// Token ids of `value` on [`ConstraintTokenizer::byte_level_with_markers`]:
    /// markers become their special token, everything else bytes.
    fn marked_tokens(markers: &[&str], value: &str) -> Vec<u32> {
        let mut tokens = Vec::new();
        let mut rest = value;
        while !rest.is_empty() {
            if let Some((index, marker)) = markers
                .iter()
                .enumerate()
                .find(|(_, marker)| rest.starts_with(**marker))
            {
                tokens.push(256 + index as u32);
                rest = &rest[marker.len()..];
            } else {
                tokens.push(u32::from(rest.as_bytes()[0]));
                rest = &rest[1..];
            }
        }
        tokens
    }

    fn inkling_tokens(value: &str) -> Vec<u32> {
        marked_tokens(&INKLING_TEST_MARKERS, value)
    }

    #[test]
    fn muse_glimmer_turns_address_each_message_and_guard_their_arguments() {
        const MARKERS: &[&str] = &["<|start|>", "<|message|>", "<|eom|>"];
        const NEXT: &str = "<|eom|><|start|>assistant";
        let tool = |name: &str| ToolDefinition {
            name: name.into(),
            description: None,
            parameters: serde_json::json!({
                "type":"object",
                "properties":{
                    "note & \"tag\"":{"type":"string"},
                    "count":{"type":"integer"},
                    "rows":{"type":"array","items":{"type":"integer"}}
                },
                "required":["count"],"additionalProperties":false
            }),
            strict: None,
        };
        let tools = [tool("save"), tool("load")];
        let tokenizer = ConstraintTokenizer::byte_level_with_markers(MARKERS).unwrap();
        let call = |name: &str, parameters: &str| {
            format!(
                " to={name}<|message|><atem:function_calls>\n<atem:invoke name=\"{name}\">\n{parameters}</atem:invoke>\n</atem:function_calls>"
            )
        };
        let count = "<atem:parameter name=\"count\">2</atem:parameter>\n";
        let note =
            "<atem:parameter name=\"note &amp; &quot;tag&quot;\">a <b>\n\"c\" </atem:parameter>\n";
        let rows = "<atem:parameter name=\"rows\">[1, 2]</atem:parameter>\n";
        let save = call("save", &format!("{note}{count}{rows}"));
        let load = call("load", count);
        let answer = " to=user<|message|>Done.";
        let commentary = format!(" to=commentary<|message|>Saving.{NEXT}");
        let thought = format!(" to=self<|message|>Plan it.{NEXT}");
        let accepts = |plan: &ConstraintPlan, text: &str| {
            let mut session = plan.start_session().unwrap();
            session.commit_tokens(&marked_tokens(MARKERS, text)).is_ok()
                && session.is_accepting().unwrap()
        };
        let options = |choice, allow_parallel_calls| ToolConstraintOptions {
            choice,
            allow_parallel_calls,
        };

        let auto = options(ToolChoiceConstraint::Auto, true);
        let plan = tokenizer
            .compile_muse_glimmer_tools(&tools, &auto, None)
            .unwrap();
        for (text, valid) in [
            (answer.to_owned(), true),
            (save.clone(), true),
            (format!("{commentary}{save}"), true),
            (format!("{commentary}{answer}"), true),
            (format!("{save}{NEXT}{commentary}{load}"), true),
            // Reasoning is off, a required argument is missing, a value has
            // the wrong type, the header is missing.
            (format!("{thought}{save}"), false),
            (call("save", note), false),
            (call("save", &count.replace('2', "two")), false),
            ("Done.".to_owned(), false),
            (format!("{save}{NEXT}"), false),
        ] {
            assert_eq!(accepts(&plan, &text), valid, "{text}");
        }
        let single = tokenizer
            .compile_muse_glimmer_tools(
                &tools,
                &options(ToolChoiceConstraint::Function("load".into()), true),
                None,
            )
            .unwrap();
        assert!(accepts(&single, &load));
        for text in [answer, &save, &format!("{load}{NEXT}{load}")] {
            assert!(!accepts(&single, text), "{text}");
        }

        let reasoning = tokenizer
            .compile_tools_with_output_and_reasoning(
                ToolDialect::MuseGlimmer,
                NativeOutputDialect::MuseGlimmer,
                &tools,
                &auto,
                None,
            )
            .unwrap();
        for text in [
            format!("{thought}{thought}{commentary}{thought}{save}{NEXT}{thought}{load}"),
            format!("{thought}{answer}"),
            save.clone(),
        ] {
            assert!(accepts(&reasoning, &text), "{text}");
        }

        let schema = serde_json::json!({
            "type":"object","properties":{"ok":{"type":"boolean"}},
            "required":["ok"],"additionalProperties":false
        });
        let json = " to=user<|message|>{\"ok\":true}";
        let output = tokenizer
            .compile_json_output_with_reasoning(&schema, NativeOutputDialect::MuseGlimmer)
            .unwrap();
        let either = tokenizer
            .compile_muse_glimmer_tools(&tools, &auto, Some(&schema))
            .unwrap();
        assert!(accepts(&output, &format!("{thought}{json}")));
        assert!(accepts(&output, json));
        assert!(!accepts(&output, answer));
        assert!(accepts(&either, json));
        assert!(accepts(&either, &format!("{save}{NEXT}{load}")));
        assert!(!accepts(&either, answer));

        let reserved = tokenizer
            .compile_muse_glimmer_tools(&[tool("user")], &auto, None)
            .unwrap_err();
        assert!(reserved.to_string().contains("rename the tool"));
    }

    #[test]
    fn inkling_channel_markers_are_special_tokens_no_text_or_json_can_hold() {
        let tool = ToolDefinition {
            name: "count".into(),
            description: None,
            parameters: serde_json::json!({
                "type":"object","properties":{"note":{"type":"string"}},
                "required":["note"],"additionalProperties":false
            }),
            strict: Some(true),
        };
        let options = ToolConstraintOptions {
            choice: ToolChoiceConstraint::Auto,
            allow_parallel_calls: true,
        };
        let tokenizer =
            ConstraintTokenizer::byte_level_with_markers(&INKLING_TEST_MARKERS).unwrap();
        let plan = tokenizer
            .compile_inkling_tools(std::slice::from_ref(&tool), &options)
            .unwrap();
        let text = "<|message_model|><|content_text|>Saving it.<|end_message|>";
        let call = "<|message_model|>count<|content_invoke_tool_json|>{\"name\":\"count\",\"args\":{\"note\":\"ok\"}}<|end_message|>";
        let end = 256 + 4;
        let mut spelled = inkling_tokens("<|message_model|><|content_text|>a ");
        spelled.extend("<|end_message|>".bytes().map(u32::from));
        spelled.push(end);
        let mut in_string = inkling_tokens(
            "<|message_model|>count<|content_invoke_tool_json|>{\"name\":\"count\",\"args\":{\"note\":\"o",
        );
        in_string.push(end);
        for (tokens, accepted, case) in [
            (inkling_tokens(text), true, "text"),
            (
                inkling_tokens(&format!("{text}{call}")),
                true,
                "text then call",
            ),
            (inkling_tokens(&format!("{call}{call}")), true, "two calls"),
            // A message ends at its marker: nothing may follow the reply.
            (
                inkling_tokens(&format!("{text}<|end_message|>")),
                false,
                "second end",
            ),
            (
                inkling_tokens(&format!("{text}<|message_model|><|content_thinking|>")),
                false,
                "thinking after text",
            ),
            (
                inkling_tokens(&format!("{call}{text}")),
                false,
                "text after call",
            ),
            // Spelling the marker in bytes is only text, then the real one ends.
            (spelled, true, "spelled marker is text"),
            // The marker cannot sit inside a JSON string.
            (in_string, false, "marker inside JSON string"),
        ] {
            let mut session = plan.start_session().unwrap();
            let ok = session.commit_tokens(&tokens).is_ok() && session.is_accepting().unwrap();
            assert_eq!(ok, accepted, "{case}");
        }
        let reasoning = tokenizer
            .compile_tools_with_output_and_reasoning(
                ToolDialect::Inkling2,
                NativeOutputDialect::Inkling2,
                std::slice::from_ref(&tool),
                &options,
                None,
            )
            .unwrap();
        let thought = "<|message_model|><|content_thinking|>Plan it.<|end_message|>";
        let mut session = reasoning.start_session().unwrap();
        assert!(session
            .commit_tokens(&inkling_tokens(&format!("{thought}{call}")))
            .is_ok());
        assert!(session.is_accepting().unwrap());
    }

    #[test]
    fn draft2020_string_intersections_preserve_enum_length_and_const_during_native_decoding() {
        let tool = ToolDefinition {
            name: "label".into(),
            description: None,
            strict: None,
            parameters: serde_json::json!({
                "$defs":{"text":{"type":"string","enum":["a","bb","cc","ddd"],
                    "allOf":[{"minLength":2},{"maxLength":2},{"const":"bb"}]}},
                "type":"object","properties":{"text":{"$ref":"#/$defs/text"}},
                "required":["text"],"additionalProperties":false
            }),
        };
        let options = ToolConstraintOptions {
            choice: ToolChoiceConstraint::Required,
            allow_parallel_calls: false,
        };
        let tools = std::slice::from_ref(&tool);
        let tokenizer = ConstraintTokenizer::byte_level().unwrap();
        let plans = [
            tokenizer.compile_qwen_tools(tools, &options).unwrap(),
            tokenizer.compile_glm_tools(tools, &options).unwrap(),
            tokenizer.compile_minicpm5_tools(tools, &options).unwrap(),
        ];
        for text in ["a", "bb", "cc", "ddd"] {
            let outputs = [format!("<tool_call><function=label><parameter=text>{text}</parameter></function></tool_call>"),
                format!("<tool_call>label<arg_key>text</arg_key><arg_value>{text}</arg_value></tool_call>"),
                format!("<function name=\"label\"><param name=\"text\">{text}</param></function>")];
            for (plan, output) in plans.iter().zip(outputs) {
                let mut session = plan.start_session().unwrap();
                let accepted = consume_bytes(&mut session, output.as_bytes()).is_ok()
                    && session.is_accepting().unwrap();
                assert_eq!(accepted, text == "bb", "{output}");
            }
        }
    }

    #[test]
    fn draft2020_annotations_are_validated_without_becoming_constraints() {
        let schema = serde_json::json!({"type":"object","properties":{"label":{
            "type":"string","deprecated":true,"readOnly":false,"writeOnly":true,"$comment":"metadata"
        }},"additionalProperties":false});
        validate_json_output_schema(&schema, false).unwrap();
        validate_schema_value(&schema, &serde_json::json!({"label":"any"})).unwrap();
        for (key, value) in [
            ("$comment", serde_json::json!(false)),
            ("deprecated", serde_json::json!("true")),
            ("readOnly", serde_json::json!(0)),
            ("writeOnly", serde_json::json!({})),
        ] {
            let mut invalid = schema.clone();
            invalid["properties"]["label"][key] = value;
            assert!(validate_json_output_schema(&invalid, false).is_err());
        }
    }

    #[test]
    fn draft2020_selected_official_suite_groups_preserve_instance_semantics() {
        for source in [
            include_str!(
                "../../tests/fixtures/json-schema-test-suite/draft2020-12-compatibility.json"
            ),
            include_str!("../../tests/fixtures/json-schema-test-suite/draft2020-12-numbers.json"),
        ] {
            let fixture: Value = serde_json::from_str(source).unwrap();
            for entry in fixture["groups"].as_array().unwrap() {
                let group = &entry["group"];
                let schema = normalize_json_schema(&group["schema"]).unwrap();
                for test in group["tests"].as_array().unwrap() {
                    assert_eq!(
                        validate_schema_value(&schema, &test["data"]).is_ok(),
                        test["valid"].as_bool().unwrap(),
                        "{} / {}",
                        group["description"],
                        test["description"]
                    );
                }
            }
        }
    }

    #[test]
    fn draft2020_numbers_preserve_nested_equality_and_decoder_validation_agreement() {
        let schema = serde_json::json!({"type":"object","properties":{
            "count":{"type":"integer","const":-2.0},
            "nested":{"enum":[{"a":[1,0]}]}
        },"required":["count","nested"],"additionalProperties":false});
        let value = serde_json::json!({"count":-2,"nested":{"a":[1.0,-0.0]}});
        validate_json_output_schema(&schema, true).unwrap();
        validate_schema_value(&schema, &value).unwrap();
        let plan = ConstraintTokenizer::byte_level()
            .unwrap()
            .compile_json_output(&schema)
            .unwrap();
        let mut session = plan.start_session().unwrap();
        consume_bytes(&mut session, br#"{"count":-2,"nested":{"a":[1,0]}}"#).unwrap();
        assert!(session.is_accepting().unwrap());
        validate_schema_value(
            &schema,
            &serde_json::from_str::<Value>(r#"{"count":-2,"nested":{"a":[1,0]}}"#).unwrap(),
        )
        .unwrap();
        for (schema, data, valid) in [
            (
                serde_json::json!({"const":9007199254740993_u64}),
                serde_json::json!(9007199254740992.0),
                false,
            ),
            (
                serde_json::json!({"const":18446744073709551615_u64}),
                serde_json::json!(18446744073709551616.0),
                false,
            ),
            (
                serde_json::json!({"type":"integer"}),
                serde_json::json!(1e20),
                true,
            ),
            (
                serde_json::json!({"type":"integer"}),
                serde_json::json!(-0.0),
                true,
            ),
            (
                serde_json::json!({"type":"integer"}),
                serde_json::json!(1.01),
                false,
            ),
            (
                serde_json::json!({"const":0}),
                serde_json::json!(false),
                false,
            ),
        ] {
            assert_eq!(
                validate_schema_value(&schema, &data).is_ok(),
                valid,
                "{schema}: {data}"
            );
        }
    }

    #[test]
    fn draft2020_pointer_escaping_and_literal_data_are_not_confused_with_schema_nodes() {
        let schema = serde_json::json!({
            "$defs": {"a/b~c%\"": {"type":"string", "enum":["yes"]}},
            "type":"object", "properties":{
                "$ref":{"$ref":"#/$defs/a~1b~0c%25%22"},
                "literal":{"const":{"$ref":"unchanged", "allOf":[false], "$defs":{"x":1}}}
            }, "required":["$ref","literal"], "additionalProperties":false
        });
        let value = serde_json::json!({"$ref":"yes", "literal":{"$ref":"unchanged", "allOf":[false], "$defs":{"x":1}}});
        validate_json_output_schema(&schema, true).unwrap();
        validate_schema_value(&schema, &value).unwrap();
        let mut invalid = value.clone();
        invalid["$ref"] = serde_json::json!("no");
        assert!(validate_schema_value(&schema, &invalid).is_err());
    }

    #[test]
    fn draft2020_unsupported_reference_and_intersection_semantics_are_rejected() {
        for schema in [
            serde_json::json!({"$ref":false}),
            serde_json::json!({"$defs":{"a":{"type":"string"}},"$ref":"%23/$defs/a"}),
            serde_json::json!({"$defs":{"a":{"type":"string"}},"$ref":"#/$defs/a%ZZ"}),
            serde_json::json!({"$ref":"https://example.invalid/schema"}),
            serde_json::json!({"$ref":"file:///private/schema.json"}),
            serde_json::json!({"$ref":"#anchor"}),
            serde_json::json!({"$defs":{"a":{"$ref":"#/$defs/b"},"b":{"$ref":"#/$defs/a"}},"$ref":"#/$defs/a"}),
            serde_json::json!({"$defs":{"a":{"type":"string"}},"$ref":"#/$defs/missing"}),
            serde_json::json!({"$defs":{"a":{"type":"string"}},"$ref":"#/$defs/a~2"}),
            serde_json::json!({"$schema":"http://json-schema.org/draft-07/schema#","$defs":{"a":{"type":"string"}},"$ref":"#/$defs/a","minLength":2}),
            serde_json::json!({"type":"object","allOf":[{"properties":{"a":{"type":"string"}},"additionalProperties":false},{"properties":{"b":{"type":"string"}}}]}),
            serde_json::json!({"type":"integer","allOf":[{"minimum":1},{"minimum":2}]}),
            serde_json::json!({"$defs":{"a":{"anyOf":[{"type":"string"},{"type":"integer"}]}},"$ref":"#/$defs/a","type":"string"}),
            serde_json::json!({"type":"object","properties":{},"$defs":{"unused":{"$id":"https://example.invalid/"}}}),
        ] {
            assert!(
                crate::core::json_schema::normalize(&schema, MAX_SCHEMA_DEPTH, MAX_SCHEMA_NODES)
                    .is_err(),
                "{schema}"
            );
        }
        let mut schema = referenced_count_schema();
        schema["$defs"]["input"]["required"] = serde_json::json!([]);
        let tool = ToolDefinition {
            name: "count".into(),
            description: None,
            parameters: schema,
            strict: Some(true),
        };
        assert!(validate_strict_tool_schema(&tool).is_err());
    }

    #[test]
    fn draft2020_reference_expansion_enforces_depth_and_node_budgets() {
        // Each source node is small, but repeated references expand exponentially.
        let mut defs = Map::new();
        defs.insert("leaf".into(), serde_json::json!({"type":"string"}));
        let mut previous = "leaf".to_owned();
        for level in 0..8 {
            let name = format!("branch{level}");
            defs.insert(
                name.clone(),
                serde_json::json!({"type":"object","properties":{
                "a":{"$ref":format!("#/$defs/{previous}")},
                "b":{"$ref":format!("#/$defs/{previous}")}
            },"additionalProperties":false}),
            );
            previous = name;
        }
        let schema = serde_json::json!({"$defs":defs,"$ref":format!("#/$defs/{previous}")});
        let lowered =
            crate::core::json_schema::normalize(&schema, MAX_SCHEMA_DEPTH, MAX_SCHEMA_NODES)
                .unwrap();
        assert!(validate_schema_node(&lowered, 0, &mut 0).is_err());
        assert!(!native_tool_schema_supported(&schema));
        assert!(normalize_json_schema(&schema).is_ok());
        let mut deep = serde_json::json!({"type":"string"});
        for _ in 0..10 {
            deep = serde_json::json!({"type":"array","items":deep});
        }
        assert!(
            crate::core::json_schema::normalize(&deep, MAX_SCHEMA_DEPTH, MAX_SCHEMA_NODES).is_err()
        );
    }

    #[test]
    fn full_standard_schemas_guard_native_envelopes_and_restore_original_arguments() {
        use crate::core::tool_calling::{lower_tool_arguments, ToolCallParser};
        use crate::core::GeneratedOutputEvent;
        let tool = ToolDefinition {
            name: "edit".into(),
            description: None,
            strict: None,
            parameters: serde_json::json!({
                "type":"object","properties":{
                    "mode":{"enum":["read","write"]},"path":{"type":"string","pattern":"[.]rs$"},
                    "range":{"type":"array","prefixItems":[{"type":"integer","minimum":1},{"type":"integer","minimum":1}],"items":false,"minItems":2,"uniqueItems":true},
                    "note":{"type":"string"}
                },"required":["mode","path"],"additionalProperties":false,
                "if":{"properties":{"mode":{"const":"write"}},"required":["mode"]},
                "then":{"required":["range"]},"else":{"not":{"required":["range"]}}
            }),
        };
        let tools = std::slice::from_ref(&tool);
        validate_tool_schemas(tools).unwrap();
        assert!(crate::core::tool_calling::tool_schemas_need_envelope(tools));
        let options = ToolConstraintOptions {
            choice: ToolChoiceConstraint::Required,
            allow_parallel_calls: false,
        };
        let tokenizer = ConstraintTokenizer::byte_level().unwrap();
        let cases = [
            (
                serde_json::json!({"mode":"read","path":"lib.rs","note":"</parameter>"}),
                true,
            ),
            (
                serde_json::json!({"mode":"write","path":"lib.rs","range":[1,2]}),
                true,
            ),
            (serde_json::json!({"mode":"write","path":"lib.rs"}), false),
            (
                serde_json::json!({"mode":"read","path":"lib.rs","range":[1,2]}),
                false,
            ),
            (serde_json::json!({"mode":"read","path":"lib.txt"}), false),
            (
                serde_json::json!({"mode":"write","path":"lib.rs","range":[1,1]}),
                false,
            ),
            (
                serde_json::json!({"mode":"write","path":"lib.rs","range":[1,2,3]}),
                false,
            ),
        ];
        for dialect in [
            ToolDialect::Qwen35,
            ToolDialect::Qwen4,
            ToolDialect::Glm,
            ToolDialect::Llama,
            ToolDialect::MiniCpmV46,
            ToolDialect::MiniCpm5,
            ToolDialect::Gemma,
        ] {
            let plan = match dialect {
                ToolDialect::Qwen35 | ToolDialect::MiniCpmV46 => {
                    tokenizer.compile_qwen_tools(tools, &options)
                }
                ToolDialect::Qwen4 => {
                    tokenizer.compile_qwen_dialect_tools(dialect, tools, &options, None)
                }
                ToolDialect::Glm => tokenizer.compile_glm_tools(tools, &options),
                ToolDialect::Llama => tokenizer.compile_llama_tools(tools, &options),
                ToolDialect::Inkling2 => tokenizer.compile_inkling_tools(tools, &options),
                ToolDialect::MuseGlimmer => {
                    tokenizer.compile_muse_glimmer_tools(tools, &options, None)
                }
                ToolDialect::MiniCpm5 => tokenizer.compile_minicpm5_tools(tools, &options),
                ToolDialect::Gemma => ConstraintTokenizer::byte_level_gemma()
                    .unwrap()
                    .compile_gemma_tools(tools, &options),
            }
            .unwrap();
            for (arguments, valid) in &cases {
                let encoded = serde_json::to_string(arguments)
                    .unwrap()
                    .replace('<', "\\u003c");
                let output = match dialect {
                    ToolDialect::Qwen35|ToolDialect::MiniCpmV46 => format!("<tool_call><function=edit><parameter=arguments_json>{encoded}</parameter></function></tool_call>"),
                    ToolDialect::Qwen4 => format!("<tool_call>\n<function=edit>\n<parameter=arguments_json>\n{encoded}\n</parameter>\n</function>\n</tool_call>"),
                    ToolDialect::Glm => format!("<tool_call>edit<arg_key>arguments_json</arg_key><arg_value>{encoded}</arg_value></tool_call>"),
                    ToolDialect::Llama => serde_json::json!({"name":"edit","parameters":{"arguments_json":encoded}}).to_string(),
                    ToolDialect::MuseGlimmer => unreachable!("not in this matrix"),
                    ToolDialect::Inkling2 => format!("<|message_model|>edit<|content_invoke_tool_json|>{}<|end_message|>", serde_json::json!({"name":"edit","args":{"arguments_json":encoded}})),
                    ToolDialect::MiniCpm5 => format!("<function name=\"edit\"><param name=\"arguments_json\">{encoded}</param></function>"),
                    ToolDialect::Gemma => format!("<|tool_call>call:edit{{arguments_json:<|\"|>{encoded}<|\"|>}}<tool_call|>"),
                };
                let tokens = if dialect == ToolDialect::Gemma {
                    gemma_tokens(&output)
                } else {
                    output.bytes().map(u32::from).collect()
                };
                let mut session = plan.start_session().unwrap();
                let prefix = session.validate_tokens(&tokens);
                if *valid {
                    assert!(prefix.is_ok(), "{dialect:?}: {arguments}: {prefix:?}");
                }
                let accepted = prefix.is_ok_and(|prefix| prefix == tokens.len())
                    && session.commit_tokens(&tokens).is_ok()
                    && session.is_accepting().unwrap();
                assert_eq!(accepted, *valid, "guard {dialect:?}: {arguments}");
                let mut parser = ToolCallParser::new(dialect, "full-schema", tools).unwrap();
                let events = parser.push(&output).and_then(|mut events| {
                    events.extend(parser.finish()?.0);
                    Ok(events)
                });
                assert_eq!(events.is_ok(), *valid, "parser {dialect:?}: {arguments}");
                if *valid {
                    let events = events.unwrap();
                    let call = events
                        .iter()
                        .find_map(|event| match event {
                            GeneratedOutputEvent::ToolCall(call) => Some(call),
                            _ => None,
                        })
                        .unwrap();
                    assert_eq!(call.arguments, *arguments);
                    let replay = lower_tool_arguments(tools, "edit", &call.arguments).unwrap();
                    assert_eq!(
                        serde_json::from_str::<Value>(replay["arguments_json"].as_str().unwrap())
                            .unwrap(),
                        *arguments
                    );
                }
            }
        }
    }

    #[test]
    fn full_schema_semantic_guard_survives_fork_rollback_and_reasoning() {
        let schema = serde_json::json!({"type":"object","properties":{"values":{"type":"array","items":{"type":"integer"},"uniqueItems":true}},"required":["values"],"additionalProperties":false});
        let tokenizer = ConstraintTokenizer::byte_level().unwrap();
        let plan = tokenizer
            .compile_json_output_with_reasoning(&schema, NativeOutputDialect::Qwen35)
            .unwrap();
        let mut session = plan.start_session().unwrap();
        consume_bytes(&mut session, b"think</think>{\"values\":[1,").unwrap();
        let mut fork = session.fork();
        consume_bytes(&mut fork, b"1]").unwrap();
        assert!(!fork.compute_mask().unwrap().is_allowed(b'}' as u32));
        consume_bytes(&mut session, b"2]}").unwrap();
        assert!(session.is_accepting().unwrap());
        session.rollback(3).unwrap();
        consume_bytes(&mut session, b"3]}").unwrap();
        assert!(session.is_accepting().unwrap());
    }

    #[test]
    fn schema_validation_is_recursive_and_rejects_unknown_keywords() {
        let schema = serde_json::json!({
            "type": "object",
            "properties": {
                "items": {
                    "type": "array",
                    "items": {"type": "integer", "enum": [1, 2]}
                }
            },
            "required": ["items"],
            "additionalProperties": false
        });
        let mut nodes = 0;
        validate_schema_node(&schema, 0, &mut nodes).unwrap();
        validate_schema_value(&schema, &serde_json::json!({"items": [1, 2]})).unwrap();
        assert!(validate_schema_value(&schema, &serde_json::json!({"items": [3]})).is_err());

        let bad = serde_json::json!({"type": "string", "format": "email"});
        let mut nodes = 0;
        assert!(validate_schema_node(&bad, 0, &mut nodes).is_err());
    }

    #[test]
    fn anchored_string_patterns_validate_and_constrain_native_tool_values() {
        let schema = serde_json::json!({
            "type":"string", "pattern":"^[a-z0-9][a-z0-9-]{0,31}$",
            "minLength":2, "maxLength":8
        });
        let mut nodes = 0;
        validate_schema_node(&schema, 0, &mut nodes).unwrap();
        validate_schema_value(&schema, &serde_json::json!("my-agent")).unwrap();
        for invalid in ["a", "A-agent", "-agent", "my-agent-long", "agent\n"] {
            assert!(validate_schema_value(&schema, &serde_json::json!(invalid)).is_err());
        }
        for pattern in [
            serde_json::json!(5),
            serde_json::json!("x"),
            serde_json::json!("^[a-$"),
            serde_json::json!("^(?=x)x$"),
            serde_json::json!("^a|b$"),
            serde_json::json!("^(?m:a$)$"),
            serde_json::json!(format!("^{}$", "a".repeat(4096))),
        ] {
            assert!(compile_string_pattern(&pattern).is_err());
        }
        assert!(!compile_string_pattern(&serde_json::json!(r"^\d+$"))
            .unwrap()
            .is_match("１２"));
        assert!(compile_string_pattern(&serde_json::json!("^a/b$"))
            .unwrap()
            .is_match("a/b"));
        let tool = ToolDefinition {
            name: "rename".to_owned(),
            description: None,
            parameters: serde_json::json!({"type":"object", "properties":{"to":schema},
                                         "required":["to"], "additionalProperties":false}),
            strict: None,
        };
        validate_tool_schemas(std::slice::from_ref(&tool)).unwrap();
        let tokenizer = ConstraintTokenizer::byte_level().unwrap();
        let options = ToolConstraintOptions {
            choice: ToolChoiceConstraint::Required,
            allow_parallel_calls: false,
        };
        let plans = [
            (
                tokenizer
                    .compile_qwen_tools(std::slice::from_ref(&tool), &options)
                    .unwrap(),
                "<tool_call><function=rename><parameter=to>",
                "</parameter></function></tool_call>",
            ),
            (
                tokenizer
                    .compile_glm_tools(std::slice::from_ref(&tool), &options)
                    .unwrap(),
                "<tool_call>rename<arg_key>to</arg_key><arg_value>",
                "</arg_value></tool_call>",
            ),
            (
                tokenizer
                    .compile_minicpm5_tools(std::slice::from_ref(&tool), &options)
                    .unwrap(),
                "<function name=\"rename\"><param name=\"to\">",
                "</param></function>",
            ),
            (
                tokenizer
                    .compile_llama_tools(std::slice::from_ref(&tool), &options)
                    .unwrap(),
                "{\"name\":\"rename\",\"parameters\":{\"to\":\"",
                "\"}}",
            ),
        ];
        for (plan, prefix, suffix) in plans {
            let mut valid = plan.start_session().unwrap();
            consume_bytes(&mut valid, format!("{prefix}my-agent{suffix}").as_bytes()).unwrap();
            assert!(valid.is_accepting().unwrap());
            for value in ["-agent", "a", "my-agent-long"] {
                let mut invalid = plan.start_session().unwrap();
                assert!(
                    consume_bytes(&mut invalid, format!("{prefix}{value}{suffix}").as_bytes())
                        .is_err()
                        || !invalid.is_accepting().unwrap()
                );
            }
        }
        let gemma = ConstraintTokenizer::byte_level_gemma()
            .unwrap()
            .compile_gemma_tools(&[tool], &options)
            .unwrap();
        let mut valid = gemma.start_session().unwrap();
        valid
            .commit_tokens(&gemma_tokens(
                "<|tool_call>call:rename{to:<|\"|>my-agent<|\"|>}<tool_call|>",
            ))
            .unwrap();
        assert!(valid.is_accepting().unwrap());
        let mut invalid = gemma.start_session().unwrap();
        assert!(
            invalid
                .commit_tokens(&gemma_tokens(
                    "<|tool_call>call:rename{to:<|\"|>-agent<|\"|>}<tool_call|>"
                ))
                .is_err()
                || !invalid.is_accepting().unwrap()
        );
    }

    #[test]
    fn prefix_patterns_preserve_json_schema_semantics_in_native_and_json_grammars() {
        let schema = serde_json::json!({"type":"string", "pattern":"^ses", "maxLength":32});
        let mut nodes = 0;
        validate_schema_node(&schema, 0, &mut nodes).unwrap();
        for value in ["ses", "ses_123", "session\nnext", "ses_日本"] {
            validate_schema_value(&schema, &serde_json::json!(value)).unwrap();
        }
        for value in [
            "",
            "xses_123",
            "SES",
            "ses_123456789012345678901234567890123",
        ] {
            assert!(validate_schema_value(&schema, &serde_json::json!(value)).is_err());
        }
        for pattern in ["ses", "ses$", "^ses|other", "^ses\\b", "^(?=ses)ses"] {
            assert!(compile_string_pattern(&serde_json::json!(pattern)).is_err());
        }
        // A final escaped dollar is a literal in a prefix pattern, not an end anchor.
        assert!(compile_string_pattern(&serde_json::json!(r"^a\$"))
            .unwrap()
            .is_match("a$tail"));
        let tool = ToolDefinition {
            name: "subagent".to_owned(),
            description: None,
            parameters: serde_json::json!({"type":"object", "properties":{"sessionID":schema},
                                         "required":["sessionID"], "additionalProperties":false}),
            strict: None,
        };
        let tokenizer = ConstraintTokenizer::byte_level().unwrap();
        let options = ToolConstraintOptions {
            choice: ToolChoiceConstraint::Required,
            allow_parallel_calls: false,
        };
        for (plan, prefix, suffix) in [
            (
                tokenizer
                    .compile_qwen_tools(std::slice::from_ref(&tool), &options)
                    .unwrap(),
                "<tool_call><function=subagent><parameter=sessionID>",
                "</parameter></function></tool_call>",
            ),
            (
                tokenizer
                    .compile_llama_tools(std::slice::from_ref(&tool), &options)
                    .unwrap(),
                "{\"name\":\"subagent\",\"parameters\":{\"sessionID\":\"",
                "\"}}",
            ),
        ] {
            for value in ["ses", "ses_123"] {
                let mut session = plan.start_session().unwrap();
                consume_bytes(&mut session, format!("{prefix}{value}{suffix}").as_bytes()).unwrap();
                assert!(session.is_accepting().unwrap());
            }
            let mut invalid = plan.start_session().unwrap();
            assert!(
                consume_bytes(&mut invalid, format!("{prefix}xses{suffix}").as_bytes()).is_err()
                    || !invalid.is_accepting().unwrap()
            );
        }
        let json = tokenizer.compile_json_output(&tool.parameters).unwrap();
        let mut valid = json.start_session().unwrap();
        consume_bytes(&mut valid, br#"{"sessionID":"ses_123"}"#).unwrap();
        assert!(valid.is_accepting().unwrap());
        let mut invalid = json.start_session().unwrap();
        assert!(
            consume_bytes(&mut invalid, br#"{"sessionID":"xses_123"}"#).is_err()
                || !invalid.is_accepting().unwrap()
        );
    }

    #[test]
    fn hermes_connection_targets_keep_nested_pattern_constraints() {
        let schema = serde_json::json!({"type":"object","properties":{
            "targets":{"type":"array","items":{"anyOf":[
                {"type":"string"}, {"type":"object","properties":{
                    "name":{"type":"string"},
                    "to":{"type":"string","pattern":"^[a-z0-9][a-z0-9-]{0,31}$"}
                },"required":["name"],"additionalProperties":false}
            ]}}},"required":["targets"],"additionalProperties":false});
        let tool: ToolDefinition = serde_json::from_value(
            serde_json::json!({"name":"manage_connections","parameters":schema}),
        )
        .unwrap();
        validate_tool_schemas(&[tool]).unwrap();
        let tokenizer = ConstraintTokenizer::byte_level().unwrap();
        let plan = tokenizer.compile_json_output(&schema).unwrap();
        let mut valid = plan.start_session().unwrap();
        consume_bytes(
            &mut valid,
            br#"{"targets":["gmail",{"name":"linear","to":"my-work"}]}"#,
        )
        .unwrap();
        assert!(valid.is_accepting().unwrap());
        let bad = serde_json::json!({"targets":[{"name":"linear","to":"-invalid"}]});
        assert!(validate_schema_value(&schema, &bad).is_err());
        let mut invalid = plan.start_session().unwrap();
        assert!(
            consume_bytes(&mut invalid, bad.to_string().as_bytes()).is_err()
                || !invalid.is_accepting().unwrap()
        );
    }

    #[test]
    fn accepts_omp_default_tool_schema_blockers_without_weakening_strict_mode() {
        let tools = [omp_bash_tool(), omp_hub_tool(), omp_ask_tool()];
        validate_tool_schemas(&tools).unwrap();
        validate_strict_tool_schema(&tools[2]).unwrap();

        assert!(validate_strict_tool_schema(&tools[0]).is_err());
        let open_root: ToolDefinition = serde_json::from_value(serde_json::json!({
            "name": "unsafe_root",
            "parameters": {
                "type": "object",
                "properties": {},
                "additionalProperties": {"type": "string"}
            }
        }))
        .unwrap();
        assert!(validate_tool_schemas(std::slice::from_ref(&open_root)).is_ok());
        assert!(crate::core::tool_calling::tool_schemas_need_envelope(&[
            open_root
        ]));
    }

    #[test]
    fn validates_dynamic_properties_and_omp_length_numeric_bounds_at_runtime() {
        let bash = omp_bash_tool();
        validate_schema_value(
            &bash.parameters,
            &serde_json::json!({"command": "echo", "env": {"FOO": "bar"}}),
        )
        .unwrap();
        assert!(validate_schema_value(
            &bash.parameters,
            &serde_json::json!({"command": "echo", "env": {"FOO": 3}}),
        )
        .is_err());

        let hub = omp_hub_tool();
        validate_schema_value(
            &hub.parameters,
            &serde_json::json!({
                "op": "start",
                "name": "worker",
                "application": "agent",
                "timeout": 0.5,
                "env": {"MODE": "safe"}
            }),
        )
        .unwrap();
        for invalid in [
            serde_json::json!({"op": "start", "name": "x".repeat(49)}),
            serde_json::json!({"op": "start", "application": ""}),
            serde_json::json!({"op": "start", "timeout": 0}),
        ] {
            assert!(validate_schema_value(&hub.parameters, &invalid).is_err());
        }
    }

    // The `at` selector shipped by @deepseek-ai/dsh-tool-schedule in DSH
    // Desktop 0.12.1, after defineTool converts required flags to JSON Schema.
    fn dsh_schedule_tool() -> ToolDefinition {
        serde_json::from_value(serde_json::json!({
            "name": "schedule_create",
            "parameters": {
                "type": "object",
                "properties": {
                    "at": {
                        "description": "An RFC 3339 timestamp or local date/time/time zone",
                        "oneOf": [
                            {"type": "string"},
                            {
                                "type": "object",
                                "properties": {
                                    "date": {"type": "string"},
                                    "time": {"type": "string"},
                                    "time_zone": {"type": "string"}
                                },
                                "required": ["date", "time", "time_zone"],
                                "additionalProperties": false
                            }
                        ]
                    }
                },
                "required": ["at"],
                "additionalProperties": false
            }
        }))
        .unwrap()
    }

    #[test]
    fn dsh_schedule_one_of_preserves_value_and_strict_validation() {
        let tool = dsh_schedule_tool();
        validate_tool_schemas(std::slice::from_ref(&tool)).unwrap();
        validate_strict_tool_schema(&tool).unwrap();
        for at in [
            serde_json::json!("2026-10-23T09:00:00+08:00"),
            serde_json::json!({"date":"2026-10-23","time":"09:00","time_zone":"Asia/Shanghai"}),
        ] {
            let args = serde_json::json!({"at": at});
            validate_schema_value(&tool.parameters, &args).unwrap();
            let lowered = crate::core::tool_calling::lower_gemma_tool_arguments(
                std::slice::from_ref(&tool),
                "schedule_create",
                &args,
            )
            .unwrap();
            assert_eq!(lowered, args);
        }
        for at in [
            serde_json::json!(42),
            serde_json::json!(null),
            serde_json::json!({"date":"2026-10-23","time":"09:00"}),
            serde_json::json!({"date":"2026-10-23","time":"09:00","time_zone":"Asia/Shanghai","extra":true}),
        ] {
            assert!(
                validate_schema_value(&tool.parameters, &serde_json::json!({"at":at})).is_err()
            );
        }
        let mut non_strict = tool.clone();
        non_strict.parameters["properties"]["at"]["oneOf"][1]["required"] =
            serde_json::json!(["date"]);
        validate_tool_schemas(std::slice::from_ref(&non_strict)).unwrap();
        assert!(validate_strict_tool_schema(&non_strict).is_err());
    }

    #[test]
    fn one_of_rejects_overlapping_or_ambiguous_branches() {
        for union in [
            serde_json::json!({"oneOf": [{"type":"string"},{"type":"string"}]}),
            serde_json::json!({"oneOf": [{"type":"number"},{"type":"integer"}]}),
            serde_json::json!({"oneOf": [{"type":["string","null"]},{"type":"null"}]}),
            serde_json::json!({"oneOf": [{"const":"x"},{"type":"number"}]}),
            serde_json::json!({"oneOf": [{"type":"string"},{"type":"number"}],"type":"string"}),
        ] {
            let mut tool = dsh_schedule_tool();
            tool.parameters["properties"]["at"] = union;
            validate_tool_schemas(std::slice::from_ref(&tool)).unwrap();
            assert!(crate::core::tool_calling::tool_schemas_need_envelope(&[
                tool
            ]));
        }
        assert!(normalize_json_schema(&serde_json::json!({"oneOf":[]})).is_err());
        // Runtime validation remains exclusive even if called defensively with
        // an overlapping schema that request validation would reject.
        assert!(validate_schema_value(
            &serde_json::json!({"oneOf":[{"type":"number"},{"type":"integer"}]}),
            &serde_json::json!(3)
        )
        .is_err());
    }

    #[test]
    fn all_tool_dialects_decode_dsh_schedule_one_of_branches() {
        let options = ToolConstraintOptions {
            choice: ToolChoiceConstraint::Required,
            allow_parallel_calls: false,
        };
        let tool = dsh_schedule_tool();
        let tokenizer = ConstraintTokenizer::byte_level().unwrap();
        for (raw, json_value, gemma_value) in [
            ("2026-10-23T09:00:00+08:00", "\"2026-10-23T09:00:00+08:00\"", "<|\"|>2026-10-23T09:00:00+08:00<|\"|>"),
            (r#"{"date":"2026-10-23","time":"09:00","time_zone":"Asia/Shanghai"}"#,
             r#"{"date":"2026-10-23","time":"09:00","time_zone":"Asia/Shanghai"}"#,
             "{date:<|\"|>2026-10-23<|\"|>,time:<|\"|>09:00<|\"|>,time_zone:<|\"|>Asia/Shanghai<|\"|>}"),
        ] {
            let tools = std::slice::from_ref(&tool);
            let cases = [
                (tokenizer.compile_qwen_tools(tools, &options).unwrap(),
                 format!("<tool_call><function=schedule_create><parameter=at>{raw}</parameter></function></tool_call>")),
                (tokenizer.compile_glm_tools(tools, &options).unwrap(),
                 format!("<tool_call>schedule_create<arg_key>at</arg_key><arg_value>{raw}</arg_value></tool_call>")),
                (tokenizer.compile_llama_tools(tools, &options).unwrap(),
                 format!("{{\"name\":\"schedule_create\",\"parameters\":{{\"at\":{json_value}}}}}")),
                (tokenizer.compile_minicpm5_tools(tools, &options).unwrap(),
                 format!("<function name=\"schedule_create\"><param name=\"at\">{raw}</param></function>")),
            ];
            for (plan, output) in cases {
                let mut session = plan.start_session().unwrap();
                consume_bytes(&mut session, output.as_bytes()).unwrap();
                assert!(session.is_accepting().unwrap());
            }
            let lowered = crate::core::tool_calling::lower_gemma_tool_definitions(tools).unwrap();
            let plan = ConstraintTokenizer::byte_level_gemma().unwrap()
                .compile_gemma_tools(&lowered, &options).unwrap();
            let mut session = plan.start_session().unwrap();
            session.commit_tokens(&gemma_tokens(&format!(
                "<|tool_call>call:schedule_create{{at:{gemma_value}}}<tool_call|>"
            ))).unwrap();
            assert!(session.is_accepting().unwrap());
            let mut parser = crate::core::tool_calling::GemmaToolCallParser::new("dsh", tools).unwrap();
            let events = parser.push(&format!(
                "<|tool_call>call:schedule_create{{at:{gemma_value}}}<tool_call|>"
            )).unwrap();
            assert!(parser.finish().unwrap().1);
            let crate::core::generated_output::GeneratedOutputEvent::ToolCall(call) = &events[0] else {
                panic!("expected schedule tool call");
            };
            assert_eq!(call.arguments, serde_json::json!({"at": serde_json::from_str::<Value>(json_value).unwrap()}));
        }
    }

    #[test]
    fn nested_one_of_grammar_keeps_literal_object_data() {
        let schema = serde_json::json!({
            "type":"object", "additionalProperties":false, "required":["values","literal"],
            "properties": {
                "values":{"type":"array","items":{"oneOf":[{"type":"string"},{"type":"null"}]}},
                "literal":{"const":{"oneOf":"literal data"}}
            }
        });
        validate_json_output_schema(&schema, false).unwrap();
        let tokenizer = ConstraintTokenizer::byte_level().unwrap();
        let plan = tokenizer.compile_json_output(&schema).unwrap();
        let mut session = plan.start_session().unwrap();
        consume_bytes(
            &mut session,
            br#"{"values":["x",null],"literal":{"oneOf":"literal data"}}"#,
        )
        .unwrap();
        assert!(session.is_accepting().unwrap());
        let mut invalid = plan.start_session().unwrap();
        assert!(consume_bytes(&mut invalid, br#"{"values":[42"#).is_err());
    }

    #[test]
    fn all_tool_dialects_accept_omp_dynamic_env_objects() {
        let options = ToolConstraintOptions {
            choice: ToolChoiceConstraint::Required,
            allow_parallel_calls: false,
        };
        let tool = omp_bash_tool();
        let tokenizer = ConstraintTokenizer::byte_level().unwrap();
        let cases = [
            (
                tokenizer
                    .compile_qwen_tools(&[tool.clone(), omp_hub_tool()], &options)
                    .unwrap(),
                b"<tool_call><function=bash><parameter=command>echo</parameter><parameter=env>{\"FOO\":\"bar\"}</parameter></function></tool_call>".as_slice(),
            ),
            (
                tokenizer
                    .compile_glm_tools(&[tool.clone(), omp_hub_tool()], &options)
                    .unwrap(),
                b"<tool_call>bash<arg_key>command</arg_key><arg_value>echo</arg_value><arg_key>env</arg_key><arg_value>{\"FOO\":\"bar\"}</arg_value></tool_call>".as_slice(),
            ),
            (
                tokenizer
                    .compile_llama_tools(&[tool.clone(), omp_hub_tool()], &options)
                    .unwrap(),
                b"{\"name\":\"bash\",\"parameters\":{\"command\":\"echo\",\"env\":{\"FOO\":\"bar\"}}}".as_slice(),
            ),
            (
                tokenizer
                    .compile_minicpm5_tools(&[tool.clone(), omp_hub_tool()], &options)
                    .unwrap(),
                b"<function name=\"bash\"><param name=\"command\">echo</param><param name=\"env\">{\"FOO\":\"bar\"}</param></function>".as_slice(),
            ),
        ];
        for (plan, output) in cases {
            let mut session = plan.start_session().unwrap();
            consume_bytes(&mut session, output).unwrap();
            assert!(session.is_accepting().unwrap());
        }

        let gemma_tokenizer = ConstraintTokenizer::byte_level_gemma().unwrap();
        let lowered =
            crate::core::tool_calling::lower_gemma_tool_definitions(&[tool, omp_hub_tool()])
                .unwrap();
        let gemma = gemma_tokenizer
            .compile_gemma_tools(&lowered, &options)
            .unwrap();
        let mut session = gemma.start_session().unwrap();
        session
            .commit_tokens(&gemma_tokens(concat!(
                "<|tool_call>call:bash{command:<|\"|>echo<|\"|>,",
                "env:[{key:<|\"|>FOO<|\"|>,value:<|\"|>bar<|\"|>}]}",
                "<tool_call|>"
            )))
            .unwrap();
        assert!(session.is_accepting().unwrap());
    }

    #[test]
    fn api_schema_profiles_preserve_object_roots_and_strict_value_shapes() {
        let cases: Value =
            serde_json::from_str(include_str!("../../tests/fixtures/api-schema-profile.json"))
                .unwrap();
        for case in cases.as_array().unwrap() {
            let schema = &case["schema"];
            // API policy must never redefine validity in the generic validator.
            crate::core::json_schema::validator(schema).unwrap();
            let output = validate_json_output_schema(schema, false);
            assert_eq!(
                output.is_ok(),
                case["output_accepted"].as_bool().unwrap(),
                "{}: {output:?}",
                case["name"]
            );
            let tool = ToolDefinition {
                name: "profile_probe".into(),
                description: None,
                parameters: schema.clone(),
                strict: Some(true),
            };
            let tool_result = validate_strict_tool_schema(&tool);
            let output_result = validate_json_output_schema(schema, true);
            for result in [tool_result, output_result] {
                assert_eq!(
                    result.is_ok(),
                    case["strict_accepted"].as_bool().unwrap(),
                    "{}: {result:?}",
                    case["name"]
                );
            }
        }
        validate_schema_value(&serde_json::json!({}), &serde_json::json!({"undeclared":1}))
            .unwrap();
        validate_schema_value(&serde_json::json!({}), &Value::Null).unwrap();
    }

    #[test]
    fn structured_output_schema_validation_enforces_root_and_strict_contracts() {
        let supported = serde_json::json!({
            "type": "object",
            "properties": {
                "answer": {"type": "string"},
                "confidence": {"type": ["number", "null"]}
            },
            "required": ["answer", "confidence"],
            "additionalProperties": false
        });
        validate_json_output_schema(&supported, true).unwrap();

        let non_object = serde_json::json!({"type": "string"});
        assert!(validate_json_output_schema(&non_object, false).is_err());

        let missing_property = serde_json::json!({
            "type": "object",
            "properties": {
                "answer": {"type": "string"},
                "confidence": {"type": "number"}
            },
            "required": ["answer"],
            "additionalProperties": false
        });
        assert!(validate_json_output_schema(&missing_property, true).is_err());

        let open_object = serde_json::json!({
            "type": "object",
            "properties": {"answer": {"type": "string"}},
            "required": ["answer"]
        });
        assert!(validate_json_output_schema(&open_object, true).is_err());
    }

    #[test]
    fn standalone_structured_output_enforces_schema_during_decoding() {
        let tokenizer = ConstraintTokenizer::byte_level().unwrap();
        let schema = serde_json::json!({
            "type": "object",
            "properties": {
                "answer": {"enum": ["sunny", "rainy"]},
                "days": {"type": "integer"}
            },
            "required": ["answer", "days"],
            "additionalProperties": false
        });
        let plan = tokenizer.compile_json_output(&schema).unwrap();

        let valid = br#"{"answer":"sunny","days":2}"#;
        let mut session = plan.start_session().unwrap();
        consume_bytes(&mut session, valid).unwrap();
        assert!(session.is_accepting().unwrap());

        let invalid = br#"{"answer":"cloudy","days":2}"#;
        let tokens = invalid.iter().copied().map(u32::from).collect::<Vec<_>>();
        assert!(
            plan.start_session()
                .unwrap()
                .validate_tokens(&tokens)
                .unwrap()
                < tokens.len()
        );
    }

    #[test]
    fn bounded_reasoning_closes_before_final_output() {
        let tokenizer = ConstraintTokenizer::byte_level().unwrap();
        let plan = tokenizer
            .with_reasoning_budget(
                None,
                NativeOutputDialect::Qwen35,
                ReasoningBudget {
                    reasoning_tokens: 8,
                    answer_reserve: 32,
                    framing_reserve: 12,
                },
            )
            .unwrap();
        let mut session = plan.start_session().unwrap();
        consume_bytes(&mut session, b"abcdefgh").unwrap();
        assert!(!session.compute_mask().unwrap().is_allowed(b'x' as u32));
        consume_bytes(&mut session, b"</think>\n\nanswer").unwrap();
        assert!(session.is_accepting().unwrap());
        let reopened = b"<think>"
            .iter()
            .copied()
            .map(u32::from)
            .collect::<Vec<_>>();
        assert!(session.validate_tokens(&reopened).unwrap() < reopened.len());
        let repeated_close = b"</think>"
            .iter()
            .copied()
            .map(u32::from)
            .collect::<Vec<_>>();
        assert!(session.validate_tokens(&repeated_close).unwrap() < repeated_close.len());
    }

    #[test]
    fn bounded_gemma_thought_cannot_hide_in_optional_plain_text_branch() {
        let tokenizer = ConstraintTokenizer::byte_level_gemma().unwrap();
        let plan = tokenizer
            .with_reasoning_budget(
                None,
                NativeOutputDialect::Gemma,
                ReasoningBudget {
                    reasoning_tokens: 8,
                    answer_reserve: 32,
                    framing_reserve: 32,
                },
            )
            .unwrap();
        let mut session = plan.start_session().unwrap();
        for token in gemma_tokens("<|channel>thought\nabcdefgh") {
            assert!(session.compute_mask().unwrap().is_allowed(token));
            session.commit_token(token).unwrap();
        }
        let closing_mask = session.compute_mask().unwrap();
        assert_eq!(closing_mask.num_set(), 1);
        assert!(closing_mask.is_allowed(260)); // native <channel|>, not byte '<'
        session
            .commit_tokens(&gemma_tokens("<channel|>answer"))
            .unwrap();
        assert!(session.is_accepting().unwrap());
        let mut direct = plan.start_session().unwrap();
        direct
            .commit_tokens(&gemma_tokens("<|channel>thought\n<channel|>direct answer"))
            .unwrap();
        assert!(direct.is_accepting().unwrap());
        let reopened = gemma_tokens("<|channel>thought\n");
        assert!(direct.validate_tokens(&reopened).unwrap() < reopened.len());
        let mut no_thought = plan.start_session().unwrap();
        consume_bytes(&mut no_thought, b"direct answer").unwrap();
        assert!(no_thought.is_accepting().unwrap());
    }

    #[test]
    fn reasoning_budget_composes_with_json_and_restores_across_speculation() {
        let tokenizer = ConstraintTokenizer::byte_level().unwrap();
        let schema = serde_json::json!({"type":"object", "properties":{"answer":{"const":42}},
            "required":["answer"], "additionalProperties":false});
        let json = tokenizer
            .compile_json_output_with_reasoning(&schema, NativeOutputDialect::Qwen35)
            .unwrap();
        let plan = tokenizer
            .with_reasoning_budget(
                Some(json),
                NativeOutputDialect::Qwen35,
                ReasoningBudget {
                    reasoning_tokens: 8,
                    answer_reserve: 32,
                    framing_reserve: 12,
                },
            )
            .unwrap();
        let mut session = plan.start_session().unwrap();
        consume_bytes(&mut session, b"abcdefg").unwrap();
        let draft = b"hx".iter().copied().map(u32::from).collect::<Vec<_>>();
        let masks = session.speculative_masks(&draft).unwrap();
        assert!(masks[0].is_allowed(b'h' as u32));
        assert!(!masks[1].is_allowed(b'x' as u32));
        assert_eq!(session.validate_tokens(&draft).unwrap(), 1);
        assert!(session.compute_mask().unwrap().is_allowed(b'h' as u32));
        let mut fork = session.fork();
        consume_bytes(&mut fork, b"h</think>\n\n{\"answer\":42}").unwrap();
        assert!(fork.is_accepting().unwrap());
        assert!(session.compute_mask().unwrap().is_allowed(b'h' as u32));
        consume_bytes(&mut session, b"h</think>").unwrap();
        assert!(!session.compute_mask().unwrap().is_allowed(b'x' as u32));
        session.rollback(9).unwrap(); // closing marker and the eighth thought token
        assert!(session.compute_mask().unwrap().is_allowed(b'h' as u32));
        consume_bytes(&mut session, b"h</think>\n\n{\"answer\":42}").unwrap();
        assert!(session.is_accepting().unwrap());
        let early_plan = tokenizer
            .with_reasoning_budget(
                Some(
                    tokenizer
                        .compile_json_output_with_reasoning(&schema, NativeOutputDialect::Qwen35)
                        .unwrap(),
                ),
                NativeOutputDialect::Qwen35,
                ReasoningBudget {
                    reasoning_tokens: 32,
                    answer_reserve: 32,
                    framing_reserve: 12,
                },
            )
            .unwrap();
        let mut early = early_plan.start_session().unwrap();
        consume_bytes(&mut early, b"ok</think>{\"answer\":42}").unwrap();
        assert!(early.is_accepting().unwrap());
        let mut invalid = early_plan.start_session().unwrap();
        consume_bytes(&mut invalid, b"ok</think>{\"answer\":").unwrap();
        assert!(!invalid.compute_mask().unwrap().is_allowed(b'5' as u32));
    }

    #[test]
    fn reasoning_budget_preserves_native_tool_constraints() {
        let tokenizer = ConstraintTokenizer::byte_level().unwrap();
        for choice in [ToolChoiceConstraint::Auto, ToolChoiceConstraint::Required] {
            let options = ToolConstraintOptions {
                choice,
                allow_parallel_calls: false,
            };
            let tools = tokenizer
                .compile_tools_with_output_and_reasoning(
                    ToolDialect::Qwen35,
                    NativeOutputDialect::Qwen35,
                    &[weather_tool()],
                    &options,
                    None,
                )
                .unwrap();
            let plan = tokenizer
                .with_reasoning_budget(
                    Some(tools),
                    NativeOutputDialect::Qwen35,
                    ReasoningBudget {
                        reasoning_tokens: 8,
                        answer_reserve: 128,
                        framing_reserve: 12,
                    },
                )
                .unwrap();
            let mut session = plan.start_session().unwrap();
            consume_bytes(&mut session, b"abcdefgh</think>\n\n<tool_call><function=get_weather><parameter=city>Tokyo</parameter></function></tool_call>").unwrap();
            assert!(session.is_accepting().unwrap());
        }
    }

    #[test]
    fn reasoning_budget_handles_utf8_and_partial_closing_markers() {
        let tokenizer = ConstraintTokenizer::byte_level().unwrap();
        let plan = tokenizer
            .with_reasoning_budget(
                None,
                NativeOutputDialect::Qwen35,
                ReasoningBudget {
                    reasoning_tokens: 8,
                    answer_reserve: 32,
                    framing_reserve: 12,
                },
            )
            .unwrap();
        for prefix in ["思考", "abc</thi"] {
            let mut session = plan.start_session().unwrap();
            consume_bytes(&mut session, prefix.as_bytes()).unwrap();
            let mut output = prefix.as_bytes().to_vec();
            // A partially generated closing marker may be charged to thought.
            // Follow the forced mask and require a complete native close in
            // bounded space, rather than assuming a particular tokenization.
            while !output.ends_with(b"</think>") {
                let mask = session.compute_mask().unwrap();
                let next = if mask.is_allowed(b'x' as u32) {
                    b'x'
                } else {
                    (0..=255).find(|&byte| mask.is_allowed(byte)).unwrap() as u8
                };
                session.commit_token(u32::from(next)).unwrap();
                output.push(next);
                assert!(
                    output.len() <= 20,
                    "unbounded delimiter transition: {output:?}"
                );
            }
            assert!(std::str::from_utf8(&output).is_ok());
            consume_bytes(&mut session, b"\n\nanswer").unwrap();
            assert!(session.is_accepting().unwrap());
        }
    }

    #[test]
    fn reasoning_aware_structured_output_constrains_only_the_final_section() {
        let schema = serde_json::json!({
            "type": "object",
            "properties": {"answer": {"const": "sunny"}},
            "required": ["answer"],
            "additionalProperties": false
        });
        let byte_tokenizer = ConstraintTokenizer::byte_level().unwrap();
        let tagged = byte_tokenizer
            .compile_json_output_with_reasoning(&schema, NativeOutputDialect::Qwen35)
            .unwrap();
        let mut tagged_valid = tagged.start_session().unwrap();
        consume_bytes(
            &mut tagged_valid,
            br#"inspect freely</think>

{"answer":"sunny"}"#,
        )
        .unwrap();
        assert!(tagged_valid.is_accepting().unwrap());

        let tagged_invalid = br#"inspect freely</think>{"answer":"cloudy"}"#
            .iter()
            .copied()
            .map(u32::from)
            .collect::<Vec<_>>();
        assert!(
            tagged
                .start_session()
                .unwrap()
                .validate_tokens(&tagged_invalid)
                .unwrap()
                < tagged_invalid.len()
        );

        let gemma_tokenizer = ConstraintTokenizer::byte_level_gemma().unwrap();
        let gemma = gemma_tokenizer
            .compile_json_output_with_reasoning(&schema, NativeOutputDialect::Gemma)
            .unwrap();
        for output in [
            "<|channel>thought\ninspect freely<channel|>{\"answer\":\"sunny\"}",
            "{\"answer\":\"sunny\"}",
        ] {
            let mut session = gemma.start_session().unwrap();
            session.commit_tokens(&gemma_tokens(output)).unwrap();
            assert!(session.is_accepting().unwrap());
        }
    }

    #[test]
    fn reasoning_aware_auto_tools_allow_calls_or_structured_final_answers() {
        let schema = serde_json::json!({
            "type": "object",
            "properties": {"answer": {"const": "sunny"}},
            "required": ["answer"],
            "additionalProperties": false
        });
        let options = ToolConstraintOptions::default();
        let tokenizer = ConstraintTokenizer::byte_level().unwrap();
        let plan = tokenizer
            .compile_tools_with_output_and_reasoning(
                ToolDialect::Qwen35,
                NativeOutputDialect::Qwen35,
                &[weather_tool()],
                &options,
                Some(&schema),
            )
            .unwrap();
        for output in [
            br#"inspect</think>{"answer":"sunny"}"#.as_slice(),
            b"inspect</think><tool_call><function=get_weather><parameter=city>Tokyo</parameter></function></tool_call>".as_slice(),
        ] {
            let mut session = plan.start_session().unwrap();
            consume_bytes(&mut session, output).unwrap();
            assert!(session.is_accepting().unwrap());
        }

        let glm = tokenizer
            .compile_tools_with_output_and_reasoning(
                ToolDialect::Glm,
                NativeOutputDialect::Glm,
                &[weather_tool()],
                &options,
                Some(&schema),
            )
            .unwrap();
        let mut glm_tool = glm.start_session().unwrap();
        consume_bytes(
            &mut glm_tool,
            b"inspect</think><tool_call>get_weather<arg_key>city</arg_key><arg_value>Tokyo</arg_value></tool_call>",
        )
        .unwrap();
        assert!(glm_tool.is_accepting().unwrap());

        let minicpm5 = tokenizer
            .compile_tools_with_output_and_reasoning(
                ToolDialect::MiniCpm5,
                NativeOutputDialect::MiniCpm5,
                &[weather_tool()],
                &options,
                Some(&schema),
            )
            .unwrap();
        let mut minicpm5_tool = minicpm5.start_session().unwrap();
        consume_bytes(
            &mut minicpm5_tool,
            b"inspect</think><function name=\"get_weather\"><param name=\"city\">Tokyo</param></function>",
        )
        .unwrap();
        assert!(minicpm5_tool.is_accepting().unwrap());

        let gemma_tokenizer = ConstraintTokenizer::byte_level_gemma().unwrap();
        let gemma = gemma_tokenizer
            .compile_tools_with_output_and_reasoning(
                ToolDialect::Gemma,
                NativeOutputDialect::Gemma,
                &[weather_tool()],
                &options,
                Some(&schema),
            )
            .unwrap();
        for output in [
            "<|channel>thought\ninspect<channel|>{\"answer\":\"sunny\"}",
            "<|channel>thought\ninspect<channel|><|tool_call>call:get_weather{city:<|\"|>Tokyo<|\"|>}<tool_call|>",
        ] {
            let mut session = gemma.start_session().unwrap();
            session.commit_tokens(&gemma_tokens(output)).unwrap();
            assert!(session.is_accepting().unwrap());
        }
    }

    #[test]
    fn reasoning_aware_speculative_masks_cross_into_structured_output() {
        let schema = serde_json::json!({
            "type": "object",
            "properties": {"answer": {"const": "sunny"}},
            "required": ["answer"],
            "additionalProperties": false
        });
        let tokenizer = ConstraintTokenizer::byte_level().unwrap();
        let plan = tokenizer
            .compile_json_output_with_reasoning(&schema, NativeOutputDialect::Qwen35)
            .unwrap();
        let mut session = plan.start_session().unwrap();
        consume_bytes(&mut session, b"inspect freely</think>").unwrap();

        let draft = br#"{"answer":"sunny"}"#.iter().copied().map(u32::from).collect::<Vec<_>>();
        let masks = session.speculative_masks(&draft).unwrap();
        assert_eq!(masks.len(), draft.len() + 1);
        assert!(masks
            .iter()
            .zip(&draft)
            .all(|(mask, token)| mask.is_allowed(*token)));

        session.commit_tokens(&draft).unwrap();
        assert!(session.is_accepting().unwrap());
    }

    #[test]
    fn auto_tool_grammars_accept_native_calls_or_structured_final_answers() {
        let schema = serde_json::json!({
            "type": "object",
            "properties": {"answer": {"const": "sunny"}},
            "required": ["answer"],
            "additionalProperties": false
        });
        let structured = br#"{"answer":"sunny"}"#;
        let options = ToolConstraintOptions::default();
        let byte_tokenizer = ConstraintTokenizer::byte_level().unwrap();

        let qwen = byte_tokenizer
            .compile_qwen_tools_with_output(&[weather_tool()], &options, Some(&schema))
            .unwrap();
        let mut qwen_json = qwen.start_session().unwrap();
        consume_bytes(&mut qwen_json, structured).unwrap();
        assert!(qwen_json.is_accepting().unwrap());
        let mut qwen_tool = qwen.start_session().unwrap();
        consume_bytes(
            &mut qwen_tool,
            b"<tool_call><function=get_weather><parameter=city>Tokyo</parameter></function></tool_call>",
        )
        .unwrap();
        assert!(qwen_tool.is_accepting().unwrap());
        let mut qwen_plain = qwen.start_session().unwrap();
        assert!(!qwen_plain
            .compute_mask()
            .unwrap()
            .is_allowed(u32::from(b'o')));
        let plain_result = consume_bytes(&mut qwen_plain, b"ordinary answer");
        assert!(plain_result.is_err() || !qwen_plain.is_accepting().unwrap());

        let glm = byte_tokenizer
            .compile_glm_tools_with_output(&[weather_tool()], &options, Some(&schema))
            .unwrap();
        let mut glm_json = glm.start_session().unwrap();
        consume_bytes(&mut glm_json, structured).unwrap();
        assert!(glm_json.is_accepting().unwrap());
        let mut glm_tool = glm.start_session().unwrap();
        consume_bytes(
            &mut glm_tool,
            b"<tool_call>get_weather<arg_key>city</arg_key><arg_value>Tokyo</arg_value></tool_call>",
        )
        .unwrap();
        assert!(glm_tool.is_accepting().unwrap());

        let llama = byte_tokenizer
            .compile_llama_tools_with_output(&[weather_tool()], &options, Some(&schema))
            .unwrap();
        let mut llama_json = llama.start_session().unwrap();
        consume_bytes(&mut llama_json, structured).unwrap();
        assert!(llama_json.is_accepting().unwrap());
        let mut llama_tool = llama.start_session().unwrap();
        consume_bytes(
            &mut llama_tool,
            br#"{"name":"get_weather","parameters":{"city":"Tokyo"}}"#,
        )
        .unwrap();
        assert!(llama_tool.is_accepting().unwrap());

        let minicpm5 = byte_tokenizer
            .compile_minicpm5_tools_with_output(&[weather_tool()], &options, Some(&schema))
            .unwrap();
        let mut minicpm5_json = minicpm5.start_session().unwrap();
        consume_bytes(&mut minicpm5_json, structured).unwrap();
        assert!(minicpm5_json.is_accepting().unwrap());
        let mut minicpm5_tool = minicpm5.start_session().unwrap();
        consume_bytes(
            &mut minicpm5_tool,
            b"<function name=\"get_weather\"><param name=\"city\">Tokyo</param></function>",
        )
        .unwrap();
        assert!(minicpm5_tool.is_accepting().unwrap());

        let gemma_tokenizer = ConstraintTokenizer::byte_level_gemma().unwrap();
        let gemma = gemma_tokenizer
            .compile_gemma_tools_with_output(&[weather_tool()], &options, Some(&schema))
            .unwrap();
        let mut gemma_json = gemma.start_session().unwrap();
        gemma_json
            .commit_tokens(&gemma_tokens(std::str::from_utf8(structured).unwrap()))
            .unwrap();
        assert!(gemma_json.is_accepting().unwrap());
        let mut gemma_tool = gemma.start_session().unwrap();
        gemma_tool
            .commit_tokens(&gemma_tokens(
                "<|tool_call>call:get_weather{city:<|\"|>Tokyo<|\"|>}<tool_call|>",
            ))
            .unwrap();
        assert!(gemma_tool.is_accepting().unwrap());
    }

    #[test]
    fn required_tool_choice_does_not_admit_structured_final_output() {
        let tokenizer = ConstraintTokenizer::byte_level().unwrap();
        let schema = serde_json::json!({
            "type": "object",
            "properties": {"answer": {"type": "string"}},
            "required": ["answer"],
            "additionalProperties": false
        });
        let plan = tokenizer
            .compile_qwen_tools_with_output(
                &[weather_tool()],
                &ToolConstraintOptions {
                    choice: ToolChoiceConstraint::Required,
                    allow_parallel_calls: true,
                },
                Some(&schema),
            )
            .unwrap();
        let structured =
            br#"{"answer":"sunny"}"#.iter().copied().map(u32::from).collect::<Vec<_>>();
        let mut session = plan.start_session().unwrap();
        assert!(session.commit_tokens(&structured).is_err());
    }

    #[test]
    fn grammar_uses_parametric_uniqueness_state() {
        let tokenizer = ConstraintTokenizer::byte_level().unwrap();
        let plan = tokenizer
            .compile_qwen_tools(&[weather_tool()], &ToolConstraintOptions::default())
            .unwrap();
        assert!(plan.grammar_source().contains("params_0::set_bit(0)"));
        assert!(plan.grammar_source().contains("%if bit_clear(1)"));
    }

    #[test]
    fn one_token_checks_agree_with_the_mask_in_every_state() {
        let tokenizer = ConstraintTokenizer::byte_level().unwrap();
        let schema = serde_json::json!({
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "year": {"type": "integer"},
                "kind": {"type": "string", "enum": ["a", "bc"]},
                "tags": {"type": "array", "items": {"type": "string"}}
            },
            "required": ["name", "year", "kind", "tags"],
            "additionalProperties": false
        });
        let outputs: [&[u8]; 2] = [
            br#"{"name":"C","year":1972,"kind":"bc","tags":["x","yz"]}"#,
            b"<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>",
        ];
        let plans = [
            tokenizer.compile_json_output(&schema).unwrap(),
            tokenizer
                .compile_qwen_tools(&[weather_tool()], &ToolConstraintOptions::default())
                .unwrap(),
        ];
        let mut states = 0;
        for (plan, output) in plans.iter().zip(outputs) {
            let mut session = plan.start_session().unwrap();
            for step in 0..=output.len() {
                let mask = session.fork().compute_mask().unwrap();
                for token in 0..session.vocab_size() as u32 {
                    assert_eq!(
                        session.allows(token).unwrap(),
                        mask.is_allowed(token),
                        "token {token} after {step} bytes"
                    );
                }
                // A check leaves the state where it was.
                assert_eq!(session.fork().compute_mask().unwrap(), mask);
                states += 1;
                let Some(&byte) = output.get(step) else { break };
                if !mask.is_allowed(u32::from(byte)) {
                    break;
                }
                session.commit_token(u32::from(byte)).unwrap();
            }
        }
        assert!(states > 60, "walked {states} states");
    }

    /// The same with a reasoning budget: while the model thinks, where the
    /// budget runs out in the middle of a character and forces the close,
    /// where the model closes by itself, and through the answer to its end.
    #[test]
    fn one_token_checks_agree_with_the_mask_under_a_reasoning_budget() {
        let tokenizer = ConstraintTokenizer::byte_level().unwrap();
        let schema = serde_json::json!({
            "type": "object",
            "properties": {"answer": {"type": "string", "enum": ["done", "no"]}},
            "required": ["answer"],
            "additionalProperties": false
        });
        let answer: &[u8] = br#"{"answer":"done"}"#;
        for dialect in [NativeOutputDialect::Qwen4, NativeOutputDialect::Qwen35] {
            // The third byte of the last character is past the budget.
            for thought in ["abcdef\u{6c49}", "abc</think>", "ab</thin"] {
                let answered = tokenizer
                    .compile_json_output_with_reasoning(&schema, dialect)
                    .unwrap();
                let plan = tokenizer
                    .with_reasoning_budget(
                        Some(answered),
                        dialect,
                        ReasoningBudget {
                            reasoning_tokens: 8,
                            answer_reserve: 32,
                            framing_reserve: 14,
                        },
                    )
                    .unwrap();
                let mut session = plan.start_session().unwrap();
                let (mut written, mut forced, mut ended) = (Vec::new(), 0, false);
                for step in 0..64 {
                    let mask = session.fork().compute_mask().unwrap();
                    for token in 0..session.vocab_size() as u32 {
                        assert_eq!(
                            session.allows(token).unwrap(),
                            mask.is_allowed(token),
                            "{dialect:?} {thought:?}: token {token} at step {step}"
                        );
                    }
                    // A check leaves the state where it was.
                    assert_eq!(session.fork().compute_mask().unwrap(), mask);
                    forced += usize::from(mask.num_set() == 1);
                    // The thought as given, then the close (forced or already
                    // there), its line breaks and the answer.
                    let text = String::from_utf8_lossy(&written).into_owned();
                    let wanted = match text.split_once("</think>") {
                        Some((_, rest)) => {
                            let rest = rest.trim_start_matches('\n').as_bytes().to_vec();
                            answer.get(rest.len()).copied()
                        }
                        None => thought.as_bytes().get(step).copied(),
                    };
                    let token = match wanted {
                        Some(byte) if mask.is_allowed(u32::from(byte)) => u32::from(byte),
                        Some(_) | None => {
                            let Some(token) = (0..256_u32).find(|&token| mask.is_allowed(token))
                            else {
                                ended = true;
                                break;
                            };
                            token
                        }
                    };
                    written.push(token as u8);
                    session.commit_token(token).unwrap();
                }
                assert!(ended && forced > 0, "{dialect:?} {thought:?}: {written:?}");
                assert!(written.ends_with(answer), "{dialect:?}: {written:?}");
            }
        }
    }

    #[test]
    fn speculative_masks_reject_invalid_draft_without_advancing_state() {
        let tokenizer = ConstraintTokenizer::byte_level().unwrap();
        let plan = tokenizer
            .compile_qwen_tools(&[weather_tool()], &ToolConstraintOptions::default())
            .unwrap();
        let mut session = plan.start_session().unwrap();
        consume_bytes(&mut session, b"<tool_call><function=").unwrap();

        let masks = session
            .speculative_masks(&[u32::from(b'x'), u32::from(b'x')])
            .unwrap();
        assert_eq!(masks.len(), 3);
        assert!(!masks[0].is_allowed(u32::from(b'x')));
        assert!(masks[0].is_allowed(u32::from(b'g')));
        assert!(masks[1].is_allowed(u32::from(b'g')));
        assert!(masks[2].is_allowed(u32::from(b'g')));
    }

    #[test]
    fn speculative_validation_preserves_eos_after_accepting_output() {
        let tokenizer = ConstraintTokenizer::byte_level().unwrap();
        let schema = serde_json::json!({
            "type": "object",
            "properties": {
                "answer": {"type": "string", "const": "done"}
            },
            "required": ["answer"],
            "additionalProperties": false
        });
        let plan = tokenizer.compile_json_output(&schema).unwrap();
        let mut session = plan.start_session().unwrap();
        consume_bytes(&mut session, br#"{"answer":"done"}"#).unwrap();
        assert!(session.is_accepting().unwrap());

        let mut resolved = vec![256];
        session
            .truncate_invalid_speculative_bonus(&mut resolved)
            .unwrap();
        assert_eq!(resolved, vec![256]);
        session.commit_tokens(&resolved).unwrap();
    }

    #[test]
    fn speculative_valid_prefix_follows_the_masks_by_position() {
        let mut open = SimpleVob::alloc_ones(8);
        open.disallow_token(3);
        let mut closed = SimpleVob::alloc(8);
        closed.allow_token(5);
        let masks = vec![open.clone(), open.clone(), closed];
        assert_eq!(speculative_valid_prefix(&masks, &[1, 2, 5]), 3);
        assert_eq!(speculative_valid_prefix(&masks, &[1, 3, 5]), 1);
        assert_eq!(speculative_valid_prefix(&masks, &[1, 2, 4]), 2);
        // A fourth token has no mask.
        assert_eq!(speculative_valid_prefix(&masks, &[1, 2, 5, 1]), 3);
        let mut tokens = vec![1, 2, 4];
        ConstraintSession::truncate_invalid_speculative_bonus_with_masks(&masks, &mut tokens)
            .unwrap();
        assert_eq!(tokens, vec![1, 2]);
        let mut tokens = vec![1, 3, 5];
        assert!(
            ConstraintSession::truncate_invalid_speculative_bonus_with_masks(&masks, &mut tokens)
                .is_err()
        );
    }

    #[test]
    fn speculative_masks_write_only_the_disallowed_entries() {
        // [2 rows, 2 steps, 6 tokens]: row 0 constrained (step 0 disallows
        // tokens 1 and 4; step 1 is a shorter mask, so token 5 is disallowed
        // with it), row 1 unconstrained.
        let values: Vec<f32> = (0..24).map(|v| v as f32).collect();
        let logits: Array = (&values[..], &[2_i32, 2, 6][..]).try_into().unwrap();
        let mut step0 = SimpleVob::alloc_ones(6);
        step0.disallow_token(1);
        step0.disallow_token(4);
        let mut step1 = SimpleVob::alloc_ones(5);
        step1.disallow_token(0);
        let masked =
            apply_speculative_token_masks(&logits, &[Some(vec![step0, step1]), None]).unwrap();
        let out = masked.to_vec::<f32>().unwrap();
        for (i, (got, want)) in out.iter().zip(&values).enumerate() {
            let disallowed = matches!(i, 1 | 4 | 6 | 11);
            if disallowed {
                assert_eq!(*got, f32::NEG_INFINITY, "entry {i}");
            } else {
                assert_eq!(got, want, "entry {i}");
            }
        }
        // Nothing disallowed: the logits come back unchanged.
        let open =
            apply_speculative_token_masks(&logits, &[Some(vec![SimpleVob::alloc_ones(6)]), None])
                .unwrap();
        assert_eq!(open.to_vec::<f32>().unwrap(), values);
    }

    #[test]
    fn additive_mask_forces_allowed_token_argmax() {
        let tokenizer = ConstraintTokenizer::byte_level().unwrap();
        let plan = tokenizer
            .compile_qwen_tools(&[weather_tool()], &ToolConstraintOptions::default())
            .unwrap();
        let mut session = plan.start_session().unwrap();
        consume_bytes(&mut session, b"<tool_call><function=").unwrap();
        let mask = session.compute_mask().unwrap();
        let mut values = vec![0.0_f32; 257];
        values[b'x' as usize] = 100.0;
        values[b'g' as usize] = 1.0;
        let logits: Array = (&values[..], &[257_i32][..]).try_into().unwrap();
        let masked = apply_token_mask(&logits, &mask).unwrap();
        let token: u32 = mlx::ops::reduction::argmax(&masked, -1, false)
            .unwrap()
            .item()
            .unwrap();
        assert_eq!(token, u32::from(b'g'));
    }

    #[test]
    fn additive_masks_reject_model_vocab_padding_without_reading_past_the_trie() {
        let tokenizer = ConstraintTokenizer::byte_level().unwrap();
        let plan = tokenizer
            .compile_qwen_tools(&[weather_tool()], &ToolConstraintOptions::default())
            .unwrap();
        let mut session = plan.start_session().unwrap();
        consume_bytes(&mut session, b"<tool_call><function=").unwrap();
        let mask = session.compute_mask().unwrap();
        let padded_vocab = mask.len() + 17;
        let mut values = vec![0.0_f32; padded_vocab];
        values[padded_vocab - 1] = 100.0;
        values[b'g' as usize] = 1.0;
        let logits: Array = (&values[..], &[padded_vocab as i32][..])
            .try_into()
            .unwrap();
        let masked = apply_token_mask(&logits, &mask).unwrap();
        let token: u32 = mlx::ops::reduction::argmax(&masked, -1, false)
            .unwrap()
            .item()
            .unwrap();
        assert_eq!(token, u32::from(b'g'));
    }

    #[test]
    fn diffusion_masks_apply_prefix_conditioned_rows_and_vocab_padding() {
        let mut first = SimpleVob::alloc(4);
        first.allow_token(1);
        let mut second = SimpleVob::alloc(4);
        second.allow_token(2);
        let logits: Array = (
            &[0.0_f32, 5.0, 100.0, 0.0, 200.0, 100.0, 0.0, 5.0, 0.0, 200.0][..],
            &[1_i32, 2_i32, 5_i32][..],
        )
            .try_into()
            .unwrap();
        let masked = apply_diffusion_token_masks(&logits, &[first, second]).unwrap();
        let selected = mlx::ops::reduction::argmax(&masked, -1, false)
            .unwrap()
            .to_vec::<u32>()
            .unwrap();
        assert_eq!(selected, vec![1, 2]);
    }

    #[test]
    fn matcher_rollback_restores_the_previous_function_name_state() {
        let tokenizer = ConstraintTokenizer::byte_level().unwrap();
        let plan = tokenizer
            .compile_qwen_tools(&[weather_tool()], &ToolConstraintOptions::default())
            .unwrap();
        let mut session = plan.start_session().unwrap();
        consume_bytes(&mut session, b"<tool_call><function=get_").unwrap();
        consume_bytes(&mut session, b"weather").unwrap();
        session.rollback("weather".len()).unwrap();

        let mask = session.compute_mask().unwrap();
        assert!(mask.is_allowed(u32::from(b'w')));
        assert!(!mask.is_allowed(u32::from(b'x')));
        consume_bytes(
            &mut session,
            b"weather><parameter=city>Tokyo</parameter></function></tool_call>",
        )
        .unwrap();
        assert!(session.is_accepting().unwrap());
    }

    #[test]
    fn grammar_accepts_multiple_calls_and_enforces_nested_json_schema() {
        let tokenizer = ConstraintTokenizer::byte_level().unwrap();
        let plan = tokenizer
            .compile_qwen_tools(
                &[weather_tool(), forecast_tool()],
                &ToolConstraintOptions::default(),
            )
            .unwrap();
        let valid = b"<tool_call><function=get_weather><parameter=city>Tokyo</parameter></function></tool_call>\n<tool_call><function=get_forecast><parameter=coordinates>[35.6,139.7]</parameter><parameter=options>{\"units\":\"metric\"}</parameter></function></tool_call>";
        let mut session = plan.start_session().unwrap();
        consume_bytes(&mut session, valid).unwrap();
        assert!(session.is_accepting().unwrap());

        let invalid = b"<tool_call><function=get_forecast><parameter=coordinates>[35.6,139.7]</parameter><parameter=options>{\"units\":\"kelvin\"}</parameter>";
        let invalid_tokens = invalid
            .iter()
            .map(|byte| u32::from(*byte))
            .collect::<Vec<_>>();
        let session = plan.start_session().unwrap();
        assert!(session.validate_tokens(&invalid_tokens).unwrap() < invalid_tokens.len());
    }

    #[test]
    fn gemma_grammar_enforces_native_syntax_and_required_arguments() {
        let tokenizer = ConstraintTokenizer::byte_level_gemma().unwrap();
        let plan = tokenizer
            .compile_gemma_tools(&[weather_tool()], &ToolConstraintOptions::default())
            .unwrap();
        let mut speculative = plan.start_session().unwrap();
        speculative
            .commit_tokens(&gemma_tokens(
                "<|tool_call>call:get_weather{city:<|\"|><|\"|>}",
            ))
            .unwrap();
        let mut resolved = vec![257, u32::from(b'X')];
        speculative
            .truncate_invalid_speculative_bonus(&mut resolved)
            .unwrap();
        assert_eq!(resolved, vec![257]);

        let valid = b"<|tool_call>call:get_weather{days:2,city:<|\"|>Tokyo<|\"|>}<tool_call|>";
        let mut session = plan.start_session().unwrap();
        session
            .commit_tokens(&gemma_tokens(std::str::from_utf8(valid).unwrap()))
            .unwrap();
        assert!(session.is_accepting().unwrap());

        let missing_required = b"<|tool_call>call:get_weather{days:2}<tool_call|>";
        let tokens = gemma_tokens(std::str::from_utf8(missing_required).unwrap());
        let session = plan.start_session().unwrap();
        assert!(session.validate_tokens(&tokens).unwrap() < tokens.len());

        let with_thinking = concat!(
            "<|channel>thought\nI should use the weather tool.<channel|>",
            "<|tool_call>call:get_weather{city:<|\"|>Tokyo<|\"|>}<tool_call|>"
        );
        let mut session = plan.start_session().unwrap();
        session.commit_tokens(&gemma_tokens(with_thinking)).unwrap();
        assert!(session.is_accepting().unwrap());
    }

    #[test]
    fn gemma_grammar_enforces_parallel_and_forced_function_semantics() {
        let tokenizer = ConstraintTokenizer::byte_level_gemma().unwrap();
        let plan = tokenizer
            .compile_gemma_tools(
                &[weather_tool(), forecast_tool()],
                &ToolConstraintOptions {
                    choice: ToolChoiceConstraint::Function("get_weather".into()),
                    allow_parallel_calls: true,
                },
            )
            .unwrap();
        let valid = b"<|tool_call>call:get_weather{city:<|\"|>Tokyo<|\"|>}<tool_call|>";
        let mut session = plan.start_session().unwrap();
        session
            .commit_tokens(&gemma_tokens(std::str::from_utf8(valid).unwrap()))
            .unwrap();
        assert!(session.is_accepting().unwrap());

        let forecast = b"<|tool_call>call:get_forecast{";
        let tokens = gemma_tokens(std::str::from_utf8(forecast).unwrap());
        let session = plan.start_session().unwrap();
        assert!(session.validate_tokens(&tokens).unwrap() < tokens.len());

        let serial = tokenizer
            .compile_gemma_tools(
                &[weather_tool()],
                &ToolConstraintOptions {
                    choice: ToolChoiceConstraint::Required,
                    allow_parallel_calls: false,
                },
            )
            .unwrap();
        let twice = gemma_tokens(&format!(
            "{}{}",
            std::str::from_utf8(valid).unwrap(),
            std::str::from_utf8(valid).unwrap()
        ));
        let session = serial.start_session().unwrap();
        assert!(session.validate_tokens(&twice).unwrap() < twice.len());

        let parallel = tokenizer
            .compile_gemma_tools(&[weather_tool()], &ToolConstraintOptions::default())
            .unwrap();
        let mut session = parallel.start_session().unwrap();
        session.commit_tokens(&twice).unwrap();
        assert!(session.is_accepting().unwrap());
    }

    #[test]
    fn gemma_grammar_enforces_nested_objects_arrays_and_string_enums() {
        let tokenizer = ConstraintTokenizer::byte_level_gemma().unwrap();
        let plan = tokenizer
            .compile_gemma_tools(&[forecast_tool()], &ToolConstraintOptions::default())
            .unwrap();
        let valid = concat!(
            "<|tool_call>call:get_forecast{coordinates:[35.6,139.7],",
            "options:{units:<|\"|>metric<|\"|>}}<tool_call|>"
        );
        let mut session = plan.start_session().unwrap();
        session.commit_tokens(&gemma_tokens(valid)).unwrap();
        assert!(session.is_accepting().unwrap());

        let invalid = valid.replace("metric", "kelvin");
        let tokens = gemma_tokens(&invalid);
        let session = plan.start_session().unwrap();
        assert!(session.validate_tokens(&tokens).unwrap() < tokens.len());
    }

    #[test]
    fn glm_grammar_enforces_native_syntax_and_required_arguments() {
        let tokenizer = ConstraintTokenizer::byte_level().unwrap();
        let plan = tokenizer
            .compile_glm_tools(&[weather_tool()], &ToolConstraintOptions::default())
            .unwrap();
        let valid = concat!(
            "<tool_call>get_weather",
            "<arg_key>days</arg_key><arg_value>2</arg_value>",
            "<arg_key>city</arg_key><arg_value>Tokyo</arg_value>",
            "</tool_call>"
        );
        let mut session = plan.start_session().unwrap();
        consume_bytes(&mut session, valid.as_bytes()).unwrap();
        assert!(session.is_accepting().unwrap());

        let missing_required = concat!(
            "<tool_call>get_weather",
            "<arg_key>days</arg_key><arg_value>2</arg_value>",
            "</tool_call>"
        );
        let tokens = missing_required.bytes().map(u32::from).collect::<Vec<_>>();
        let session = plan.start_session().unwrap();
        assert!(session.validate_tokens(&tokens).unwrap() < tokens.len());

        let unknown = b"<tool_call>unknown";
        let tokens = unknown.iter().copied().map(u32::from).collect::<Vec<_>>();
        let session = plan.start_session().unwrap();
        assert!(session.validate_tokens(&tokens).unwrap() < tokens.len());
    }

    #[test]
    fn completed_glm_constraint_accepts_eos_without_consuming_it_as_grammar_text() {
        let tokenizer = ConstraintTokenizer::byte_level().unwrap();
        let plan = tokenizer
            .compile_glm_tools(
                &[weather_tool()],
                &ToolConstraintOptions {
                    choice: ToolChoiceConstraint::Required,
                    allow_parallel_calls: false,
                },
            )
            .unwrap();
        let mut incomplete = plan.start_session().unwrap();
        assert!(incomplete.commit_token(256).is_err());

        let valid = concat!(
            "<tool_call>get_weather",
            "<arg_key>city</arg_key><arg_value>Tokyo</arg_value>",
            "</tool_call>"
        );
        let mut complete = plan.start_session().unwrap();
        consume_bytes(&mut complete, valid.as_bytes()).unwrap();
        assert!(complete.is_accepting().unwrap());
        assert!(complete.compute_mask().unwrap().is_allowed(256));
        complete.commit_token(256).unwrap();
        assert!(complete.is_accepting().unwrap());
    }

    #[test]
    fn glm_grammar_enforces_parallel_and_forced_function_semantics() {
        let tokenizer = ConstraintTokenizer::byte_level().unwrap();
        let weather = concat!(
            "<tool_call>get_weather",
            "<arg_key>city</arg_key><arg_value>Tokyo</arg_value>",
            "</tool_call>"
        );
        let forced = tokenizer
            .compile_glm_tools(
                &[weather_tool(), forecast_tool()],
                &ToolConstraintOptions {
                    choice: ToolChoiceConstraint::Function("get_weather".into()),
                    allow_parallel_calls: true,
                },
            )
            .unwrap();
        let mut session = forced.start_session().unwrap();
        consume_bytes(&mut session, weather.as_bytes()).unwrap();
        assert!(session.is_accepting().unwrap());

        let forecast = b"<tool_call>get_forecast";
        let tokens = forecast.iter().copied().map(u32::from).collect::<Vec<_>>();
        let session = forced.start_session().unwrap();
        assert!(session.validate_tokens(&tokens).unwrap() < tokens.len());

        let twice = format!("{weather}{weather}");
        let serial = tokenizer
            .compile_glm_tools(
                &[weather_tool()],
                &ToolConstraintOptions {
                    choice: ToolChoiceConstraint::Required,
                    allow_parallel_calls: false,
                },
            )
            .unwrap();
        let session = serial.start_session().unwrap();
        let tokens = twice.bytes().map(u32::from).collect::<Vec<_>>();
        assert!(session.validate_tokens(&tokens).unwrap() < tokens.len());

        let parallel = tokenizer
            .compile_glm_tools(&[weather_tool()], &ToolConstraintOptions::default())
            .unwrap();
        let mut session = parallel.start_session().unwrap();
        session.commit_tokens(&tokens).unwrap();
        assert!(session.is_accepting().unwrap());
    }

    #[test]
    fn glm_grammar_enforces_nested_json_and_string_enums() {
        let tokenizer = ConstraintTokenizer::byte_level().unwrap();
        let plan = tokenizer
            .compile_glm_tools(&[forecast_tool()], &ToolConstraintOptions::default())
            .unwrap();
        let valid = concat!(
            "<tool_call>get_forecast",
            "<arg_key>coordinates</arg_key><arg_value>[35.6,139.7]</arg_value>",
            "<arg_key>options</arg_key><arg_value>{\"units\":\"metric\"}</arg_value>",
            "</tool_call>"
        );
        let mut session = plan.start_session().unwrap();
        consume_bytes(&mut session, valid.as_bytes()).unwrap();
        assert!(session.is_accepting().unwrap());

        let invalid = valid.replace("metric", "kelvin");
        let tokens = invalid.bytes().map(u32::from).collect::<Vec<_>>();
        let session = plan.start_session().unwrap();
        assert!(session.validate_tokens(&tokens).unwrap() < tokens.len());
    }
}
