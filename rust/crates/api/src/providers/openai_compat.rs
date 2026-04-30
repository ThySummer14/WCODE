use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::Deserialize;
use serde_json::{json, Value};

use crate::error::ApiError;
use crate::http_client::build_http_client_or_default;
use crate::types::{
    ContentBlockDelta, ContentBlockDeltaEvent, ContentBlockStartEvent, ContentBlockStopEvent,
    InputContentBlock, InputMessage, MessageDelta, MessageDeltaEvent, MessageRequest,
    MessageResponse, MessageStartEvent, MessageStopEvent, OutputContentBlock, StreamEvent,
    ToolChoice, ToolDefinition, ToolResultContentBlock, Usage,
};

use super::{missing_credentials_hint, preflight_message_request, Provider, ProviderFuture};

pub const DEFAULT_XAI_BASE_URL: &str = "https://api.x.ai/v1";
pub const DEFAULT_OPENAI_BASE_URL: &str = "https://api.openai.com/v1";
pub const DEFAULT_DASHSCOPE_BASE_URL: &str = "https://dashscope.aliyuncs.com/compatible-mode/v1";
pub const DEFAULT_DEEPSEEK_BASE_URL: &str = "https://api.deepseek.com";
pub const DEFAULT_MINIMAX_BASE_URL: &str = "https://api.minimaxi.com/v1";
pub const DEFAULT_MOONSHOT_BASE_URL: &str = "https://api.moonshot.cn/v1";
const REQUEST_ID_HEADER: &str = "request-id";
const ALT_REQUEST_ID_HEADER: &str = "x-request-id";
const DEFAULT_INITIAL_BACKOFF: Duration = Duration::from_secs(1);
const DEFAULT_MAX_BACKOFF: Duration = Duration::from_secs(128);
const DEFAULT_MAX_RETRIES: u32 = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OpenAiCompatConfig {
    pub provider_name: &'static str,
    pub api_key_env: &'static str,
    pub base_url_env: &'static str,
    pub default_base_url: &'static str,
    pub force_responses_api: bool,
    /// Maximum request body size in bytes. Provider-specific limits:
    /// - `DashScope`: 6MB (`6_291_456` bytes) - observed in dogfood testing
    /// - `OpenAI`: 100MB (`104_857_600` bytes)
    /// - `xAI`: 50MB (`52_428_800` bytes)
    pub max_request_body_bytes: usize,
}

const XAI_ENV_VARS: &[&str] = &["XAI_API_KEY"];
const OPENAI_ENV_VARS: &[&str] = &["OPENAI_API_KEY"];
const DASHSCOPE_ENV_VARS: &[&str] = &["DASHSCOPE_API_KEY"];
const DEEPSEEK_ENV_VARS: &[&str] = &["DEEPSEEK_API_KEY"];
const MINIMAX_ENV_VARS: &[&str] = &["MINIMAX_API_KEY"];
const MOONSHOT_ENV_VARS: &[&str] = &["MOONSHOT_API_KEY"];

// Provider-specific request body size limits in bytes
const XAI_MAX_REQUEST_BODY_BYTES: usize = 52_428_800; // 50MB
const OPENAI_MAX_REQUEST_BODY_BYTES: usize = 104_857_600; // 100MB
const DASHSCOPE_MAX_REQUEST_BODY_BYTES: usize = 6_291_456; // 6MB (observed limit in dogfood)

impl OpenAiCompatConfig {
    #[must_use]
    pub const fn xai() -> Self {
        Self {
            provider_name: "xAI",
            api_key_env: "XAI_API_KEY",
            base_url_env: "XAI_BASE_URL",
            default_base_url: DEFAULT_XAI_BASE_URL,
            force_responses_api: false,
            max_request_body_bytes: XAI_MAX_REQUEST_BODY_BYTES,
        }
    }

    #[must_use]
    pub const fn openai() -> Self {
        Self {
            provider_name: "OpenAI",
            api_key_env: "OPENAI_API_KEY",
            base_url_env: "OPENAI_BASE_URL",
            default_base_url: DEFAULT_OPENAI_BASE_URL,
            force_responses_api: false,
            max_request_body_bytes: OPENAI_MAX_REQUEST_BODY_BYTES,
        }
    }

    #[must_use]
    pub const fn openai_responses() -> Self {
        Self {
            provider_name: "OpenAI Responses",
            api_key_env: "OPENAI_API_KEY",
            base_url_env: "OPENAI_BASE_URL",
            default_base_url: DEFAULT_OPENAI_BASE_URL,
            force_responses_api: true,
            max_request_body_bytes: OPENAI_MAX_REQUEST_BODY_BYTES,
        }
    }

    /// Alibaba `DashScope` compatible-mode endpoint (Qwen family models).
    /// Uses the OpenAI-compatible REST shape at /compatible-mode/v1.
    /// Requested via Discord #clawcode-get-help: native Alibaba API for
    /// higher rate limits than going through `OpenRouter`.
    #[must_use]
    pub const fn dashscope() -> Self {
        Self {
            provider_name: "DashScope",
            api_key_env: "DASHSCOPE_API_KEY",
            base_url_env: "DASHSCOPE_BASE_URL",
            default_base_url: DEFAULT_DASHSCOPE_BASE_URL,
            force_responses_api: false,
            max_request_body_bytes: DASHSCOPE_MAX_REQUEST_BODY_BYTES,
        }
    }

    #[must_use]
    pub const fn deepseek() -> Self {
        Self {
            provider_name: "DeepSeek",
            api_key_env: "DEEPSEEK_API_KEY",
            base_url_env: "DEEPSEEK_BASE_URL",
            default_base_url: DEFAULT_DEEPSEEK_BASE_URL,
            force_responses_api: false,
            max_request_body_bytes: OPENAI_MAX_REQUEST_BODY_BYTES,
        }
    }

    #[must_use]
    pub const fn minimax() -> Self {
        Self {
            provider_name: "MiniMax",
            api_key_env: "MINIMAX_API_KEY",
            base_url_env: "MINIMAX_BASE_URL",
            default_base_url: DEFAULT_MINIMAX_BASE_URL,
            force_responses_api: false,
            max_request_body_bytes: OPENAI_MAX_REQUEST_BODY_BYTES,
        }
    }

    #[must_use]
    pub const fn moonshot() -> Self {
        Self {
            provider_name: "Moonshot AI",
            api_key_env: "MOONSHOT_API_KEY",
            base_url_env: "MOONSHOT_BASE_URL",
            default_base_url: DEFAULT_MOONSHOT_BASE_URL,
            force_responses_api: false,
            max_request_body_bytes: OPENAI_MAX_REQUEST_BODY_BYTES,
        }
    }

    #[must_use]
    pub fn credential_env_vars(self) -> &'static [&'static str] {
        match self.provider_name {
            "xAI" => XAI_ENV_VARS,
            "OpenAI" | "OpenAI Responses" => OPENAI_ENV_VARS,
            "DashScope" => DASHSCOPE_ENV_VARS,
            "DeepSeek" => DEEPSEEK_ENV_VARS,
            "MiniMax" => MINIMAX_ENV_VARS,
            "Moonshot AI" => MOONSHOT_ENV_VARS,
            _ => &[],
        }
    }

    #[must_use]
    fn should_use_responses_api(self, base_url: &str, model: &str) -> bool {
        self.force_responses_api || should_use_responses_api(base_url, model)
    }
}

#[derive(Debug, Clone)]
pub struct OpenAiCompatClient {
    http: reqwest::Client,
    api_key: String,
    config: OpenAiCompatConfig,
    base_url: String,
    max_retries: u32,
    initial_backoff: Duration,
    max_backoff: Duration,
}

impl OpenAiCompatClient {
    const fn config(&self) -> OpenAiCompatConfig {
        self.config
    }

    #[must_use]
    pub fn base_url(&self) -> &str {
        &self.base_url
    }
    #[must_use]
    pub fn new(api_key: impl Into<String>, config: OpenAiCompatConfig) -> Self {
        Self {
            http: build_http_client_or_default(),
            api_key: api_key.into(),
            config,
            base_url: read_base_url(config),
            max_retries: DEFAULT_MAX_RETRIES,
            initial_backoff: DEFAULT_INITIAL_BACKOFF,
            max_backoff: DEFAULT_MAX_BACKOFF,
        }
    }

    pub fn from_env(config: OpenAiCompatConfig) -> Result<Self, ApiError> {
        let Some(api_key) = read_env_non_empty(config.api_key_env)? else {
            let hint = missing_credentials_hint(config.credential_env_vars()).or_else(|| {
                (config.api_key_env == "OPENAI_API_KEY"
                    && std::env::var_os(config.base_url_env).is_some())
                .then(|| {
                    format!(
                        "I see {} is set — if you are pointing at a local OpenAI-compatible server that does not require auth, export {} with any non-empty placeholder value so the OpenAI-compatible provider can start.",
                        config.base_url_env, config.api_key_env
                    )
                })
            });
            return Err(match hint {
                Some(hint) => ApiError::missing_credentials_with_hint(
                    config.provider_name,
                    config.credential_env_vars(),
                    hint,
                ),
                None => ApiError::missing_credentials(
                    config.provider_name,
                    config.credential_env_vars(),
                ),
            });
        };
        Ok(Self::new(api_key, config))
    }

    #[must_use]
    pub fn with_base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = base_url.into();
        self
    }

    #[must_use]
    pub fn with_retry_policy(
        mut self,
        max_retries: u32,
        initial_backoff: Duration,
        max_backoff: Duration,
    ) -> Self {
        self.max_retries = max_retries;
        self.initial_backoff = initial_backoff;
        self.max_backoff = max_backoff;
        self
    }

    pub async fn send_message(
        &self,
        request: &MessageRequest,
    ) -> Result<MessageResponse, ApiError> {
        let request = MessageRequest {
            stream: false,
            ..request.clone()
        };
        preflight_message_request(&request)?;
        let response = self.send_with_retry(&request).await?;
        let request_id = request_id_from_headers(response.headers());
        let body = response.text().await.map_err(ApiError::from)?;
        // Some backends return {"error":{"message":"...","type":"...","code":...}}
        // instead of a valid completion object. Check for this before attempting
        // full deserialization so the user sees the actual error, not a cryptic
        // "missing field 'id'" parse failure.
        if let Ok(raw) = serde_json::from_str::<serde_json::Value>(&body) {
            if let Some(err_obj) = raw.get("error") {
                if let Some(error) = api_error_from_error_object(
                    &raw,
                    err_obj,
                    &body,
                    request_id.clone(),
                    "provider returned an error",
                ) {
                    return Err(error);
                }
            }
        }
        if self
            .config
            .should_use_responses_api(&self.base_url, &request.model)
        {
            let payload = serde_json::from_str::<ResponsesApiResponse>(&body).map_err(|error| {
                ApiError::json_deserialize(self.config.provider_name, &request.model, &body, error)
            })?;
            let mut normalized = normalize_responses_response(&request.model, payload);
            if normalized.request_id.is_none() {
                normalized.request_id = request_id;
            }
            return Ok(normalized);
        }
        let payload = serde_json::from_str::<ChatCompletionResponse>(&body).map_err(|error| {
            ApiError::json_deserialize(self.config.provider_name, &request.model, &body, error)
        })?;
        let mut normalized = normalize_response(&request.model, payload)?;
        if normalized.request_id.is_none() {
            normalized.request_id = request_id;
        }
        Ok(normalized)
    }

    pub async fn stream_message(
        &self,
        request: &MessageRequest,
    ) -> Result<MessageStream, ApiError> {
        preflight_message_request(request)?;
        if self
            .config
            .should_use_responses_api(&self.base_url, &request.model)
        {
            let response = self
                .send_with_retry(&request.clone().with_streaming())
                .await?;
            return Ok(MessageStream {
                request_id: request_id_from_headers(response.headers()),
                kind: MessageStreamKind::Responses {
                    response,
                    parser: ResponsesSseParser::with_context(
                        self.config.provider_name,
                        request.model.clone(),
                    ),
                    pending: VecDeque::new(),
                    done: false,
                    state: ResponsesStreamState::new(request.model.clone()),
                },
            });
        }
        let response = self
            .send_with_retry(&request.clone().with_streaming())
            .await?;
        Ok(MessageStream {
            request_id: request_id_from_headers(response.headers()),
            kind: MessageStreamKind::Chat {
                response,
                parser: OpenAiSseParser::with_context(
                    self.config.provider_name,
                    request.model.clone(),
                ),
                pending: VecDeque::new(),
                done: false,
                state: StreamState::new(request.model.clone()),
            },
        })
    }

    async fn send_with_retry(
        &self,
        request: &MessageRequest,
    ) -> Result<reqwest::Response, ApiError> {
        let mut attempts = 0;

        let last_error = loop {
            attempts += 1;
            let retryable_error = match self.send_raw_request(request).await {
                Ok(response) => match expect_success(response).await {
                    Ok(response) => return Ok(response),
                    Err(error) if error.is_retryable() && attempts <= self.max_retries + 1 => error,
                    Err(error) => return Err(error),
                },
                Err(error) if error.is_retryable() && attempts <= self.max_retries + 1 => error,
                Err(error) => return Err(error),
            };

            if attempts > self.max_retries {
                break retryable_error;
            }

            tokio::time::sleep(self.jittered_backoff_for_attempt(attempts)?).await;
        };

        Err(ApiError::RetriesExhausted {
            attempts,
            last_error: Box::new(last_error),
        })
    }

    async fn send_raw_request(
        &self,
        request: &MessageRequest,
    ) -> Result<reqwest::Response, ApiError> {
        let use_responses = self
            .config
            .should_use_responses_api(&self.base_url, &request.model);
        let payload = if use_responses {
            let payload = build_responses_request(request);
            check_payload_body_size(&payload, self.config())?;
            payload
        } else {
            check_request_body_size(request, self.config())?;
            build_chat_completion_request(request, self.config())
        };

        let request_url = if use_responses {
            responses_endpoint(&self.base_url)
        } else {
            chat_completions_endpoint(&self.base_url)
        };
        self.http
            .post(&request_url)
            .header("content-type", "application/json")
            .bearer_auth(&self.api_key)
            .json(&payload)
            .send()
            .await
            .map_err(ApiError::from)
    }

    fn backoff_for_attempt(&self, attempt: u32) -> Result<Duration, ApiError> {
        let Some(multiplier) = 1_u32.checked_shl(attempt.saturating_sub(1)) else {
            return Err(ApiError::BackoffOverflow {
                attempt,
                base_delay: self.initial_backoff,
            });
        };
        Ok(self
            .initial_backoff
            .checked_mul(multiplier)
            .map_or(self.max_backoff, |delay| delay.min(self.max_backoff)))
    }

    fn jittered_backoff_for_attempt(&self, attempt: u32) -> Result<Duration, ApiError> {
        let base = self.backoff_for_attempt(attempt)?;
        Ok(base + jitter_for_base(base))
    }
}

/// Process-wide counter that guarantees distinct jitter samples even when
/// the system clock resolution is coarser than consecutive retry sleeps.
static JITTER_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Returns a random additive jitter in `[0, base]` to decorrelate retries
/// Deserialize a JSON field as a `Vec<T>`, treating an explicit `null` value
/// the same as a missing field (i.e. as an empty vector).
/// Some OpenAI-compatible providers emit `"tool_calls": null` instead of
/// omitting the field or using `[]`, which serde's `#[serde(default)]` alone
/// does not tolerate — `default` only handles absent keys, not null values.
fn deserialize_null_as_empty_vec<'de, D, T>(deserializer: D) -> Result<Vec<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: serde::Deserialize<'de>,
{
    Ok(Option::<Vec<T>>::deserialize(deserializer)?.unwrap_or_default())
}

/// from multiple concurrent clients. Entropy is drawn from the nanosecond
/// wall clock mixed with a monotonic counter and run through a splitmix64
/// finalizer; adequate for retry jitter (no cryptographic requirement).
fn jitter_for_base(base: Duration) -> Duration {
    let base_nanos = u64::try_from(base.as_nanos()).unwrap_or(u64::MAX);
    if base_nanos == 0 {
        return Duration::ZERO;
    }
    let raw_nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| {
            u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX)
        });
    let tick = JITTER_COUNTER.fetch_add(1, Ordering::Relaxed);
    let mut mixed = raw_nanos
        .wrapping_add(tick)
        .wrapping_add(0x9E37_79B9_7F4A_7C15);
    mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    mixed ^= mixed >> 31;
    let jitter_nanos = mixed % base_nanos.saturating_add(1);
    Duration::from_nanos(jitter_nanos)
}

impl Provider for OpenAiCompatClient {
    type Stream = MessageStream;

    fn send_message<'a>(
        &'a self,
        request: &'a MessageRequest,
    ) -> ProviderFuture<'a, MessageResponse> {
        Box::pin(async move { self.send_message(request).await })
    }

    fn stream_message<'a>(
        &'a self,
        request: &'a MessageRequest,
    ) -> ProviderFuture<'a, Self::Stream> {
        Box::pin(async move { self.stream_message(request).await })
    }
}

#[derive(Debug)]
pub struct MessageStream {
    request_id: Option<String>,
    kind: MessageStreamKind,
}

#[derive(Debug)]
enum MessageStreamKind {
    Chat {
        response: reqwest::Response,
        parser: OpenAiSseParser,
        pending: VecDeque<StreamEvent>,
        done: bool,
        state: StreamState,
    },
    Responses {
        response: reqwest::Response,
        parser: ResponsesSseParser,
        pending: VecDeque<StreamEvent>,
        done: bool,
        state: ResponsesStreamState,
    },
}

impl MessageStream {
    #[must_use]
    pub fn request_id(&self) -> Option<&str> {
        self.request_id.as_deref()
    }

    pub async fn next_event(&mut self) -> Result<Option<StreamEvent>, ApiError> {
        match &mut self.kind {
            MessageStreamKind::Chat {
                response,
                parser,
                pending,
                done,
                state,
            } => loop {
                if let Some(event) = pending.pop_front() {
                    return Ok(Some(event));
                }

                if *done {
                    pending.extend(state.finish()?);
                    if let Some(event) = pending.pop_front() {
                        return Ok(Some(event));
                    }
                    return Ok(None);
                }

                match response.chunk().await? {
                    Some(chunk) => {
                        for parsed in parser.push(&chunk)? {
                            pending.extend(state.ingest_chunk(parsed)?);
                        }
                    }
                    None => {
                        *done = true;
                    }
                }
            },
            MessageStreamKind::Responses {
                response,
                parser,
                pending,
                done,
                state,
            } => loop {
                if let Some(event) = pending.pop_front() {
                    return Ok(Some(event));
                }

                if *done {
                    pending.extend(state.finish());
                    if let Some(event) = pending.pop_front() {
                        return Ok(Some(event));
                    }
                    return Ok(None);
                }

                match response.chunk().await? {
                    Some(chunk) => {
                        for parsed in parser.push(&chunk)? {
                            pending.extend(state.ingest_chunk(parsed));
                        }
                    }
                    None => {
                        *done = true;
                    }
                }
            },
        }
    }
}

#[derive(Debug, Default)]
struct OpenAiSseParser {
    buffer: Vec<u8>,
    provider: String,
    model: String,
}

impl OpenAiSseParser {
    fn with_context(provider: impl Into<String>, model: impl Into<String>) -> Self {
        Self {
            buffer: Vec::new(),
            provider: provider.into(),
            model: model.into(),
        }
    }

    fn push(&mut self, chunk: &[u8]) -> Result<Vec<ChatCompletionChunk>, ApiError> {
        self.buffer.extend_from_slice(chunk);
        let mut events = Vec::new();

        while let Some(frame) = next_sse_frame(&mut self.buffer) {
            if let Some(event) = parse_sse_frame(&frame, &self.provider, &self.model)? {
                events.push(event);
            }
        }

        Ok(events)
    }
}

#[derive(Debug, Default)]
struct ResponsesSseParser {
    buffer: Vec<u8>,
    provider: String,
    model: String,
}

impl ResponsesSseParser {
    fn with_context(provider: impl Into<String>, model: impl Into<String>) -> Self {
        Self {
            buffer: Vec::new(),
            provider: provider.into(),
            model: model.into(),
        }
    }

    fn push(&mut self, chunk: &[u8]) -> Result<Vec<ResponsesStreamChunk>, ApiError> {
        self.buffer.extend_from_slice(chunk);
        let mut events = Vec::new();

        while let Some(frame) = next_sse_frame(&mut self.buffer) {
            if let Some(event) = parse_responses_sse_frame(&frame, &self.provider, &self.model)? {
                events.push(event);
            }
        }

        Ok(events)
    }
}

#[derive(Debug)]
struct ResponsesStreamState {
    fallback_model: String,
    response_id: Option<String>,
    response_model: Option<String>,
    response_status: Option<String>,
    next_content_index: u32,
    message_started: bool,
    finished: bool,
    saw_tool_use: bool,
    usage: Option<Usage>,
    text_blocks: BTreeMap<ResponsesTextBlockKey, ResponsesTextBlockState>,
    reasoning_blocks: BTreeMap<ResponsesReasoningBlockKey, ResponsesReasoningBlockState>,
    tool_calls: BTreeMap<u32, ResponsesToolCallState>,
}

impl ResponsesStreamState {
    fn new(fallback_model: String) -> Self {
        Self {
            fallback_model,
            response_id: None,
            response_model: None,
            response_status: None,
            next_content_index: 0,
            message_started: false,
            finished: false,
            saw_tool_use: false,
            usage: None,
            text_blocks: BTreeMap::new(),
            reasoning_blocks: BTreeMap::new(),
            tool_calls: BTreeMap::new(),
        }
    }

    #[allow(clippy::too_many_lines)]
    fn ingest_chunk(&mut self, chunk: ResponsesStreamChunk) -> Vec<StreamEvent> {
        let mut events = Vec::new();
        match chunk {
            ResponsesStreamChunk::ResponseCreated { response }
            | ResponsesStreamChunk::ResponseInProgress { response } => {
                self.apply_response_summary(response);
                self.ensure_message_started(&mut events);
            }
            ResponsesStreamChunk::ResponseOutputItemAdded { item, output_index } => {
                self.ensure_message_started(&mut events);
                if let ResponsesStreamOutputItem::FunctionCall {
                    call_id,
                    name,
                    arguments,
                } = item
                {
                    self.saw_tool_use = true;
                    self.prepare_tool_call(output_index, &mut events);
                    let state = self.tool_call_mut(output_index);
                    state.set_metadata(call_id, name);
                    if !arguments.is_empty() {
                        state.arguments.push_str(&arguments);
                    }
                    events.extend(state.start_and_delta_events());
                }
            }
            ResponsesStreamChunk::ResponseContentPartAdded {
                part,
                output_index,
                content_index,
            } => {
                self.ensure_message_started(&mut events);
                let state = self.text_block_mut(output_index, content_index, &mut events);
                match part {
                    ResponsesContentBlock::OutputText { text } => {
                        events.extend(state.delta_events(&text));
                    }
                    ResponsesContentBlock::Refusal { refusal } => {
                        events.extend(state.delta_events(&refusal));
                    }
                    ResponsesContentBlock::Other => {}
                }
            }
            ResponsesStreamChunk::ResponseOutputTextDelta {
                output_index,
                content_index,
                delta,
            }
            | ResponsesStreamChunk::ResponseRefusalDelta {
                output_index,
                content_index,
                delta,
            } => {
                self.ensure_message_started(&mut events);
                let state = self.text_block_mut(output_index, content_index, &mut events);
                events.extend(state.delta_events(&delta));
            }
            ResponsesStreamChunk::ResponseOutputTextDone {
                output_index,
                content_index,
                text,
            } => {
                self.ensure_message_started(&mut events);
                let state = self.text_block_mut(output_index, content_index, &mut events);
                events.extend(state.done_events(&text));
            }
            ResponsesStreamChunk::ResponseRefusalDone {
                output_index,
                content_index,
                refusal,
            } => {
                self.ensure_message_started(&mut events);
                let state = self.text_block_mut(output_index, content_index, &mut events);
                events.extend(state.done_events(&refusal));
            }
            ResponsesStreamChunk::ResponseFunctionCallArgumentsDelta {
                output_index,
                delta,
            } => {
                self.ensure_message_started(&mut events);
                self.saw_tool_use = true;
                self.prepare_tool_call(output_index, &mut events);
                let state = self.tool_call_mut(output_index);
                state.arguments.push_str(&delta);
                events.extend(state.start_and_delta_events());
            }
            ResponsesStreamChunk::ResponseFunctionCallArgumentsDone {
                output_index,
                arguments,
            } => {
                self.ensure_message_started(&mut events);
                self.saw_tool_use = true;
                self.prepare_tool_call(output_index, &mut events);
                let state = self.tool_call_mut(output_index);
                state.replace_arguments_if_more_complete(arguments);
                events.extend(state.start_and_delta_events());
            }
            ResponsesStreamChunk::ResponseReasoningSummaryPartAdded {
                part,
                output_index,
                summary_index,
            } => {
                self.ensure_message_started(&mut events);
                if let ResponsesReasoningSummaryPart::SummaryText { text } = part {
                    let state = self.reasoning_block_mut(output_index, summary_index, &mut events);
                    events.extend(state.delta_events(&text));
                }
            }
            ResponsesStreamChunk::ResponseReasoningSummaryTextDelta {
                output_index,
                summary_index,
                delta,
            } => {
                self.ensure_message_started(&mut events);
                let state = self.reasoning_block_mut(output_index, summary_index, &mut events);
                events.extend(state.delta_events(&delta));
            }
            ResponsesStreamChunk::ResponseReasoningSummaryTextDone {
                output_index,
                summary_index,
                text,
            } => {
                self.ensure_message_started(&mut events);
                let state = self.reasoning_block_mut(output_index, summary_index, &mut events);
                events.extend(state.done_events(&text));
            }
            ResponsesStreamChunk::ResponseOutputItemDone { item, output_index } => {
                self.ensure_message_started(&mut events);
                match item {
                    ResponsesStreamOutputItem::FunctionCall {
                        call_id,
                        name,
                        arguments,
                    } => {
                        self.saw_tool_use = true;
                        self.prepare_tool_call(output_index, &mut events);
                        let state = self.tool_call_mut(output_index);
                        state.set_metadata(call_id, name);
                        state.replace_arguments_if_more_complete(arguments);
                        events.extend(state.start_and_delta_events());
                        events.extend(state.stop_events());
                    }
                    ResponsesStreamOutputItem::Message { content, .. } => {
                        for (content_index, block) in content.into_iter().enumerate() {
                            let Ok(content_index) = u32::try_from(content_index) else {
                                continue;
                            };
                            let state =
                                self.text_block_mut(output_index, content_index, &mut events);
                            match block {
                                ResponsesContentBlock::OutputText { text } => {
                                    events.extend(state.done_events(&text));
                                }
                                ResponsesContentBlock::Refusal { refusal } => {
                                    events.extend(state.done_events(&refusal));
                                }
                                ResponsesContentBlock::Other => {}
                            }
                        }
                    }
                    ResponsesStreamOutputItem::Reasoning { summary } => {
                        for (summary_index, part) in summary.into_iter().enumerate() {
                            let Ok(summary_index) = u32::try_from(summary_index) else {
                                continue;
                            };
                            if let ResponsesReasoningSummaryPart::SummaryText { text } = part {
                                let state = self.reasoning_block_mut(
                                    output_index,
                                    summary_index,
                                    &mut events,
                                );
                                events.extend(state.done_events(&text));
                            }
                        }
                    }
                    ResponsesStreamOutputItem::Other => {}
                }
            }
            ResponsesStreamChunk::ResponseCompleted { response } => {
                self.apply_response_summary(response);
                events.extend(self.finish());
            }
            ResponsesStreamChunk::Other => {}
        }
        events
    }

    fn apply_response_summary(&mut self, response: ResponsesStreamResponse) {
        self.response_id = Some(response.id);
        if let Some(model) = response.model.filter(|value| !value.is_empty()) {
            self.response_model = Some(model);
        }
        if let Some(status) = response.status.filter(|value| !value.is_empty()) {
            self.response_status = Some(status);
        }
        if let Some(usage) = response.usage {
            self.usage = Some(Usage {
                input_tokens: usage.input_tokens,
                cache_creation_input_tokens: 0,
                cache_read_input_tokens: 0,
                output_tokens: usage.output_tokens,
            });
        }
    }

    fn ensure_message_started(&mut self, events: &mut Vec<StreamEvent>) {
        if self.message_started {
            return;
        }
        self.message_started = true;
        events.push(StreamEvent::MessageStart(MessageStartEvent {
            message: MessageResponse {
                id: self
                    .response_id
                    .clone()
                    .unwrap_or_else(|| "resp_stream".to_string()),
                kind: "message".to_string(),
                role: "assistant".to_string(),
                content: Vec::new(),
                model: self
                    .response_model
                    .clone()
                    .unwrap_or_else(|| self.fallback_model.clone()),
                stop_reason: None,
                stop_sequence: None,
                usage: Usage::default(),
                request_id: None,
            },
        }));
    }

    fn allocate_content_block_index(&mut self) -> u32 {
        let index = self.next_content_index;
        self.next_content_index = self.next_content_index.saturating_add(1);
        index
    }

    fn text_block_mut(
        &mut self,
        output_index: u32,
        content_index: u32,
        events: &mut Vec<StreamEvent>,
    ) -> &mut ResponsesTextBlockState {
        let key = ResponsesTextBlockKey {
            output_index,
            content_index,
        };
        if !self.text_blocks.contains_key(&key) {
            self.stop_open_reasoning_blocks(events);
            self.stop_open_tool_calls(events);
            let block_index = self.allocate_content_block_index();
            self.text_blocks
                .insert(key, ResponsesTextBlockState::new(block_index));
        }
        self.text_blocks
            .get_mut(&key)
            .expect("text block should exist after insert")
    }

    fn tool_call_mut(&mut self, output_index: u32) -> &mut ResponsesToolCallState {
        if !self.tool_calls.contains_key(&output_index) {
            let block_index = self.allocate_content_block_index();
            self.tool_calls.insert(
                output_index,
                ResponsesToolCallState::new_pending(block_index),
            );
        }
        self.tool_calls
            .get_mut(&output_index)
            .expect("tool call should exist after insert")
    }

    fn reasoning_block_mut(
        &mut self,
        output_index: u32,
        summary_index: u32,
        events: &mut Vec<StreamEvent>,
    ) -> &mut ResponsesReasoningBlockState {
        let key = ResponsesReasoningBlockKey {
            output_index,
            summary_index,
        };
        if !self.reasoning_blocks.contains_key(&key) {
            self.stop_open_text_blocks(events);
            self.stop_open_tool_calls(events);
            let block_index = self.allocate_content_block_index();
            self.reasoning_blocks
                .insert(key, ResponsesReasoningBlockState::new(block_index));
        }
        self.reasoning_blocks
            .get_mut(&key)
            .expect("reasoning block should exist after insert")
    }

    fn prepare_tool_call(&mut self, output_index: u32, events: &mut Vec<StreamEvent>) {
        if !self.tool_calls.contains_key(&output_index) {
            self.stop_open_text_blocks(events);
            self.stop_open_reasoning_blocks(events);
        }
    }

    fn stop_open_text_blocks(&mut self, events: &mut Vec<StreamEvent>) {
        for state in self.text_blocks.values_mut() {
            events.extend(state.stop_events());
        }
    }

    fn stop_open_reasoning_blocks(&mut self, events: &mut Vec<StreamEvent>) {
        for state in self.reasoning_blocks.values_mut() {
            events.extend(state.stop_events());
        }
    }

    fn stop_open_tool_calls(&mut self, events: &mut Vec<StreamEvent>) {
        for state in self.tool_calls.values_mut() {
            events.extend(state.start_and_delta_events());
            events.extend(state.stop_events());
        }
    }

    fn finish(&mut self) -> Vec<StreamEvent> {
        if self.finished {
            return Vec::new();
        }
        self.finished = true;

        let mut events = Vec::new();
        self.ensure_message_started(&mut events);
        self.stop_open_text_blocks(&mut events);
        self.stop_open_reasoning_blocks(&mut events);
        self.stop_open_tool_calls(&mut events);
        events.push(StreamEvent::MessageDelta(MessageDeltaEvent {
            delta: MessageDelta {
                stop_reason: Some(responses_stop_reason(
                    self.response_status.as_deref(),
                    self.saw_tool_use,
                )),
                stop_sequence: None,
            },
            usage: self.usage.clone().unwrap_or_default(),
        }));
        events.push(StreamEvent::MessageStop(MessageStopEvent {}));
        events
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct ResponsesTextBlockKey {
    output_index: u32,
    content_index: u32,
}

#[derive(Debug)]
struct ResponsesTextBlockState {
    block_index: u32,
    started: bool,
    stopped: bool,
    emitted_len: usize,
}

impl ResponsesTextBlockState {
    const fn new(block_index: u32) -> Self {
        Self {
            block_index,
            started: false,
            stopped: false,
            emitted_len: 0,
        }
    }

    fn delta_events(&mut self, delta: &str) -> Vec<StreamEvent> {
        if self.stopped {
            return Vec::new();
        }
        let mut events = self.start_events();
        if !delta.is_empty() {
            self.emitted_len += delta.len();
            events.push(StreamEvent::ContentBlockDelta(ContentBlockDeltaEvent {
                index: self.block_index,
                delta: ContentBlockDelta::TextDelta {
                    text: delta.to_string(),
                },
            }));
        }
        events
    }

    fn done_events(&mut self, text: &str) -> Vec<StreamEvent> {
        if self.stopped {
            return Vec::new();
        }
        let mut events = self.start_events();
        if text.len() > self.emitted_len {
            let delta = text[self.emitted_len..].to_string();
            self.emitted_len = text.len();
            events.push(StreamEvent::ContentBlockDelta(ContentBlockDeltaEvent {
                index: self.block_index,
                delta: ContentBlockDelta::TextDelta { text: delta },
            }));
        }
        events.extend(self.stop_events());
        events
    }

    fn start_events(&mut self) -> Vec<StreamEvent> {
        if self.started {
            return Vec::new();
        }
        self.started = true;
        vec![StreamEvent::ContentBlockStart(ContentBlockStartEvent {
            index: self.block_index,
            content_block: OutputContentBlock::Text {
                text: String::new(),
            },
        })]
    }

    fn stop_events(&mut self) -> Vec<StreamEvent> {
        if !self.started || self.stopped {
            return Vec::new();
        }
        self.stopped = true;
        vec![StreamEvent::ContentBlockStop(ContentBlockStopEvent {
            index: self.block_index,
        })]
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct ResponsesReasoningBlockKey {
    output_index: u32,
    summary_index: u32,
}

#[derive(Debug)]
struct ResponsesReasoningBlockState {
    block_index: u32,
    started: bool,
    stopped: bool,
    emitted_len: usize,
}

impl ResponsesReasoningBlockState {
    const fn new(block_index: u32) -> Self {
        Self {
            block_index,
            started: false,
            stopped: false,
            emitted_len: 0,
        }
    }

    fn delta_events(&mut self, delta: &str) -> Vec<StreamEvent> {
        if self.stopped {
            return Vec::new();
        }
        let mut events = self.start_events();
        if !delta.is_empty() {
            self.emitted_len += delta.len();
            events.push(StreamEvent::ContentBlockDelta(ContentBlockDeltaEvent {
                index: self.block_index,
                delta: ContentBlockDelta::ThinkingDelta {
                    thinking: delta.to_string(),
                },
            }));
        }
        events
    }

    fn done_events(&mut self, text: &str) -> Vec<StreamEvent> {
        if self.stopped {
            return Vec::new();
        }
        let mut events = self.start_events();
        if text.len() > self.emitted_len {
            let delta = text[self.emitted_len..].to_string();
            self.emitted_len = text.len();
            events.push(StreamEvent::ContentBlockDelta(ContentBlockDeltaEvent {
                index: self.block_index,
                delta: ContentBlockDelta::ThinkingDelta { thinking: delta },
            }));
        }
        events.extend(self.stop_events());
        events
    }

    fn start_events(&mut self) -> Vec<StreamEvent> {
        if self.started {
            return Vec::new();
        }
        self.started = true;
        vec![StreamEvent::ContentBlockStart(ContentBlockStartEvent {
            index: self.block_index,
            content_block: OutputContentBlock::Thinking {
                thinking: String::new(),
                signature: None,
            },
        })]
    }

    fn stop_events(&mut self) -> Vec<StreamEvent> {
        if !self.started || self.stopped {
            return Vec::new();
        }
        self.stopped = true;
        vec![StreamEvent::ContentBlockStop(ContentBlockStopEvent {
            index: self.block_index,
        })]
    }
}

#[derive(Debug)]
struct ResponsesToolCallState {
    block_index: u32,
    id: Option<String>,
    name: Option<String>,
    arguments: String,
    emitted_len: usize,
    started: bool,
    stopped: bool,
}

impl ResponsesToolCallState {
    fn new_pending(block_index: u32) -> Self {
        Self {
            block_index,
            id: None,
            name: None,
            arguments: String::new(),
            emitted_len: 0,
            started: false,
            stopped: false,
        }
    }

    fn set_metadata(&mut self, id: String, name: String) {
        if !id.is_empty() {
            self.id = Some(id);
        }
        if !name.is_empty() {
            self.name = Some(name);
        }
    }

    fn replace_arguments_if_more_complete(&mut self, arguments: String) {
        if arguments.len() > self.arguments.len() && arguments.starts_with(&self.arguments) {
            self.arguments = arguments;
        }
    }

    fn start_and_delta_events(&mut self) -> Vec<StreamEvent> {
        if self.stopped {
            return Vec::new();
        }
        let mut events = Vec::new();
        if !self.started {
            let Some(name) = self.name.clone() else {
                return events;
            };
            self.started = true;
            events.push(StreamEvent::ContentBlockStart(ContentBlockStartEvent {
                index: self.block_index,
                content_block: OutputContentBlock::ToolUse {
                    id: self
                        .id
                        .clone()
                        .unwrap_or_else(|| format!("call_{}", self.block_index)),
                    name,
                    input: json!({}),
                },
            }));
        }
        if self.emitted_len < self.arguments.len() {
            let delta = self.arguments[self.emitted_len..].to_string();
            self.emitted_len = self.arguments.len();
            events.push(StreamEvent::ContentBlockDelta(ContentBlockDeltaEvent {
                index: self.block_index,
                delta: ContentBlockDelta::InputJsonDelta {
                    partial_json: delta,
                },
            }));
        }
        events
    }

    fn stop_events(&mut self) -> Vec<StreamEvent> {
        if !self.started || self.stopped {
            return Vec::new();
        }
        self.stopped = true;
        vec![StreamEvent::ContentBlockStop(ContentBlockStopEvent {
            index: self.block_index,
        })]
    }
}

#[allow(clippy::struct_excessive_bools)]
#[derive(Debug)]
struct StreamState {
    model: String,
    next_content_index: u32,
    message_started: bool,
    text_block_index: Option<u32>,
    text_finished: bool,
    thinking_block_index: Option<u32>,
    thinking_finished: bool,
    finished: bool,
    stop_reason: Option<String>,
    usage: Option<Usage>,
    tool_calls: BTreeMap<u32, ToolCallState>,
}

impl StreamState {
    fn new(model: String) -> Self {
        Self {
            model,
            next_content_index: 0,
            message_started: false,
            text_block_index: None,
            text_finished: false,
            thinking_block_index: None,
            thinking_finished: false,
            finished: false,
            stop_reason: None,
            usage: None,
            tool_calls: BTreeMap::new(),
        }
    }

    fn ingest_chunk(&mut self, chunk: ChatCompletionChunk) -> Result<Vec<StreamEvent>, ApiError> {
        let mut events = Vec::new();
        if !self.message_started {
            self.message_started = true;
            events.push(StreamEvent::MessageStart(MessageStartEvent {
                message: MessageResponse {
                    id: chunk.id.clone(),
                    kind: "message".to_string(),
                    role: "assistant".to_string(),
                    content: Vec::new(),
                    model: chunk.model.clone().unwrap_or_else(|| self.model.clone()),
                    stop_reason: None,
                    stop_sequence: None,
                    usage: Usage {
                        input_tokens: 0,
                        cache_creation_input_tokens: 0,
                        cache_read_input_tokens: 0,
                        output_tokens: 0,
                    },
                    request_id: None,
                },
            }));
        }

        if let Some(usage) = chunk.usage {
            self.usage = Some(Usage {
                input_tokens: usage.prompt_tokens,
                cache_creation_input_tokens: 0,
                cache_read_input_tokens: 0,
                output_tokens: usage.completion_tokens,
            });
        }

        for choice in chunk.choices {
            self.ingest_choice(choice, &mut events)?;
        }

        Ok(events)
    }

    fn ingest_choice(
        &mut self,
        choice: ChunkChoice,
        events: &mut Vec<StreamEvent>,
    ) -> Result<(), ApiError> {
        let finish_reason = choice.finish_reason;
        let delta = choice.delta;
        let has_content = delta
            .content
            .as_ref()
            .is_some_and(|value| !value.is_empty());
        let has_tool_calls = !delta.tool_calls.is_empty();
        let reasoning = (!has_content && !has_tool_calls)
            .then(|| delta.reasoning_delta())
            .flatten();

        if let Some(content) = delta.content.filter(|value| !value.is_empty()) {
            let index = self.ensure_text_started(events);
            events.push(StreamEvent::ContentBlockDelta(ContentBlockDeltaEvent {
                index,
                delta: ContentBlockDelta::TextDelta { text: content },
            }));
        }

        if has_tool_calls {
            self.stop_text_if_open(events);
            self.stop_thinking_if_open(events);
        }
        for tool_call in delta.tool_calls {
            self.ingest_tool_call(tool_call, finish_reason.as_deref(), events)?;
        }

        if let Some(reasoning) = reasoning {
            let index = self.ensure_thinking_started(events);
            if !reasoning.thinking.is_empty() {
                events.push(StreamEvent::ContentBlockDelta(ContentBlockDeltaEvent {
                    index,
                    delta: ContentBlockDelta::ThinkingDelta {
                        thinking: reasoning.thinking,
                    },
                }));
            }
        }

        if let Some(finish_reason) = finish_reason {
            self.stop_reason = Some(normalize_finish_reason(&finish_reason));
            if finish_reason == "tool_calls" {
                self.stop_open_tool_calls(events);
            }
        }

        Ok(())
    }

    fn ingest_tool_call(
        &mut self,
        tool_call: DeltaToolCall,
        finish_reason: Option<&str>,
        events: &mut Vec<StreamEvent>,
    ) -> Result<(), ApiError> {
        if !self.tool_calls.contains_key(&tool_call.index) {
            let block_index = self.allocate_content_block_index();
            self.tool_calls.insert(
                tool_call.index,
                ToolCallState::new(tool_call.index, block_index),
            );
        }
        let state = self
            .tool_calls
            .get_mut(&tool_call.index)
            .expect("tool call should exist after insert");
        if state.stopped {
            return Ok(());
        }
        state.apply(tool_call);
        let block_index = state.block_index();
        if !state.started {
            if let Some(start_event) = state.start_event()? {
                state.started = true;
                events.push(StreamEvent::ContentBlockStart(start_event));
            } else {
                return Ok(());
            }
        }
        if let Some(delta_event) = state.delta_event() {
            events.push(StreamEvent::ContentBlockDelta(delta_event));
        }
        if finish_reason == Some("tool_calls") && !state.stopped {
            state.stopped = true;
            events.push(StreamEvent::ContentBlockStop(ContentBlockStopEvent {
                index: block_index,
            }));
        }
        Ok(())
    }

    fn stop_open_tool_calls(&mut self, events: &mut Vec<StreamEvent>) {
        for state in self.tool_calls.values_mut() {
            if state.started && !state.stopped {
                state.stopped = true;
                events.push(StreamEvent::ContentBlockStop(ContentBlockStopEvent {
                    index: state.block_index(),
                }));
            }
        }
    }

    fn allocate_content_block_index(&mut self) -> u32 {
        let index = self.next_content_index;
        self.next_content_index = self.next_content_index.saturating_add(1);
        index
    }

    fn ensure_text_started(&mut self, events: &mut Vec<StreamEvent>) -> u32 {
        self.stop_thinking_if_open(events);
        self.stop_open_tool_calls(events);
        if let Some(index) = self.text_block_index {
            if !self.text_finished {
                return index;
            }
        }
        let index = self.allocate_content_block_index();
        self.text_block_index = Some(index);
        self.text_finished = false;
        events.push(StreamEvent::ContentBlockStart(ContentBlockStartEvent {
            index,
            content_block: OutputContentBlock::Text {
                text: String::new(),
            },
        }));
        index
    }

    fn ensure_thinking_started(&mut self, events: &mut Vec<StreamEvent>) -> u32 {
        self.stop_text_if_open(events);
        self.stop_open_tool_calls(events);
        if let Some(index) = self.thinking_block_index {
            if !self.thinking_finished {
                return index;
            }
        }
        let index = self.allocate_content_block_index();
        self.thinking_block_index = Some(index);
        self.thinking_finished = false;
        events.push(StreamEvent::ContentBlockStart(ContentBlockStartEvent {
            index,
            content_block: OutputContentBlock::Thinking {
                thinking: String::new(),
                signature: None,
            },
        }));
        index
    }

    fn stop_text_if_open(&mut self, events: &mut Vec<StreamEvent>) {
        if let Some(index) = self.text_block_index {
            if !self.text_finished {
                self.text_finished = true;
                events.push(StreamEvent::ContentBlockStop(ContentBlockStopEvent {
                    index,
                }));
            }
        }
    }

    fn stop_thinking_if_open(&mut self, events: &mut Vec<StreamEvent>) {
        if let Some(index) = self.thinking_block_index {
            if !self.thinking_finished {
                self.thinking_finished = true;
                events.push(StreamEvent::ContentBlockStop(ContentBlockStopEvent {
                    index,
                }));
            }
        }
    }

    fn finish(&mut self) -> Result<Vec<StreamEvent>, ApiError> {
        if self.finished {
            return Ok(Vec::new());
        }
        self.finished = true;

        let mut events = Vec::new();
        self.stop_text_if_open(&mut events);
        self.stop_thinking_if_open(&mut events);

        for state in self.tool_calls.values_mut() {
            if !state.started {
                if let Some(start_event) = state.start_event()? {
                    state.started = true;
                    events.push(StreamEvent::ContentBlockStart(start_event));
                    if let Some(delta_event) = state.delta_event() {
                        events.push(StreamEvent::ContentBlockDelta(delta_event));
                    }
                }
            }
            if state.started && !state.stopped {
                state.stopped = true;
                events.push(StreamEvent::ContentBlockStop(ContentBlockStopEvent {
                    index: state.block_index(),
                }));
            }
        }

        if self.message_started {
            events.push(StreamEvent::MessageDelta(MessageDeltaEvent {
                delta: MessageDelta {
                    stop_reason: Some(
                        self.stop_reason
                            .clone()
                            .unwrap_or_else(|| "end_turn".to_string()),
                    ),
                    stop_sequence: None,
                },
                usage: self.usage.clone().unwrap_or(Usage {
                    input_tokens: 0,
                    cache_creation_input_tokens: 0,
                    cache_read_input_tokens: 0,
                    output_tokens: 0,
                }),
            }));
            events.push(StreamEvent::MessageStop(MessageStopEvent {}));
        }
        Ok(events)
    }
}

#[derive(Debug, Default)]
struct ToolCallState {
    openai_index: u32,
    block_index: u32,
    id: Option<String>,
    name: Option<String>,
    arguments: String,
    emitted_len: usize,
    started: bool,
    stopped: bool,
}

impl ToolCallState {
    const fn new(openai_index: u32, block_index: u32) -> Self {
        Self {
            openai_index,
            block_index,
            id: None,
            name: None,
            arguments: String::new(),
            emitted_len: 0,
            started: false,
            stopped: false,
        }
    }

    fn apply(&mut self, tool_call: DeltaToolCall) {
        self.openai_index = tool_call.index;
        if let Some(id) = tool_call.id {
            self.id = Some(id);
        }
        if let Some(name) = tool_call.function.name {
            self.name = Some(name);
        }
        if let Some(arguments) = tool_call.function.arguments {
            self.arguments.push_str(&arguments);
        }
    }

    const fn block_index(&self) -> u32 {
        self.block_index
    }

    #[allow(clippy::unnecessary_wraps)]
    fn start_event(&self) -> Result<Option<ContentBlockStartEvent>, ApiError> {
        let Some(name) = self.name.clone() else {
            return Ok(None);
        };
        let id = self
            .id
            .clone()
            .unwrap_or_else(|| format!("tool_call_{}", self.openai_index));
        Ok(Some(ContentBlockStartEvent {
            index: self.block_index(),
            content_block: OutputContentBlock::ToolUse {
                id,
                name,
                input: json!({}),
            },
        }))
    }

    fn delta_event(&mut self) -> Option<ContentBlockDeltaEvent> {
        if self.emitted_len >= self.arguments.len() {
            return None;
        }
        let delta = self.arguments[self.emitted_len..].to_string();
        self.emitted_len = self.arguments.len();
        Some(ContentBlockDeltaEvent {
            index: self.block_index(),
            delta: ContentBlockDelta::InputJsonDelta {
                partial_json: delta,
            },
        })
    }
}

#[derive(Debug, Deserialize)]
struct ChatCompletionResponse {
    id: String,
    model: String,
    choices: Vec<ChatChoice>,
    #[serde(default)]
    usage: Option<OpenAiUsage>,
}

#[derive(Debug, Deserialize)]
struct ChatChoice {
    message: ChatMessage,
    #[serde(default)]
    finish_reason: Option<String>,
}

#[derive(Debug, Deserialize)]
struct ChatMessage {
    role: String,
    #[serde(default)]
    content: Option<String>,
    #[serde(default)]
    reasoning_content: Option<String>,
    #[serde(default)]
    reasoning: Option<String>,
    #[serde(default)]
    thinking_blocks: Vec<DeltaThinkingBlock>,
    #[serde(default)]
    tool_calls: Vec<ResponseToolCall>,
}

impl ChatMessage {
    fn reasoning_delta(&self) -> Option<ReasoningDelta> {
        reasoning_delta_from_parts(
            self.reasoning_content.as_deref(),
            self.reasoning.as_deref(),
            &self.thinking_blocks,
        )
    }
}

#[derive(Debug, Deserialize)]
struct ResponseToolCall {
    id: String,
    function: ResponseToolFunction,
}

#[derive(Debug, Deserialize)]
struct ResponseToolFunction {
    name: String,
    arguments: String,
}

#[derive(Debug, Deserialize)]
struct OpenAiUsage {
    #[serde(default)]
    prompt_tokens: u32,
    #[serde(default)]
    completion_tokens: u32,
}

#[derive(Debug, Deserialize)]
struct ResponsesApiResponse {
    id: String,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    status: Option<String>,
    #[serde(default)]
    output: Vec<ResponsesOutputItem>,
    #[serde(default)]
    usage: Option<ResponsesUsage>,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum ResponsesOutputItem {
    Message {
        #[serde(default)]
        role: String,
        #[serde(default)]
        content: Vec<ResponsesContentBlock>,
    },
    FunctionCall {
        #[serde(default)]
        call_id: String,
        name: String,
        #[serde(default)]
        arguments: String,
    },
    Reasoning {
        #[serde(default)]
        summary: Vec<ResponsesReasoningSummaryPart>,
    },
    #[serde(other)]
    Other,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum ResponsesContentBlock {
    OutputText {
        #[serde(default)]
        text: String,
    },
    Refusal {
        #[serde(default)]
        refusal: String,
    },
    #[serde(other)]
    Other,
}

#[derive(Debug, Deserialize)]
struct ResponsesUsage {
    #[serde(default)]
    input_tokens: u32,
    #[serde(default)]
    output_tokens: u32,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type")]
enum ResponsesStreamChunk {
    #[serde(rename = "response.created")]
    ResponseCreated { response: ResponsesStreamResponse },
    #[serde(rename = "response.in_progress")]
    ResponseInProgress { response: ResponsesStreamResponse },
    #[serde(rename = "response.output_item.added")]
    ResponseOutputItemAdded {
        item: ResponsesStreamOutputItem,
        #[serde(default)]
        output_index: u32,
    },
    #[serde(rename = "response.content_part.added")]
    ResponseContentPartAdded {
        part: ResponsesContentBlock,
        #[serde(default)]
        output_index: u32,
        #[serde(default)]
        content_index: u32,
    },
    #[serde(rename = "response.output_text.delta")]
    ResponseOutputTextDelta {
        delta: String,
        #[serde(default)]
        output_index: u32,
        #[serde(default)]
        content_index: u32,
    },
    #[serde(rename = "response.output_text.done")]
    ResponseOutputTextDone {
        #[serde(default)]
        output_index: u32,
        #[serde(default)]
        content_index: u32,
        #[serde(default)]
        text: String,
    },
    #[serde(rename = "response.refusal.delta")]
    ResponseRefusalDelta {
        delta: String,
        #[serde(default)]
        output_index: u32,
        #[serde(default)]
        content_index: u32,
    },
    #[serde(rename = "response.refusal.done")]
    ResponseRefusalDone {
        #[serde(default)]
        refusal: String,
        #[serde(default)]
        output_index: u32,
        #[serde(default)]
        content_index: u32,
    },
    #[serde(rename = "response.function_call_arguments.delta")]
    ResponseFunctionCallArgumentsDelta {
        delta: String,
        #[serde(default)]
        output_index: u32,
    },
    #[serde(rename = "response.function_call_arguments.done")]
    ResponseFunctionCallArgumentsDone {
        #[serde(default)]
        arguments: String,
        #[serde(default)]
        output_index: u32,
    },
    #[serde(rename = "response.reasoning_summary_part.added")]
    ResponseReasoningSummaryPartAdded {
        part: ResponsesReasoningSummaryPart,
        #[serde(default)]
        output_index: u32,
        #[serde(default)]
        summary_index: u32,
    },
    #[serde(rename = "response.reasoning_summary_text.delta")]
    ResponseReasoningSummaryTextDelta {
        delta: String,
        #[serde(default)]
        output_index: u32,
        #[serde(default)]
        summary_index: u32,
    },
    #[serde(rename = "response.reasoning_summary_text.done")]
    ResponseReasoningSummaryTextDone {
        #[serde(default)]
        text: String,
        #[serde(default)]
        output_index: u32,
        #[serde(default)]
        summary_index: u32,
    },
    #[serde(rename = "response.output_item.done")]
    ResponseOutputItemDone {
        item: ResponsesStreamOutputItem,
        #[serde(default)]
        output_index: u32,
    },
    #[serde(rename = "response.completed")]
    ResponseCompleted { response: ResponsesStreamResponse },
    #[serde(other)]
    Other,
}

#[derive(Debug, Deserialize)]
struct ResponsesStreamResponse {
    id: String,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    status: Option<String>,
    #[serde(default)]
    usage: Option<ResponsesUsage>,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum ResponsesStreamOutputItem {
    Message {
        #[serde(default)]
        content: Vec<ResponsesContentBlock>,
    },
    FunctionCall {
        #[serde(default)]
        call_id: String,
        #[serde(default)]
        name: String,
        #[serde(default)]
        arguments: String,
    },
    Reasoning {
        #[serde(default)]
        summary: Vec<ResponsesReasoningSummaryPart>,
    },
    #[serde(other)]
    Other,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum ResponsesReasoningSummaryPart {
    SummaryText {
        #[serde(default)]
        text: String,
    },
    #[serde(other)]
    Other,
}

#[derive(Debug, Deserialize)]
struct ChatCompletionChunk {
    id: String,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    choices: Vec<ChunkChoice>,
    #[serde(default)]
    usage: Option<OpenAiUsage>,
}

#[derive(Debug, Deserialize)]
struct ChunkChoice {
    delta: ChunkDelta,
    #[serde(default)]
    finish_reason: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
struct ChunkDelta {
    #[serde(default)]
    content: Option<String>,
    #[serde(default)]
    reasoning_content: Option<String>,
    #[serde(default)]
    reasoning: Option<String>,
    #[serde(default)]
    thinking_blocks: Vec<DeltaThinkingBlock>,
    #[serde(default, deserialize_with = "deserialize_null_as_empty_vec")]
    tool_calls: Vec<DeltaToolCall>,
}

impl ChunkDelta {
    fn reasoning_delta(&self) -> Option<ReasoningDelta> {
        reasoning_delta_from_parts(
            self.reasoning_content.as_deref(),
            self.reasoning.as_deref(),
            &self.thinking_blocks,
        )
    }
}

#[derive(Debug)]
struct ReasoningDelta {
    thinking: String,
}

fn reasoning_delta_from_parts(
    reasoning_content: Option<&str>,
    reasoning: Option<&str>,
    thinking_blocks: &[DeltaThinkingBlock],
) -> Option<ReasoningDelta> {
    if let Some(thinking) = reasoning_content.filter(|value| !value.is_empty()) {
        return Some(ReasoningDelta {
            thinking: thinking.to_string(),
        });
    }
    if let Some(thinking) = reasoning.filter(|value| !value.is_empty()) {
        return Some(ReasoningDelta {
            thinking: thinking.to_string(),
        });
    }
    thinking_blocks
        .iter()
        .find(|block| block.kind == "thinking" && !block.thinking.is_empty())
        .map(|block| ReasoningDelta {
            thinking: block.thinking.clone(),
        })
}

#[derive(Debug, Default, Deserialize)]
struct DeltaThinkingBlock {
    #[serde(default, rename = "type")]
    kind: String,
    #[serde(default)]
    thinking: String,
}

#[derive(Debug, Deserialize)]
struct DeltaToolCall {
    #[serde(default)]
    index: u32,
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    function: DeltaFunction,
}

#[derive(Debug, Default, Deserialize)]
struct DeltaFunction {
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    arguments: Option<String>,
}

#[derive(Debug, Deserialize)]
struct ErrorEnvelope {
    error: ErrorBody,
}

#[derive(Debug, Deserialize)]
struct ErrorBody {
    #[serde(rename = "type")]
    error_type: Option<String>,
    message: Option<String>,
}

/// Returns true for models known to reject tuning parameters like temperature,
/// `top_p`, `frequency_penalty`, and `presence_penalty`. These are typically
/// reasoning/chain-of-thought models with fixed sampling.
/// Returns true for models known to reject tuning parameters like temperature,
/// `top_p`, `frequency_penalty`, and `presence_penalty`. These are typically
/// reasoning/chain-of-thought models with fixed sampling.
/// Public for benchmarking and testing purposes.
#[must_use]
pub fn is_reasoning_model(model: &str) -> bool {
    let lowered = model.to_ascii_lowercase();
    // Strip any provider/ prefix for the check (e.g. qwen/qwen-qwq -> qwen-qwq)
    let canonical = lowered.rsplit('/').next().unwrap_or(lowered.as_str());
    // OpenAI reasoning models
    canonical.starts_with("o1")
        || canonical.starts_with("o3")
        || canonical.starts_with("o4")
        // xAI reasoning: grok-3-mini always uses reasoning mode
        || canonical == "grok-3-mini"
        // Alibaba DashScope reasoning variants (QwQ + Qwen3-Thinking family)
        || canonical.starts_with("qwen-qwq")
        || canonical.starts_with("qwq")
        || canonical.contains("thinking")
}

/// Strip routing prefix (e.g., "openai/gpt-4" → "gpt-4") for the wire.
/// The prefix is used only to select transport; the backend expects the
/// bare model id.
fn strip_routing_prefix(model: &str) -> &str {
    if let Some(pos) = model.find('/') {
        let prefix = &model[..pos];
        // Only strip if the prefix before "/" is a known routing prefix,
        // not if "/" appears in the middle of the model name for other reasons.
        if matches!(
            prefix,
            "openai"
                | "openai-responses"
                | "responses"
                | "xai"
                | "grok"
                | "qwen"
                | "kimi"
                | "deepseek"
                | "minimax"
                | "moonshot"
        ) {
            &model[pos + 1..]
        } else {
            model
        }
    } else {
        model
    }
}

/// Estimate the serialized JSON size of a request payload in bytes.
/// This is a pre-flight check to avoid hitting provider-specific size limits.
pub fn estimate_request_body_size(request: &MessageRequest, config: OpenAiCompatConfig) -> usize {
    let payload = build_chat_completion_request(request, config);
    // serde_json::to_vec gives us the exact byte size of the serialized JSON
    serde_json::to_vec(&payload).map_or(0, |v| v.len())
}

/// Pre-flight check for request body size against provider limits.
/// Returns Ok(()) if the request is within limits, or an error with
/// a clear message about the size limit being exceeded.
pub fn check_request_body_size(
    request: &MessageRequest,
    config: OpenAiCompatConfig,
) -> Result<(), ApiError> {
    let estimated_bytes = estimate_request_body_size(request, config);
    check_estimated_body_size(estimated_bytes, config)
}

fn check_payload_body_size(payload: &Value, config: OpenAiCompatConfig) -> Result<(), ApiError> {
    let estimated_bytes = serde_json::to_vec(payload).map_or(0, |v| v.len());
    check_estimated_body_size(estimated_bytes, config)
}

fn check_estimated_body_size(
    estimated_bytes: usize,
    config: OpenAiCompatConfig,
) -> Result<(), ApiError> {
    let max_bytes = config.max_request_body_bytes;

    if estimated_bytes > max_bytes {
        Err(ApiError::RequestBodySizeExceeded {
            estimated_bytes,
            max_bytes,
            provider: config.provider_name,
        })
    } else {
        Ok(())
    }
}

/// Builds a chat completion request payload from a `MessageRequest`.
/// Public for benchmarking purposes.
pub fn build_chat_completion_request(
    request: &MessageRequest,
    config: OpenAiCompatConfig,
) -> Value {
    let mut messages = Vec::new();
    if let Some(system) = request.system.as_ref().filter(|value| !value.is_empty()) {
        messages.push(json!({
            "role": "system",
            "content": system,
        }));
    }
    // Strip routing prefix (e.g., "openai/gpt-4" → "gpt-4") for the wire.
    let wire_model = strip_routing_prefix(&request.model);
    for message in &request.messages {
        messages.extend(translate_message(message, wire_model));
    }
    // Sanitize: drop any `role:"tool"` message that does not have a valid
    // paired `role:"assistant"` with a `tool_calls` entry carrying the same
    // `id` immediately before it (directly or as part of a run of tool
    // results). OpenAI-compatible backends return 400 for orphaned tool
    // messages regardless of how they were produced (compaction, session
    // editing, resume, etc.). We drop rather than error so the request can
    // still proceed with the remaining history intact.
    messages = sanitize_tool_message_pairing(messages);

    // gpt-5* requires `max_completion_tokens`; older OpenAI models accept both.
    // We send the correct field based on the wire model name so gpt-5.x requests
    // don't fail with "unknown field max_tokens".
    let max_tokens_key = if wire_model.starts_with("gpt-5") {
        "max_completion_tokens"
    } else {
        "max_tokens"
    };

    let mut payload = json!({
        "model": wire_model,
        max_tokens_key: request.max_tokens,
        "messages": messages,
        "stream": request.stream,
    });

    if request.stream && should_request_stream_usage(config) {
        payload["stream_options"] = json!({ "include_usage": true });
    }

    if let Some(tools) = &request.tools {
        payload["tools"] =
            Value::Array(tools.iter().map(openai_tool_definition).collect::<Vec<_>>());
    }
    if let Some(tool_choice) = &request.tool_choice {
        payload["tool_choice"] = openai_tool_choice(tool_choice);
    }

    // OpenAI-compatible tuning parameters — only included when explicitly set.
    // Reasoning models (o1/o3/o4/grok-3-mini) reject these params with 400;
    // silently strip them to avoid cryptic provider errors.
    if !is_reasoning_model(&request.model) {
        if let Some(temperature) = request.temperature {
            payload["temperature"] = json!(temperature);
        }
        if let Some(top_p) = request.top_p {
            payload["top_p"] = json!(top_p);
        }
        if let Some(frequency_penalty) = request.frequency_penalty {
            payload["frequency_penalty"] = json!(frequency_penalty);
        }
        if let Some(presence_penalty) = request.presence_penalty {
            payload["presence_penalty"] = json!(presence_penalty);
        }
    }
    // stop is generally safe for all providers
    if let Some(stop) = &request.stop {
        if !stop.is_empty() {
            payload["stop"] = json!(stop);
        }
    }
    // reasoning_effort for OpenAI-compatible reasoning models (o4-mini, o3, etc.)
    if let Some(effort) = &request.reasoning_effort {
        payload["reasoning_effort"] = json!(effort);
    }

    payload
}

/// Builds an `OpenAI` Responses API payload from a `MessageRequest`.
pub fn build_responses_request(request: &MessageRequest) -> Value {
    let wire_model = strip_routing_prefix(&request.model);
    let mut input = Vec::new();
    let instructions = request
        .system
        .as_deref()
        .filter(|value| !value.is_empty())
        .unwrap_or("You are a helpful coding assistant.");
    for message in &request.messages {
        input.extend(translate_responses_message(message));
    }

    let mut payload = json!({
        "model": wire_model,
        "instructions": instructions,
        "input": input,
        "max_output_tokens": request.max_tokens,
    });
    if request.stream {
        payload["stream"] = json!(true);
    }

    if let Some(tools) = &request.tools {
        payload["tools"] = Value::Array(
            tools
                .iter()
                .map(responses_tool_definition)
                .collect::<Vec<_>>(),
        );
    }
    if let Some(tool_choice) = &request.tool_choice {
        payload["tool_choice"] = responses_tool_choice(tool_choice);
    }
    if let Some(stop) = &request.stop {
        if !stop.is_empty() {
            payload["stop"] = json!(stop);
        }
    }
    if let Some(effort) = &request.reasoning_effort {
        payload["reasoning"] = json!({ "effort": effort });
    }
    if !is_reasoning_model(&request.model) {
        if let Some(temperature) = request.temperature {
            payload["temperature"] = json!(temperature);
        }
        if let Some(top_p) = request.top_p {
            payload["top_p"] = json!(top_p);
        }
    }

    payload
}

fn translate_responses_message(message: &InputMessage) -> Vec<Value> {
    match message.role.as_str() {
        "assistant" => translate_responses_assistant_message(message),
        "system" | "developer" => translate_responses_user_like_message(&message.role, message),
        _ => translate_responses_user_like_message("user", message),
    }
}

fn translate_responses_assistant_message(message: &InputMessage) -> Vec<Value> {
    let mut values = Vec::new();
    let mut text = String::new();
    for block in &message.content {
        match block {
            InputContentBlock::Text { text: value } => text.push_str(value),
            InputContentBlock::ToolUse { id, name, input } => {
                if !text.is_empty() {
                    values.push(responses_text_message(
                        "assistant",
                        "output_text",
                        &std::mem::take(&mut text),
                    ));
                }
                values.push(json!({
                    "type": "function_call",
                    "call_id": id,
                    "name": name,
                    "arguments": input.to_string(),
                }));
            }
            InputContentBlock::ToolResult { .. } => {}
        }
    }
    if !text.is_empty() {
        values.push(responses_text_message("assistant", "output_text", &text));
    }
    values
}

fn translate_responses_user_like_message(role: &str, message: &InputMessage) -> Vec<Value> {
    let mut values = Vec::new();
    let mut text = String::new();
    for block in &message.content {
        match block {
            InputContentBlock::Text { text: value } => text.push_str(value),
            InputContentBlock::ToolResult {
                tool_use_id,
                content,
                ..
            } => {
                if !text.is_empty() {
                    values.push(responses_text_message(
                        role,
                        "input_text",
                        &std::mem::take(&mut text),
                    ));
                }
                values.push(json!({
                    "type": "function_call_output",
                    "call_id": tool_use_id,
                    "output": flatten_tool_result_content(content),
                }));
            }
            InputContentBlock::ToolUse { .. } => {}
        }
    }
    if !text.is_empty() {
        values.push(responses_text_message(role, "input_text", &text));
    }
    values
}

fn responses_text_message(role: &str, content_type: &str, text: &str) -> Value {
    json!({
        "role": role,
        "content": [{
            "type": content_type,
            "text": text,
        }],
    })
}

/// Returns true for models that do NOT support the `is_error` field in tool results.
/// kimi models (via Moonshot AI/Dashscope) reject this field with 400 Bad Request.
/// Returns true for models that do NOT support the `is_error` field in tool results.
/// kimi models (via Moonshot AI/Dashscope) reject this field with 400 Bad Request.
/// Public for benchmarking and testing purposes.
#[must_use]
pub fn model_rejects_is_error_field(model: &str) -> bool {
    let lowered = model.to_ascii_lowercase();
    // Strip any provider/ prefix for the check
    let canonical = lowered.rsplit('/').next().unwrap_or(lowered.as_str());
    // kimi models (kimi-k2.5, kimi-k1.5, kimi-moonshot, etc.)
    canonical.starts_with("kimi")
}

/// Translates an `InputMessage` into OpenAI-compatible message format.
/// Public for benchmarking purposes.
#[must_use]
pub fn translate_message(message: &InputMessage, model: &str) -> Vec<Value> {
    let supports_is_error = !model_rejects_is_error_field(model);
    match message.role.as_str() {
        "assistant" => {
            let mut text = String::new();
            let mut tool_calls = Vec::new();
            for block in &message.content {
                match block {
                    InputContentBlock::Text { text: value } => text.push_str(value),
                    InputContentBlock::ToolUse { id, name, input } => tool_calls.push(json!({
                        "id": id,
                        "type": "function",
                        "function": {
                            "name": name,
                            "arguments": input.to_string(),
                        }
                    })),
                    InputContentBlock::ToolResult { .. } => {}
                }
            }
            if text.is_empty() && tool_calls.is_empty() {
                Vec::new()
            } else {
                let mut msg = serde_json::json!({
                    "role": "assistant",
                    "content": (!text.is_empty()).then_some(text),
                });
                // Only include tool_calls when non-empty: some providers reject
                // assistant messages with an explicit empty tool_calls array.
                if !tool_calls.is_empty() {
                    msg["tool_calls"] = json!(tool_calls);
                }
                vec![msg]
            }
        }
        _ => message
            .content
            .iter()
            .filter_map(|block| match block {
                InputContentBlock::Text { text } => Some(json!({
                    "role": "user",
                    "content": text,
                })),
                InputContentBlock::ToolResult {
                    tool_use_id,
                    content,
                    is_error,
                } => {
                    let mut msg = json!({
                        "role": "tool",
                        "tool_call_id": tool_use_id,
                        "content": flatten_tool_result_content(content),
                    });
                    // Only include is_error for models that support it.
                    // kimi models reject this field with 400 Bad Request.
                    if supports_is_error {
                        msg["is_error"] = json!(is_error);
                    }
                    Some(msg)
                }
                InputContentBlock::ToolUse { .. } => None,
            })
            .collect(),
    }
}

/// Remove `role:"tool"` messages from `messages` that have no valid paired
/// `role:"assistant"` message with a matching `tool_calls[].id` immediately
/// preceding them. This is a last-resort safety net at the request-building
/// layer — the compaction boundary fix (6e301c8) prevents the most common
/// producer path, but resume, session editing, or future compaction variants
/// could still create orphaned tool messages.
///
/// Algorithm: scan left-to-right. For each `role:"tool"` message, check the
/// immediately preceding non-tool message. If it's `role:"assistant"` with a
/// `tool_calls` array containing an entry whose `id` matches the tool
/// message's `tool_call_id`, the pair is valid and both are kept. Otherwise
/// the tool message is dropped.
/// Remove `role:"tool"` messages from `messages` that have no valid paired
/// `role:"assistant"` message with a matching `tool_calls[].id` immediately
/// preceding them. Public for benchmarking purposes.
pub fn sanitize_tool_message_pairing(messages: Vec<Value>) -> Vec<Value> {
    // Collect indices of tool messages that are orphaned.
    let mut drop_indices = std::collections::HashSet::new();
    for (i, msg) in messages.iter().enumerate() {
        if msg.get("role").and_then(|v| v.as_str()) != Some("tool") {
            continue;
        }
        let tool_call_id = msg
            .get("tool_call_id")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        // Find the nearest preceding non-tool message.
        let preceding = messages[..i]
            .iter()
            .rev()
            .find(|m| m.get("role").and_then(|v| v.as_str()) != Some("tool"));
        // A tool message is considered paired when:
        // (a) the nearest preceding non-tool message is an assistant message
        //     whose `tool_calls` array contains an entry with the matching id, OR
        // (b) there's no clear preceding context (e.g. the message comes right
        //     after a user turn — this can happen with translated mixed-content
        //     user messages). In case (b) we allow the message through rather
        //     than silently dropping potentially valid history.
        let preceding_role = preceding
            .and_then(|m| m.get("role"))
            .and_then(|v| v.as_str())
            .unwrap_or("");
        // Only apply sanitization when the preceding message is an assistant
        // turn (the invariant is: assistant-with-tool_calls must precede tool).
        // If the preceding is something else (user, system) don't drop — it
        // may be a valid translation artifact or a path we don't understand.
        if preceding_role != "assistant" {
            continue;
        }
        let paired = preceding
            .and_then(|m| m.get("tool_calls").and_then(|tc| tc.as_array()))
            .is_some_and(|tool_calls| {
                tool_calls
                    .iter()
                    .any(|tc| tc.get("id").and_then(|v| v.as_str()) == Some(tool_call_id))
            });
        if !paired {
            drop_indices.insert(i);
        }
    }
    if drop_indices.is_empty() {
        return messages;
    }
    messages
        .into_iter()
        .enumerate()
        .filter(|(i, _)| !drop_indices.contains(i))
        .map(|(_, m)| m)
        .collect()
}

/// Flattens tool result content blocks into a single string.
/// Optimized to pre-allocate capacity and avoid intermediate `Vec` construction.
#[must_use]
pub fn flatten_tool_result_content(content: &[ToolResultContentBlock]) -> String {
    // Pre-calculate total capacity needed to avoid reallocations
    let total_len: usize = content
        .iter()
        .map(|block| match block {
            ToolResultContentBlock::Text { text } => text.len(),
            ToolResultContentBlock::Json { value } => value.to_string().len(),
        })
        .sum();

    // Add capacity for newlines between blocks
    let capacity = total_len + content.len().saturating_sub(1);

    let mut result = String::with_capacity(capacity);
    for (i, block) in content.iter().enumerate() {
        if i > 0 {
            result.push('\n');
        }
        match block {
            ToolResultContentBlock::Text { text } => result.push_str(text),
            ToolResultContentBlock::Json { value } => {
                // Use write! to append without creating intermediate String
                result.push_str(&value.to_string());
            }
        }
    }
    result
}

/// Recursively ensure every object-type node in a JSON Schema has
/// `"properties"` (at least `{}`) and `"additionalProperties": false`.
/// The `OpenAI` `/responses` endpoint validates schemas strictly and rejects
/// objects that omit these fields; `/chat/completions` is lenient but also
/// accepts them, so we normalise unconditionally.
fn normalize_object_schema(schema: &mut Value) {
    if let Some(obj) = schema.as_object_mut() {
        if obj.get("type").and_then(Value::as_str) == Some("object") {
            obj.entry("properties").or_insert_with(|| json!({}));
            obj.entry("additionalProperties")
                .or_insert(Value::Bool(false));
        }
        // Recurse into properties values
        if let Some(props) = obj.get_mut("properties") {
            if let Some(props_obj) = props.as_object_mut() {
                let keys: Vec<String> = props_obj.keys().cloned().collect();
                for k in keys {
                    if let Some(v) = props_obj.get_mut(&k) {
                        normalize_object_schema(v);
                    }
                }
            }
        }
        // Recurse into items (arrays)
        if let Some(items) = obj.get_mut("items") {
            normalize_object_schema(items);
        }
    }
}

fn openai_tool_definition(tool: &ToolDefinition) -> Value {
    let mut parameters = tool.input_schema.clone();
    normalize_object_schema(&mut parameters);
    json!({
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description,
            "parameters": parameters,
        }
    })
}

fn responses_tool_definition(tool: &ToolDefinition) -> Value {
    let mut parameters = tool.input_schema.clone();
    normalize_object_schema(&mut parameters);
    let mut value = json!({
        "type": "function",
        "name": tool.name,
        "parameters": parameters,
    });
    if let Some(description) = &tool.description {
        value["description"] = json!(description);
    }
    value
}

fn openai_tool_choice(tool_choice: &ToolChoice) -> Value {
    match tool_choice {
        ToolChoice::Auto => Value::String("auto".to_string()),
        ToolChoice::Any => Value::String("required".to_string()),
        ToolChoice::Tool { name } => json!({
            "type": "function",
            "function": { "name": name },
        }),
    }
}

fn responses_tool_choice(tool_choice: &ToolChoice) -> Value {
    match tool_choice {
        ToolChoice::Auto => Value::String("auto".to_string()),
        ToolChoice::Any => Value::String("required".to_string()),
        ToolChoice::Tool { name } => json!({
            "type": "function",
            "name": name,
        }),
    }
}

fn should_request_stream_usage(config: OpenAiCompatConfig) -> bool {
    matches!(config.provider_name, "OpenAI")
}

fn normalize_response(
    model: &str,
    response: ChatCompletionResponse,
) -> Result<MessageResponse, ApiError> {
    let choice = response
        .choices
        .into_iter()
        .next()
        .ok_or(ApiError::InvalidSseFrame(
            "chat completion response missing choices",
        ))?;
    let mut content = Vec::new();
    if let Some(reasoning) = choice.message.reasoning_delta() {
        content.push(OutputContentBlock::Thinking {
            thinking: reasoning.thinking,
            signature: None,
        });
    }
    if let Some(text) = choice.message.content.filter(|value| !value.is_empty()) {
        content.push(OutputContentBlock::Text { text });
    }
    for tool_call in choice.message.tool_calls {
        content.push(OutputContentBlock::ToolUse {
            id: tool_call.id,
            name: tool_call.function.name,
            input: parse_tool_arguments(&tool_call.function.arguments),
        });
    }

    Ok(MessageResponse {
        id: response.id,
        kind: "message".to_string(),
        role: choice.message.role,
        content,
        model: response.model.if_empty_then(model.to_string()),
        stop_reason: choice
            .finish_reason
            .map(|value| normalize_finish_reason(&value)),
        stop_sequence: None,
        usage: Usage {
            input_tokens: response
                .usage
                .as_ref()
                .map_or(0, |usage| usage.prompt_tokens),
            cache_creation_input_tokens: 0,
            cache_read_input_tokens: 0,
            output_tokens: response
                .usage
                .as_ref()
                .map_or(0, |usage| usage.completion_tokens),
        },
        request_id: None,
    })
}

fn normalize_responses_response(model: &str, response: ResponsesApiResponse) -> MessageResponse {
    let mut content = Vec::new();
    let mut role = "assistant".to_string();
    let mut saw_tool_use = false;
    for item in response.output {
        match item {
            ResponsesOutputItem::Message {
                role: item_role,
                content: item_content,
            } => {
                if !item_role.is_empty() {
                    role = item_role;
                }
                for block in item_content {
                    match block {
                        ResponsesContentBlock::OutputText { text } if !text.is_empty() => {
                            content.push(OutputContentBlock::Text { text });
                        }
                        ResponsesContentBlock::Refusal { refusal } if !refusal.is_empty() => {
                            content.push(OutputContentBlock::Text { text: refusal });
                        }
                        _ => {}
                    }
                }
            }
            ResponsesOutputItem::FunctionCall {
                call_id,
                name,
                arguments,
            } => {
                saw_tool_use = true;
                content.push(OutputContentBlock::ToolUse {
                    id: call_id,
                    name,
                    input: parse_tool_arguments(&arguments),
                });
            }
            ResponsesOutputItem::Reasoning { summary } => {
                for part in summary {
                    if let ResponsesReasoningSummaryPart::SummaryText { text } = part {
                        if !text.is_empty() {
                            content.push(OutputContentBlock::Thinking {
                                thinking: text,
                                signature: None,
                            });
                        }
                    }
                }
            }
            ResponsesOutputItem::Other => {}
        }
    }

    MessageResponse {
        id: response.id,
        kind: "message".to_string(),
        role,
        content,
        model: response
            .model
            .unwrap_or_default()
            .if_empty_then(model.to_string()),
        stop_reason: Some(responses_stop_reason(
            response.status.as_deref(),
            saw_tool_use,
        )),
        stop_sequence: None,
        usage: Usage {
            input_tokens: response
                .usage
                .as_ref()
                .map_or(0, |usage| usage.input_tokens),
            cache_creation_input_tokens: 0,
            cache_read_input_tokens: 0,
            output_tokens: response
                .usage
                .as_ref()
                .map_or(0, |usage| usage.output_tokens),
        },
        request_id: None,
    }
}

fn parse_tool_arguments(arguments: &str) -> Value {
    serde_json::from_str(arguments)
        .ok()
        .or_else(|| parse_repeated_json_arguments(arguments))
        .unwrap_or_else(|| json!({ "raw": arguments }))
}

fn parse_repeated_json_arguments(arguments: &str) -> Option<Value> {
    let mut iter = serde_json::Deserializer::from_str(arguments).into_iter::<Value>();
    let first = iter.next()?.ok()?;
    let mut saw_repeat = false;
    for item in iter {
        saw_repeat = true;
        if item.ok()? != first {
            return None;
        }
    }
    saw_repeat.then_some(first)
}

fn next_sse_frame(buffer: &mut Vec<u8>) -> Option<String> {
    let separator = buffer
        .windows(2)
        .position(|window| window == b"\n\n")
        .map(|position| (position, 2))
        .or_else(|| {
            buffer
                .windows(4)
                .position(|window| window == b"\r\n\r\n")
                .map(|position| (position, 4))
        })?;

    let (position, separator_len) = separator;
    let frame = buffer.drain(..position + separator_len).collect::<Vec<_>>();
    let frame_len = frame.len().saturating_sub(separator_len);
    Some(String::from_utf8_lossy(&frame[..frame_len]).into_owned())
}

fn parse_sse_frame(
    frame: &str,
    provider: &str,
    model: &str,
) -> Result<Option<ChatCompletionChunk>, ApiError> {
    let Some(payload) = sse_payload(frame) else {
        return Ok(None);
    };
    // Some backends embed an error object in a data: frame instead of using an
    // HTTP error status. Surface the error message directly rather than letting
    // ChatCompletionChunk deserialization fail with a cryptic 'missing field' error.
    if let Some(error) = stream_error_from_payload(&payload) {
        return Err(error);
    }
    serde_json::from_str::<ChatCompletionChunk>(&payload)
        .map(Some)
        .map_err(|error| ApiError::json_deserialize(provider, model, &payload, error))
}

fn parse_responses_sse_frame(
    frame: &str,
    provider: &str,
    model: &str,
) -> Result<Option<ResponsesStreamChunk>, ApiError> {
    let Some(payload) = sse_payload(frame) else {
        return Ok(None);
    };
    if let Some(error) = stream_error_from_payload(&payload) {
        return Err(error);
    }
    serde_json::from_str::<ResponsesStreamChunk>(&payload)
        .map(Some)
        .map_err(|error| ApiError::json_deserialize(provider, model, &payload, error))
}

fn sse_payload(frame: &str) -> Option<String> {
    let trimmed = frame.trim();
    if trimmed.is_empty() {
        return None;
    }

    let mut data_lines = Vec::new();
    for line in trimmed.lines() {
        if line.starts_with(':') {
            continue;
        }
        if let Some(data) = line.strip_prefix("data:") {
            data_lines.push(data.trim_start());
        }
    }
    if data_lines.is_empty() {
        return None;
    }
    let payload = data_lines.join("\n");
    if payload == "[DONE]" {
        return None;
    }
    Some(payload)
}

const EMBEDDED_REQUEST_ID_FIELDS: &[&str] = &["request_id", "requestId", "request-id"];

fn json_string_field<'a>(value: &'a serde_json::Value, keys: &[&str]) -> Option<&'a str> {
    keys.iter().find_map(|key| value.get(*key)?.as_str())
}

fn embedded_error_request_id(
    raw: &serde_json::Value,
    err_obj: &serde_json::Value,
    header_request_id: Option<String>,
) -> Option<String> {
    header_request_id.or_else(|| {
        json_string_field(err_obj, EMBEDDED_REQUEST_ID_FIELDS)
            .or_else(|| json_string_field(raw, EMBEDDED_REQUEST_ID_FIELDS))
            .map(ToOwned::to_owned)
    })
}

fn api_error_from_error_object(
    raw: &serde_json::Value,
    err_obj: &serde_json::Value,
    body: &str,
    request_id: Option<String>,
    fallback_message: &str,
) -> Option<ApiError> {
    let serde_json::Value::Object(_) = err_obj else {
        return None;
    };

    let msg = err_obj
        .get("message")
        .and_then(|m| m.as_str())
        .unwrap_or(fallback_message)
        .to_string();
    let code = err_obj.get("code");
    let status_code = code.and_then(serde_json::Value::as_u64).map(|c| c as u16);
    let status = reqwest::StatusCode::from_u16(status_code.unwrap_or(400))
        .unwrap_or(reqwest::StatusCode::BAD_REQUEST);
    let error_type = err_obj
        .get("type")
        .and_then(|t| t.as_str())
        .map(str::to_owned);
    let error_code = code.and_then(|code| match code {
        serde_json::Value::String(value) => Some(value.as_str()),
        _ => None,
    });
    let retryable = is_retryable_error_context(status, error_type.as_deref(), error_code);
    let suggested_action =
        suggested_action_for_error_context(status, error_type.as_deref(), Some(&msg), error_code);
    Some(ApiError::Api {
        status,
        error_type,
        message: Some(msg),
        request_id: embedded_error_request_id(raw, err_obj, request_id),
        body: body.to_string(),
        retryable,
        suggested_action,
    })
}

fn stream_error_from_payload(payload: &str) -> Option<ApiError> {
    let raw = serde_json::from_str::<serde_json::Value>(payload).ok()?;
    let err_obj = raw.get("error")?;
    api_error_from_error_object(
        &raw,
        err_obj,
        payload,
        None,
        "provider returned an error in stream",
    )
}

fn read_env_non_empty(key: &str) -> Result<Option<String>, ApiError> {
    match std::env::var(key) {
        Ok(value) if !value.is_empty() => Ok(Some(value)),
        Ok(_) | Err(std::env::VarError::NotPresent) => Ok(super::dotenv_value(key)),
        Err(error) => Err(ApiError::from(error)),
    }
}

#[must_use]
pub fn has_api_key(key: &str) -> bool {
    read_env_non_empty(key)
        .ok()
        .and_then(std::convert::identity)
        .is_some()
}

#[must_use]
pub fn read_base_url(config: OpenAiCompatConfig) -> String {
    std::env::var(config.base_url_env)
        .ok()
        .filter(|value| !value.is_empty())
        .or_else(|| super::dotenv_value(config.base_url_env))
        .unwrap_or_else(|| config.default_base_url.to_string())
}

fn chat_completions_endpoint(base_url: &str) -> String {
    let trimmed = base_url.trim_end_matches('/');
    if trimmed.ends_with("/chat/completions") {
        trimmed.to_string()
    } else {
        format!("{trimmed}/chat/completions")
    }
}

fn responses_endpoint(base_url: &str) -> String {
    let trimmed = base_url.trim_end_matches('/');
    if trimmed.ends_with("/responses") {
        trimmed.to_string()
    } else if let Some(prefix) = trimmed.strip_suffix("/chat/completions") {
        format!("{prefix}/responses")
    } else {
        format!("{trimmed}/responses")
    }
}

fn should_use_responses_api(base_url: &str, model: &str) -> bool {
    let base_url = base_url.to_ascii_lowercase();
    let wire_model = strip_routing_prefix(model).to_ascii_lowercase();
    base_url.contains("xlabapi") && wire_model.starts_with("gpt-5")
}

fn request_id_from_headers(headers: &reqwest::header::HeaderMap) -> Option<String> {
    headers
        .get(REQUEST_ID_HEADER)
        .or_else(|| headers.get(ALT_REQUEST_ID_HEADER))
        .and_then(|value| value.to_str().ok())
        .map(ToOwned::to_owned)
}

async fn expect_success(response: reqwest::Response) -> Result<reqwest::Response, ApiError> {
    let status = response.status();
    if status.is_success() {
        return Ok(response);
    }

    let request_id = request_id_from_headers(response.headers());
    let body = response.text().await.unwrap_or_default();
    let parsed_error = serde_json::from_str::<ErrorEnvelope>(&body).ok();
    let retryable = is_retryable_status(status);

    let error_type = parsed_error
        .as_ref()
        .and_then(|error| error.error.error_type.clone());
    let message = parsed_error
        .as_ref()
        .and_then(|error| error.error.message.clone());
    let suggested_action =
        suggested_action_for_error(status, error_type.as_deref(), message.as_deref());

    Err(ApiError::Api {
        status,
        error_type,
        message,
        request_id,
        body,
        retryable,
        suggested_action,
    })
}

const fn is_retryable_status(status: reqwest::StatusCode) -> bool {
    matches!(status.as_u16(), 408 | 409 | 429 | 500 | 502 | 503 | 504)
}

fn is_retryable_error_context(
    status: reqwest::StatusCode,
    error_type: Option<&str>,
    error_code: Option<&str>,
) -> bool {
    is_retryable_status(status) || is_rate_limit_error_context(error_type, error_code)
}

fn is_rate_limit_error_context(error_type: Option<&str>, error_code: Option<&str>) -> bool {
    error_code.is_some_and(is_rate_limit_marker) || error_type.is_some_and(is_rate_limit_marker)
}

fn is_rate_limit_marker(value: &str) -> bool {
    let value = value.trim().to_ascii_lowercase();
    value.contains("rate_limit")
        || value.contains("rate-limit")
        || value.contains("too_many_requests")
        || value.contains("insufficient_quota")
}

fn suggested_action_for_error(
    status: reqwest::StatusCode,
    error_type: Option<&str>,
    message: Option<&str>,
) -> Option<String> {
    suggested_action_for_error_context(status, error_type, message, None)
}

fn suggested_action_for_error_context(
    status: reqwest::StatusCode,
    error_type: Option<&str>,
    message: Option<&str>,
    error_code: Option<&str>,
) -> Option<String> {
    let error_code = error_code
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_ascii_lowercase);
    let error_type = error_type
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_ascii_lowercase);
    let message = message
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_ascii_lowercase);

    if is_rate_limit_error_context(error_type.as_deref(), error_code.as_deref()) {
        return Some("Wait a moment before retrying; consider reducing request rate".to_string());
    }

    if message.as_deref().is_some_and(|text| {
        text.contains("context length")
            || text.contains("maximum context")
            || text.contains("max context")
            || (text.contains("token") && text.contains("limit"))
    }) {
        return Some("Reduce prompt size or context window before retrying".to_string());
    }

    if status.as_u16() == 401 {
        if error_type.as_deref() == Some("invalid_api_key")
            || message.as_deref().is_some_and(|text| {
                text.contains("incorrect api key") || text.contains("invalid api key")
            })
        {
            return Some(
                "Check that the API key matches the selected provider; if you meant a different backend, switch model prefix or provider credentials."
                    .to_string(),
            );
        }
        return Some("Check API key is set correctly and has not expired".to_string());
    }

    if status.as_u16() == 403 {
        return Some("Verify API key has required permissions for this operation".to_string());
    }

    if status.as_u16() == 404 {
        if error_type.as_deref() == Some("model_not_found")
            || message.as_deref().is_some_and(|text| {
                text.contains("model")
                    && (text.contains("not found")
                        || text.contains("does not exist")
                        || text.contains("no such model"))
            })
        {
            return Some(
                "Check the model id and routing prefix; for OpenAI-compatible backends, use the provider prefix that matches your credentials and base URL."
                    .to_string(),
            );
        }
        return Some(
            "Check the configured base URL and endpoint path; some OpenAI-compatible servers require a different /v1 root."
                .to_string(),
        );
    }

    match status.as_u16() {
        413 => Some("Reduce prompt size or context window before retrying".to_string()),
        429 => Some("Wait a moment before retrying; consider reducing request rate".to_string()),
        500 => Some("Provider server error - retry after a brief wait".to_string()),
        502..=504 => Some("Provider gateway error - retry after a brief wait".to_string()),
        _ => None,
    }
}

fn normalize_finish_reason(value: &str) -> String {
    match value {
        "stop" => "end_turn",
        "tool_calls" => "tool_use",
        other => other,
    }
    .to_string()
}

fn responses_stop_reason(status: Option<&str>, saw_tool_use: bool) -> String {
    match status {
        Some("incomplete") => "max_tokens".to_string(),
        _ if saw_tool_use => "tool_use".to_string(),
        _ => "end_turn".to_string(),
    }
}

trait StringExt {
    fn if_empty_then(self, fallback: String) -> String;
}

impl StringExt for String {
    fn if_empty_then(self, fallback: String) -> String {
        if self.is_empty() {
            fallback
        } else {
            self
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        build_chat_completion_request, build_responses_request, chat_completions_endpoint,
        is_reasoning_model, normalize_finish_reason, openai_tool_choice, parse_tool_arguments,
        responses_endpoint, should_use_responses_api, stream_error_from_payload,
        suggested_action_for_error, OpenAiCompatClient, OpenAiCompatConfig, OPENAI_ENV_VARS,
        XAI_ENV_VARS,
    };
    use crate::error::ApiError;
    use crate::types::{
        InputContentBlock, InputMessage, MessageRequest, ToolChoice, ToolDefinition,
        ToolResultContentBlock,
    };
    use serde_json::json;
    use std::sync::{Mutex, OnceLock};

    #[test]
    fn request_translation_uses_openai_compatible_shape() {
        let payload = build_chat_completion_request(
            &MessageRequest {
                model: "grok-3".to_string(),
                max_tokens: 64,
                messages: vec![InputMessage {
                    role: "user".to_string(),
                    content: vec![
                        InputContentBlock::Text {
                            text: "hello".to_string(),
                        },
                        InputContentBlock::ToolResult {
                            tool_use_id: "tool_1".to_string(),
                            content: vec![ToolResultContentBlock::Json {
                                value: json!({"ok": true}),
                            }],
                            is_error: false,
                        },
                    ],
                }],
                system: Some("be helpful".to_string()),
                tools: Some(vec![ToolDefinition {
                    name: "weather".to_string(),
                    description: Some("Get weather".to_string()),
                    input_schema: json!({"type": "object"}),
                }]),
                tool_choice: Some(ToolChoice::Auto),
                stream: false,
                ..Default::default()
            },
            OpenAiCompatConfig::xai(),
        );

        assert_eq!(payload["messages"][0]["role"], json!("system"));
        assert_eq!(payload["messages"][1]["role"], json!("user"));
        assert_eq!(payload["messages"][2]["role"], json!("tool"));
        assert_eq!(payload["tools"][0]["type"], json!("function"));
        assert_eq!(payload["tool_choice"], json!("auto"));
    }

    #[test]
    fn responses_request_translation_uses_responses_shape() {
        let payload = build_responses_request(&MessageRequest {
            model: "openai/gpt-5.5".to_string(),
            max_tokens: 64,
            messages: vec![
                InputMessage::user_text("hello"),
                InputMessage {
                    role: "assistant".to_string(),
                    content: vec![InputContentBlock::ToolUse {
                        id: "call_1".to_string(),
                        name: "read_file".to_string(),
                        input: json!({"path": "a.txt"}),
                    }],
                },
                InputMessage::user_tool_result("call_1", "file contents", false),
            ],
            system: Some("be concise".to_string()),
            tools: Some(vec![ToolDefinition {
                name: "read_file".to_string(),
                description: Some("Read a file".to_string()),
                input_schema: json!({"type": "object"}),
            }]),
            tool_choice: Some(ToolChoice::Tool {
                name: "read_file".to_string(),
            }),
            ..Default::default()
        });

        assert_eq!(payload["model"], json!("gpt-5.5"));
        assert_eq!(payload["instructions"], json!("be concise"));
        assert_eq!(payload["max_output_tokens"], json!(64));
        assert_eq!(payload["input"][0]["role"], json!("user"));
        assert_eq!(
            payload["input"][0]["content"][0]["type"],
            json!("input_text")
        );
        assert_eq!(payload["input"][1]["type"], json!("function_call"));
        assert_eq!(payload["input"][1]["call_id"], json!("call_1"));
        assert_eq!(payload["input"][2]["type"], json!("function_call_output"));
        assert_eq!(payload["tools"][0]["type"], json!("function"));
        assert_eq!(payload["tools"][0]["name"], json!("read_file"));
        assert_eq!(
            payload["tools"][0]["parameters"]["additionalProperties"],
            json!(false)
        );
        assert_eq!(
            payload["tool_choice"],
            json!({"type": "function", "name": "read_file"})
        );
    }

    #[test]
    fn responses_streaming_request_sets_stream_flag() {
        let payload = build_responses_request(&MessageRequest {
            model: "openai/gpt-5.5".to_string(),
            max_tokens: 64,
            messages: vec![InputMessage::user_text("hello")],
            stream: true,
            ..Default::default()
        });

        assert_eq!(payload["stream"], json!(true));
        assert_eq!(
            payload["instructions"],
            json!("You are a helpful coding assistant.")
        );
    }

    #[test]
    fn tool_schema_object_gets_strict_fields_for_responses_endpoint() {
        // OpenAI /responses endpoint rejects object schemas missing
        // "properties" and "additionalProperties". Verify normalize_object_schema
        // fills them in so the request shape is strict-validator-safe.
        use super::normalize_object_schema;

        // Bare object — no properties at all
        let mut schema = json!({"type": "object"});
        normalize_object_schema(&mut schema);
        assert_eq!(schema["properties"], json!({}));
        assert_eq!(schema["additionalProperties"], json!(false));

        // Nested object inside properties
        let mut schema2 = json!({
            "type": "object",
            "properties": {
                "location": {"type": "object", "properties": {"lat": {"type": "number"}}}
            }
        });
        normalize_object_schema(&mut schema2);
        assert_eq!(schema2["additionalProperties"], json!(false));
        assert_eq!(
            schema2["properties"]["location"]["additionalProperties"],
            json!(false)
        );

        // Existing properties/additionalProperties should not be overwritten
        let mut schema3 = json!({
            "type": "object",
            "properties": {"x": {"type": "string"}},
            "additionalProperties": true
        });
        normalize_object_schema(&mut schema3);
        assert_eq!(
            schema3["additionalProperties"],
            json!(true),
            "must not overwrite existing"
        );
    }

    #[test]
    fn reasoning_effort_is_included_when_set() {
        let payload = build_chat_completion_request(
            &MessageRequest {
                model: "o4-mini".to_string(),
                max_tokens: 1024,
                messages: vec![InputMessage::user_text("think hard")],
                reasoning_effort: Some("high".to_string()),
                ..Default::default()
            },
            OpenAiCompatConfig::openai(),
        );
        assert_eq!(payload["reasoning_effort"], json!("high"));
    }

    #[test]
    fn reasoning_effort_omitted_when_not_set() {
        let payload = build_chat_completion_request(
            &MessageRequest {
                model: "gpt-4o".to_string(),
                max_tokens: 64,
                messages: vec![InputMessage::user_text("hello")],
                ..Default::default()
            },
            OpenAiCompatConfig::openai(),
        );
        assert!(payload.get("reasoning_effort").is_none());
    }

    #[test]
    fn openai_streaming_requests_include_usage_opt_in() {
        let payload = build_chat_completion_request(
            &MessageRequest {
                model: "gpt-5".to_string(),
                max_tokens: 64,
                messages: vec![InputMessage::user_text("hello")],
                system: None,
                tools: None,
                tool_choice: None,
                stream: true,
                ..Default::default()
            },
            OpenAiCompatConfig::openai(),
        );

        assert_eq!(payload["stream_options"], json!({"include_usage": true}));
    }

    #[test]
    fn xai_streaming_requests_skip_openai_specific_usage_opt_in() {
        let payload = build_chat_completion_request(
            &MessageRequest {
                model: "grok-3".to_string(),
                max_tokens: 64,
                messages: vec![InputMessage::user_text("hello")],
                system: None,
                tools: None,
                tool_choice: None,
                stream: true,
                ..Default::default()
            },
            OpenAiCompatConfig::xai(),
        );

        assert!(payload.get("stream_options").is_none());
    }

    #[test]
    fn openai_chat_stream_reasoning_content_is_normalized_as_thinking() {
        let events = collect_openai_stream_events(&[
            r#"{"id":"chatcmpl_1","model":"deepseek-chat","choices":[{"delta":{"content":"","reasoning_content":"Let me think"},"finish_reason":null}]}"#,
            r#"{"id":"chatcmpl_1","choices":[{"delta":{"reasoning_content":" about it"},"finish_reason":null}]}"#,
            r#"{"id":"chatcmpl_1","choices":[{"delta":{"content":"Answer"},"finish_reason":null}]}"#,
            r#"{"id":"chatcmpl_1","choices":[{"delta":{},"finish_reason":"stop"}]}"#,
        ]);

        let thinking = events
            .iter()
            .filter_map(|event| match event {
                crate::types::StreamEvent::ContentBlockDelta(delta) => match &delta.delta {
                    crate::types::ContentBlockDelta::ThinkingDelta { thinking } => {
                        Some(thinking.as_str())
                    }
                    _ => None,
                },
                _ => None,
            })
            .collect::<String>();
        assert_eq!(thinking, "Let me think about it");

        let text = events
            .iter()
            .filter_map(|event| match event {
                crate::types::StreamEvent::ContentBlockDelta(delta) => match &delta.delta {
                    crate::types::ContentBlockDelta::TextDelta { text } => Some(text.as_str()),
                    _ => None,
                },
                _ => None,
            })
            .collect::<String>();
        assert_eq!(text, "Answer");

        let starts = events
            .iter()
            .filter_map(|event| match event {
                crate::types::StreamEvent::ContentBlockStart(start) => Some(start),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert!(matches!(
            starts[0].content_block,
            crate::types::OutputContentBlock::Thinking { .. }
        ));
        assert!(matches!(
            starts[1].content_block,
            crate::types::OutputContentBlock::Text { .. }
        ));
        assert!(starts[0].index < starts[1].index);
    }

    #[test]
    fn openai_chat_stream_reasoning_variants_are_normalized_as_thinking() {
        let events = collect_openai_stream_events(&[
            r#"{"id":"chatcmpl_1","model":"glm-5","choices":[{"delta":{"reasoning":"Plain reasoning"},"finish_reason":null}]}"#,
            r#"{"id":"chatcmpl_1","choices":[{"delta":{"thinking_blocks":[{"type":"thinking","thinking":" and o-series"}]},"finish_reason":null}]}"#,
            r#"{"id":"chatcmpl_1","choices":[{"delta":{},"finish_reason":"stop"}]}"#,
        ]);

        let thinking = events
            .iter()
            .filter_map(|event| match event {
                crate::types::StreamEvent::ContentBlockDelta(delta) => match &delta.delta {
                    crate::types::ContentBlockDelta::ThinkingDelta { thinking } => {
                        Some(thinking.as_str())
                    }
                    _ => None,
                },
                _ => None,
            })
            .collect::<String>();
        assert_eq!(thinking, "Plain reasoning and o-series");
    }

    #[test]
    fn openai_sse_parser_handles_split_crlf_comments_done_and_multiline_data() {
        let mut parser = super::OpenAiSseParser::with_context("OpenAI", "gpt-4o");

        let first = parser
            .push(br#"data: {"id":"chatcmpl_split","#)
            .expect("partial frame should be buffered");
        assert!(first.is_empty());

        let second = parser
            .push(
                b"\r\ndata: \"choices\":[{\"delta\":{\"content\":\"hi\"},\"finish_reason\":null}]}\r\n\r\n: keepalive\r\ndata: [DONE]\r\n\r\n",
            )
            .expect("completed frame should parse");

        assert_eq!(second.len(), 1);
        assert_eq!(second[0].id, "chatcmpl_split");
        assert_eq!(second[0].choices[0].delta.content.as_deref(), Some("hi"));
    }

    #[test]
    fn openai_chat_stream_closes_reasoning_and_text_before_tool_use() {
        let events = collect_openai_stream_events(&[
            r#"{"id":"chatcmpl_1","model":"deepseek-chat","choices":[{"delta":{"reasoning_content":"Need a plan"},"finish_reason":null}]}"#,
            r#"{"id":"chatcmpl_1","choices":[{"delta":{"content":"I'll search"},"finish_reason":null}]}"#,
            r#"{"id":"chatcmpl_1","choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"search","arguments":"{\"q\":\"test\"}"}}]},"finish_reason":null}]}"#,
            r#"{"id":"chatcmpl_1","choices":[{"delta":{},"finish_reason":"tool_calls"}]}"#,
            r#"{"id":"chatcmpl_1","choices":[],"usage":{"prompt_tokens":21,"completion_tokens":8}}"#,
        ]);

        let (thinking_start, thinking_index) = content_block_start_position(&events, |block| {
            matches!(block, crate::types::OutputContentBlock::Thinking { .. })
        });
        let (text_start, text_index) = content_block_start_position(&events, |block| {
            matches!(block, crate::types::OutputContentBlock::Text { .. })
        });
        let (tool_start, _tool_index) = content_block_start_position(&events, |block| {
            matches!(block, crate::types::OutputContentBlock::ToolUse { .. })
        });
        let thinking_stop = content_block_stop_position(&events, thinking_index);
        let text_stop = content_block_stop_position(&events, text_index);

        assert!(thinking_start < thinking_stop);
        assert!(thinking_stop < text_start);
        assert!(text_start < text_stop);
        assert!(text_stop < tool_start);
        assert_eq!(stream_stop_reason(&events), Some("tool_use"));
        let usage = stream_usage(&events);
        assert_eq!(usage.input_tokens, 21);
        assert_eq!(usage.output_tokens, 8);
    }

    #[test]
    fn openai_chat_stream_closes_tool_use_before_late_text() {
        let events = collect_openai_stream_events(&[
            r#"{"id":"chatcmpl_1","model":"gpt-4o","choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"search","arguments":"{\"q\":\"test\"}"}}]},"finish_reason":null}]}"#,
            r#"{"id":"chatcmpl_1","choices":[{"delta":{"content":"Then answer"},"finish_reason":null}]}"#,
            r#"{"id":"chatcmpl_1","choices":[{"delta":{},"finish_reason":"tool_calls"}]}"#,
            r#"{"id":"chatcmpl_1","choices":[],"usage":{"prompt_tokens":12,"completion_tokens":4}}"#,
        ]);

        let (tool_start, tool_index) = content_block_start_position(&events, |block| {
            matches!(block, crate::types::OutputContentBlock::ToolUse { .. })
        });
        let (text_start, text_index) = content_block_start_position(&events, |block| {
            matches!(block, crate::types::OutputContentBlock::Text { .. })
        });
        let tool_delta = events
            .iter()
            .position(|event| {
                matches!(
                    event,
                    crate::types::StreamEvent::ContentBlockDelta(delta)
                        if delta.index == tool_index
                )
            })
            .expect("tool arguments delta should be emitted");
        let tool_stop = content_block_stop_position(&events, tool_index);
        let text_stop = content_block_stop_position(&events, text_index);

        assert!(tool_start < tool_delta);
        assert!(tool_delta < tool_stop);
        assert!(tool_stop < text_start);
        assert!(text_start < text_stop);
        assert_eq!(stream_stop_reason(&events), Some("tool_use"));
        let usage = stream_usage(&events);
        assert_eq!(usage.input_tokens, 12);
        assert_eq!(usage.output_tokens, 4);
    }

    #[test]
    fn openai_chat_stream_finalizes_split_tool_arguments_before_stop() {
        let events = collect_openai_stream_events(&[
            r#"{"id":"chatcmpl_1","model":"gpt-4o","choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"echo","arguments":"{\"text\":\"hel"}}]},"finish_reason":null}]}"#,
            r#"{"id":"chatcmpl_1","choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"lo\"}"}}]},"finish_reason":null}]}"#,
            r#"{"id":"chatcmpl_1","choices":[{"delta":{},"finish_reason":"tool_calls"}]}"#,
        ]);

        let arguments = events
            .iter()
            .filter_map(|event| match event {
                crate::types::StreamEvent::ContentBlockDelta(delta) => match &delta.delta {
                    crate::types::ContentBlockDelta::InputJsonDelta { partial_json } => {
                        Some(partial_json.as_str())
                    }
                    _ => None,
                },
                _ => None,
            })
            .collect::<String>();
        assert_eq!(arguments, r#"{"text":"hello"}"#);

        let (tool_start, tool_index) = content_block_start_position(&events, |block| {
            matches!(block, crate::types::OutputContentBlock::ToolUse { .. })
        });
        let tool_stop = content_block_stop_position(&events, tool_index);
        let last_tool_delta = events
            .iter()
            .rposition(|event| {
                matches!(
                    event,
                    crate::types::StreamEvent::ContentBlockDelta(delta)
                        if delta.index == tool_index
                )
            })
            .expect("tool arguments delta should be emitted");
        assert!(tool_start < last_tool_delta);
        assert!(last_tool_delta < tool_stop);
        assert_eq!(stream_stop_reason(&events), Some("tool_use"));
    }

    #[test]
    fn openai_chat_stream_ignores_duplicate_terminal_events_and_finish_calls() {
        let mut parser = super::OpenAiSseParser::with_context("OpenAI", "gpt-4o");
        let mut state = super::StreamState::new("gpt-4o".to_string());
        let mut events = Vec::new();

        for frame in [
            r#"{"id":"chatcmpl_1","model":"gpt-4o","choices":[{"delta":{"content":"hello"},"finish_reason":null}]}"#,
            r#"{"id":"chatcmpl_1","choices":[{"delta":{},"finish_reason":"stop"}]}"#,
            r#"{"id":"chatcmpl_1","choices":[{"delta":{},"finish_reason":"stop"}]}"#,
            r#"{"id":"chatcmpl_1","choices":[],"usage":{"prompt_tokens":9,"completion_tokens":3}}"#,
        ] {
            let sse = format!("data: {frame}\n\n");
            for chunk in parser.push(sse.as_bytes()).expect("frame should parse") {
                events.extend(state.ingest_chunk(chunk).expect("chunk should normalize"));
            }
        }
        events.extend(state.finish().expect("stream should finish"));
        let duplicate_finish = state.finish().expect("second finish should be harmless");

        assert!(duplicate_finish.is_empty());
        assert_eq!(
            events
                .iter()
                .filter(|event| matches!(event, crate::types::StreamEvent::ContentBlockStop(_)))
                .count(),
            1
        );
        assert_eq!(
            events
                .iter()
                .filter(|event| matches!(event, crate::types::StreamEvent::MessageDelta(_)))
                .count(),
            1
        );
        assert_eq!(
            events
                .iter()
                .filter(|event| matches!(event, crate::types::StreamEvent::MessageStop(_)))
                .count(),
            1
        );
        let usage = stream_usage(&events);
        assert_eq!(usage.input_tokens, 9);
        assert_eq!(usage.output_tokens, 3);
    }

    #[test]
    fn tool_choice_translation_supports_required_function() {
        assert_eq!(openai_tool_choice(&ToolChoice::Any), json!("required"));
        assert_eq!(
            openai_tool_choice(&ToolChoice::Tool {
                name: "weather".to_string(),
            }),
            json!({"type": "function", "function": {"name": "weather"}})
        );
    }

    #[test]
    fn parses_tool_arguments_fallback() {
        assert_eq!(
            parse_tool_arguments("{\"city\":\"Paris\"}"),
            json!({"city": "Paris"})
        );
        assert_eq!(
            parse_tool_arguments("{\"city\":\"Paris\"}{\"city\":\"Paris\"}"),
            json!({"city": "Paris"})
        );
        assert_eq!(parse_tool_arguments("not-json"), json!({"raw": "not-json"}));
    }

    #[test]
    fn openai_chat_response_normalizes_reasoning_variants_as_thinking() {
        let normalize = |message: serde_json::Value| -> crate::types::MessageResponse {
            let response: super::ChatCompletionResponse = serde_json::from_value(json!({
                "id": "chatcmpl_reasoning",
                "model": "glm-5",
                "choices": [{
                    "message": message,
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 13, "completion_tokens": 5}
            }))
            .expect("chat completion response should parse");
            super::normalize_response("fallback-model", response)
                .expect("chat completion response should normalize")
        };

        for (message, expected) in [
            (
                json!({
                    "role": "assistant",
                    "reasoning_content": "DeepSeek thought",
                    "content": "Answer",
                    "tool_calls": []
                }),
                "DeepSeek thought",
            ),
            (
                json!({
                    "role": "assistant",
                    "reasoning": "GLM thought",
                    "content": "Answer",
                    "tool_calls": []
                }),
                "GLM thought",
            ),
            (
                json!({
                    "role": "assistant",
                    "thinking_blocks": [{"type": "thinking", "thinking": "O-series thought"}],
                    "content": "Answer",
                    "tool_calls": []
                }),
                "O-series thought",
            ),
        ] {
            let normalized = normalize(message);
            assert!(matches!(
                &normalized.content[0],
                crate::types::OutputContentBlock::Thinking { thinking, .. }
                    if thinking == expected
            ));
            assert!(matches!(
                &normalized.content[1],
                crate::types::OutputContentBlock::Text { text } if text == "Answer"
            ));
        }
    }

    #[test]
    fn responses_response_normalizes_text_and_tool_calls() {
        let raw = r#"{
            "id": "resp_1",
            "model": "gpt-5.5",
            "output": [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [
                        {"type": "output_text", "text": "Need a file."}
                    ]
                },
                {
                    "type": "function_call",
                    "call_id": "call_1",
                    "name": "read_file",
                    "arguments": "{\"path\":\"a.txt\"}"
                }
            ],
            "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}
        }"#;
        let response: super::ResponsesApiResponse = serde_json::from_str(raw).unwrap();
        let normalized = super::normalize_responses_response("openai/gpt-5.5", response);

        assert_eq!(normalized.id, "resp_1");
        assert_eq!(normalized.model, "gpt-5.5");
        assert_eq!(normalized.stop_reason.as_deref(), Some("tool_use"));
        assert_eq!(normalized.usage.input_tokens, 10);
        assert_eq!(normalized.usage.output_tokens, 5);
        assert!(matches!(
            normalized.content[0],
            crate::types::OutputContentBlock::Text { .. }
        ));
        assert!(matches!(
            normalized.content[1],
            crate::types::OutputContentBlock::ToolUse { .. }
        ));
    }

    #[test]
    fn responses_response_normalizes_reasoning_summary_as_thinking() {
        let raw = r#"{
            "id": "resp_1",
            "model": "gpt-5.5",
            "output": [
                {
                    "type": "reasoning",
                    "summary": [
                        {"type": "summary_text", "text": "Checked the file plan."}
                    ]
                },
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [
                        {"type": "output_text", "text": "Done."}
                    ]
                }
            ],
            "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}
        }"#;
        let response: super::ResponsesApiResponse = serde_json::from_str(raw).unwrap();
        let normalized = super::normalize_responses_response("openai/gpt-5.5", response);

        assert!(matches!(
            &normalized.content[0],
            crate::types::OutputContentBlock::Thinking { thinking, .. }
                if thinking == "Checked the file plan."
        ));
        assert!(matches!(
            &normalized.content[1],
            crate::types::OutputContentBlock::Text { text } if text == "Done."
        ));
    }

    #[test]
    fn responses_response_incomplete_status_maps_to_max_tokens() {
        let raw = r#"{
            "id": "resp_1",
            "model": "gpt-5.5",
            "status": "incomplete",
            "output": [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [
                        {"type": "output_text", "text": "partial"}
                    ]
                }
            ],
            "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}
        }"#;
        let response: super::ResponsesApiResponse = serde_json::from_str(raw).unwrap();
        let normalized = super::normalize_responses_response("openai/gpt-5.5", response);

        assert_eq!(normalized.stop_reason.as_deref(), Some("max_tokens"));
    }

    #[test]
    fn responses_stream_text_events_are_normalized() {
        let events = collect_responses_stream_events(&[
            r#"{"type":"response.created","response":{"id":"resp_1","model":"gpt-5.5","usage":null}}"#,
            r#"{"type":"response.output_item.added","item":{"type":"message","role":"assistant","content":[]},"output_index":0}"#,
            r#"{"type":"response.output_text.delta","delta":"stream","output_index":0}"#,
            r#"{"type":"response.output_text.delta","delta":"-ok","output_index":0}"#,
            r#"{"type":"response.output_text.done","text":"stream-ok","output_index":0}"#,
            r#"{"type":"response.completed","response":{"id":"resp_1","model":"gpt-5.5","usage":{"input_tokens":31,"output_tokens":6}}}"#,
        ]);

        assert!(matches!(
            events[0],
            crate::types::StreamEvent::MessageStart(_)
        ));
        assert!(matches!(
            events[1],
            crate::types::StreamEvent::ContentBlockStart(_)
        ));
        let text = events
            .iter()
            .filter_map(|event| match event {
                crate::types::StreamEvent::ContentBlockDelta(delta) => match &delta.delta {
                    crate::types::ContentBlockDelta::TextDelta { text } => Some(text.as_str()),
                    _ => None,
                },
                _ => None,
            })
            .collect::<String>();
        assert_eq!(text, "stream-ok");
        let usage = events
            .iter()
            .find_map(|event| match event {
                crate::types::StreamEvent::MessageDelta(delta) => Some(&delta.usage),
                _ => None,
            })
            .expect("message delta must include usage");
        assert_eq!(usage.input_tokens, 31);
        assert_eq!(usage.output_tokens, 6);
    }

    #[test]
    fn responses_stream_reasoning_summary_events_are_normalized_as_thinking() {
        let events = collect_responses_stream_events(&[
            r#"{"type":"response.created","response":{"id":"resp_1","model":"gpt-5.5","status":"in_progress","usage":null}}"#,
            r#"{"type":"response.output_item.added","item":{"id":"rs_1","type":"reasoning","summary":[]},"output_index":0}"#,
            r#"{"type":"response.reasoning_summary_part.added","part":{"type":"summary_text","text":""},"output_index":0,"summary_index":0}"#,
            r#"{"type":"response.reasoning_summary_text.delta","delta":"Checked","output_index":0,"summary_index":0}"#,
            r#"{"type":"response.reasoning_summary_text.delta","delta":" plan","output_index":0,"summary_index":0}"#,
            r#"{"type":"response.reasoning_summary_text.done","text":"Checked plan","output_index":0,"summary_index":0}"#,
            r#"{"type":"response.output_item.done","item":{"id":"rs_1","type":"reasoning","summary":[{"type":"summary_text","text":"Checked plan"}]},"output_index":0}"#,
            r#"{"type":"response.completed","response":{"id":"resp_1","model":"gpt-5.5","status":"completed","usage":{"input_tokens":20,"output_tokens":3}}}"#,
        ]);

        assert!(events.iter().any(|event| matches!(
            event,
            crate::types::StreamEvent::ContentBlockStart(start)
                if matches!(start.content_block, crate::types::OutputContentBlock::Thinking { .. })
        )));
        let thinking = events
            .iter()
            .filter_map(|event| match event {
                crate::types::StreamEvent::ContentBlockDelta(delta) => match &delta.delta {
                    crate::types::ContentBlockDelta::ThinkingDelta { thinking } => {
                        Some(thinking.as_str())
                    }
                    _ => None,
                },
                _ => None,
            })
            .collect::<String>();
        assert_eq!(thinking, "Checked plan");
    }

    #[test]
    fn responses_stream_tool_call_events_are_normalized() {
        let events = collect_responses_stream_events(&[
            r#"{"type":"response.created","response":{"id":"resp_1","model":"gpt-5.5","usage":null}}"#,
            r#"{"type":"response.output_item.added","item":{"id":"fc_1","type":"function_call","status":"in_progress","arguments":"","call_id":"call_1","name":"echo"},"output_index":0}"#,
            r#"{"type":"response.function_call_arguments.delta","delta":"{\"","output_index":0}"#,
            r#"{"type":"response.function_call_arguments.delta","delta":"text","output_index":0}"#,
            r#"{"type":"response.function_call_arguments.delta","delta":"\":\"hello\"}","output_index":0}"#,
            r#"{"type":"response.function_call_arguments.done","arguments":"{\"text\":\"hello\"}","output_index":0}"#,
            r#"{"type":"response.output_item.done","item":{"id":"fc_1","type":"function_call","status":"completed","arguments":"{\"text\":\"hello\"}","call_id":"call_1","name":"echo"},"output_index":0}"#,
            r#"{"type":"response.completed","response":{"id":"resp_1","model":"gpt-5.5","usage":{"input_tokens":66,"output_tokens":17}}}"#,
        ]);

        assert!(matches!(
            events[0],
            crate::types::StreamEvent::MessageStart(_)
        ));
        assert!(matches!(
            events[1],
            crate::types::StreamEvent::ContentBlockStart(crate::types::ContentBlockStartEvent {
                content_block: crate::types::OutputContentBlock::ToolUse { .. },
                ..
            })
        ));
        let arguments = events
            .iter()
            .filter_map(|event| match event {
                crate::types::StreamEvent::ContentBlockDelta(delta) => match &delta.delta {
                    crate::types::ContentBlockDelta::InputJsonDelta { partial_json } => {
                        Some(partial_json.as_str())
                    }
                    _ => None,
                },
                _ => None,
            })
            .collect::<String>();
        assert_eq!(arguments, r#"{"text":"hello"}"#);
        assert!(events.iter().any(|event| matches!(
            event,
            crate::types::StreamEvent::ContentBlockStop(crate::types::ContentBlockStopEvent {
                index: 0
            })
        )));
        let stop_reason = events.iter().find_map(|event| match event {
            crate::types::StreamEvent::MessageDelta(delta) => delta.delta.stop_reason.as_deref(),
            _ => None,
        });
        assert_eq!(stop_reason, Some("tool_use"));
    }

    #[test]
    fn responses_stream_refusal_events_are_normalized_as_text() {
        let events = collect_responses_stream_events(&[
            r#"{"type":"response.created","response":{"id":"resp_1","model":"gpt-5.5","status":"in_progress","usage":null}}"#,
            r#"{"type":"response.content_part.added","part":{"type":"refusal","refusal":""},"output_index":0,"content_index":0}"#,
            r#"{"type":"response.refusal.delta","delta":"blocked","output_index":0,"content_index":0}"#,
            r#"{"type":"response.refusal.done","refusal":"blocked","output_index":0,"content_index":0}"#,
            r#"{"type":"response.completed","response":{"id":"resp_1","model":"gpt-5.5","status":"completed","usage":{"input_tokens":20,"output_tokens":3}}}"#,
        ]);

        let text = events
            .iter()
            .filter_map(|event| match event {
                crate::types::StreamEvent::ContentBlockDelta(delta) => match &delta.delta {
                    crate::types::ContentBlockDelta::TextDelta { text } => Some(text.as_str()),
                    _ => None,
                },
                _ => None,
            })
            .collect::<String>();
        assert_eq!(text, "blocked");
        let stop_reason = events.iter().find_map(|event| match event {
            crate::types::StreamEvent::MessageDelta(delta) => delta.delta.stop_reason.as_deref(),
            _ => None,
        });
        assert_eq!(stop_reason, Some("end_turn"));
    }

    #[test]
    fn responses_stream_incomplete_status_maps_to_max_tokens() {
        let events = collect_responses_stream_events(&[
            r#"{"type":"response.created","response":{"id":"resp_1","model":"gpt-5.5","status":"in_progress","usage":null}}"#,
            r#"{"type":"response.output_text.delta","delta":"partial","output_index":0,"content_index":0}"#,
            r#"{"type":"response.completed","response":{"id":"resp_1","model":"gpt-5.5","status":"incomplete","usage":{"input_tokens":20,"output_tokens":3}}}"#,
        ]);

        let stop_reason = events.iter().find_map(|event| match event {
            crate::types::StreamEvent::MessageDelta(delta) => delta.delta.stop_reason.as_deref(),
            _ => None,
        });
        assert_eq!(stop_reason, Some("max_tokens"));
    }

    #[test]
    fn responses_sse_parser_handles_split_crlf_comments_done_and_multiline_data() {
        let mut parser = super::ResponsesSseParser::with_context("OpenAI", "openai/gpt-5.5");

        let first = parser
            .push(br#"data: {"type":"response.output_text.delta","#)
            .expect("partial frame should be buffered");
        assert!(first.is_empty());

        let second = parser
            .push(
                b"\r\ndata: \"delta\":\"hi\",\"output_index\":0,\"content_index\":0}\r\n\r\n: keepalive\r\ndata: [DONE]\r\n\r\n",
            )
            .expect("completed frame should parse");

        assert_eq!(second.len(), 1);
        assert!(matches!(
            &second[0],
            super::ResponsesStreamChunk::ResponseOutputTextDelta {
                delta,
                output_index: 0,
                content_index: 0,
            } if delta == "hi"
        ));
    }

    #[test]
    fn responses_stream_ignores_duplicate_terminal_events() {
        let events = collect_responses_stream_events(&[
            r#"{"type":"response.created","response":{"id":"resp_1","model":"gpt-5.5","status":"in_progress","usage":null}}"#,
            r#"{"type":"response.output_text.delta","delta":"hello","output_index":0,"content_index":0}"#,
            r#"{"type":"response.output_text.done","text":"hello","output_index":0,"content_index":0}"#,
            r#"{"type":"response.output_text.done","text":"hello","output_index":0,"content_index":0}"#,
            r#"{"type":"response.completed","response":{"id":"resp_1","model":"gpt-5.5","status":"completed","usage":{"input_tokens":10,"output_tokens":1}}}"#,
            r#"{"type":"response.completed","response":{"id":"resp_1","model":"gpt-5.5","status":"completed","usage":{"input_tokens":10,"output_tokens":1}}}"#,
        ]);

        let text = events
            .iter()
            .filter_map(|event| match event {
                crate::types::StreamEvent::ContentBlockDelta(delta) => match &delta.delta {
                    crate::types::ContentBlockDelta::TextDelta { text } => Some(text.as_str()),
                    _ => None,
                },
                _ => None,
            })
            .collect::<String>();
        assert_eq!(text, "hello");

        assert_eq!(
            events
                .iter()
                .filter(|event| matches!(event, crate::types::StreamEvent::ContentBlockStop(_)))
                .count(),
            1
        );
        assert_eq!(
            events
                .iter()
                .filter(|event| matches!(event, crate::types::StreamEvent::MessageDelta(_)))
                .count(),
            1
        );
        assert_eq!(
            events
                .iter()
                .filter(|event| matches!(event, crate::types::StreamEvent::MessageStop(_)))
                .count(),
            1
        );
    }

    #[test]
    fn responses_stream_arguments_done_extends_partial_delta() {
        let events = collect_responses_stream_events(&[
            r#"{"type":"response.created","response":{"id":"resp_1","model":"gpt-5.5","usage":null}}"#,
            r#"{"type":"response.output_item.added","item":{"id":"fc_1","type":"function_call","status":"in_progress","arguments":"","call_id":"call_1","name":"echo"},"output_index":0}"#,
            r#"{"type":"response.function_call_arguments.delta","delta":"{\"text\":\"hel","output_index":0}"#,
            r#"{"type":"response.function_call_arguments.done","arguments":"{\"text\":\"hello\"}","output_index":0}"#,
            r#"{"type":"response.output_item.done","item":{"id":"fc_1","type":"function_call","status":"completed","arguments":"{\"text\":\"hello\"}","call_id":"call_1","name":"echo"},"output_index":0}"#,
            r#"{"type":"response.completed","response":{"id":"resp_1","model":"gpt-5.5","usage":{"input_tokens":66,"output_tokens":17}}}"#,
        ]);

        let arguments = events
            .iter()
            .filter_map(|event| match event {
                crate::types::StreamEvent::ContentBlockDelta(delta) => match &delta.delta {
                    crate::types::ContentBlockDelta::InputJsonDelta { partial_json } => {
                        Some(partial_json.as_str())
                    }
                    _ => None,
                },
                _ => None,
            })
            .collect::<String>();
        assert_eq!(arguments, r#"{"text":"hello"}"#);
    }

    #[test]
    fn responses_stream_closes_reasoning_and_text_before_tool_use() {
        let events = collect_responses_stream_events(&[
            r#"{"type":"response.created","response":{"id":"resp_1","model":"gpt-5.5","status":"in_progress","usage":null}}"#,
            r#"{"type":"response.reasoning_summary_text.delta","delta":"Need a plan","output_index":0,"summary_index":0}"#,
            r#"{"type":"response.output_text.delta","delta":"I'll search","output_index":1,"content_index":0}"#,
            r#"{"type":"response.output_item.added","item":{"id":"fc_1","type":"function_call","status":"in_progress","arguments":"{\"q\":\"test\"}","call_id":"call_1","name":"search"},"output_index":2}"#,
            r#"{"type":"response.output_item.done","item":{"id":"fc_1","type":"function_call","status":"completed","arguments":"{\"q\":\"test\"}","call_id":"call_1","name":"search"},"output_index":2}"#,
            r#"{"type":"response.completed","response":{"id":"resp_1","model":"gpt-5.5","status":"completed","usage":{"input_tokens":34,"output_tokens":9}}}"#,
        ]);

        let (thinking_start, thinking_index) = content_block_start_position(&events, |block| {
            matches!(block, crate::types::OutputContentBlock::Thinking { .. })
        });
        let (text_start, text_index) = content_block_start_position(&events, |block| {
            matches!(block, crate::types::OutputContentBlock::Text { .. })
        });
        let (tool_start, _tool_index) = content_block_start_position(&events, |block| {
            matches!(block, crate::types::OutputContentBlock::ToolUse { .. })
        });
        let thinking_stop = content_block_stop_position(&events, thinking_index);
        let text_stop = content_block_stop_position(&events, text_index);

        assert!(thinking_start < thinking_stop);
        assert!(thinking_stop < text_start);
        assert!(text_start < text_stop);
        assert!(text_stop < tool_start);
        assert_eq!(stream_stop_reason(&events), Some("tool_use"));
        let usage = stream_usage(&events);
        assert_eq!(usage.input_tokens, 34);
        assert_eq!(usage.output_tokens, 9);
    }

    fn collect_openai_stream_events(frames: &[&str]) -> Vec<crate::types::StreamEvent> {
        let mut parser = super::OpenAiSseParser::with_context("OpenAI", "gpt-4o");
        let mut state = super::StreamState::new("gpt-4o".to_string());
        let mut events = Vec::new();
        for frame in frames {
            let sse = format!("data: {frame}\n\n");
            for chunk in parser.push(sse.as_bytes()).expect("frame should parse") {
                events.extend(state.ingest_chunk(chunk).expect("chunk should normalize"));
            }
        }
        events.extend(state.finish().expect("stream should finish"));
        events
    }

    fn collect_responses_stream_events(frames: &[&str]) -> Vec<crate::types::StreamEvent> {
        let mut parser = super::ResponsesSseParser::with_context("OpenAI", "openai/gpt-5.5");
        let mut state = super::ResponsesStreamState::new("openai/gpt-5.5".to_string());
        let mut events = Vec::new();
        for frame in frames {
            let sse = format!("data: {frame}\n\n");
            for chunk in parser.push(sse.as_bytes()).expect("frame should parse") {
                events.extend(state.ingest_chunk(chunk));
            }
        }
        events.extend(state.finish());
        events
    }

    fn content_block_start_position<F>(
        events: &[crate::types::StreamEvent],
        predicate: F,
    ) -> (usize, u32)
    where
        F: Fn(&crate::types::OutputContentBlock) -> bool,
    {
        events
            .iter()
            .enumerate()
            .find_map(|(position, event)| match event {
                crate::types::StreamEvent::ContentBlockStart(start)
                    if predicate(&start.content_block) =>
                {
                    Some((position, start.index))
                }
                _ => None,
            })
            .expect("matching content block start should be emitted")
    }

    fn content_block_stop_position(
        events: &[crate::types::StreamEvent],
        block_index: u32,
    ) -> usize {
        events
            .iter()
            .position(|event| {
                matches!(
                    event,
                    crate::types::StreamEvent::ContentBlockStop(stop)
                        if stop.index == block_index
                )
            })
            .expect("matching content block stop should be emitted")
    }

    fn stream_usage(events: &[crate::types::StreamEvent]) -> &crate::types::Usage {
        events
            .iter()
            .find_map(|event| match event {
                crate::types::StreamEvent::MessageDelta(delta) => Some(&delta.usage),
                _ => None,
            })
            .expect("message delta should include usage")
    }

    fn stream_stop_reason(events: &[crate::types::StreamEvent]) -> Option<&str> {
        events.iter().find_map(|event| match event {
            crate::types::StreamEvent::MessageDelta(delta) => delta.delta.stop_reason.as_deref(),
            _ => None,
        })
    }

    #[test]
    fn suggested_action_detects_invalid_api_key_mismatch() {
        let action = suggested_action_for_error(
            reqwest::StatusCode::UNAUTHORIZED,
            Some("invalid_api_key"),
            Some("Incorrect API key provided: sk-ant-test"),
        )
        .expect("401 invalid_api_key should produce a suggestion");

        assert!(action.contains("selected provider"), "action was: {action}");
        assert!(action.contains("different backend"), "action was: {action}");
    }

    #[test]
    fn suggested_action_detects_model_not_found_routing_issue() {
        let action = suggested_action_for_error(
            reqwest::StatusCode::NOT_FOUND,
            Some("model_not_found"),
            Some("The model `gpt-foo` does not exist"),
        )
        .expect("404 model_not_found should produce a suggestion");

        assert!(action.contains("model id"), "action was: {action}");
        assert!(action.contains("routing prefix"), "action was: {action}");
    }

    #[test]
    fn suggested_action_detects_base_url_misconfiguration() {
        let action = suggested_action_for_error(
            reqwest::StatusCode::NOT_FOUND,
            Some("not_found_error"),
            Some("Not Found"),
        )
        .expect("generic 404 should produce a base URL suggestion");

        assert!(action.contains("base URL"), "action was: {action}");
        assert!(action.contains("/v1"), "action was: {action}");
    }

    #[test]
    fn suggested_action_detects_context_limit_errors_without_413_status() {
        let action = suggested_action_for_error(
            reqwest::StatusCode::BAD_REQUEST,
            Some("invalid_request_error"),
            Some("This model's maximum context length is 128000 tokens. Please reduce your messages."),
        )
        .expect("context length errors should produce a suggestion");

        assert!(
            action.contains("Reduce prompt size"),
            "action was: {action}"
        );
        assert!(action.contains("context window"), "action was: {action}");
    }

    #[test]
    fn stream_error_detects_string_rate_limit_code() {
        let error = stream_error_from_payload(
            r#"{"error":{"code":"rate_limit_exceeded","message":"Slow down and retry later","type":"server_error"}}"#,
        )
        .expect("stream error payload should parse");

        match error {
            ApiError::Api {
                status,
                error_type,
                retryable,
                suggested_action,
                ..
            } => {
                assert_eq!(status, reqwest::StatusCode::BAD_REQUEST);
                assert_eq!(error_type.as_deref(), Some("server_error"));
                assert!(retryable, "rate limit stream errors should be retryable");
                let suggested_action =
                    suggested_action.expect("rate limit code should suggest retry pacing");
                assert!(
                    suggested_action.contains("reducing request rate"),
                    "action was: {suggested_action}"
                );
            }
            other => panic!("expected Api error, got {other:?}"),
        }
    }

    #[test]
    fn stream_error_ignores_non_object_error_payload() {
        let error = stream_error_from_payload(r#"{"error":"temporarily unavailable"}"#);

        assert!(error.is_none());
    }

    #[test]
    fn stream_error_uses_stream_specific_fallback_message() {
        let error = stream_error_from_payload(r#"{"error":{"code":400,"type":"server_error"}}"#)
            .expect("stream error payload should parse");

        match error {
            ApiError::Api { message, .. } => {
                assert_eq!(
                    message.as_deref(),
                    Some("provider returned an error in stream")
                );
            }
            other => panic!("expected Api error, got {other:?}"),
        }
    }

    #[test]
    fn missing_openai_api_key_hints_when_xai_key_is_set() {
        let _lock = env_lock();
        let _openai = EnvVarGuard::set("OPENAI_API_KEY", None);
        let _openai_base = EnvVarGuard::set("OPENAI_BASE_URL", None);
        let _xai = EnvVarGuard::set("XAI_API_KEY", Some("xai-test-key"));

        let error = OpenAiCompatClient::from_env(OpenAiCompatConfig::openai())
            .expect_err("missing OpenAI key should error");

        match error {
            ApiError::MissingCredentials {
                provider,
                env_vars,
                hint,
            } => {
                assert_eq!(provider, "OpenAI");
                assert_eq!(env_vars, OPENAI_ENV_VARS);
                let hint = hint.expect("foreign xAI credentials should produce a hint");
                assert!(
                    hint.contains("XAI_API_KEY is set"),
                    "hint should name XAI_API_KEY: {hint}"
                );
                assert!(hint.contains("xAI"), "hint should identify xAI: {hint}");
                assert!(
                    hint.contains("grok"),
                    "hint should suggest a grok model alias: {hint}"
                );
            }
            other => panic!("expected MissingCredentials, got {other:?}"),
        }
    }

    #[test]
    fn missing_xai_api_key_hints_when_openai_key_is_set() {
        let _lock = env_lock();
        let _xai = EnvVarGuard::set("XAI_API_KEY", None);
        let _xai_base = EnvVarGuard::set("XAI_BASE_URL", None);
        let _openai = EnvVarGuard::set("OPENAI_API_KEY", Some("sk-openai-test"));

        let error = OpenAiCompatClient::from_env(OpenAiCompatConfig::xai())
            .expect_err("missing xAI key should error");

        match error {
            ApiError::MissingCredentials {
                provider,
                env_vars,
                hint,
            } => {
                assert_eq!(provider, "xAI");
                assert_eq!(env_vars, XAI_ENV_VARS);
                let hint = hint.expect("foreign OpenAI credentials should produce a hint");
                assert!(
                    hint.contains("OPENAI_API_KEY is set"),
                    "hint should name OPENAI_API_KEY: {hint}"
                );
                assert!(
                    hint.contains("OpenAI-compat"),
                    "hint should identify the OpenAI-compatible provider: {hint}"
                );
                assert!(
                    hint.contains("openai/"),
                    "hint should suggest the openai/ prefix routing fix: {hint}"
                );
            }
            other => panic!("expected MissingCredentials, got {other:?}"),
        }
    }

    #[test]
    fn missing_openai_api_key_hints_for_local_base_url_placeholder_key() {
        let _lock = env_lock();
        let _openai = EnvVarGuard::set("OPENAI_API_KEY", None);
        let _openai_base = EnvVarGuard::set("OPENAI_BASE_URL", Some("http://127.0.0.1:11434/v1"));
        let _xai = EnvVarGuard::set("XAI_API_KEY", None);
        let _dashscope = EnvVarGuard::set("DASHSCOPE_API_KEY", None);
        let _deepseek = EnvVarGuard::set("DEEPSEEK_API_KEY", None);
        let _minimax = EnvVarGuard::set("MINIMAX_API_KEY", None);
        let _moonshot = EnvVarGuard::set("MOONSHOT_API_KEY", None);

        let error = OpenAiCompatClient::from_env(OpenAiCompatConfig::openai())
            .expect_err("missing OpenAI key should error");

        match error {
            ApiError::MissingCredentials {
                provider,
                env_vars,
                hint,
            } => {
                assert_eq!(provider, "OpenAI");
                assert_eq!(env_vars, OPENAI_ENV_VARS);
                let hint = hint.expect("OPENAI_BASE_URL should trigger a local-server hint");
                assert!(
                    hint.contains("OPENAI_BASE_URL is set"),
                    "hint should name OPENAI_BASE_URL: {hint}"
                );
                assert!(
                    hint.contains("OPENAI_API_KEY"),
                    "hint should tell the user which env var to populate: {hint}"
                );
                assert!(
                    hint.contains("placeholder"),
                    "hint should explain the placeholder-key workaround for local providers: {hint}"
                );
            }
            other => panic!("expected MissingCredentials, got {other:?}"),
        }
    }
    #[test]
    fn endpoint_builder_accepts_base_urls_and_full_endpoints() {
        assert_eq!(
            chat_completions_endpoint("https://api.x.ai/v1"),
            "https://api.x.ai/v1/chat/completions"
        );
        assert_eq!(
            chat_completions_endpoint("https://api.x.ai/v1/"),
            "https://api.x.ai/v1/chat/completions"
        );
        assert_eq!(
            chat_completions_endpoint("https://api.x.ai/v1/chat/completions"),
            "https://api.x.ai/v1/chat/completions"
        );
        assert_eq!(
            responses_endpoint("https://xlabapi.com/v1"),
            "https://xlabapi.com/v1/responses"
        );
        assert_eq!(
            responses_endpoint("https://xlabapi.com/v1/chat/completions"),
            "https://xlabapi.com/v1/responses"
        );
        assert!(should_use_responses_api(
            "https://xlabapi.com/v1",
            "openai/gpt-5.5"
        ));
        assert!(should_use_responses_api(
            "https://xlabapi.top/v1",
            "openai/gpt-5.5"
        ));
        assert!(!should_use_responses_api(
            "https://api.openai.com/v1",
            "openai/gpt-5.5"
        ));
        assert!(OpenAiCompatConfig::openai_responses()
            .should_use_responses_api("https://api.openai.com/v1", "responses/gpt-5.5"));
    }

    fn env_lock() -> std::sync::MutexGuard<'static, ()> {
        static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
        LOCK.get_or_init(|| Mutex::new(()))
            .lock()
            .expect("env lock")
    }

    struct EnvVarGuard {
        key: &'static str,
        original: Option<std::ffi::OsString>,
    }

    impl EnvVarGuard {
        fn set(key: &'static str, value: Option<&str>) -> Self {
            let original = std::env::var_os(key);
            match value {
                Some(value) => std::env::set_var(key, value),
                None => std::env::remove_var(key),
            }
            Self { key, original }
        }
    }

    impl Drop for EnvVarGuard {
        fn drop(&mut self) {
            match self.original.take() {
                Some(value) => std::env::set_var(self.key, value),
                None => std::env::remove_var(self.key),
            }
        }
    }

    #[test]
    fn normalizes_stop_reasons() {
        assert_eq!(normalize_finish_reason("stop"), "end_turn");
        assert_eq!(normalize_finish_reason("tool_calls"), "tool_use");
    }

    #[test]
    fn tuning_params_included_in_payload_when_set() {
        let request = MessageRequest {
            model: "gpt-4o".to_string(),
            max_tokens: 1024,
            messages: vec![],
            system: None,
            tools: None,
            tool_choice: None,
            stream: false,
            temperature: Some(0.7),
            top_p: Some(0.9),
            frequency_penalty: Some(0.5),
            presence_penalty: Some(0.3),
            stop: Some(vec!["\n".to_string()]),
            reasoning_effort: None,
        };
        let payload = build_chat_completion_request(&request, OpenAiCompatConfig::openai());
        assert_eq!(payload["temperature"], 0.7);
        assert_eq!(payload["top_p"], 0.9);
        assert_eq!(payload["frequency_penalty"], 0.5);
        assert_eq!(payload["presence_penalty"], 0.3);
        assert_eq!(payload["stop"], json!(["\n"]));
    }

    #[test]
    fn reasoning_model_strips_tuning_params() {
        let request = MessageRequest {
            model: "o1-mini".to_string(),
            max_tokens: 1024,
            messages: vec![],
            stream: false,
            temperature: Some(0.7),
            top_p: Some(0.9),
            frequency_penalty: Some(0.5),
            presence_penalty: Some(0.3),
            stop: Some(vec!["\n".to_string()]),
            ..Default::default()
        };
        let payload = build_chat_completion_request(&request, OpenAiCompatConfig::openai());
        assert!(
            payload.get("temperature").is_none(),
            "reasoning model should strip temperature"
        );
        assert!(
            payload.get("top_p").is_none(),
            "reasoning model should strip top_p"
        );
        assert!(payload.get("frequency_penalty").is_none());
        assert!(payload.get("presence_penalty").is_none());
        // stop is safe for all providers
        assert_eq!(payload["stop"], json!(["\n"]));
    }

    #[test]
    fn grok_3_mini_is_reasoning_model() {
        assert!(is_reasoning_model("grok-3-mini"));
        assert!(is_reasoning_model("o1"));
        assert!(is_reasoning_model("o1-mini"));
        assert!(is_reasoning_model("o3-mini"));
        assert!(!is_reasoning_model("gpt-4o"));
        assert!(!is_reasoning_model("grok-3"));
        assert!(!is_reasoning_model("claude-sonnet-4-6"));
    }

    #[test]
    fn qwen_reasoning_variants_are_detected() {
        // QwQ reasoning model
        assert!(is_reasoning_model("qwen-qwq-32b"));
        assert!(is_reasoning_model("qwen/qwen-qwq-32b"));
        // Qwen3 thinking family
        assert!(is_reasoning_model("qwen3-30b-a3b-thinking"));
        assert!(is_reasoning_model("qwen/qwen3-30b-a3b-thinking"));
        // Bare qwq
        assert!(is_reasoning_model("qwq-plus"));
        // Regular Qwen models must NOT be classified as reasoning
        assert!(!is_reasoning_model("qwen-max"));
        assert!(!is_reasoning_model("qwen/qwen-plus"));
        assert!(!is_reasoning_model("qwen-turbo"));
    }

    #[test]
    fn tuning_params_omitted_from_payload_when_none() {
        let request = MessageRequest {
            model: "gpt-4o".to_string(),
            max_tokens: 1024,
            messages: vec![],
            stream: false,
            ..Default::default()
        };
        let payload = build_chat_completion_request(&request, OpenAiCompatConfig::openai());
        assert!(
            payload.get("temperature").is_none(),
            "temperature should be absent"
        );
        assert!(payload.get("top_p").is_none(), "top_p should be absent");
        assert!(payload.get("frequency_penalty").is_none());
        assert!(payload.get("presence_penalty").is_none());
        assert!(payload.get("stop").is_none());
    }

    #[test]
    fn gpt5_uses_max_completion_tokens_not_max_tokens() {
        // gpt-5* models require `max_completion_tokens`; legacy `max_tokens` causes
        // a request-validation failure. Verify the correct key is emitted.
        let request = MessageRequest {
            model: "gpt-5.2".to_string(),
            max_tokens: 512,
            messages: vec![],
            stream: false,
            ..Default::default()
        };
        let payload = build_chat_completion_request(&request, OpenAiCompatConfig::openai());
        assert_eq!(
            payload["max_completion_tokens"],
            json!(512),
            "gpt-5.2 should emit max_completion_tokens"
        );
        assert!(
            payload.get("max_tokens").is_none(),
            "gpt-5.2 must not emit max_tokens"
        );
    }

    /// Regression test: some OpenAI-compatible providers emit `"tool_calls": null`
    /// in stream delta chunks instead of omitting the field or using `[]`.
    /// Before the fix this produced: `invalid type: null, expected a sequence`.
    #[test]
    fn delta_with_null_tool_calls_deserializes_as_empty_vec() {
        use super::deserialize_null_as_empty_vec;

        #[allow(dead_code)]
        #[derive(serde::Deserialize, Debug)]
        struct Delta {
            content: Option<String>,
            #[serde(default, deserialize_with = "deserialize_null_as_empty_vec")]
            tool_calls: Vec<super::DeltaToolCall>,
        }

        // Simulate the exact shape observed in the wild (gaebal-gajae repro 2026-04-09)
        let json = r#"{
            "content": "",
            "function_call": null,
            "refusal": null,
            "role": "assistant",
            "tool_calls": null
        }"#;
        let delta: Delta = serde_json::from_str(json)
            .expect("delta with tool_calls:null must deserialize without error");
        assert!(
            delta.tool_calls.is_empty(),
            "tool_calls:null must produce an empty vec, not an error"
        );
    }

    /// Regression: when building a multi-turn request where a prior assistant
    /// turn has no tool calls, the serialized assistant message must NOT include
    /// `tool_calls: []`. Some providers reject requests that carry an empty
    /// `tool_calls` array on assistant turns (gaebal-gajae repro 2026-04-09).
    #[test]
    fn assistant_message_without_tool_calls_omits_tool_calls_field() {
        use crate::types::{InputContentBlock, InputMessage};

        let request = MessageRequest {
            model: "gpt-4o".to_string(),
            max_tokens: 100,
            messages: vec![InputMessage {
                role: "assistant".to_string(),
                content: vec![InputContentBlock::Text {
                    text: "Hello".to_string(),
                }],
            }],
            stream: false,
            ..Default::default()
        };
        let payload = build_chat_completion_request(&request, OpenAiCompatConfig::openai());
        let messages = payload["messages"].as_array().unwrap();
        let assistant_msg = messages
            .iter()
            .find(|m| m["role"] == "assistant")
            .expect("assistant message must be present");
        assert!(
            assistant_msg.get("tool_calls").is_none(),
            "assistant message without tool calls must omit tool_calls field: {assistant_msg:?}"
        );
    }

    /// Regression: assistant messages WITH tool calls must still include
    /// the `tool_calls` array (normal multi-turn tool-use flow).
    #[test]
    fn assistant_message_with_tool_calls_includes_tool_calls_field() {
        use crate::types::{InputContentBlock, InputMessage};

        let request = MessageRequest {
            model: "gpt-4o".to_string(),
            max_tokens: 100,
            messages: vec![InputMessage {
                role: "assistant".to_string(),
                content: vec![InputContentBlock::ToolUse {
                    id: "call_1".to_string(),
                    name: "read_file".to_string(),
                    input: serde_json::json!({"path": "/tmp/test"}),
                }],
            }],
            stream: false,
            ..Default::default()
        };
        let payload = build_chat_completion_request(&request, OpenAiCompatConfig::openai());
        let messages = payload["messages"].as_array().unwrap();
        let assistant_msg = messages
            .iter()
            .find(|m| m["role"] == "assistant")
            .expect("assistant message must be present");
        let tool_calls = assistant_msg
            .get("tool_calls")
            .expect("assistant message with tool calls must include tool_calls field");
        assert!(tool_calls.is_array());
        assert_eq!(tool_calls.as_array().unwrap().len(), 1);
    }

    /// Orphaned tool messages (no preceding assistant `tool_calls`) must be
    /// dropped by the request-builder sanitizer. Regression for the second
    /// layer of the tool-pairing invariant fix (gaebal-gajae 2026-04-10).
    #[test]
    fn sanitize_drops_orphaned_tool_messages() {
        use super::sanitize_tool_message_pairing;

        // Valid pair: assistant with tool_calls → tool result
        let valid = vec![
            json!({"role": "assistant", "content": null, "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "search", "arguments": "{}"}}]}),
            json!({"role": "tool", "tool_call_id": "call_1", "content": "result"}),
        ];
        let out = sanitize_tool_message_pairing(valid);
        assert_eq!(out.len(), 2, "valid pair must be preserved");

        // Orphaned tool message: no preceding assistant tool_calls
        let orphaned = vec![
            json!({"role": "assistant", "content": "hi"}),
            json!({"role": "tool", "tool_call_id": "call_2", "content": "orphaned"}),
        ];
        let out = sanitize_tool_message_pairing(orphaned);
        assert_eq!(out.len(), 1, "orphaned tool message must be dropped");
        assert_eq!(out[0]["role"], json!("assistant"));

        // Mismatched tool_call_id
        let mismatched = vec![
            json!({"role": "assistant", "content": null, "tool_calls": [{"id": "call_3", "type": "function", "function": {"name": "f", "arguments": "{}"}}]}),
            json!({"role": "tool", "tool_call_id": "call_WRONG", "content": "bad"}),
        ];
        let out = sanitize_tool_message_pairing(mismatched);
        assert_eq!(out.len(), 1, "tool message with wrong id must be dropped");

        // Two tool results both valid (same preceding assistant)
        let two_results = vec![
            json!({"role": "assistant", "content": null, "tool_calls": [
                {"id": "call_a", "type": "function", "function": {"name": "fa", "arguments": "{}"}},
                {"id": "call_b", "type": "function", "function": {"name": "fb", "arguments": "{}"}}
            ]}),
            json!({"role": "tool", "tool_call_id": "call_a", "content": "ra"}),
            json!({"role": "tool", "tool_call_id": "call_b", "content": "rb"}),
        ];
        let out = sanitize_tool_message_pairing(two_results);
        assert_eq!(out.len(), 3, "both valid tool results must be preserved");
    }

    #[test]
    fn non_gpt5_uses_max_tokens() {
        // Older OpenAI models expect `max_tokens`; verify gpt-4o is unaffected.
        let request = MessageRequest {
            model: "gpt-4o".to_string(),
            max_tokens: 512,
            messages: vec![],
            stream: false,
            ..Default::default()
        };
        let payload = build_chat_completion_request(&request, OpenAiCompatConfig::openai());
        assert_eq!(payload["max_tokens"], json!(512));
        assert!(
            payload.get("max_completion_tokens").is_none(),
            "gpt-4o must not emit max_completion_tokens"
        );
    }

    // ============================================================================
    // US-009: kimi model compatibility tests
    // ============================================================================

    #[test]
    fn model_rejects_is_error_field_detects_kimi_models() {
        // kimi models (various formats) should be detected
        assert!(super::model_rejects_is_error_field("kimi-k2.5"));
        assert!(super::model_rejects_is_error_field("kimi-k1.5"));
        assert!(super::model_rejects_is_error_field("kimi-moonshot"));
        assert!(super::model_rejects_is_error_field("KIMI-K2.5")); // case insensitive
        assert!(super::model_rejects_is_error_field("dashscope/kimi-k2.5")); // with prefix
        assert!(super::model_rejects_is_error_field("moonshot/kimi-k2.5")); // different prefix

        // Non-kimi models should NOT be detected
        assert!(!super::model_rejects_is_error_field("gpt-4o"));
        assert!(!super::model_rejects_is_error_field("gpt-4"));
        assert!(!super::model_rejects_is_error_field("claude-sonnet-4-6"));
        assert!(!super::model_rejects_is_error_field("grok-3"));
        assert!(!super::model_rejects_is_error_field("grok-3-mini"));
        assert!(!super::model_rejects_is_error_field("xai/grok-3"));
        assert!(!super::model_rejects_is_error_field("qwen/qwen-plus"));
        assert!(!super::model_rejects_is_error_field("o1-mini"));
    }

    #[test]
    fn translate_message_includes_is_error_for_non_kimi_models() {
        use crate::types::{InputContentBlock, InputMessage, ToolResultContentBlock};

        // Test with gpt-4o (should include is_error)
        let message = InputMessage {
            role: "user".to_string(),
            content: vec![InputContentBlock::ToolResult {
                tool_use_id: "call_1".to_string(),
                content: vec![ToolResultContentBlock::Text {
                    text: "Error occurred".to_string(),
                }],
                is_error: true,
            }],
        };

        let translated = super::translate_message(&message, "gpt-4o");
        assert_eq!(translated.len(), 1);
        let tool_msg = &translated[0];
        assert_eq!(tool_msg["role"], json!("tool"));
        assert_eq!(tool_msg["tool_call_id"], json!("call_1"));
        assert_eq!(tool_msg["content"], json!("Error occurred"));
        assert!(
            tool_msg.get("is_error").is_some(),
            "gpt-4o should include is_error field"
        );
        assert_eq!(tool_msg["is_error"], json!(true));

        // Test with grok-3 (should include is_error)
        let message2 = InputMessage {
            role: "user".to_string(),
            content: vec![InputContentBlock::ToolResult {
                tool_use_id: "call_2".to_string(),
                content: vec![ToolResultContentBlock::Text {
                    text: "Success".to_string(),
                }],
                is_error: false,
            }],
        };

        let translated2 = super::translate_message(&message2, "grok-3");
        assert!(
            translated2[0].get("is_error").is_some(),
            "grok-3 should include is_error field"
        );
        assert_eq!(translated2[0]["is_error"], json!(false));

        // Test with claude model (should include is_error)
        let translated3 = super::translate_message(&message, "claude-sonnet-4-6");
        assert!(
            translated3[0].get("is_error").is_some(),
            "claude should include is_error field"
        );
    }

    #[test]
    fn translate_message_excludes_is_error_for_kimi_models() {
        use crate::types::{InputContentBlock, InputMessage, ToolResultContentBlock};

        // Test with kimi-k2.5 (should EXCLUDE is_error)
        let message = InputMessage {
            role: "user".to_string(),
            content: vec![InputContentBlock::ToolResult {
                tool_use_id: "call_1".to_string(),
                content: vec![ToolResultContentBlock::Text {
                    text: "Error occurred".to_string(),
                }],
                is_error: true,
            }],
        };

        let translated = super::translate_message(&message, "kimi-k2.5");
        assert_eq!(translated.len(), 1);
        let tool_msg = &translated[0];
        assert_eq!(tool_msg["role"], json!("tool"));
        assert_eq!(tool_msg["tool_call_id"], json!("call_1"));
        assert_eq!(tool_msg["content"], json!("Error occurred"));
        assert!(
            tool_msg.get("is_error").is_none(),
            "kimi-k2.5 must NOT include is_error field (would cause 400 Bad Request)"
        );

        // Test with kimi-k1.5
        let translated2 = super::translate_message(&message, "kimi-k1.5");
        assert!(
            translated2[0].get("is_error").is_none(),
            "kimi-k1.5 must NOT include is_error field"
        );

        // Test with dashscope/kimi-k2.5 (with provider prefix)
        let translated3 = super::translate_message(&message, "dashscope/kimi-k2.5");
        assert!(
            translated3[0].get("is_error").is_none(),
            "dashscope/kimi-k2.5 must NOT include is_error field"
        );
    }

    #[test]
    fn build_chat_completion_request_kimi_vs_non_kimi_tool_results() {
        use crate::types::{InputContentBlock, InputMessage, ToolResultContentBlock};

        // Helper to create a request with a tool result
        let make_request = |model: &str| MessageRequest {
            model: model.to_string(),
            max_tokens: 100,
            messages: vec![
                InputMessage {
                    role: "assistant".to_string(),
                    content: vec![InputContentBlock::ToolUse {
                        id: "call_1".to_string(),
                        name: "read_file".to_string(),
                        input: serde_json::json!({"path": "/tmp/test"}),
                    }],
                },
                InputMessage {
                    role: "user".to_string(),
                    content: vec![InputContentBlock::ToolResult {
                        tool_use_id: "call_1".to_string(),
                        content: vec![ToolResultContentBlock::Text {
                            text: "file contents".to_string(),
                        }],
                        is_error: false,
                    }],
                },
            ],
            stream: false,
            ..Default::default()
        };

        // Non-kimi model: should have is_error field
        let request_gpt = make_request("gpt-4o");
        let payload_gpt = build_chat_completion_request(&request_gpt, OpenAiCompatConfig::openai());
        let messages_gpt = payload_gpt["messages"].as_array().unwrap();
        let tool_msg_gpt = messages_gpt.iter().find(|m| m["role"] == "tool").unwrap();
        assert!(
            tool_msg_gpt.get("is_error").is_some(),
            "gpt-4o request should include is_error in tool result"
        );

        // kimi model: should NOT have is_error field
        let request_kimi = make_request("kimi-k2.5");
        let payload_kimi =
            build_chat_completion_request(&request_kimi, OpenAiCompatConfig::dashscope());
        let messages_kimi = payload_kimi["messages"].as_array().unwrap();
        let tool_msg_kimi = messages_kimi.iter().find(|m| m["role"] == "tool").unwrap();
        assert!(
            tool_msg_kimi.get("is_error").is_none(),
            "kimi-k2.5 request must NOT include is_error in tool result (would cause 400)"
        );

        // Verify both have the essential fields
        assert_eq!(tool_msg_gpt["tool_call_id"], json!("call_1"));
        assert_eq!(tool_msg_kimi["tool_call_id"], json!("call_1"));
        assert_eq!(tool_msg_gpt["content"], json!("file contents"));
        assert_eq!(tool_msg_kimi["content"], json!("file contents"));
    }

    // ============================================================================
    // US-021: Request body size pre-flight check tests
    // ============================================================================

    #[test]
    fn estimate_request_body_size_returns_reasonable_estimate() {
        let request = MessageRequest {
            model: "gpt-4o".to_string(),
            max_tokens: 100,
            messages: vec![InputMessage::user_text("Hello world".to_string())],
            stream: false,
            ..Default::default()
        };

        let size = super::estimate_request_body_size(&request, OpenAiCompatConfig::openai());
        // Should be non-zero and reasonable for a small request
        assert!(size > 0, "estimated size should be positive");
        assert!(size < 10_000, "small request should be under 10KB");
    }

    #[test]
    fn check_request_body_size_passes_for_small_requests() {
        let request = MessageRequest {
            model: "gpt-4o".to_string(),
            max_tokens: 100,
            messages: vec![InputMessage::user_text("Hello".to_string())],
            stream: false,
            ..Default::default()
        };

        // Should pass for all providers with a small request
        assert!(super::check_request_body_size(&request, OpenAiCompatConfig::openai()).is_ok());
        assert!(super::check_request_body_size(&request, OpenAiCompatConfig::xai()).is_ok());
        assert!(super::check_request_body_size(&request, OpenAiCompatConfig::dashscope()).is_ok());
    }

    #[test]
    fn check_request_body_size_fails_for_dashscope_when_exceeds_6mb() {
        // Create a request that exceeds DashScope's 6MB limit
        let large_content = "x".repeat(7_000_000); // 7MB of content
        let request = MessageRequest {
            model: "qwen-plus".to_string(),
            max_tokens: 100,
            messages: vec![InputMessage::user_text(large_content)],
            stream: false,
            ..Default::default()
        };

        let result = super::check_request_body_size(&request, OpenAiCompatConfig::dashscope());
        assert!(result.is_err(), "should fail for 7MB request to DashScope");

        let err = result.unwrap_err();
        match err {
            crate::error::ApiError::RequestBodySizeExceeded {
                estimated_bytes,
                max_bytes,
                provider,
            } => {
                assert_eq!(provider, "DashScope");
                assert_eq!(max_bytes, 6_291_456); // 6MB limit
                assert!(estimated_bytes > max_bytes);
            }
            _ => panic!("expected RequestBodySizeExceeded error, got {err:?}"),
        }
    }

    #[test]
    fn check_request_body_size_allows_large_requests_for_openai() {
        // Create a request that exceeds DashScope's limit but is under OpenAI's 100MB limit
        let large_content = "x".repeat(10_000_000); // 10MB of content
        let request = MessageRequest {
            model: "gpt-4o".to_string(),
            max_tokens: 100,
            messages: vec![InputMessage::user_text(large_content)],
            stream: false,
            ..Default::default()
        };

        // Should pass for OpenAI (100MB limit)
        assert!(
            super::check_request_body_size(&request, OpenAiCompatConfig::openai()).is_ok(),
            "10MB request should pass for OpenAI's 100MB limit"
        );

        // Should fail for DashScope (6MB limit)
        assert!(
            super::check_request_body_size(&request, OpenAiCompatConfig::dashscope()).is_err(),
            "10MB request should fail for DashScope's 6MB limit"
        );
    }

    #[test]
    fn provider_specific_size_limits_are_correct() {
        assert_eq!(
            OpenAiCompatConfig::dashscope().max_request_body_bytes,
            6_291_456
        ); // 6MB
        assert_eq!(
            OpenAiCompatConfig::openai().max_request_body_bytes,
            104_857_600
        ); // 100MB
        assert_eq!(
            OpenAiCompatConfig::deepseek().max_request_body_bytes,
            104_857_600
        );
        assert_eq!(
            OpenAiCompatConfig::minimax().max_request_body_bytes,
            104_857_600
        );
        assert_eq!(OpenAiCompatConfig::xai().max_request_body_bytes, 52_428_800);
        // 50MB
    }

    #[test]
    fn strip_routing_prefix_strips_kimi_provider_prefix() {
        // US-023: kimi prefix should be stripped for wire format
        assert_eq!(super::strip_routing_prefix("kimi/kimi-k2.5"), "kimi-k2.5");
        assert_eq!(super::strip_routing_prefix("kimi-k2.5"), "kimi-k2.5"); // no prefix, unchanged
        assert_eq!(super::strip_routing_prefix("kimi/kimi-k1.5"), "kimi-k1.5");
        assert_eq!(
            super::strip_routing_prefix("deepseek/deepseek-reasoner"),
            "deepseek-reasoner"
        );
        assert_eq!(
            super::strip_routing_prefix("minimax/MiniMax-M2.7"),
            "MiniMax-M2.7"
        );
        assert_eq!(
            super::strip_routing_prefix("moonshot/kimi-k2-0905"),
            "kimi-k2-0905"
        );
        assert_eq!(super::strip_routing_prefix("responses/gpt-5.5"), "gpt-5.5");
        assert_eq!(
            super::strip_routing_prefix("openai-responses/gpt-5.5"),
            "gpt-5.5"
        );
    }
}
