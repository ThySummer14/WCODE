use crate::error::ApiError;
use crate::prompt_cache::{PromptCache, PromptCacheRecord, PromptCacheStats};
use crate::providers::anthropic::{self, AnthropicClient, AuthSource};
use crate::providers::openai_compat::{self, OpenAiCompatClient, OpenAiCompatConfig};
use crate::providers::{self, ProviderKind};
use crate::types::{MessageRequest, MessageResponse, StreamEvent};

#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone)]
pub enum ProviderClient {
    Anthropic(AnthropicClient),
    Xai(OpenAiCompatClient),
    OpenAi(OpenAiCompatClient),
}

impl ProviderClient {
    pub fn from_model(model: &str) -> Result<Self, ApiError> {
        Self::from_model_with_anthropic_auth(model, None)
    }

    pub fn from_model_with_anthropic_auth(
        model: &str,
        anthropic_auth: Option<AuthSource>,
    ) -> Result<Self, ApiError> {
        let resolved_model = providers::resolve_model_alias(model);
        match providers::detect_provider_kind(&resolved_model) {
            ProviderKind::Anthropic => Ok(Self::Anthropic(match anthropic_auth {
                Some(auth) => AnthropicClient::from_auth(auth),
                None => AnthropicClient::from_env()?,
            })),
            ProviderKind::Xai => {
                let config = providers::presets::openai_compat_config_for_model(&resolved_model)
                    .unwrap_or_else(OpenAiCompatConfig::xai);
                Ok(Self::Xai(OpenAiCompatClient::from_env(config)?))
            }
            ProviderKind::OpenAi => {
                let config = openai_compat_config_for_model(&resolved_model);
                Ok(Self::OpenAi(OpenAiCompatClient::from_env(config)?))
            }
        }
    }

    #[must_use]
    pub const fn provider_kind(&self) -> ProviderKind {
        match self {
            Self::Anthropic(_) => ProviderKind::Anthropic,
            Self::Xai(_) => ProviderKind::Xai,
            Self::OpenAi(_) => ProviderKind::OpenAi,
        }
    }

    #[must_use]
    pub fn with_prompt_cache(self, prompt_cache: PromptCache) -> Self {
        match self {
            Self::Anthropic(client) => Self::Anthropic(client.with_prompt_cache(prompt_cache)),
            other => other,
        }
    }

    #[must_use]
    pub fn prompt_cache_stats(&self) -> Option<PromptCacheStats> {
        match self {
            Self::Anthropic(client) => client.prompt_cache_stats(),
            Self::Xai(_) | Self::OpenAi(_) => None,
        }
    }

    #[must_use]
    pub fn take_last_prompt_cache_record(&self) -> Option<PromptCacheRecord> {
        match self {
            Self::Anthropic(client) => client.take_last_prompt_cache_record(),
            Self::Xai(_) | Self::OpenAi(_) => None,
        }
    }

    pub async fn send_message(
        &self,
        request: &MessageRequest,
    ) -> Result<MessageResponse, ApiError> {
        match self {
            Self::Anthropic(client) => client.send_message(request).await,
            Self::Xai(client) | Self::OpenAi(client) => client.send_message(request).await,
        }
    }

    pub async fn stream_message(
        &self,
        request: &MessageRequest,
    ) -> Result<MessageStream, ApiError> {
        match self {
            Self::Anthropic(client) => client
                .stream_message(request)
                .await
                .map(MessageStream::Anthropic),
            Self::Xai(client) | Self::OpenAi(client) => client
                .stream_message(request)
                .await
                .map(MessageStream::OpenAiCompat),
        }
    }
}

#[derive(Debug)]
pub enum MessageStream {
    Anthropic(anthropic::MessageStream),
    OpenAiCompat(openai_compat::MessageStream),
}

impl MessageStream {
    #[must_use]
    pub fn request_id(&self) -> Option<&str> {
        match self {
            Self::Anthropic(stream) => stream.request_id(),
            Self::OpenAiCompat(stream) => stream.request_id(),
        }
    }

    pub async fn next_event(&mut self) -> Result<Option<StreamEvent>, ApiError> {
        match self {
            Self::Anthropic(stream) => stream.next_event().await,
            Self::OpenAiCompat(stream) => stream.next_event().await,
        }
    }
}

pub use anthropic::{
    oauth_token_is_expired, resolve_saved_oauth_token, resolve_startup_auth_source, OAuthTokenSet,
};
#[must_use]
pub fn read_base_url() -> String {
    anthropic::read_base_url()
}

#[must_use]
pub fn read_xai_base_url() -> String {
    openai_compat::read_base_url(OpenAiCompatConfig::xai())
}

fn openai_compat_config_for_model(model: &str) -> OpenAiCompatConfig {
    providers::presets::openai_compat_config_for_model(model)
        .unwrap_or_else(OpenAiCompatConfig::openai)
}

#[cfg(test)]
mod tests {
    use std::sync::{Mutex, OnceLock};

    use super::ProviderClient;
    use crate::providers::{detect_provider_kind, resolve_model_alias, ProviderKind};

    /// Serializes every test in this module that mutates process-wide
    /// environment variables so concurrent test threads cannot observe
    /// each other's partially-applied state.
    fn env_lock() -> std::sync::MutexGuard<'static, ()> {
        static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
        LOCK.get_or_init(|| Mutex::new(()))
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    #[test]
    fn resolves_existing_and_grok_aliases() {
        assert_eq!(resolve_model_alias("opus"), "claude-opus-4-6");
        assert_eq!(resolve_model_alias("grok"), "grok-3");
        assert_eq!(resolve_model_alias("grok-mini"), "grok-3-mini");
    }

    #[test]
    fn provider_detection_prefers_model_family() {
        assert_eq!(detect_provider_kind("grok-3"), ProviderKind::Xai);
        assert_eq!(
            detect_provider_kind("claude-sonnet-4-6"),
            ProviderKind::Anthropic
        );
    }

    #[test]
    fn responses_prefix_uses_openai_responses_config() {
        let config = super::openai_compat_config_for_model("responses/gpt-5.5");

        assert!(
            config.force_responses_api,
            "responses/ prefix should force the OpenAI Responses API transport"
        );
        assert_eq!(config.api_key_env, "OPENAI_API_KEY");
        assert_eq!(config.base_url_env, "OPENAI_BASE_URL");
    }

    /// Snapshot-restore guard for a single environment variable. Mirrors
    /// the pattern used in `providers/mod.rs` tests: captures the original
    /// value on construction, applies the override, and restores on drop so
    /// tests leave the process env untouched even when they panic.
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
    fn dashscope_model_uses_dashscope_config_not_openai() {
        // Regression: qwen-plus was being routed to OpenAiCompatConfig::openai()
        // which reads OPENAI_API_KEY and points at api.openai.com, when it should
        // use OpenAiCompatConfig::dashscope() which reads DASHSCOPE_API_KEY and
        // points at dashscope.aliyuncs.com.
        let _lock = env_lock();
        let _dashscope = EnvVarGuard::set("DASHSCOPE_API_KEY", Some("test-dashscope-key"));
        let _dashscope_base_url = EnvVarGuard::set("DASHSCOPE_BASE_URL", None);
        let _openai = EnvVarGuard::set("OPENAI_API_KEY", None);

        let client = ProviderClient::from_model("qwen-plus");

        // Must succeed (not fail with "missing OPENAI_API_KEY")
        assert!(
            client.is_ok(),
            "qwen-plus with DASHSCOPE_API_KEY set should build successfully, got: {:?}",
            client.err()
        );

        // Verify it's the OpenAi variant pointed at the DashScope base URL.
        match client.unwrap() {
            ProviderClient::OpenAi(openai_client) => {
                assert!(
                    openai_client.base_url().contains("dashscope.aliyuncs.com"),
                    "qwen-plus should route to DashScope base URL (contains 'dashscope.aliyuncs.com'), got: {}",
                    openai_client.base_url()
                );
            }
            other => panic!("Expected ProviderClient::OpenAi for qwen-plus, got: {other:?}"),
        }
    }

    #[test]
    fn deepseek_model_uses_deepseek_config_not_openai() {
        let _lock = env_lock();
        let _deepseek = EnvVarGuard::set("DEEPSEEK_API_KEY", Some("test-deepseek-key"));
        let _deepseek_base_url = EnvVarGuard::set("DEEPSEEK_BASE_URL", None);
        let _openai = EnvVarGuard::set("OPENAI_API_KEY", None);

        let client = ProviderClient::from_model("deepseek-v4-pro");

        assert!(
            client.is_ok(),
            "deepseek-v4-pro with DEEPSEEK_API_KEY set should build successfully, got: {:?}",
            client.err()
        );

        match client.unwrap() {
            ProviderClient::OpenAi(openai_client) => {
                assert_eq!(
                    openai_client.base_url(),
                    "https://api.deepseek.com",
                    "deepseek-v4-pro should route to the DeepSeek base URL"
                );
            }
            other => panic!("Expected ProviderClient::OpenAi for deepseek-v4-pro, got: {other:?}"),
        }
    }

    #[test]
    fn minimax_model_uses_minimax_config_not_openai() {
        let _lock = env_lock();
        let _minimax = EnvVarGuard::set("MINIMAX_API_KEY", Some("test-minimax-key"));
        let _minimax_base_url = EnvVarGuard::set("MINIMAX_BASE_URL", None);
        let _openai = EnvVarGuard::set("OPENAI_API_KEY", None);

        let client = ProviderClient::from_model("MiniMax-M2.7");

        assert!(
            client.is_ok(),
            "MiniMax-M2.7 with MINIMAX_API_KEY set should build successfully, got: {:?}",
            client.err()
        );

        match client.unwrap() {
            ProviderClient::OpenAi(openai_client) => {
                assert_eq!(
                    openai_client.base_url(),
                    "https://api.minimaxi.com/v1",
                    "MiniMax-M2.7 should route to the MiniMax base URL"
                );
            }
            other => panic!("Expected ProviderClient::OpenAi for MiniMax-M2.7, got: {other:?}"),
        }
    }

    #[test]
    fn moonshot_model_uses_moonshot_config_not_openai() {
        let _lock = env_lock();
        let _moonshot = EnvVarGuard::set("MOONSHOT_API_KEY", Some("test-moonshot-key"));
        let _moonshot_base_url = EnvVarGuard::set("MOONSHOT_BASE_URL", None);
        let _openai = EnvVarGuard::set("OPENAI_API_KEY", None);

        let client = ProviderClient::from_model("moonshot/kimi-k2-0905");

        assert!(
            client.is_ok(),
            "moonshot/kimi-k2-0905 with MOONSHOT_API_KEY set should build successfully, got: {:?}",
            client.err()
        );

        match client.unwrap() {
            ProviderClient::OpenAi(openai_client) => {
                assert_eq!(
                    openai_client.base_url(),
                    "https://api.moonshot.cn/v1",
                    "moonshot/kimi-k2-0905 should route to the Moonshot AI base URL"
                );
            }
            other => {
                panic!("Expected ProviderClient::OpenAi for moonshot/kimi-k2-0905, got: {other:?}")
            }
        }
    }
}
