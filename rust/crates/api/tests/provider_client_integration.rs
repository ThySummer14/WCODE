use std::ffi::OsString;
use std::fs;
use std::sync::{Mutex, OnceLock};

use api::{read_xai_base_url, ApiError, AuthSource, ProviderClient, ProviderKind};

#[test]
fn provider_client_routes_grok_aliases_through_xai() {
    let _lock = env_lock();
    let _xai_api_key = EnvVarGuard::set("XAI_API_KEY", Some("xai-test-key"));

    let client = ProviderClient::from_model("grok-mini").expect("grok alias should resolve");

    assert_eq!(client.provider_kind(), ProviderKind::Xai);
}

#[test]
fn provider_client_routes_dashscope_models_through_openai_compat() {
    let _lock = env_lock();
    let _api_key = EnvVarGuard::set("DASHSCOPE_API_KEY", Some("dashscope-test-key"));

    let client = ProviderClient::from_model("qwen-plus").expect("qwen model should resolve");

    assert_eq!(client.provider_kind(), ProviderKind::OpenAi);
}

#[test]
fn provider_client_routes_deepseek_models_through_openai_compat() {
    let _lock = env_lock();
    let _api_key = EnvVarGuard::set("DEEPSEEK_API_KEY", Some("deepseek-test-key"));

    let client =
        ProviderClient::from_model("deepseek-chat").expect("deepseek model should resolve");

    assert_eq!(client.provider_kind(), ProviderKind::OpenAi);
}

#[test]
fn provider_client_routes_minimax_models_through_openai_compat() {
    let _lock = env_lock();
    let _api_key = EnvVarGuard::set("MINIMAX_API_KEY", Some("minimax-test-key"));

    let client = ProviderClient::from_model("MiniMax-M2.7").expect("minimax model should resolve");

    assert_eq!(client.provider_kind(), ProviderKind::OpenAi);
}

#[test]
fn provider_client_routes_moonshot_models_through_openai_compat() {
    let _lock = env_lock();
    let _api_key = EnvVarGuard::set("MOONSHOT_API_KEY", Some("moonshot-test-key"));

    let client =
        ProviderClient::from_model("moonshot/kimi-k2-0905").expect("moonshot model should resolve");

    assert_eq!(client.provider_kind(), ProviderKind::OpenAi);
}

#[test]
fn provider_client_reports_missing_xai_credentials_for_grok_models() {
    let _lock = env_lock();
    let _xai_api_key = EnvVarGuard::set("XAI_API_KEY", None);

    let error = ProviderClient::from_model("grok-3")
        .expect_err("grok requests without XAI_API_KEY should fail fast");

    match error {
        ApiError::MissingCredentials {
            provider, env_vars, ..
        } => {
            assert_eq!(provider, "xAI");
            assert_eq!(env_vars, &["XAI_API_KEY"]);
        }
        other => panic!("expected missing xAI credentials, got {other:?}"),
    }
}

#[test]
fn provider_client_reports_missing_dashscope_credentials_for_qwen_models() {
    let _lock = env_lock();
    let _api_key = EnvVarGuard::set("DASHSCOPE_API_KEY", None);

    let error = ProviderClient::from_model("qwen-plus")
        .expect_err("qwen requests without DASHSCOPE_API_KEY should fail fast");

    match error {
        ApiError::MissingCredentials {
            provider, env_vars, ..
        } => {
            assert_eq!(provider, "DashScope");
            assert_eq!(env_vars, &["DASHSCOPE_API_KEY"]);
        }
        other => panic!("expected missing DashScope credentials, got {other:?}"),
    }
}

#[test]
fn provider_client_reports_missing_deepseek_credentials_for_deepseek_models() {
    let _lock = env_lock();
    let _api_key = EnvVarGuard::set("DEEPSEEK_API_KEY", None);

    let error = ProviderClient::from_model("deepseek-chat")
        .expect_err("deepseek requests without DEEPSEEK_API_KEY should fail fast");

    match error {
        ApiError::MissingCredentials {
            provider, env_vars, ..
        } => {
            assert_eq!(provider, "DeepSeek");
            assert_eq!(env_vars, &["DEEPSEEK_API_KEY"]);
        }
        other => panic!("expected missing DeepSeek credentials, got {other:?}"),
    }
}

#[test]
fn provider_client_reports_missing_minimax_credentials_for_minimax_models() {
    let _lock = env_lock();
    let _api_key = EnvVarGuard::set("MINIMAX_API_KEY", None);

    let error = ProviderClient::from_model("MiniMax-M2.7")
        .expect_err("minimax requests without MINIMAX_API_KEY should fail fast");

    match error {
        ApiError::MissingCredentials {
            provider, env_vars, ..
        } => {
            assert_eq!(provider, "MiniMax");
            assert_eq!(env_vars, &["MINIMAX_API_KEY"]);
        }
        other => panic!("expected missing MiniMax credentials, got {other:?}"),
    }
}

#[test]
fn provider_client_reports_missing_moonshot_credentials_for_moonshot_models() {
    let _lock = env_lock();
    let _api_key = EnvVarGuard::set("MOONSHOT_API_KEY", None);

    let error = ProviderClient::from_model("moonshot/kimi-k2-0905")
        .expect_err("moonshot requests without MOONSHOT_API_KEY should fail fast");

    match error {
        ApiError::MissingCredentials {
            provider, env_vars, ..
        } => {
            assert_eq!(provider, "Moonshot AI");
            assert_eq!(env_vars, &["MOONSHOT_API_KEY"]);
        }
        other => panic!("expected missing Moonshot AI credentials, got {other:?}"),
    }
}

#[test]
fn provider_client_uses_explicit_anthropic_auth_without_env_lookup() {
    let _lock = env_lock();
    let _anthropic_api_key = EnvVarGuard::set("ANTHROPIC_API_KEY", None);
    let _anthropic_auth_token = EnvVarGuard::set("ANTHROPIC_AUTH_TOKEN", None);

    let client = ProviderClient::from_model_with_anthropic_auth(
        "claude-sonnet-4-6",
        Some(AuthSource::ApiKey("anthropic-test-key".to_string())),
    )
    .expect("explicit anthropic auth should avoid env lookup");

    assert_eq!(client.provider_kind(), ProviderKind::Anthropic);
}

#[test]
fn read_xai_base_url_prefers_env_override() {
    let _lock = env_lock();
    let _xai_base_url = EnvVarGuard::set("XAI_BASE_URL", Some("https://example.xai.test/v1"));

    assert_eq!(read_xai_base_url(), "https://example.xai.test/v1");
}

#[test]
fn read_xai_base_url_falls_back_to_dotenv_override() {
    let _lock = env_lock();
    let _cwd = CurrentDirGuard::push(unique_temp_dir("xai-dotenv-base-url"));
    fs::write(
        std::env::current_dir()
            .expect("cwd should exist")
            .join(".env"),
        "XAI_BASE_URL=https://dotenv.xai.test/v1\n",
    )
    .expect("dotenv file should be written");
    let _xai_base_url = EnvVarGuard::set("XAI_BASE_URL", None);

    assert_eq!(read_xai_base_url(), "https://dotenv.xai.test/v1");
}

fn env_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

struct CurrentDirGuard {
    original: std::path::PathBuf,
}

impl CurrentDirGuard {
    fn push(path: std::path::PathBuf) -> Self {
        let original = std::env::current_dir().expect("cwd should exist");
        fs::create_dir_all(&path).expect("temp dir should exist");
        std::env::set_current_dir(&path).expect("cwd should switch");
        Self { original }
    }
}

impl Drop for CurrentDirGuard {
    fn drop(&mut self) {
        std::env::set_current_dir(&self.original).expect("cwd should restore");
    }
}

struct EnvVarGuard {
    key: &'static str,
    original: Option<OsString>,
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
        match &self.original {
            Some(value) => std::env::set_var(self.key, value),
            None => std::env::remove_var(self.key),
        }
    }
}

fn unique_temp_dir(label: &str) -> std::path::PathBuf {
    let millis = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("clock should be after epoch")
        .as_millis();
    std::env::temp_dir().join(format!("claw-api-{label}-{}-{millis}", std::process::id()))
}
