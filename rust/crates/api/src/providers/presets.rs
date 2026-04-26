use super::{anthropic, openai_compat, ProviderKind, ProviderMetadata};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProviderApiFormat {
    Anthropic,
    OpenAiChat,
    OpenAiResponses,
}

impl ProviderApiFormat {
    #[must_use]
    pub const fn endpoint_path(self) -> &'static str {
        match self {
            Self::Anthropic => "/v1/messages",
            Self::OpenAiChat => "/v1/chat/completions",
            Self::OpenAiResponses => "/v1/responses",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelAlias {
    pub alias: &'static str,
    pub model: &'static str,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProviderPreset {
    pub id: &'static str,
    pub display_name: &'static str,
    pub provider: ProviderKind,
    pub api_format: ProviderApiFormat,
    pub auth_env: &'static str,
    pub base_url_env: &'static str,
    pub default_base_url: &'static str,
    pub default_model: Option<&'static str>,
    pub model_aliases: &'static [ModelAlias],
    pub model_prefixes: &'static [&'static str],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProviderProfile {
    pub id: &'static str,
    pub display_name: &'static str,
    pub provider: ProviderKind,
    pub api_format: ProviderApiFormat,
    pub auth_env: &'static str,
    pub base_url_env: &'static str,
    pub base_url: &'static str,
    pub default_model: Option<&'static str>,
}

impl ProviderPreset {
    #[must_use]
    pub const fn metadata(self) -> ProviderMetadata {
        ProviderMetadata {
            provider: self.provider,
            auth_env: self.auth_env,
            base_url_env: self.base_url_env,
            default_base_url: self.default_base_url,
        }
    }

    #[must_use]
    pub const fn profile(self) -> ProviderProfile {
        ProviderProfile {
            id: self.id,
            display_name: self.display_name,
            provider: self.provider,
            api_format: self.api_format,
            auth_env: self.auth_env,
            base_url_env: self.base_url_env,
            base_url: self.default_base_url,
            default_model: self.default_model,
        }
    }

    #[must_use]
    pub fn resolves_alias(self, model: &str) -> Option<&'static str> {
        let lower = model.trim().to_ascii_lowercase();
        self.model_aliases
            .iter()
            .find_map(|entry| (entry.alias == lower).then_some(entry.model))
    }

    #[must_use]
    pub fn matches_model(self, model: &str) -> bool {
        let lower = model.trim().to_ascii_lowercase();
        self.model_aliases
            .iter()
            .any(|entry| entry.alias == lower || entry.model == lower)
            || self
                .model_prefixes
                .iter()
                .any(|prefix| lower.starts_with(prefix))
    }

    #[must_use]
    pub fn openai_compat_config(self) -> Option<openai_compat::OpenAiCompatConfig> {
        match self.id {
            "openai" => Some(openai_compat::OpenAiCompatConfig::openai()),
            "xai" => Some(openai_compat::OpenAiCompatConfig::xai()),
            "dashscope" => Some(openai_compat::OpenAiCompatConfig::dashscope()),
            "deepseek" => Some(openai_compat::OpenAiCompatConfig::deepseek()),
            "minimax" => Some(openai_compat::OpenAiCompatConfig::minimax()),
            "moonshot" => Some(openai_compat::OpenAiCompatConfig::moonshot()),
            "custom-openai-responses" => {
                Some(openai_compat::OpenAiCompatConfig::openai_responses())
            }
            _ => None,
        }
    }
}

const ANTHROPIC_ALIASES: &[ModelAlias] = &[
    ModelAlias {
        alias: "opus",
        model: "claude-opus-4-6",
    },
    ModelAlias {
        alias: "sonnet",
        model: "claude-sonnet-4-6",
    },
    ModelAlias {
        alias: "haiku",
        model: "claude-haiku-4-5-20251213",
    },
];

const XAI_ALIASES: &[ModelAlias] = &[
    ModelAlias {
        alias: "grok",
        model: "grok-3",
    },
    ModelAlias {
        alias: "grok-mini",
        model: "grok-3-mini",
    },
    ModelAlias {
        alias: "grok-3-mini",
        model: "grok-3-mini",
    },
    ModelAlias {
        alias: "grok-2",
        model: "grok-2",
    },
];

const DASHSCOPE_ALIASES: &[ModelAlias] = &[ModelAlias {
    alias: "kimi",
    model: "kimi-k2.5",
}];

pub const BUILTIN_PROVIDER_PRESETS: &[ProviderPreset] = &[
    ProviderPreset {
        id: "anthropic",
        display_name: "Anthropic",
        provider: ProviderKind::Anthropic,
        api_format: ProviderApiFormat::Anthropic,
        auth_env: "ANTHROPIC_API_KEY",
        base_url_env: "ANTHROPIC_BASE_URL",
        default_base_url: anthropic::DEFAULT_BASE_URL,
        default_model: Some("claude-sonnet-4-6"),
        model_aliases: ANTHROPIC_ALIASES,
        model_prefixes: &["claude"],
    },
    ProviderPreset {
        id: "openai",
        display_name: "OpenAI-compatible",
        provider: ProviderKind::OpenAi,
        api_format: ProviderApiFormat::OpenAiChat,
        auth_env: "OPENAI_API_KEY",
        base_url_env: "OPENAI_BASE_URL",
        default_base_url: openai_compat::DEFAULT_OPENAI_BASE_URL,
        default_model: None,
        model_aliases: &[],
        model_prefixes: &["openai/", "gpt-", "o1", "o3", "o4"],
    },
    ProviderPreset {
        id: "xai",
        display_name: "xAI",
        provider: ProviderKind::Xai,
        api_format: ProviderApiFormat::OpenAiChat,
        auth_env: "XAI_API_KEY",
        base_url_env: "XAI_BASE_URL",
        default_base_url: openai_compat::DEFAULT_XAI_BASE_URL,
        default_model: Some("grok-3"),
        model_aliases: XAI_ALIASES,
        model_prefixes: &["xai/", "grok"],
    },
    ProviderPreset {
        id: "dashscope",
        display_name: "Alibaba DashScope",
        provider: ProviderKind::OpenAi,
        api_format: ProviderApiFormat::OpenAiChat,
        auth_env: "DASHSCOPE_API_KEY",
        base_url_env: "DASHSCOPE_BASE_URL",
        default_base_url: openai_compat::DEFAULT_DASHSCOPE_BASE_URL,
        default_model: None,
        model_aliases: DASHSCOPE_ALIASES,
        model_prefixes: &["qwen/", "qwen-", "kimi/", "kimi-"],
    },
    ProviderPreset {
        id: "deepseek",
        display_name: "DeepSeek",
        provider: ProviderKind::OpenAi,
        api_format: ProviderApiFormat::OpenAiChat,
        auth_env: "DEEPSEEK_API_KEY",
        base_url_env: "DEEPSEEK_BASE_URL",
        default_base_url: openai_compat::DEFAULT_DEEPSEEK_BASE_URL,
        default_model: None,
        model_aliases: &[],
        model_prefixes: &["deepseek/", "deepseek-"],
    },
    ProviderPreset {
        id: "minimax",
        display_name: "MiniMax",
        provider: ProviderKind::OpenAi,
        api_format: ProviderApiFormat::OpenAiChat,
        auth_env: "MINIMAX_API_KEY",
        base_url_env: "MINIMAX_BASE_URL",
        default_base_url: openai_compat::DEFAULT_MINIMAX_BASE_URL,
        default_model: None,
        model_aliases: &[],
        model_prefixes: &["minimax/", "minimax-"],
    },
    ProviderPreset {
        id: "moonshot",
        display_name: "Moonshot AI",
        provider: ProviderKind::OpenAi,
        api_format: ProviderApiFormat::OpenAiChat,
        auth_env: "MOONSHOT_API_KEY",
        base_url_env: "MOONSHOT_BASE_URL",
        default_base_url: openai_compat::DEFAULT_MOONSHOT_BASE_URL,
        default_model: None,
        model_aliases: &[],
        model_prefixes: &["moonshot/", "moonshot-"],
    },
    ProviderPreset {
        id: "custom-openai-responses",
        display_name: "Custom OpenAI Responses",
        provider: ProviderKind::OpenAi,
        api_format: ProviderApiFormat::OpenAiResponses,
        auth_env: "OPENAI_API_KEY",
        base_url_env: "OPENAI_BASE_URL",
        default_base_url: openai_compat::DEFAULT_OPENAI_BASE_URL,
        default_model: None,
        model_aliases: &[],
        model_prefixes: &["openai-responses/", "responses/"],
    },
];

#[must_use]
pub const fn provider_presets() -> &'static [ProviderPreset] {
    BUILTIN_PROVIDER_PRESETS
}

#[must_use]
pub fn provider_profiles() -> impl ExactSizeIterator<Item = ProviderProfile> {
    BUILTIN_PROVIDER_PRESETS
        .iter()
        .copied()
        .map(ProviderPreset::profile)
}

#[must_use]
pub fn provider_preset(id: &str) -> Option<&'static ProviderPreset> {
    let id = id.trim();
    BUILTIN_PROVIDER_PRESETS
        .iter()
        .find(|preset| preset.id == id)
}

#[must_use]
pub fn provider_profile(id: &str) -> Option<ProviderProfile> {
    provider_preset(id).map(|preset| preset.profile())
}

#[must_use]
pub fn resolve_builtin_model_alias(model: &str) -> Option<&'static str> {
    let trimmed = model.trim();
    BUILTIN_PROVIDER_PRESETS
        .iter()
        .find_map(|preset| preset.resolves_alias(trimmed))
}

#[must_use]
pub fn provider_preset_for_model(model: &str) -> Option<&'static ProviderPreset> {
    let trimmed = model.trim();
    if trimmed.is_empty() {
        return None;
    }

    BUILTIN_PROVIDER_PRESETS
        .iter()
        .find(|preset| preset.resolves_alias(trimmed).is_some())
        .or_else(|| {
            let canonical = resolve_builtin_model_alias(trimmed).unwrap_or(trimmed);
            BUILTIN_PROVIDER_PRESETS
                .iter()
                .find(|preset| preset.matches_model(canonical))
        })
}

#[must_use]
pub fn provider_profile_for_model(model: &str) -> Option<ProviderProfile> {
    provider_preset_for_model(model).map(|preset| preset.profile())
}

#[must_use]
pub fn metadata_for_model(model: &str) -> Option<ProviderMetadata> {
    provider_preset_for_model(model).map(|preset| preset.metadata())
}

#[must_use]
pub fn openai_compat_config_for_model(model: &str) -> Option<openai_compat::OpenAiCompatConfig> {
    provider_preset_for_model(model).and_then(|preset| preset.openai_compat_config())
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};

    use super::*;

    #[test]
    fn exposes_builtin_provider_presets() {
        let ids = provider_presets()
            .iter()
            .map(|preset| preset.id)
            .collect::<Vec<_>>();

        assert_eq!(
            ids,
            vec![
                "anthropic",
                "openai",
                "xai",
                "dashscope",
                "deepseek",
                "minimax",
                "moonshot",
                "custom-openai-responses"
            ]
        );
    }

    #[test]
    fn provider_preset_ids_are_unique() {
        let mut seen = BTreeSet::new();

        for preset in provider_presets() {
            assert!(!preset.id.trim().is_empty(), "preset id must be set");
            assert_eq!(preset.id, preset.id.trim(), "preset id should be trimmed");
            assert!(
                seen.insert(preset.id),
                "duplicate provider preset id: {}",
                preset.id
            );
        }
    }

    #[test]
    fn provider_preset_metadata_is_complete() {
        for preset in provider_presets() {
            assert!(
                !preset.display_name.trim().is_empty(),
                "{} should have a display name",
                preset.id
            );
            assert!(
                !preset.auth_env.trim().is_empty(),
                "{} should declare an auth env var",
                preset.id
            );
            assert!(
                !preset.base_url_env.trim().is_empty(),
                "{} should declare a base URL env var",
                preset.id
            );
            assert!(
                !preset.default_base_url.trim().is_empty(),
                "{} should declare a default base URL",
                preset.id
            );
            assert!(
                preset.default_base_url.starts_with("http"),
                "{} default base URL should be absolute: {}",
                preset.id,
                preset.default_base_url
            );

            match preset.provider {
                ProviderKind::Anthropic => {
                    assert_eq!(preset.api_format, ProviderApiFormat::Anthropic);
                    assert!(
                        preset.openai_compat_config().is_none(),
                        "{} should not expose OpenAI-compatible runtime config",
                        preset.id
                    );
                }
                ProviderKind::OpenAi | ProviderKind::Xai => {
                    assert!(
                        matches!(
                            preset.api_format,
                            ProviderApiFormat::OpenAiChat | ProviderApiFormat::OpenAiResponses
                        ),
                        "{} should use an OpenAI-compatible API format",
                        preset.id
                    );
                    assert!(
                        preset.openai_compat_config().is_some(),
                        "{} should expose OpenAI-compatible runtime config",
                        preset.id
                    );
                }
            }

            if let Some(default_model) = preset.default_model {
                assert!(
                    preset.matches_model(default_model),
                    "{} default model should route back to its preset: {}",
                    preset.id,
                    default_model
                );
            }
        }
    }

    #[test]
    fn provider_profiles_match_builtin_presets_in_order() {
        let profiles = provider_profiles().collect::<Vec<_>>();

        assert_eq!(profiles.len(), provider_presets().len());
        for (profile, preset) in profiles.iter().zip(provider_presets()) {
            assert_eq!(profile.id, preset.id);
            assert_eq!(profile.display_name, preset.display_name);
            assert_eq!(profile.provider, preset.provider);
            assert_eq!(profile.api_format, preset.api_format);
            assert_eq!(profile.auth_env, preset.auth_env);
            assert_eq!(profile.base_url_env, preset.base_url_env);
            assert_eq!(profile.base_url, preset.default_base_url);
            assert_eq!(profile.default_model, preset.default_model);
        }
    }

    #[test]
    fn provider_profile_exposes_configurable_surface() {
        let deepseek = provider_profile("deepseek").expect("deepseek profile");
        assert_eq!(deepseek.id, "deepseek");
        assert_eq!(deepseek.display_name, "DeepSeek");
        assert_eq!(deepseek.provider, ProviderKind::OpenAi);
        assert_eq!(deepseek.api_format, ProviderApiFormat::OpenAiChat);
        assert_eq!(deepseek.auth_env, "DEEPSEEK_API_KEY");
        assert_eq!(deepseek.base_url_env, "DEEPSEEK_BASE_URL");
        assert_eq!(deepseek.base_url, "https://api.deepseek.com");
        assert_eq!(deepseek.default_model, None);

        let responses =
            provider_profile("custom-openai-responses").expect("custom responses profile");
        assert_eq!(responses.api_format, ProviderApiFormat::OpenAiResponses);
        assert_eq!(responses.auth_env, "OPENAI_API_KEY");
        assert_eq!(responses.base_url_env, "OPENAI_BASE_URL");
        assert_eq!(responses.base_url, "https://api.openai.com/v1");
    }

    #[test]
    fn provider_profile_for_model_uses_existing_routing() {
        assert_eq!(
            provider_profile_for_model("grok-mini").map(|profile| profile.id),
            Some("xai")
        );
        assert_eq!(
            provider_profile_for_model("qwen/qwen-max").map(|profile| profile.id),
            Some("dashscope")
        );
        assert_eq!(
            provider_profile_for_model("responses/gpt-5.5").map(|profile| profile.api_format),
            Some(ProviderApiFormat::OpenAiResponses)
        );
        assert_eq!(provider_profile_for_model("unknown-model"), None);
    }

    #[test]
    fn provider_aliases_are_unique_normalized_and_self_routing() {
        let mut aliases = BTreeMap::new();

        for preset in provider_presets() {
            for alias in preset.model_aliases {
                assert!(
                    !alias.alias.trim().is_empty(),
                    "{} contains an empty alias",
                    preset.id
                );
                assert_eq!(
                    alias.alias,
                    alias.alias.trim(),
                    "{} alias should be trimmed: {}",
                    preset.id,
                    alias.alias
                );
                assert_eq!(
                    alias.alias,
                    alias.alias.to_ascii_lowercase(),
                    "{} alias should be lowercase: {}",
                    preset.id,
                    alias.alias
                );
                assert!(
                    !alias.model.trim().is_empty(),
                    "{} alias should point at a model",
                    preset.id
                );

                if let Some(previous_preset) = aliases.insert(alias.alias, preset.id) {
                    panic!(
                        "alias {} is shared by presets {} and {}",
                        alias.alias, previous_preset, preset.id
                    );
                }

                assert_eq!(
                    provider_preset_for_model(alias.alias).map(|matched| matched.id),
                    Some(preset.id),
                    "alias should route to its owning preset"
                );
                assert_eq!(
                    provider_preset_for_model(alias.model).map(|matched| matched.id),
                    Some(preset.id),
                    "alias target should route to its owning preset"
                );
            }
        }
    }

    #[test]
    fn provider_prefixes_are_unique_normalized_and_non_overlapping() {
        let mut prefixes = Vec::new();
        let mut exact_prefixes = BTreeMap::new();

        for preset in provider_presets() {
            for prefix in preset.model_prefixes {
                assert!(
                    !prefix.trim().is_empty(),
                    "{} contains an empty model prefix",
                    preset.id
                );
                assert_eq!(
                    *prefix,
                    prefix.trim(),
                    "{} prefix should be trimmed: {}",
                    preset.id,
                    prefix
                );
                assert_eq!(
                    *prefix,
                    prefix.to_ascii_lowercase(),
                    "{} prefix should be lowercase: {}",
                    preset.id,
                    prefix
                );

                if let Some(previous_preset) = exact_prefixes.insert(*prefix, preset.id) {
                    panic!(
                        "prefix {} is shared by presets {} and {}",
                        prefix, previous_preset, preset.id
                    );
                }
                prefixes.push((preset.id, *prefix));
            }
        }

        for (left_index, (left_preset, left_prefix)) in prefixes.iter().enumerate() {
            for (right_preset, right_prefix) in prefixes.iter().skip(left_index + 1) {
                assert!(
                    !(left_prefix.starts_with(right_prefix)
                        || right_prefix.starts_with(left_prefix)),
                    "prefixes should not overlap: {left_preset}:{left_prefix} vs {right_preset}:{right_prefix}"
                );
            }
        }
    }

    #[test]
    fn api_formats_expose_expected_endpoint_paths() {
        assert_eq!(ProviderApiFormat::Anthropic.endpoint_path(), "/v1/messages");
        assert_eq!(
            ProviderApiFormat::OpenAiChat.endpoint_path(),
            "/v1/chat/completions"
        );
        assert_eq!(
            ProviderApiFormat::OpenAiResponses.endpoint_path(),
            "/v1/responses"
        );
    }

    #[test]
    fn resolves_model_aliases_from_presets() {
        assert_eq!(
            resolve_builtin_model_alias("sonnet"),
            Some("claude-sonnet-4-6")
        );
        assert_eq!(
            resolve_builtin_model_alias("GROK-MINI"),
            Some("grok-3-mini")
        );
        assert_eq!(resolve_builtin_model_alias("kimi"), Some("kimi-k2.5"));
        assert_eq!(resolve_builtin_model_alias("unknown"), None);
    }

    #[test]
    fn maps_models_to_provider_presets() {
        assert_eq!(
            provider_preset_for_model("claude-sonnet-4-6").map(|preset| preset.id),
            Some("anthropic")
        );
        assert_eq!(
            provider_preset_for_model("openai/gpt-5.5").map(|preset| preset.id),
            Some("openai")
        );
        assert_eq!(
            provider_preset_for_model("o3").map(|preset| preset.id),
            Some("openai")
        );
        assert_eq!(
            provider_preset_for_model("grok-mini").map(|preset| preset.id),
            Some("xai")
        );
        assert_eq!(
            provider_preset_for_model("qwen-plus").map(|preset| preset.id),
            Some("dashscope")
        );
        assert_eq!(
            provider_preset_for_model("kimi").map(|preset| preset.id),
            Some("dashscope")
        );
        assert_eq!(
            provider_preset_for_model("deepseek-chat").map(|preset| preset.id),
            Some("deepseek")
        );
        assert_eq!(
            provider_preset_for_model("deepseek-v4-pro").map(|preset| preset.id),
            Some("deepseek")
        );
        assert_eq!(
            provider_preset_for_model("deepseek/deepseek-reasoner").map(|preset| preset.id),
            Some("deepseek")
        );
        assert_eq!(
            provider_preset_for_model("MiniMax-M2.7").map(|preset| preset.id),
            Some("minimax")
        );
        assert_eq!(
            provider_preset_for_model("minimax/MiniMax-M2.7").map(|preset| preset.id),
            Some("minimax")
        );
        assert_eq!(
            provider_preset_for_model("moonshot/kimi-k2-0905").map(|preset| preset.id),
            Some("moonshot")
        );
        assert_eq!(
            provider_preset_for_model("moonshot-v1-8k").map(|preset| preset.id),
            Some("moonshot")
        );
        assert_eq!(
            provider_preset_for_model("responses/gpt-5.5").map(|preset| preset.id),
            Some("custom-openai-responses")
        );
        assert_eq!(
            provider_preset_for_model("openai-responses/gpt-5.5").map(|preset| preset.id),
            Some("custom-openai-responses")
        );
    }

    #[test]
    fn preset_metadata_matches_existing_routing_envs() {
        let dashscope = metadata_for_model("qwen/qwen-max").expect("qwen should route");
        assert_eq!(dashscope.provider, ProviderKind::OpenAi);
        assert_eq!(dashscope.auth_env, "DASHSCOPE_API_KEY");
        assert_eq!(dashscope.base_url_env, "DASHSCOPE_BASE_URL");

        let openai = metadata_for_model("openai/gpt-4.1").expect("openai should route");
        assert_eq!(openai.provider, ProviderKind::OpenAi);
        assert_eq!(openai.auth_env, "OPENAI_API_KEY");
        assert_eq!(openai.base_url_env, "OPENAI_BASE_URL");

        let deepseek = metadata_for_model("deepseek-chat").expect("deepseek should route");
        assert_eq!(deepseek.provider, ProviderKind::OpenAi);
        assert_eq!(deepseek.auth_env, "DEEPSEEK_API_KEY");
        assert_eq!(deepseek.base_url_env, "DEEPSEEK_BASE_URL");

        let minimax = metadata_for_model("MiniMax-M2.7").expect("minimax should route");
        assert_eq!(minimax.provider, ProviderKind::OpenAi);
        assert_eq!(minimax.auth_env, "MINIMAX_API_KEY");
        assert_eq!(minimax.base_url_env, "MINIMAX_BASE_URL");

        let moonshot = metadata_for_model("moonshot/kimi-k2-0905").expect("moonshot should route");
        assert_eq!(moonshot.provider, ProviderKind::OpenAi);
        assert_eq!(moonshot.auth_env, "MOONSHOT_API_KEY");
        assert_eq!(moonshot.base_url_env, "MOONSHOT_BASE_URL");
    }

    #[test]
    fn openai_compat_configs_match_provider_presets() {
        for preset in provider_presets() {
            let config = preset.openai_compat_config();
            match preset.provider {
                ProviderKind::Anthropic => {
                    assert!(
                        config.is_none(),
                        "Anthropic preset should not expose OpenAI-compatible config"
                    );
                }
                ProviderKind::OpenAi | ProviderKind::Xai => {
                    let config = config.unwrap_or_else(|| {
                        panic!("{} preset should expose runtime config", preset.id)
                    });
                    assert_eq!(config.api_key_env, preset.auth_env);
                    assert_eq!(config.base_url_env, preset.base_url_env);
                    assert_eq!(config.default_base_url, preset.default_base_url);
                    assert_eq!(
                        config.force_responses_api,
                        preset.api_format == ProviderApiFormat::OpenAiResponses
                    );
                }
            }
        }
    }

    #[test]
    fn openai_compat_config_for_model_uses_provider_preset() {
        let moonshot = openai_compat_config_for_model("moonshot/kimi-k2-0905")
            .expect("moonshot should expose OpenAI-compatible config");
        assert_eq!(moonshot.api_key_env, "MOONSHOT_API_KEY");
        assert_eq!(moonshot.base_url_env, "MOONSHOT_BASE_URL");
        assert_eq!(moonshot.default_base_url, "https://api.moonshot.cn/v1");

        let responses = openai_compat_config_for_model("responses/gpt-5.5")
            .expect("responses prefix should expose OpenAI Responses config");
        assert_eq!(responses.api_key_env, "OPENAI_API_KEY");
        assert!(
            responses.force_responses_api,
            "responses prefix should force Responses API transport"
        );

        assert!(
            openai_compat_config_for_model("claude-sonnet-4-6").is_none(),
            "Anthropic models should not expose OpenAI-compatible config"
        );
    }
}
