use std::{fmt::Debug, time::Duration};

use crate::cli::{ConnectionArgs, ProviderKind};
use url::Url;

#[derive(custom_debug::Debug)]
pub struct AppConfig {
    pub azure_openai_endpoint: String,
    #[debug(with = redacted)]
    pub azure_openai_api_key: String,
    pub azure_openai_api_version: String,
    pub azure_openai_embedding_deployment: String,
    pub azure_openai_chat_deployment: String,
    pub qdrant_url: Url,
    #[debug(with = redacted)]
    pub qdrant_api_key: Option<String>,
    pub qdrant_collection: String,
    pub embedding_dimensions: u16,
    pub request_timeout: Duration,
    pub max_attempts: u32,
}

fn redacted<T>(_: &T, f: &mut std::fmt::Formatter) -> std::fmt::Result {
    f.write_str("[REDACTED]")
}

impl TryFrom<ConnectionArgs> for AppConfig {
    type Error = ConfigError;

    /// Every Azure setting is required. Commands say what they need with `AppConfig::new`.
    fn try_from(cargs: ConnectionArgs) -> Result<Self, Self::Error> {
        AppConfig::new(cargs, AzureUse::EmbeddingsAndChat)
    }
}

/// What a command asks of Azure OpenAI. It decides which Azure settings have to be set: the
/// offline hash provider needs none, and a command that never writes an answer needs no chat
/// deployment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AzureUse {
    /// No call to Azure: the hash provider makes the vectors and no model writes an answer.
    Nothing,
    /// Embeddings only: `ingest`, and `query --retrieval-only`.
    Embeddings,
    /// Embeddings and a chat model: `query` when it prints an answer, and `doctor`.
    EmbeddingsAndChat,
}

impl AzureUse {
    /// What `ingest` needs: it embeds the passages and never asks the chat model.
    pub fn for_ingest(provider: &ProviderKind) -> AzureUse {
        match provider {
            ProviderKind::Azure => AzureUse::Embeddings,
            ProviderKind::Hash => AzureUse::Nothing,
        }
    }

    /// What `query` needs: it embeds the question and, unless only the passages are printed,
    /// asks the chat model to write an answer. The hash provider has no chat model.
    pub fn for_query(provider: &ProviderKind, retrieval_only: bool) -> AzureUse {
        match (provider, retrieval_only) {
            (ProviderKind::Azure, false) => AzureUse::EmbeddingsAndChat,
            (ProviderKind::Azure, true) => AzureUse::Embeddings,
            (ProviderKind::Hash, false) => AzureUse::Nothing,
            (ProviderKind::Hash, true) => AzureUse::Nothing,
        }
    }

    /// What `doctor` checks: everything the provider can use.
    pub fn for_doctor(provider: &ProviderKind) -> AzureUse {
        match provider {
            ProviderKind::Azure => AzureUse::EmbeddingsAndChat,
            ProviderKind::Hash => AzureUse::Nothing,
        }
    }
}

/// Every problem with `args` for a command that uses Azure like this, all at once. They come
/// in a fixed order: the endpoint, the API key, the embedding deployment and the chat
/// deployment (only the ones `azure` calls for), then the Qdrant URL. A setting that is empty
/// or only spaces counts as missing. The list is empty when the settings are fine.
pub fn problems(args: &ConnectionArgs, azure: AzureUse) -> Vec<ConfigError> {
    let needs_embeddings = matches!(azure, AzureUse::Embeddings | AzureUse::EmbeddingsAndChat);
    let needs_chat = azure == AzureUse::EmbeddingsAndChat;
    let mut errors = vec![];
    if needs_embeddings && is_none_or_empty_or_space(&args.endpoint) {
        errors.push(ConfigError::Missing {
            field: "azure_openai_endpoint",
            env_var: "AZURE_OPENAI_ENDPOINT",
            flag: "endpoint",
        });
    }
    if needs_embeddings && is_none_or_empty_or_space(&args.api_key) {
        errors.push(ConfigError::Missing {
            field: "azure_openai_api_key",
            env_var: "AZURE_OPENAI_API_KEY",
            flag: "api-key",
        });
    }
    if needs_embeddings && is_none_or_empty_or_space(&args.embedding_deployment) {
        errors.push(ConfigError::Missing {
            field: "azure_openai_embedding_deployment",
            env_var: "AZURE_OPENAI_EMBEDDING_DEPLOYMENT",
            flag: "embedding-deployment",
        });
    }
    if needs_chat && is_none_or_empty_or_space(&args.chat_deployment) {
        errors.push(ConfigError::Missing {
            field: "azure_openai_chat_deployment",
            env_var: "AZURE_OPENAI_CHAT_DEPLOYMENT",
            flag: "chat-deployment",
        });
    }
    // The Qdrant URL is needed whatever Azure is used for.
    if let Err(e) = Url::parse(&args.qdrant_url) {
        errors.push(ConfigError::InvalidQdrantUrl(args.qdrant_url.clone(), e));
    }
    errors
}

fn is_none_or_empty_or_space(input: &Option<String>) -> bool {
    input.as_ref().is_none_or(|s| s.trim().is_empty())
}

impl AppConfig {
    /// The settings for a command that uses Azure like this, or the first of its `problems`.
    /// An Azure setting the command does not use may be absent, and is left empty.
    pub fn new(args: ConnectionArgs, azure: AzureUse) -> Result<AppConfig, ConfigError> {
        if let Some(first) = problems(&args, azure).into_iter().next() {
            return Err(first);
        }
        let qdrant_url = Url::parse(&args.qdrant_url)
            .map_err(|e| ConfigError::InvalidQdrantUrl(args.qdrant_url.clone(), e))?;
        Ok(AppConfig {
            azure_openai_endpoint: args.endpoint.unwrap_or_default(),
            azure_openai_api_key: args.api_key.unwrap_or_default(),
            azure_openai_api_version: args.api_version,
            azure_openai_embedding_deployment: args.embedding_deployment.unwrap_or_default(),
            azure_openai_chat_deployment: args.chat_deployment.unwrap_or_default(),
            qdrant_url,
            qdrant_api_key: args.qdrant_api_key,
            qdrant_collection: args.qdrant_collection,
            embedding_dimensions: args.embedding_dimensions,
            request_timeout: Duration::from_secs(args.request_timeout_secs),
            max_attempts: args.max_attempts,
        })
    }
}

#[derive(thiserror::Error, Debug)]
pub enum ConfigError {
    #[error(
        "missing {field}: set the {env_var} environment variable, add it to .env or pass --{flag}"
    )]
    Missing {
        field: &'static str,
        env_var: &'static str,
        flag: &'static str,
    },
    #[error("invalid Qdrant URL {0:?}")]
    InvalidQdrantUrl(String, #[source] url::ParseError),
    #[error("ConfigError occurred: {0}")]
    Other(String),
}

/*
 * TEST SUITE
 */

#[cfg(test)]
mod tests {
    use crate::cli::ProviderKind::{self, Hash};
    use rstest::rstest;

    use super::*;

    fn valid_connection_args() -> ConnectionArgs {
        ConnectionArgs {
            endpoint: Some("https://my-resource.openai.azure.com".to_string()),
            api_key: Some("secret-key".to_string()),
            api_version: "2024-08-01-preview".to_string(),
            embedding_deployment: Some("embeddings-prod".to_string()),
            chat_deployment: Some("chat-prod".to_string()),
            qdrant_url: "http://localhost:6334".to_string(),
            qdrant_api_key: None,
            qdrant_collection: "machinery_docs".to_string(),
            embedding_dimensions: 1536,
            provider_kind: Hash,
            request_timeout_secs: 120,
            max_attempts: 5,
        }
    }

    #[test]
    fn valid_args_produce_ok_config() {
        let config = AppConfig::try_from(valid_connection_args()).expect("should build config");

        assert_eq!(
            config.azure_openai_endpoint,
            "https://my-resource.openai.azure.com"
        );
        assert_eq!(config.azure_openai_api_key, "secret-key");
        assert_eq!(config.azure_openai_api_version, "2024-08-01-preview");
        assert_eq!(config.azure_openai_embedding_deployment, "embeddings-prod");
        assert_eq!(config.azure_openai_chat_deployment, "chat-prod");
        assert_eq!(
            config.qdrant_url,
            Url::parse("http://localhost:6334").unwrap()
        );
        assert_eq!(config.qdrant_api_key, None);
        assert_eq!(config.qdrant_collection, "machinery_docs");
        assert_eq!(config.embedding_dimensions, 1536);
        assert_eq!(config.request_timeout, Duration::from_secs(120));
        assert_eq!(config.max_attempts, 5);
    }

    #[test]
    fn the_request_timeout_and_attempts_reach_the_config() {
        let args = ConnectionArgs {
            request_timeout_secs: 30,
            max_attempts: 3,
            ..valid_connection_args()
        };

        let config = AppConfig::try_from(args).expect("should build config");

        assert_eq!(config.request_timeout, Duration::from_secs(30));
        assert_eq!(config.max_attempts, 3);
    }

    #[test]
    fn qdrant_api_key_is_optional() {
        let args = ConnectionArgs {
            qdrant_api_key: Some("qdrant-secret".to_string()),
            ..valid_connection_args()
        };

        let config = AppConfig::try_from(args).expect("should build config");
        assert_eq!(config.qdrant_api_key, Some("qdrant-secret".to_string()));
    }

    #[test]
    fn missing_endpoint_reports_actionable_error() {
        let args = ConnectionArgs {
            endpoint: None,
            ..valid_connection_args()
        };

        let err = AppConfig::try_from(args).expect_err("should fail without endpoint");

        assert!(matches!(
            err,
            ConfigError::Missing {
                field: "azure_openai_endpoint",
                env_var: "AZURE_OPENAI_ENDPOINT",
                flag: "endpoint",
            }
        ));
        assert_eq!(
            err.to_string(),
            "missing azure_openai_endpoint: set the AZURE_OPENAI_ENDPOINT environment variable, add it to .env or pass --endpoint"
        );
    }

    #[test]
    fn missing_api_key_reports_actionable_error() {
        let args = ConnectionArgs {
            api_key: None,
            ..valid_connection_args()
        };

        let err = AppConfig::try_from(args).expect_err("should fail without api key");

        assert!(matches!(
            err,
            ConfigError::Missing {
                field: "azure_openai_api_key",
                env_var: "AZURE_OPENAI_API_KEY",
                flag: "api-key",
            }
        ));
    }

    #[test]
    fn missing_embedding_deployment_reports_actionable_error() {
        let args = ConnectionArgs {
            embedding_deployment: None,
            ..valid_connection_args()
        };

        let err = AppConfig::try_from(args).expect_err("should fail without embedding deployment");

        assert!(matches!(
            err,
            ConfigError::Missing {
                field: "azure_openai_embedding_deployment",
                env_var: "AZURE_OPENAI_EMBEDDING_DEPLOYMENT",
                flag: "embedding-deployment",
            }
        ));
    }

    #[test]
    fn missing_chat_deployment_reports_actionable_error() {
        let args = ConnectionArgs {
            chat_deployment: None,
            ..valid_connection_args()
        };

        let err = AppConfig::try_from(args).expect_err("should fail without chat deployment");

        assert!(matches!(
            err,
            ConfigError::Missing {
                field: "azure_openai_chat_deployment",
                env_var: "AZURE_OPENAI_CHAT_DEPLOYMENT",
                flag: "chat-deployment",
            }
        ));
    }

    #[test]
    fn invalid_qdrant_url_is_rejected() {
        let args = ConnectionArgs {
            qdrant_url: "not a url".to_string(),
            ..valid_connection_args()
        };

        let err = AppConfig::try_from(args).expect_err("should fail on malformed qdrant url");

        match err {
            ConfigError::InvalidQdrantUrl(raw, _source) => assert_eq!(raw, "not a url"),
            other => panic!("expected InvalidQdrantUrl, got {other:?}"),
        }
    }

    #[test]
    fn debug_output_never_contains_either_api_key() {
        let args = ConnectionArgs {
            qdrant_api_key: Some("qdrant-secret".to_string()),
            ..valid_connection_args()
        };
        let config = AppConfig::try_from(args).unwrap();

        for rendered in [format!("{config:?}"), format!("{config:#?}")] {
            assert!(
                !rendered.contains("secret-key"),
                "azure api key leaked: {rendered}"
            );
            assert!(
                !rendered.contains("qdrant-secret"),
                "qdrant api key leaked: {rendered}"
            );
            assert!(rendered.contains("[REDACTED]"));
        }
    }

    #[test]
    fn debug_output_still_shows_the_non_secret_settings() {
        let config = AppConfig::try_from(valid_connection_args()).unwrap();
        let rendered = format!("{config:?}");

        assert!(rendered.contains("https://my-resource.openai.azure.com"));
        assert!(rendered.contains("embeddings-prod"));
        assert!(rendered.contains("machinery_docs"));
        assert!(rendered.contains("1536"));
    }

    // ---- which Azure settings a command needs ----

    // The valid settings with none of the Azure ones.
    fn no_azure_settings() -> ConnectionArgs {
        ConnectionArgs {
            endpoint: None,
            api_key: None,
            embedding_deployment: None,
            chat_deployment: None,
            ..valid_connection_args()
        }
    }

    // The valid settings without one Azure setting, named by its flag.
    fn without(flag: &str) -> ConnectionArgs {
        let mut args = valid_connection_args();
        match flag {
            "endpoint" => args.endpoint = None,
            "api-key" => args.api_key = None,
            "embedding-deployment" => args.embedding_deployment = None,
            "chat-deployment" => args.chat_deployment = None,
            other => panic!("not an Azure setting: {other}"),
        }
        args
    }

    // What each problem is about, in the order they were found.
    fn about(found: &[ConfigError]) -> Vec<&'static str> {
        found
            .iter()
            .map(|problem| match problem {
                ConfigError::Missing { field, .. } => *field,
                ConfigError::InvalidQdrantUrl(..) => "qdrant_url",
                ConfigError::Other(_) => "other",
            })
            .collect()
    }

    // The valid settings with some Azure settings left out (bit 1 = endpoint, 2 = key,
    // 4 = embedding deployment, 8 = chat deployment) and, perhaps, a Qdrant URL that is no URL.
    // Built again for every call, because ConnectionArgs cannot be cloned.
    fn args_missing(left_out: u8, bad_url: bool) -> ConnectionArgs {
        let mut args = valid_connection_args();
        if left_out & 1 != 0 {
            args.endpoint = None;
        }
        if left_out & 2 != 0 {
            args.api_key = None;
        }
        if left_out & 4 != 0 {
            args.embedding_deployment = None;
        }
        if left_out & 8 != 0 {
            args.chat_deployment = None;
        }
        if bad_url {
            args.qdrant_url = "not a url".to_string();
        }
        args
    }

    #[rstest]
    #[case::azure(ProviderKind::Azure, AzureUse::Embeddings)]
    #[case::hash(ProviderKind::Hash, AzureUse::Nothing)]
    fn ingest_needs_azure_for_the_embeddings_only(
        #[case] provider: ProviderKind,
        #[case] expected: AzureUse,
    ) {
        assert_eq!(AzureUse::for_ingest(&provider), expected);
    }

    #[rstest]
    #[case::azure_answer(ProviderKind::Azure, false, AzureUse::EmbeddingsAndChat)]
    #[case::azure_passages_only(ProviderKind::Azure, true, AzureUse::Embeddings)]
    #[case::hash_answer(ProviderKind::Hash, false, AzureUse::Nothing)]
    #[case::hash_passages_only(ProviderKind::Hash, true, AzureUse::Nothing)]
    fn query_needs_the_chat_model_only_to_write_an_answer(
        #[case] provider: ProviderKind,
        #[case] retrieval_only: bool,
        #[case] expected: AzureUse,
    ) {
        assert_eq!(AzureUse::for_query(&provider, retrieval_only), expected);
    }

    #[rstest]
    #[case::azure(ProviderKind::Azure, AzureUse::EmbeddingsAndChat)]
    #[case::hash(ProviderKind::Hash, AzureUse::Nothing)]
    fn doctor_checks_everything_the_provider_can_use(
        #[case] provider: ProviderKind,
        #[case] expected: AzureUse,
    ) {
        assert_eq!(AzureUse::for_doctor(&provider), expected);
    }

    #[rstest]
    #[case::nothing(AzureUse::Nothing)]
    #[case::embeddings(AzureUse::Embeddings)]
    #[case::embeddings_and_chat(AzureUse::EmbeddingsAndChat)]
    fn settings_that_are_all_there_are_no_problem(#[case] azure: AzureUse) {
        assert!(problems(&valid_connection_args(), azure).is_empty());
    }

    // The offline provider: no Azure setting at all, and still nothing wrong.
    #[test]
    fn using_nothing_from_azure_needs_no_azure_setting() {
        assert!(problems(&no_azure_settings(), AzureUse::Nothing).is_empty());
    }

    #[test]
    fn embeddings_need_the_endpoint_the_key_and_the_embedding_deployment() {
        let found = problems(&no_azure_settings(), AzureUse::Embeddings);

        assert_eq!(
            about(&found),
            [
                "azure_openai_endpoint",
                "azure_openai_api_key",
                "azure_openai_embedding_deployment"
            ]
        );
    }

    #[test]
    fn the_chat_deployment_may_be_absent_when_only_embeddings_are_used() {
        assert!(problems(&without("chat-deployment"), AzureUse::Embeddings).is_empty());
    }

    #[test]
    fn a_chat_model_needs_the_chat_deployment_as_well() {
        let found = problems(&no_azure_settings(), AzureUse::EmbeddingsAndChat);

        assert_eq!(
            about(&found),
            [
                "azure_openai_endpoint",
                "azure_openai_api_key",
                "azure_openai_embedding_deployment",
                "azure_openai_chat_deployment"
            ]
        );
    }

    // The advice has to name a flag that exists: clap spells them with hyphens.
    #[rstest]
    #[case("endpoint", "azure_openai_endpoint", "AZURE_OPENAI_ENDPOINT")]
    #[case("api-key", "azure_openai_api_key", "AZURE_OPENAI_API_KEY")]
    #[case(
        "embedding-deployment",
        "azure_openai_embedding_deployment",
        "AZURE_OPENAI_EMBEDDING_DEPLOYMENT"
    )]
    #[case(
        "chat-deployment",
        "azure_openai_chat_deployment",
        "AZURE_OPENAI_CHAT_DEPLOYMENT"
    )]
    fn a_missing_setting_names_its_env_var_and_its_flag(
        #[case] flag: &str,
        #[case] field: &str,
        #[case] env_var: &str,
    ) {
        let found = problems(&without(flag), AzureUse::EmbeddingsAndChat);

        assert_eq!(found.len(), 1, "got {found:?}");
        match &found[0] {
            ConfigError::Missing {
                field: found_field,
                env_var: found_env_var,
                flag: found_flag,
            } => {
                assert_eq!(*found_field, field);
                assert_eq!(*found_env_var, env_var);
                assert_eq!(*found_flag, flag);
            }
            other => panic!("expected Missing, got {other:?}"),
        }
    }

    // A .env line like AZURE_OPENAI_API_KEY= (copied and never filled in) sets the
    // variable to nothing. That is not a key.
    #[rstest]
    #[case::empty("")]
    #[case::spaces("   ")]
    #[case::tab_and_newline("\t\n")]
    fn a_blank_setting_counts_as_missing(#[case] blank: &str) {
        let args = ConnectionArgs {
            endpoint: Some(blank.to_string()),
            api_key: Some(blank.to_string()),
            embedding_deployment: Some(blank.to_string()),
            chat_deployment: Some(blank.to_string()),
            ..valid_connection_args()
        };

        let found = problems(&args, AzureUse::EmbeddingsAndChat);

        assert_eq!(
            about(&found),
            [
                "azure_openai_endpoint",
                "azure_openai_api_key",
                "azure_openai_embedding_deployment",
                "azure_openai_chat_deployment"
            ]
        );
    }

    #[test]
    fn a_blank_setting_the_command_does_not_use_is_no_problem() {
        let blank = ConnectionArgs {
            endpoint: Some("  ".to_string()),
            api_key: Some(String::new()),
            embedding_deployment: Some("\t".to_string()),
            chat_deployment: Some(" ".to_string()),
            ..valid_connection_args()
        };
        assert!(problems(&blank, AzureUse::Nothing).is_empty());

        let blank_chat = ConnectionArgs {
            chat_deployment: Some(" ".to_string()),
            ..valid_connection_args()
        };
        assert!(problems(&blank_chat, AzureUse::Embeddings).is_empty());
    }

    #[test]
    fn a_setting_with_text_in_it_is_not_blank() {
        let args = ConnectionArgs {
            api_key: Some(" a key ".to_string()),
            ..valid_connection_args()
        };

        assert!(problems(&args, AzureUse::EmbeddingsAndChat).is_empty());
    }

    // The Qdrant URL is checked whatever Azure is used for, offline mode included.
    #[rstest]
    #[case::nothing(AzureUse::Nothing)]
    #[case::embeddings(AzureUse::Embeddings)]
    #[case::embeddings_and_chat(AzureUse::EmbeddingsAndChat)]
    fn a_malformed_qdrant_url_is_reported_whatever_azure_is_used_for(#[case] azure: AzureUse) {
        let args = ConnectionArgs {
            qdrant_url: "not a url".to_string(),
            ..valid_connection_args()
        };

        let found = problems(&args, azure);

        assert_eq!(found.len(), 1, "got {found:?}");
        match &found[0] {
            ConfigError::InvalidQdrantUrl(raw, _source) => assert_eq!(raw, "not a url"),
            other => panic!("expected InvalidQdrantUrl, got {other:?}"),
        }
    }

    // doctor needs to show everything that is wrong, not only the first thing.
    #[test]
    fn every_problem_is_reported_at_once_with_the_qdrant_url_last() {
        let args = ConnectionArgs {
            qdrant_url: "not a url".to_string(),
            ..no_azure_settings()
        };

        let found = problems(&args, AzureUse::EmbeddingsAndChat);

        assert_eq!(
            about(&found),
            [
                "azure_openai_endpoint",
                "azure_openai_api_key",
                "azure_openai_embedding_deployment",
                "azure_openai_chat_deployment",
                "qdrant_url"
            ]
        );
    }

    #[test]
    fn new_carries_every_setting_into_the_config() {
        let config = AppConfig::new(valid_connection_args(), AzureUse::EmbeddingsAndChat)
            .expect("should build config");

        assert_eq!(
            config.azure_openai_endpoint,
            "https://my-resource.openai.azure.com"
        );
        assert_eq!(config.azure_openai_api_key, "secret-key");
        assert_eq!(config.azure_openai_api_version, "2024-08-01-preview");
        assert_eq!(config.azure_openai_embedding_deployment, "embeddings-prod");
        assert_eq!(config.azure_openai_chat_deployment, "chat-prod");
        assert_eq!(
            config.qdrant_url,
            Url::parse("http://localhost:6334").unwrap()
        );
        assert_eq!(config.qdrant_api_key, None);
        assert_eq!(config.qdrant_collection, "machinery_docs");
        assert_eq!(config.embedding_dimensions, 1536);
        assert_eq!(config.request_timeout, Duration::from_secs(120));
        assert_eq!(config.max_attempts, 5);
    }

    #[test]
    fn new_builds_a_config_for_the_hash_provider_without_any_azure_setting() {
        let args = ConnectionArgs {
            qdrant_collection: "offline_docs".to_string(),
            embedding_dimensions: 8,
            request_timeout_secs: 7,
            max_attempts: 2,
            ..no_azure_settings()
        };

        let config = AppConfig::new(args, AzureUse::Nothing).expect("no Azure setting is needed");

        assert_eq!(
            config.qdrant_url,
            Url::parse("http://localhost:6334").unwrap()
        );
        assert_eq!(config.qdrant_collection, "offline_docs");
        assert_eq!(config.embedding_dimensions, 8);
        assert_eq!(config.request_timeout, Duration::from_secs(7));
        assert_eq!(config.max_attempts, 2);
    }

    #[test]
    fn new_builds_a_config_for_embeddings_without_a_chat_deployment() {
        let config = AppConfig::new(without("chat-deployment"), AzureUse::Embeddings)
            .expect("the chat deployment is not needed");

        assert_eq!(
            config.azure_openai_endpoint,
            "https://my-resource.openai.azure.com"
        );
        assert_eq!(config.azure_openai_api_key, "secret-key");
        assert_eq!(config.azure_openai_embedding_deployment, "embeddings-prod");
    }

    // new fails exactly when there is a problem, and with the first one: the same error the
    // list of problems starts with, for every combination of what is missing.
    #[test]
    fn new_fails_with_the_first_problem_and_only_when_there_is_one() {
        let uses = [
            AzureUse::Nothing,
            AzureUse::Embeddings,
            AzureUse::EmbeddingsAndChat,
        ];
        for azure in uses {
            for left_out in 0..16u8 {
                for bad_url in [false, true] {
                    let all = problems(&args_missing(left_out, bad_url), azure);
                    let built = AppConfig::new(args_missing(left_out, bad_url), azure);
                    let case = format!("{azure:?}, left out {left_out:#06b}, bad url {bad_url}");

                    match (all.first(), built) {
                        (None, Ok(_)) => {}
                        (Some(first), Err(err)) => {
                            assert_eq!(err.to_string(), first.to_string(), "{case}")
                        }
                        (None, Err(err)) => {
                            panic!("refused settings with no problem ({case}): {err}")
                        }
                        (Some(first), Ok(_)) => {
                            panic!("accepted settings with a problem ({case}): {first}")
                        }
                    }
                }
            }
        }
    }
}
