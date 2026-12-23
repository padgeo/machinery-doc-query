//! The `doctor` command: checks the settings, Qdrant and the models one by one and says what
//! to fix. Each check stands on its own, so one failure never hides another.

use tokio::time::{Instant, timeout};

use crate::{
    ai::{
        prompt::build_prompt,
        provider::{ChatProvider, EmbeddingProvider, ProviderError},
        schema::{SCHEMA_NAME, answer_schema, parse_answer},
    },
    cli::ProviderKind,
    config::{AppConfig, ConfigError},
    vector_store::qdrant::{QdrantStore, QdrantStoreError},
};
use std::time::Duration;

/// How long `doctor` waits for Azure OpenAI. `doctor` answers "is my setup right?", so it makes
/// no retries of its own and gives up after this long, however long the other commands are
/// willing to wait. The Azure library still retries rate limits and server errors in that time.
pub const AZURE_CHECK_TIMEOUT: Duration = Duration::from_secs(10);

/// The same for the local server. It is longer because the server may have to load a model
/// before it can answer.
pub const LOCAL_CHECK_TIMEOUT: Duration = Duration::from_secs(90);

/// The timeout `doctor` gives each request to a model: the one that was set with
/// `--request-timeout-secs`, but never more than the provider's limit above.
pub fn check_timeout(kind: &ProviderKind, configured: Duration) -> Duration {
    configured.min(check_limit(kind))
}

// The longest `doctor` waits for one check of a model, retries of the library included.
fn check_limit(kind: &ProviderKind) -> Duration {
    match kind {
        ProviderKind::Local => LOCAL_CHECK_TIMEOUT,
        ProviderKind::Azure | ProviderKind::Hash => AZURE_CHECK_TIMEOUT,
    }
}

// The error of a check that `doctor` stopped waiting for. The library can wait for as long as
// the server asks before it tries again, which the limit on one request does not cover.
fn gave_up(limit: Duration) -> ProviderError {
    let seconds = limit.as_secs();
    ProviderError::RequestFailed(format!("no answer within {seconds} s"))
}

/// Why the Embeddings check is not run with the hash provider.
pub const NO_AZURE_CALL: &str =
    "the hash provider makes its vectors on this machine, so there is no Azure call to check";
/// Why the Chat check is not run with the hash provider.
pub const NO_CHAT_MODEL: &str = "the hash provider has no chat model";
/// Why a model check is not run when one of its settings is missing.
pub const SETTINGS_MISSING: &str = "its settings are missing (see Settings above)";
/// Why a check is not run when the Qdrant URL is not a URL.
pub const FIX_THE_URL_FIRST: &str = "the Qdrant URL above has to be fixed first";
/// Why a model check is not run when the local server's URL is not an http URL.
pub const FIX_THE_LOCAL_URL_FIRST: &str = "the local AI URL above has to be fixed first";
/// What to do about an embeddings check that did not answer.
const EMBEDDINGS_HINT: &str = "check AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_API_KEY and AZURE_OPENAI_EMBEDDING_DEPLOYMENT (the name of the deployment, not of the model)";
/// What to do about a chat check that did not pass.
const CHAT_HINT: &str = "check AZURE_OPENAI_CHAT_DEPLOYMENT (the name of the deployment, not of the model). It has to support structured outputs: gpt-4o 2024-08-06 or newer, gpt-4.1 or the gpt-5 family, with API version 2024-08-01-preview or newer";
/// The same two hints for the local server.
const LOCAL_EMBEDDINGS_HINT: &str = "check LOCAL_AI_URL (it usually ends in /v1) and LOCAL_EMBEDDING_MODEL, and that the server is running, with your SSH tunnel to it if you use one";
const LOCAL_CHAT_HINT: &str = "check LOCAL_AI_URL (it usually ends in /v1) and LOCAL_CHAT_MODEL, and that the server is running, with your SSH tunnel to it if you use one. The model has to be able to follow a JSON schema";

/// The words of a model check that differ between the providers: Azure has deployments, the
/// local server has models, and each has its own settings to look at.
struct Wording {
    noun: &'static str,
    embeddings_hint: &'static str,
    chat_hint: &'static str,
}

impl Wording {
    fn of(kind: &ProviderKind) -> Wording {
        match kind {
            ProviderKind::Local => Wording {
                noun: "model",
                embeddings_hint: LOCAL_EMBEDDINGS_HINT,
                chat_hint: LOCAL_CHAT_HINT,
            },
            ProviderKind::Azure | ProviderKind::Hash => Wording {
                noun: "deployment",
                embeddings_hint: EMBEDDINGS_HINT,
                chat_hint: CHAT_HINT,
            },
        }
    }
}

/// How one check ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    /// It works.
    Ok,
    /// It works, but there is something to do before the other commands are useful.
    Warn,
    /// It does not work.
    Fail,
    /// It was not run. The message says why.
    Skipped,
}

/// One line of the report.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Check {
    /// What was checked: "Settings", "Qdrant", "Embeddings" or "Chat".
    pub name: &'static str,
    pub status: Status,
    /// One line: what was found, or why the check was not run.
    pub message: String,
    /// One line on what to do about it. Nothing for a check that passed.
    pub hint: Option<String>,
}

impl Check {
    /// A check that was not run, and why.
    pub fn skipped(name: &'static str, reason: &str) -> Check {
        Check {
            name,
            status: Status::Skipped,
            message: reason.to_owned(),
            hint: None,
        }
    }
}

/// Everything `doctor` found, in the order the checks ran.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Report {
    pub checks: Vec<Check>,
}

impl Report {
    /// How many checks have the status `Fail`. Only those make `doctor` exit with 1.
    pub fn failed(&self) -> usize {
        self.checks
            .iter()
            .filter(|c| c.status == Status::Fail)
            .count()
    }

    /// How many checks have the status `Warn`.
    pub fn warnings(&self) -> usize {
        self.checks
            .iter()
            .filter(|c| c.status == Status::Warn)
            .count()
    }

    /// The last line of the report, in these exact words:
    ///
    /// - nothing failed, no warning: `All checks passed.`
    /// - nothing failed: `All checks passed, with 1 warning.` or `... with 3 warnings.`
    /// - something failed: `1 check failed.` or `2 checks failed.`
    /// - both: `1 check failed, 1 warning.` or `2 checks failed, 3 warnings.`
    ///
    /// Skipped checks are not counted.
    pub fn summary(&self) -> String {
        let fail_count = self.failed();
        let warn_count = self.warnings();

        if fail_count == 0 && warn_count == 0 {
            return "All checks passed.".to_owned();
        };

        let warn_count_str = if warn_count == 1 {
            "1 warning".to_owned()
        } else {
            format!("{} warnings", warn_count)
        };

        if fail_count == 0 {
            return format!("All checks passed, with {}.", warn_count_str);
        };

        let fail_count_str = if fail_count == 1 {
            "1 check failed".to_owned()
        } else {
            format!("{} checks failed", fail_count)
        };

        if warn_count == 0 {
            return format!("{}.", fail_count_str);
        };

        format!("{}, {}.", fail_count_str, warn_count_str)
    }

    /// The report as text, with no colors and no newline at the end. One line per check:
    ///
    /// ```text
    /// [ ok ] Settings   fine
    /// [warn] Qdrant     no collection yet
    ///                   hint: run ingest
    /// [FAIL] Embeddings no answer
    /// [skip] Chat       no chat model
    ///
    /// 1 check failed, 1 warning.
    /// ```
    ///
    /// The tag is `[ ok ]`, `[warn]`, `[FAIL]` or `[skip]`. The names are padded to the
    /// longest name, so the messages line up. A hint is a line of its own under its check,
    /// indented to start under the message, as `hint: ...`. A blank line and the summary
    /// close the report. A report without checks is only its summary.
    pub fn render(&self) -> String {
        if self.checks.is_empty() {
            return self.summary();
        }

        let name_max_len = self.checks.iter().map(|c| c.name.len()).max().unwrap_or(0);
        let hint_start_pos = 7 + name_max_len + 1; // len of tag (with brackets and space) + len of name + space after name
        let mut render = self
            .checks
            .iter()
            .map(|check| Self::render_check(check, name_max_len, hint_start_pos))
            .collect::<Vec<_>>()
            .join("\n");
        render.push_str(&format!("\n\n{}", self.summary()));
        render
    }

    fn render_check(check: &Check, name_width: usize, hint_start: usize) -> String {
        let mut render = String::new();
        let is_msg_empty = check.message.trim().is_empty();
        if is_msg_empty {
            render.push_str(&format!(
                "[{}] {}",
                Self::render_tag(check.status),
                check.name
            ));
        } else {
            render.push_str(&format!(
                "[{}] {} {}",
                Self::render_tag(check.status),
                Self::render_name(check.name, name_width),
                check.message
            ));
        }
        if let Some(hint) = &check.hint {
            render.push('\n');
            render.push_str(&Self::render_hint(hint, hint_start));
        }
        render.trim_end().to_owned()
    }

    fn render_tag(tag: Status) -> String {
        match tag {
            Status::Fail => "FAIL".to_owned(),
            Status::Ok => " ok ".to_owned(),
            Status::Warn => "warn".to_owned(),
            Status::Skipped => "skip".to_owned(),
        }
    }

    fn render_name(name: &'static str, width: usize) -> String {
        format!("{:<width$}", name, width = width)
    }

    fn render_hint(hint: &String, start: usize) -> String {
        format!("{}hint: {}", " ".repeat(start), hint)
    }
}

/// Whether a check runs, and if not why not.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    Run,
    Skip(&'static str),
}

/// Which checks `doctor` can run with the settings it was given.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plan {
    pub qdrant: Step,
    pub embeddings: Step,
    pub chat: Step,
}

/// Decides which checks can run, from the `problems` of the settings and the provider.
///
/// - Qdrant runs unless the Qdrant URL is not a URL: then nothing can be connected, and it is
///   `Skip(FIX_THE_URL_FIRST)`.
/// - Embeddings with the hash provider is `Skip(NO_AZURE_CALL)`. With the azure provider it
///   runs, unless the endpoint, the API key or the embedding deployment is missing
///   (`Skip(SETTINGS_MISSING)`) or the Qdrant URL is not a URL (`Skip(FIX_THE_URL_FIRST)`).
/// - Chat with the hash provider is `Skip(NO_CHAT_MODEL)`. With the azure provider it runs,
///   unless the endpoint, the API key or the chat deployment is missing
///   (`Skip(SETTINGS_MISSING)`) or the Qdrant URL is not a URL (`Skip(FIX_THE_URL_FIRST)`).
/// - With the local provider both work the same way, on the server's URL and the model of the
///   check. A URL that is no http URL is `Skip(FIX_THE_LOCAL_URL_FIRST)`.
///
/// The reasons come in that order: the provider first, then a missing setting, then the local
/// URL, then the Qdrant URL.
pub fn plan(found: &[ConfigError], provider: &ProviderKind) -> Plan {
    // What a check that can otherwise run comes to when the URL is no URL: nothing is connected
    // without it, so it is the last word of every check.
    let url_is_bad = found
        .iter()
        .any(|problem| matches!(problem, ConfigError::InvalidQdrantUrl(..)));
    let url_step = if url_is_bad {
        Step::Skip(FIX_THE_URL_FIRST)
    } else {
        Step::Run
    };

    // Only the local provider's settings can have this problem.
    let local_url_is_bad = found
        .iter()
        .any(|problem| matches!(problem, ConfigError::InvalidLocalAiUrl(_)));

    // After the provider, a missing setting is a better reason than a bad URL: it is still
    // there once the URL is fixed. `env_vars` are the settings this check needs.
    let model_check = |env_vars: &[&str]| {
        let is_missing = found.iter().any(|problem| {
            matches!(problem, ConfigError::Missing { env_var, .. } if env_vars.contains(env_var))
        });
        if is_missing {
            Step::Skip(SETTINGS_MISSING)
        } else if local_url_is_bad {
            Step::Skip(FIX_THE_LOCAL_URL_FIRST)
        } else {
            url_step
        }
    };

    let (embeddings, chat) = match provider {
        ProviderKind::Hash => (Step::Skip(NO_AZURE_CALL), Step::Skip(NO_CHAT_MODEL)),
        ProviderKind::Azure => (
            model_check(&[
                "AZURE_OPENAI_ENDPOINT",
                "AZURE_OPENAI_API_KEY",
                "AZURE_OPENAI_EMBEDDING_DEPLOYMENT",
            ]),
            model_check(&[
                "AZURE_OPENAI_ENDPOINT",
                "AZURE_OPENAI_API_KEY",
                "AZURE_OPENAI_CHAT_DEPLOYMENT",
            ]),
        ),
        ProviderKind::Local => (
            model_check(&["LOCAL_AI_URL", "LOCAL_EMBEDDING_MODEL"]),
            model_check(&["LOCAL_AI_URL", "LOCAL_CHAT_MODEL"]),
        ),
    };
    Plan {
        qdrant: url_step,
        embeddings,
        chat,
    }
}

/// The Settings part of the report.
///
/// Without problems it is one `Ok` check named "Settings" with the message
/// `every setting the azure provider needs is set` (or `hash`, or `local`). With problems it is
/// one `Fail` check named "Settings" for each of them, in their order: the message is the error
/// as it is written (`ConfigError`'s `to_string`). A Qdrant URL that is no URL also gets the
/// hint `use the address of the Qdrant gRPC port, for example http://localhost:6334`. The
/// others have no hint, because their message already says what to do.
pub fn check_settings(found: &[ConfigError], provider: &ProviderKind) -> Vec<Check> {
    if found.is_empty() {
        return vec![Check {
            name: "Settings",
            status: Status::Ok,
            message: format!("every setting the {provider} provider needs is set"),
            hint: None,
        }];
    }

    // One failed check for each problem, in the order they were found. The message is the
    // error as `ConfigError` writes it, and for most of them that already says what to do.
    // A Qdrant URL that is no URL is the exception: the error cannot show what a good one is.
    found
        .iter()
        .map(|problem| Check {
            name: "Settings",
            status: Status::Fail,
            message: problem.to_string(),
            hint: match problem {
                ConfigError::InvalidQdrantUrl(..) => Some(
                    "use the address of the Qdrant gRPC port, for example http://localhost:6334"
                        .to_owned(),
                ),
                _ => None,
            },
        })
        .collect()
}

/// Is Qdrant up, and is the collection ready? Named "Qdrant".
///
/// - It cannot be reached: `Fail`, `cannot reach Qdrant at <url>`, hint
///   `is Docker running? Start Qdrant with `docker compose up -d``.
/// - It answers, but the collection does not exist: `Warn`,
///   `reachable at <url>, but the collection "<name>" does not exist yet`, hint
///   `run `machinery-doc-query ingest --input-dir <folder>` to create it`.
/// - The collection holds vectors of another size than `EMBEDDING_DIMENSIONS`: `Fail`,
///   `the collection "<name>" holds vectors of <actual> numbers, but EMBEDDING_DIMENSIONS is
///   <expected>`, hint `set EMBEDDING_DIMENSIONS=<actual>, or ingest again with
///   --recreate-collection to rebuild it with <expected>`.
/// - It does not hold one plain vector per point, so another program made it: `Fail`, `the
///   collection "<name>" has no plain vector, so it cannot be used`, hint `ingest again with
///   --recreate-collection to rebuild it`.
/// - It exists and is empty: `Warn`, `reachable at <url>; the collection "<name>" is empty`,
///   hint `run `machinery-doc-query ingest --input-dir <folder>``.
/// - It holds passages: `Ok`, `reachable at <url>; the collection "<name>" holds 3 passages`
///   (`1 passage` for one).
/// - Anything else that goes wrong while looking at the collection is a `Fail` whose message
///   says what could not be read.
///
/// `<url>` is `config.qdrant_url` as the URL type writes it, with the slash at the end.
pub async fn check_qdrant(config: &AppConfig) -> Check {
    let url = &config.qdrant_url;
    let collection = &config.qdrant_collection;
    let check = |status, message: String, hint: Option<&str>| Check {
        name: "Qdrant",
        status,
        message,
        hint: hint.map(str::to_owned),
    };

    let store = match QdrantStore::connect(url.as_str(), config.qdrant_api_key.as_deref()) {
        Ok(store) => store,
        Err(why) => {
            return check(
                Status::Fail,
                format!("cannot set up a client for Qdrant at {url}: {why}"),
                None,
            );
        }
    };
    // Whether the server answers at all comes first. Everything after it is about the
    // collection, and a failure there is not a reason to send the user to Docker.
    if store.health_check().await.is_err() {
        return check(
            Status::Fail,
            format!("cannot reach Qdrant at {url}"),
            Some("is Docker running? Start Qdrant with `docker compose up -d`"),
        );
    }

    let verified = store
        .verify_collection(collection, u64::from(config.embedding_dimensions))
        .await;
    match verified {
        Err(QdrantStoreError::CollectionDoesntExist(_)) => check(
            Status::Warn,
            format!("reachable at {url}, but the collection \"{collection}\" does not exist yet"),
            Some("run `machinery-doc-query ingest --input-dir <folder>` to create it"),
        ),
        Err(QdrantStoreError::VectorSizeMismatch { expected, actual }) => check(
            Status::Fail,
            format!(
                "the collection \"{collection}\" holds vectors of {actual} numbers, but EMBEDDING_DIMENSIONS is {expected}"
            ),
            Some(&format!(
                "set EMBEDDING_DIMENSIONS={actual}, or ingest again with --recreate-collection to rebuild it with {expected}"
            )),
        ),
        Err(QdrantStoreError::NoPlainVector(_)) => check(
            Status::Fail,
            format!("the collection \"{collection}\" has no plain vector, so it cannot be used"),
            Some("ingest again with --recreate-collection to rebuild it"),
        ),
        Err(other) => check(
            Status::Fail,
            format!("cannot read the collection \"{collection}\": {other}"),
            None,
        ),
        Ok(()) => match store.count_points(collection).await {
            Ok(0) => check(
                Status::Warn,
                format!("reachable at {url}; the collection \"{collection}\" is empty"),
                Some("run `machinery-doc-query ingest --input-dir <folder>`"),
            ),
            Ok(count) => {
                let passages = if count == 1 { "passage" } else { "passages" };
                check(
                    Status::Ok,
                    format!(
                        "reachable at {url}; the collection \"{collection}\" holds {count} {passages}"
                    ),
                    None,
                )
            }
            Err(why) => check(
                Status::Fail,
                format!("cannot count the passages of the collection \"{collection}\": {why}"),
                None,
            ),
        },
    }
}

/// Does the embedding model answer, with vectors of the size the collection needs?
/// Named "Embeddings". It embeds one short text, once, and nothing more: with Azure every
/// request costs money.
///
/// `deployment` is the name of the Azure deployment, or of the local model. With the local
/// provider the messages say `model` where these say `deployment`, and the hint is about the
/// local settings.
///
/// - It answers: `Ok`, `deployment "<deployment>" answered with <n> numbers per vector (<t>
///   ms)`.
/// - `ProviderError::DimensionMismatch { expected, got }`: `Fail`, `deployment "<deployment>"
///   makes vectors of <got> numbers, but EMBEDDING_DIMENSIONS is <expected>`, hint `set
///   EMBEDDING_DIMENSIONS=<got> and ingest again with --recreate-collection, or use a
///   deployment that makes <expected>`.
/// - Any other error: `Fail`, `deployment "<deployment>" did not answer: <the error>`, hint
///   `check AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_API_KEY and AZURE_OPENAI_EMBEDDING_DEPLOYMENT
///   (the name of the deployment, not of the model)`.
/// - An answer without a vector is a `Fail` too, not a panic.
pub async fn check_embeddings<P: EmbeddingProvider>(
    provider: &P,
    deployment: &str,
    kind: &ProviderKind,
) -> Check {
    let check = |status, message: String, hint: Option<&str>| Check {
        name: "Embeddings",
        status,
        message,
        hint: hint.map(str::to_owned),
    };
    let words = Wording::of(kind);
    let noun = words.noun;

    let started = Instant::now();
    let limit = check_limit(kind);
    // One short text, once: with Azure every request costs money.
    let answer = timeout(limit, provider.embed(&["connection test"])).await;
    match answer.unwrap_or_else(|_| Err(gave_up(limit))) {
        Ok(vectors) => match vectors.first() {
            Some(vector) => check(
                Status::Ok,
                format!(
                    "{noun} \"{deployment}\" answered with {} numbers per vector ({} ms)",
                    vector.len(),
                    started.elapsed().as_millis()
                ),
                None,
            ),
            None => check(
                Status::Fail,
                format!("{noun} \"{deployment}\" answered without a vector"),
                Some(words.embeddings_hint),
            ),
        },
        Err(ProviderError::DimensionMismatch { expected, got }) => check(
            Status::Fail,
            format!(
                "{noun} \"{deployment}\" makes vectors of {got} numbers, but EMBEDDING_DIMENSIONS is {expected}"
            ),
            Some(&format!(
                "set EMBEDDING_DIMENSIONS={got} and ingest again with --recreate-collection, or use a {noun} that makes {expected}"
            )),
        ),
        Err(other) => check(
            Status::Fail,
            format!("{noun} \"{deployment}\" did not answer: {other}"),
            Some(words.embeddings_hint),
        ),
    }
}

/// Does the chat model answer in the strict answer format? Named "Chat". It asks once,
/// with the prompt the `query` command builds for a question that found no passages and with
/// the real answer schema, so it also shows whether the model supports structured outputs.
/// As in `check_embeddings`, the local provider says `model` and has a hint of its own.
///
/// - The reply follows the schema: `Ok`, `deployment "<deployment>" answered in the strict
///   answer format (<t> ms)`.
/// - The reply is text, but does not follow the schema: `Fail`, `deployment "<deployment>"
///   answered, but not in the answer format: <the error>`.
/// - The request fails (any `ProviderError`): `Fail`, `deployment "<deployment>" did not
///   answer: <the error>`.
///
/// Both failures carry the hint `check AZURE_OPENAI_CHAT_DEPLOYMENT (the name of the
/// deployment, not of the model). It has to support structured outputs: gpt-4o 2024-08-06 or
/// newer, gpt-4.1 or the gpt-5 family, with API version 2024-08-01-preview or newer`.
pub async fn check_chat<C: ChatProvider>(chat: &C, deployment: &str, kind: &ProviderKind) -> Check {
    let check = |status, message: String, hint: Option<&str>| Check {
        name: "Chat",
        status,
        message,
        hint: hint.map(str::to_owned),
    };
    let words = Wording::of(kind);
    let noun = words.noun;

    // What `query` sends when it found no passages, with the real schema: a deployment that
    // passes this can write answers.
    let prompt = build_prompt(
        "This is only a connection test. Answer in the required format.",
        &[],
    );
    let started = Instant::now();
    let schema = answer_schema();
    let limit = check_limit(kind);
    let answer = timeout(limit, chat.complete(&prompt, SCHEMA_NAME, &schema)).await;
    match answer.unwrap_or_else(|_| Err(gave_up(limit))) {
        Ok(reply) => match parse_answer(&reply) {
            Ok(_) => check(
                Status::Ok,
                format!(
                    "{noun} \"{deployment}\" answered in the strict answer format ({} ms)",
                    started.elapsed().as_millis()
                ),
                None,
            ),
            Err(why) => check(
                Status::Fail,
                format!("{noun} \"{deployment}\" answered, but not in the answer format: {why}"),
                Some(words.chat_hint),
            ),
        },
        Err(other) => check(
            Status::Fail,
            format!("{noun} \"{deployment}\" did not answer: {other}"),
            Some(words.chat_hint),
        ),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use rstest::rstest;
    use serde_json::{Value, json};

    use super::*;
    use crate::{
        ai::{
            prompt::Prompt,
            provider::ProviderError,
            schema::{SCHEMA_NAME, answer_schema},
        },
        cli::ConnectionArgs,
        config::{AzureUse, problems},
    };

    fn check(name: &'static str, status: Status, message: &str) -> Check {
        Check {
            name,
            status,
            message: message.to_owned(),
            hint: None,
        }
    }

    fn with_hint(mut check: Check, hint: &str) -> Check {
        check.hint = Some(hint.to_owned());
        check
    }

    fn report(checks: Vec<Check>) -> Report {
        Report { checks }
    }

    // ---- Report: counts ----

    #[test]
    fn only_failed_checks_count_as_failed() {
        let report = report(vec![
            check("Settings", Status::Ok, "fine"),
            check("Qdrant", Status::Warn, "empty"),
            check("Embeddings", Status::Fail, "no answer"),
            check("Chat", Status::Skipped, "no chat model"),
            check("Chat", Status::Fail, "no answer"),
        ]);

        assert_eq!(report.failed(), 2);
    }

    #[test]
    fn only_warned_checks_count_as_warnings() {
        let report = report(vec![
            check("Settings", Status::Ok, "fine"),
            check("Qdrant", Status::Warn, "empty"),
            check("Embeddings", Status::Fail, "no answer"),
            check("Chat", Status::Skipped, "no chat model"),
            check("Chat", Status::Warn, "slow"),
        ]);

        assert_eq!(report.warnings(), 2);
    }

    #[test]
    fn an_empty_report_has_nothing_failed_and_no_warning() {
        assert_eq!(Report::default().failed(), 0);
        assert_eq!(Report::default().warnings(), 0);
    }

    // ---- Report: the last line ----

    #[rstest]
    #[case::nothing_to_say(0, 0, "All checks passed.")]
    #[case::one_warning(0, 1, "All checks passed, with 1 warning.")]
    #[case::three_warnings(0, 3, "All checks passed, with 3 warnings.")]
    #[case::one_failure(1, 0, "1 check failed.")]
    #[case::two_failures(2, 0, "2 checks failed.")]
    #[case::one_failure_one_warning(1, 1, "1 check failed, 1 warning.")]
    #[case::two_failures_three_warnings(2, 3, "2 checks failed, 3 warnings.")]
    fn the_summary_says_what_failed_and_what_only_warned(
        #[case] failed: usize,
        #[case] warned: usize,
        #[case] expected: &str,
    ) {
        let mut checks = vec![check("Settings", Status::Ok, "fine")];
        checks.extend((0..failed).map(|_| check("Qdrant", Status::Fail, "down")));
        checks.extend((0..warned).map(|_| check("Qdrant", Status::Warn, "empty")));

        assert_eq!(report(checks).summary(), expected);
    }

    #[test]
    fn skipped_checks_do_not_change_the_summary() {
        let checks = vec![
            check("Settings", Status::Ok, "fine"),
            check("Embeddings", Status::Skipped, NO_AZURE_CALL),
            check("Chat", Status::Skipped, NO_CHAT_MODEL),
        ];

        assert_eq!(report(checks).summary(), "All checks passed.");
    }

    // ---- Report: the text ----

    #[test]
    fn one_passing_check_is_a_line_a_blank_line_and_the_summary() {
        let report = report(vec![check("Settings", Status::Ok, "all set")]);

        assert_eq!(
            report.render(),
            "[ ok ] Settings all set\n\nAll checks passed."
        );
    }

    #[test]
    fn the_names_are_padded_to_the_longest_one_so_the_messages_line_up() {
        let report = report(vec![
            check("Qdrant", Status::Ok, "reachable"),
            check("Embeddings", Status::Ok, "answered"),
        ]);

        assert_eq!(
            report.render(),
            "[ ok ] Qdrant     reachable\n[ ok ] Embeddings answered\n\nAll checks passed."
        );
    }

    #[test]
    fn every_status_has_its_own_tag_and_a_hint_sits_under_the_start_of_its_message() {
        let report = report(vec![
            check("Settings", Status::Ok, "fine"),
            with_hint(
                check("Qdrant", Status::Warn, "no collection yet"),
                "run ingest",
            ),
            with_hint(
                check("Embeddings", Status::Fail, "no answer"),
                "check the key",
            ),
            check("Chat", Status::Skipped, "no chat model"),
        ]);

        let expected = [
            "[ ok ] Settings   fine",
            "[warn] Qdrant     no collection yet",
            "                  hint: run ingest",
            "[FAIL] Embeddings no answer",
            "                  hint: check the key",
            "[skip] Chat       no chat model",
            "",
            "1 check failed, 1 warning.",
        ]
        .join("\n");
        assert_eq!(report.render(), expected);
    }

    #[test]
    fn a_report_without_checks_is_only_its_summary() {
        assert_eq!(Report::default().render(), "All checks passed.");
    }

    #[test]
    fn no_line_of_the_report_ends_in_a_space() {
        let report = report(vec![
            check("Chat", Status::Ok, "fine"),
            check("Qdrant", Status::Skipped, ""),
            with_hint(check("Embeddings", Status::Fail, "no answer"), "check it"),
        ]);

        for line in report.render().lines() {
            assert_eq!(line, line.trim_end(), "trailing space in {line:?}");
        }
    }

    // ---- the timeout ----

    #[rstest]
    #[case::the_default_of_the_other_commands(ProviderKind::Azure, 120, 10)]
    #[case::just_above_the_limit(ProviderKind::Azure, 11, 10)]
    #[case::exactly_the_limit(ProviderKind::Azure, 10, 10)]
    #[case::shorter_is_kept(ProviderKind::Azure, 1, 1)]
    #[case::local_may_have_to_load_a_model_so_it_gets_longer(ProviderKind::Local, 120, 90)]
    #[case::local_shorter_is_kept(ProviderKind::Local, 30, 30)]
    fn doctor_never_waits_longer_than_the_providers_limit_but_may_wait_less(
        #[case] provider: ProviderKind,
        #[case] configured_secs: u64,
        #[case] expected_secs: u64,
    ) {
        assert_eq!(
            check_timeout(&provider, Duration::from_secs(configured_secs)),
            Duration::from_secs(expected_secs)
        );
    }

    // ---- the settings ----

    // The problems a doctor run would find, from real settings with some taken away. That way
    // these tests also pin how `plan` and `check_settings` fit the rules of `problems`.
    #[derive(Clone, Copy)]
    enum Gap {
        Endpoint,
        Key,
        EmbeddingDeployment,
        ChatDeployment,
        QdrantUrl,
    }

    fn args(provider_kind: ProviderKind) -> ConnectionArgs {
        ConnectionArgs {
            endpoint: Some("https://my-resource.openai.azure.com".to_string()),
            api_key: Some("secret-key".to_string()),
            api_version: "2024-08-01-preview".to_string(),
            embedding_deployment: Some("emb-prod".to_string()),
            chat_deployment: Some("chat-prod".to_string()),
            qdrant_url: "http://localhost:6334".to_string(),
            qdrant_api_key: None,
            qdrant_collection: "machinery_docs".to_string(),
            embedding_dimensions: 8,
            provider_kind,
            request_timeout_secs: 5,
            max_attempts: 1,
            local_ai_url: None,
            local_chat_model: None,
            local_embedding_model: None,
        }
    }

    fn found_with(provider: &ProviderKind, gaps: &[Gap]) -> Vec<ConfigError> {
        let mut args = args(provider.clone());
        for gap in gaps {
            match gap {
                Gap::Endpoint => args.endpoint = None,
                Gap::Key => args.api_key = None,
                Gap::EmbeddingDeployment => args.embedding_deployment = None,
                Gap::ChatDeployment => args.chat_deployment = None,
                Gap::QdrantUrl => args.qdrant_url = "not a url".to_string(),
            }
        }
        problems(&args, AzureUse::for_doctor(provider))
    }

    #[rstest]
    #[case::azure(ProviderKind::Azure, "azure")]
    #[case::hash(ProviderKind::Hash, "hash")]
    #[case::local(ProviderKind::Local, "local")]
    fn settings_without_problems_are_one_ok_check_that_names_the_provider(
        #[case] provider: ProviderKind,
        #[case] word: &str,
    ) {
        let checks = check_settings(&[], &provider);

        assert_eq!(
            checks,
            vec![Check {
                name: "Settings",
                status: Status::Ok,
                message: format!("every setting the {word} provider needs is set"),
                hint: None,
            }]
        );
    }

    #[test]
    fn every_problem_is_a_failed_check_of_its_own_in_the_order_found() {
        let found = found_with(&ProviderKind::Azure, &[Gap::Endpoint, Gap::ChatDeployment]);
        assert_eq!(found.len(), 2);

        let checks = check_settings(&found, &ProviderKind::Azure);

        assert_eq!(checks.len(), 2);
        for (check, problem) in checks.iter().zip(&found) {
            assert_eq!(check.name, "Settings");
            assert_eq!(check.status, Status::Fail);
            assert_eq!(check.message, problem.to_string());
            assert_eq!(check.hint, None, "the message says what to do already");
        }
    }

    #[test]
    fn a_malformed_qdrant_url_comes_with_the_shape_of_a_good_one() {
        let found = found_with(&ProviderKind::Hash, &[Gap::QdrantUrl]);

        let checks = check_settings(&found, &ProviderKind::Hash);

        assert_eq!(checks.len(), 1);
        assert_eq!(checks[0].status, Status::Fail);
        assert_eq!(checks[0].message, found[0].to_string());
        assert_eq!(
            checks[0].hint.as_deref(),
            Some("use the address of the Qdrant gRPC port, for example http://localhost:6334")
        );
    }

    // The message is the error as it is written, whatever the URL holds.
    #[rstest]
    #[case::quotes("no \"url\" here")]
    #[case::backslash("back\\slash")]
    #[case::tab("tab\there")]
    fn a_malformed_qdrant_url_is_shown_the_way_the_error_writes_it(#[case] url: &str) {
        let args = ConnectionArgs {
            qdrant_url: url.to_string(),
            ..args(ProviderKind::Hash)
        };
        let found = problems(&args, AzureUse::for_doctor(&ProviderKind::Hash));
        assert_eq!(found.len(), 1);

        let checks = check_settings(&found, &ProviderKind::Hash);

        assert_eq!(checks.len(), 1);
        assert_eq!(checks[0].message, found[0].to_string());
    }

    // ---- which checks can run ----

    // Complete settings for the local provider, for a test to break.
    fn local_args() -> ConnectionArgs {
        ConnectionArgs {
            local_ai_url: Some("http://127.0.0.1:8080/v1".to_string()),
            local_embedding_model: Some("qwen3-embedding-4b".to_string()),
            local_chat_model: Some("qwen-general".to_string()),
            ..args(ProviderKind::Local)
        }
    }

    fn local_plan(args: ConnectionArgs) -> Plan {
        let found = problems(&args, AzureUse::for_doctor(&ProviderKind::Local));
        plan(&found, &ProviderKind::Local)
    }

    #[test]
    fn with_everything_in_place_the_local_provider_runs_every_check() {
        assert_eq!(
            local_plan(local_args()),
            Plan {
                qdrant: Step::Run,
                embeddings: Step::Run,
                chat: Step::Run
            }
        );
    }

    // Nothing can be asked at an address without http, so asking would only add a second and
    // less helpful failure.
    #[test]
    fn a_local_url_without_http_skips_both_model_checks_but_not_qdrant() {
        let args = ConnectionArgs {
            local_ai_url: Some("localhost:8080/v1".to_string()),
            ..local_args()
        };

        assert_eq!(
            local_plan(args),
            Plan {
                qdrant: Step::Run,
                embeddings: Step::Skip(FIX_THE_LOCAL_URL_FIRST),
                chat: Step::Skip(FIX_THE_LOCAL_URL_FIRST)
            }
        );
    }

    #[test]
    fn a_missing_local_model_is_a_better_reason_than_the_bad_url() {
        let args = ConnectionArgs {
            local_ai_url: Some("localhost:8080/v1".to_string()),
            local_chat_model: None,
            ..local_args()
        };

        assert_eq!(
            local_plan(args),
            Plan {
                qdrant: Step::Run,
                embeddings: Step::Skip(FIX_THE_LOCAL_URL_FIRST),
                chat: Step::Skip(SETTINGS_MISSING)
            }
        );
    }

    #[test]
    fn with_both_urls_bad_the_model_checks_name_the_local_one() {
        let args = ConnectionArgs {
            local_ai_url: Some("localhost:8080/v1".to_string()),
            qdrant_url: "not a url".to_string(),
            ..local_args()
        };

        assert_eq!(
            local_plan(args),
            Plan {
                qdrant: Step::Skip(FIX_THE_URL_FIRST),
                embeddings: Step::Skip(FIX_THE_LOCAL_URL_FIRST),
                chat: Step::Skip(FIX_THE_LOCAL_URL_FIRST)
            }
        );
    }

    #[test]
    fn with_everything_in_place_the_azure_provider_runs_every_check() {
        let found = found_with(&ProviderKind::Azure, &[]);

        assert_eq!(
            plan(&found, &ProviderKind::Azure),
            Plan {
                qdrant: Step::Run,
                embeddings: Step::Run,
                chat: Step::Run
            }
        );
    }

    #[test]
    fn a_missing_chat_deployment_skips_only_the_chat_check() {
        let found = found_with(&ProviderKind::Azure, &[Gap::ChatDeployment]);

        assert_eq!(
            plan(&found, &ProviderKind::Azure),
            Plan {
                qdrant: Step::Run,
                embeddings: Step::Run,
                chat: Step::Skip(SETTINGS_MISSING)
            }
        );
    }

    #[test]
    fn a_missing_embedding_deployment_skips_only_the_embeddings_check() {
        let found = found_with(&ProviderKind::Azure, &[Gap::EmbeddingDeployment]);

        assert_eq!(
            plan(&found, &ProviderKind::Azure),
            Plan {
                qdrant: Step::Run,
                embeddings: Step::Skip(SETTINGS_MISSING),
                chat: Step::Run
            }
        );
    }

    // Both Azure checks need to know where Azure is and who is asking.
    #[rstest]
    #[case::endpoint(Gap::Endpoint)]
    #[case::key(Gap::Key)]
    fn a_missing_endpoint_or_key_skips_both_azure_checks(#[case] gap: Gap) {
        let found = found_with(&ProviderKind::Azure, &[gap]);

        assert_eq!(
            plan(&found, &ProviderKind::Azure),
            Plan {
                qdrant: Step::Run,
                embeddings: Step::Skip(SETTINGS_MISSING),
                chat: Step::Skip(SETTINGS_MISSING)
            }
        );
    }

    #[test]
    fn with_no_azure_setting_at_all_qdrant_is_still_checked() {
        let found = found_with(
            &ProviderKind::Azure,
            &[
                Gap::Endpoint,
                Gap::Key,
                Gap::EmbeddingDeployment,
                Gap::ChatDeployment,
            ],
        );

        assert_eq!(
            plan(&found, &ProviderKind::Azure),
            Plan {
                qdrant: Step::Run,
                embeddings: Step::Skip(SETTINGS_MISSING),
                chat: Step::Skip(SETTINGS_MISSING)
            }
        );
    }

    #[test]
    fn the_hash_provider_checks_qdrant_and_skips_both_azure_checks() {
        let found = found_with(&ProviderKind::Hash, &[]);

        assert_eq!(
            plan(&found, &ProviderKind::Hash),
            Plan {
                qdrant: Step::Run,
                embeddings: Step::Skip(NO_AZURE_CALL),
                chat: Step::Skip(NO_CHAT_MODEL)
            }
        );
    }

    // The hash provider needs no Azure setting, so there is nothing missing to report.
    #[test]
    fn the_hash_provider_gives_the_hash_reasons_even_with_the_azure_settings_gone() {
        let found = found_with(
            &ProviderKind::Hash,
            &[Gap::Endpoint, Gap::Key, Gap::ChatDeployment],
        );

        assert_eq!(
            plan(&found, &ProviderKind::Hash),
            Plan {
                qdrant: Step::Run,
                embeddings: Step::Skip(NO_AZURE_CALL),
                chat: Step::Skip(NO_CHAT_MODEL)
            }
        );
    }

    #[test]
    fn a_malformed_qdrant_url_skips_every_check_of_the_azure_provider() {
        let found = found_with(&ProviderKind::Azure, &[Gap::QdrantUrl]);

        assert_eq!(
            plan(&found, &ProviderKind::Azure),
            Plan {
                qdrant: Step::Skip(FIX_THE_URL_FIRST),
                embeddings: Step::Skip(FIX_THE_URL_FIRST),
                chat: Step::Skip(FIX_THE_URL_FIRST)
            }
        );
    }

    #[test]
    fn with_the_hash_provider_a_malformed_url_keeps_the_hash_reasons() {
        let found = found_with(&ProviderKind::Hash, &[Gap::QdrantUrl]);

        assert_eq!(
            plan(&found, &ProviderKind::Hash),
            Plan {
                qdrant: Step::Skip(FIX_THE_URL_FIRST),
                embeddings: Step::Skip(NO_AZURE_CALL),
                chat: Step::Skip(NO_CHAT_MODEL)
            }
        );
    }

    // A missing setting is a better reason than the URL: it is the reason the check would
    // not run after the URL is fixed too. Each check has its own settings: the endpoint and the
    // key are needed by both, each deployment by its own check.
    #[rstest]
    #[case::endpoint(&[Gap::Endpoint], SETTINGS_MISSING, SETTINGS_MISSING)]
    #[case::key(&[Gap::Key], SETTINGS_MISSING, SETTINGS_MISSING)]
    #[case::embedding_deployment(&[Gap::EmbeddingDeployment], SETTINGS_MISSING, FIX_THE_URL_FIRST)]
    #[case::chat_deployment(&[Gap::ChatDeployment], FIX_THE_URL_FIRST, SETTINGS_MISSING)]
    #[case::both_deployments(
        &[Gap::EmbeddingDeployment, Gap::ChatDeployment],
        SETTINGS_MISSING,
        SETTINGS_MISSING
    )]
    #[case::all_four(
        &[Gap::Endpoint, Gap::Key, Gap::EmbeddingDeployment, Gap::ChatDeployment],
        SETTINGS_MISSING,
        SETTINGS_MISSING
    )]
    fn a_missing_setting_is_the_reason_even_when_the_url_is_malformed_too(
        #[case] missing: &[Gap],
        #[case] embeddings: &'static str,
        #[case] chat: &'static str,
    ) {
        let mut gaps = missing.to_vec();
        gaps.push(Gap::QdrantUrl);
        let found = found_with(&ProviderKind::Azure, &gaps);

        assert_eq!(
            plan(&found, &ProviderKind::Azure),
            Plan {
                qdrant: Step::Skip(FIX_THE_URL_FIRST),
                embeddings: Step::Skip(embeddings),
                chat: Step::Skip(chat)
            }
        );
    }

    // ---- Qdrant (no Docker: nothing listens on port 1) ----

    fn config_with_qdrant_at(qdrant_url: &str) -> AppConfig {
        let args = ConnectionArgs {
            qdrant_url: qdrant_url.to_string(),
            ..args(ProviderKind::Hash)
        };
        AppConfig::new(args, AzureUse::Nothing).expect("a config without Azure")
    }

    #[tokio::test]
    async fn an_unreachable_qdrant_fails_and_asks_whether_docker_is_running() {
        let check = check_qdrant(&config_with_qdrant_at("http://127.0.0.1:1")).await;

        assert_eq!(check.name, "Qdrant");
        assert_eq!(check.status, Status::Fail);
        assert_eq!(check.message, "cannot reach Qdrant at http://127.0.0.1:1/");
        assert_eq!(
            check.hint.as_deref(),
            Some("is Docker running? Start Qdrant with `docker compose up -d`")
        );
    }

    // `<prefix><n> ms)` with n a whole number: the time is the one part of the message that
    // is not the same from one run to the next.
    fn assert_ends_with_a_time(message: &str, prefix: &str) {
        let time = message
            .strip_prefix(prefix)
            .and_then(|rest| rest.strip_suffix(" ms)"))
            .unwrap_or_else(|| panic!("expected {prefix:?}<n> ms), got {message:?}"));
        assert!(
            !time.is_empty() && time.chars().all(|c| c.is_ascii_digit()),
            "expected a whole number of milliseconds, got {message:?}"
        );
    }

    // ---- the embeddings ----

    // An embedding provider with one prepared answer. It remembers what it was asked, and
    // a second request is a mistake of the check: the answer is gone.
    struct StubEmbeddings {
        reply: Mutex<Option<Result<Vec<Vec<f32>>, ProviderError>>>,
        asked: Mutex<Vec<Vec<String>>>,
    }

    impl StubEmbeddings {
        fn replying(reply: Result<Vec<Vec<f32>>, ProviderError>) -> Self {
            Self {
                reply: Mutex::new(Some(reply)),
                asked: Mutex::new(Vec::new()),
            }
        }
    }

    impl EmbeddingProvider for StubEmbeddings {
        fn embedded_dimensions(&self) -> u16 {
            4
        }

        async fn embed(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, ProviderError> {
            self.asked
                .lock()
                .unwrap()
                .push(texts.iter().map(|text| (*text).to_owned()).collect());
            self.reply
                .lock()
                .unwrap()
                .take()
                .expect("the check asked more than once")
        }
    }

    #[tokio::test]
    async fn a_deployment_that_answers_is_ok_and_says_how_long_its_vectors_are() {
        let provider = StubEmbeddings::replying(Ok(vec![vec![0.5; 4]]));

        let check = check_embeddings(&provider, "emb-prod", &ProviderKind::Azure).await;

        assert_eq!(check.name, "Embeddings");
        assert_eq!(check.status, Status::Ok);
        assert_ends_with_a_time(
            &check.message,
            "deployment \"emb-prod\" answered with 4 numbers per vector (",
        );
        assert_eq!(check.hint, None);
    }

    // Every request costs money, so doctor sends one short text, once.
    #[tokio::test]
    async fn the_deployment_is_asked_once_with_one_short_text() {
        let provider = StubEmbeddings::replying(Ok(vec![vec![0.5; 4]]));

        check_embeddings(&provider, "emb-prod", &ProviderKind::Azure).await;

        let asked = provider.asked.lock().unwrap();
        assert_eq!(asked.len(), 1, "one request");
        assert_eq!(asked[0].len(), 1, "one text");
        assert!(
            !asked[0][0].trim().is_empty() && asked[0][0].len() <= 40,
            "got {:?}",
            asked[0][0]
        );
    }

    #[tokio::test]
    async fn vectors_of_another_size_fail_and_name_both_sizes() {
        let provider = StubEmbeddings::replying(Err(ProviderError::DimensionMismatch {
            expected: 8,
            got: 4,
        }));

        let check = check_embeddings(&provider, "emb-prod", &ProviderKind::Azure).await;

        assert_eq!(check.status, Status::Fail);
        assert_eq!(
            check.message,
            "deployment \"emb-prod\" makes vectors of 4 numbers, but EMBEDDING_DIMENSIONS is 8"
        );
        assert_eq!(
            check.hint.as_deref(),
            Some(
                "set EMBEDDING_DIMENSIONS=4 and ingest again with --recreate-collection, or use a deployment that makes 8"
            )
        );
    }

    #[tokio::test]
    async fn a_request_that_fails_shows_what_went_wrong_and_which_settings_to_check() {
        let provider = StubEmbeddings::replying(Err(ProviderError::RequestFailed(
            "401 Unauthorized: invalid subscription key".to_string(),
        )));

        let check = check_embeddings(&provider, "emb-prod", &ProviderKind::Azure).await;

        assert_eq!(check.status, Status::Fail);
        assert_eq!(
            check.message,
            "deployment \"emb-prod\" did not answer: request to the model failed: 401 Unauthorized: invalid subscription key"
        );
        assert_eq!(
            check.hint.as_deref(),
            Some(
                "check AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_API_KEY and AZURE_OPENAI_EMBEDDING_DEPLOYMENT (the name of the deployment, not of the model)"
            )
        );
    }

    #[tokio::test]
    async fn any_other_error_of_the_provider_fails_the_check_too() {
        let provider = StubEmbeddings::replying(Err(ProviderError::CountMismatch {
            expected: 1,
            got: 0,
        }));

        let check = check_embeddings(&provider, "emb-prod", &ProviderKind::Azure).await;

        assert_eq!(check.status, Status::Fail);
        assert!(
            check
                .message
                .starts_with("deployment \"emb-prod\" did not answer: "),
            "got {:?}",
            check.message
        );
    }

    #[tokio::test]
    async fn an_answer_without_a_vector_fails_instead_of_panicking() {
        let provider = StubEmbeddings::replying(Ok(vec![]));

        let check = check_embeddings(&provider, "emb-prod", &ProviderKind::Azure).await;

        assert_eq!(check.status, Status::Fail);
        assert!(
            check.message.contains("emb-prod"),
            "got {:?}",
            check.message
        );
    }

    // The local server has models, not deployments, and the Azure settings are not its own.
    #[tokio::test]
    async fn a_local_embedding_model_that_does_not_answer_gets_the_local_hint() {
        let provider = StubEmbeddings::replying(Err(ProviderError::RequestFailed(
            "connection refused".to_string(),
        )));

        let check = check_embeddings(&provider, "qwen3-embedding-4b", &ProviderKind::Local).await;

        assert_eq!(check.status, Status::Fail);
        assert_eq!(
            check.message,
            "model \"qwen3-embedding-4b\" did not answer: request to the model failed: connection refused"
        );
        let hint = check.hint.expect("a hint");
        assert!(
            hint.contains("LOCAL_AI_URL") && hint.contains("LOCAL_EMBEDDING_MODEL"),
            "got {hint:?}"
        );
        assert!(!hint.contains("AZURE"), "got {hint:?}");
    }

    // The likeliest first mistake: the default size is 1536, the local model makes 2560.
    #[tokio::test]
    async fn local_vectors_of_another_size_suggest_another_model() {
        let provider = StubEmbeddings::replying(Err(ProviderError::DimensionMismatch {
            expected: 1536,
            got: 2560,
        }));

        let check = check_embeddings(&provider, "qwen3-embedding-4b", &ProviderKind::Local).await;

        assert_eq!(
            check.message,
            "model \"qwen3-embedding-4b\" makes vectors of 2560 numbers, but EMBEDDING_DIMENSIONS is 1536"
        );
        assert_eq!(
            check.hint.as_deref(),
            Some(
                "set EMBEDDING_DIMENSIONS=2560 and ingest again with --recreate-collection, or use a model that makes 1536"
            )
        );
    }

    // ---- the chat ----

    #[tokio::test]
    async fn a_local_chat_model_that_does_not_answer_gets_the_local_hint() {
        let chat = StubChat::replying(Err(ProviderError::NoAnswer));

        let check = check_chat(&chat, "qwen-general", &ProviderKind::Local).await;

        assert_eq!(check.status, Status::Fail);
        assert!(
            check
                .message
                .starts_with("model \"qwen-general\" did not answer: "),
            "got {:?}",
            check.message
        );
        let hint = check.hint.expect("a hint");
        assert!(
            hint.contains("LOCAL_AI_URL") && hint.contains("LOCAL_CHAT_MODEL"),
            "got {hint:?}"
        );
        assert!(!hint.contains("AZURE"), "got {hint:?}");
    }

    const CHAT_HINT: &str = "check AZURE_OPENAI_CHAT_DEPLOYMENT (the name of the deployment, not of the model). It has to support structured outputs: gpt-4o 2024-08-06 or newer, gpt-4.1 or the gpt-5 family, with API version 2024-08-01-preview or newer";

    // A chat provider with one prepared answer that remembers the request it got.
    struct StubChat {
        reply: Mutex<Option<Result<String, ProviderError>>>,
        seen: Mutex<Vec<(Prompt, String, Value)>>,
    }

    impl StubChat {
        fn replying(reply: Result<String, ProviderError>) -> Self {
            Self {
                reply: Mutex::new(Some(reply)),
                seen: Mutex::new(Vec::new()),
            }
        }
    }

    impl ChatProvider for StubChat {
        async fn complete(
            &self,
            prompt: &Prompt,
            schema_name: &str,
            schema: &Value,
        ) -> Result<String, ProviderError> {
            self.seen.lock().unwrap().push((
                prompt.clone(),
                schema_name.to_owned(),
                schema.clone(),
            ));
            self.reply
                .lock()
                .unwrap()
                .take()
                .expect("the check asked more than once")
        }
    }

    fn a_valid_answer() -> String {
        json!({"summary": "Connection test.", "unable_to_answer": true, "steps": []}).to_string()
    }

    #[tokio::test]
    async fn a_reply_in_the_answer_format_is_ok() {
        let chat = StubChat::replying(Ok(a_valid_answer()));

        let check = check_chat(&chat, "chat-prod", &ProviderKind::Azure).await;

        assert_eq!(check.name, "Chat");
        assert_eq!(check.status, Status::Ok);
        assert_ends_with_a_time(
            &check.message,
            "deployment \"chat-prod\" answered in the strict answer format (",
        );
        assert_eq!(check.hint, None);
    }

    // The point of the check: it uses what the query command uses, so a deployment that
    // passes it can write answers.
    #[tokio::test]
    async fn the_request_has_the_real_schema_and_no_passages_and_is_made_once() {
        let chat = StubChat::replying(Ok(a_valid_answer()));

        check_chat(&chat, "chat-prod", &ProviderKind::Azure).await;

        let seen = chat.seen.lock().unwrap();
        assert_eq!(seen.len(), 1, "one request");
        let (prompt, schema_name, schema) = &seen[0];
        assert_eq!(schema_name, SCHEMA_NAME);
        assert_eq!(schema, &answer_schema());
        assert!(
            prompt.user.contains("No passages were found."),
            "got {:?}",
            prompt.user
        );
    }

    #[rstest]
    #[case::not_json("this is not json")]
    #[case::another_shape(r#"{"answer": "ok"}"#)]
    #[case::a_field_missing(r#"{"summary": "x", "steps": []}"#)]
    #[tokio::test]
    async fn a_reply_that_does_not_follow_the_schema_fails_with_the_structured_output_hint(
        #[case] reply: &str,
    ) {
        let chat = StubChat::replying(Ok(reply.to_string()));

        let check = check_chat(&chat, "chat-prod", &ProviderKind::Azure).await;

        assert_eq!(check.status, Status::Fail);
        assert!(
            check
                .message
                .starts_with("deployment \"chat-prod\" answered, but not in the answer format: "),
            "got {:?}",
            check.message
        );
        assert_eq!(check.hint.as_deref(), Some(CHAT_HINT));
    }

    #[rstest]
    #[case::request_failed(ProviderError::RequestFailed("400 Bad Request: response_format is not supported".to_string()))]
    #[case::refused(ProviderError::Refused("no".to_string()))]
    #[case::truncated(ProviderError::Truncated)]
    #[case::filtered(ProviderError::Filtered("hate".to_string()))]
    #[case::no_answer(ProviderError::NoAnswer)]
    #[tokio::test]
    async fn a_request_that_fails_shows_the_error_and_the_structured_output_hint(
        #[case] error: ProviderError,
    ) {
        let written = error.to_string();
        let chat = StubChat::replying(Err(error));

        let check = check_chat(&chat, "chat-prod", &ProviderKind::Azure).await;

        assert_eq!(check.status, Status::Fail);
        assert_eq!(
            check.message,
            format!("deployment \"chat-prod\" did not answer: {written}")
        );
        assert_eq!(check.hint.as_deref(), Some(CHAT_HINT));
    }
}
