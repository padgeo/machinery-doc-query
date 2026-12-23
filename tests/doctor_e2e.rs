// Runs `doctor` the way a user does: the real binary, with a mock server playing Azure OpenAI
// and, for some tests, the throwaway Qdrant of tests/common. A test that gives Qdrant a
// closed port (nothing listens on port 1) needs no Docker. The others do: they use
// collections of their own, and have to be run in the foreground, one test run at a time.

mod common;

use std::{
    path::{Path, PathBuf},
    time::Duration,
};

use assert_cmd::{Command, assert::Assert};
use common::{client, qdrant_url};
use machinery_doc_query::{
    chunk::Chunk,
    cli::{ConnectionArgs, ProviderKind},
    config::{AppConfig, AzureUse},
    doctor::{Status, check_qdrant},
    vector_store::qdrant::QdrantStore,
};
use predicates::prelude::*;
use qdrant_client::qdrant::{
    CreateCollectionBuilder, Distance, VectorParamsBuilder, VectorsConfigBuilder,
};
use serde_json::{Value, json};
use tempfile::TempDir;
use wiremock::{
    Mock, MockServer, ResponseTemplate,
    matchers::{header, method, path, query_param},
};

// Size of the vectors in these tests: the hash provider makes them, the mock Azure imitates them.
const VECTOR_SIZE: u16 = 8;
const API_KEY: &str = "doctor-test-key-never-print-me";
const QDRANT_KEY: &str = "doctor-qdrant-key-never-print-me";
const API_VERSION: &str = "2024-08-01-preview";
const EMBEDDINGS_PATH: &str = "/openai/deployments/emb-doc/embeddings";
const CHAT_PATH: &str = "/openai/deployments/chat-doc/chat/completions";
// Nothing listens on port 1.
const NO_QDRANT: &str = "http://127.0.0.1:1";

fn fixtures_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/pdfs")
}

// ---- the mock Azure ----

// An embeddings answer with one vector of `size` numbers: what a request for one text gets.
fn embeddings_of(size: usize) -> ResponseTemplate {
    ResponseTemplate::new(200).set_body_json(json!({
        "object": "list",
        "model": "text-embedding-3-small",
        "data": [{"object": "embedding", "index": 0, "embedding": vec![0.5_f32; size]}],
        "usage": {"prompt_tokens": 1, "total_tokens": 1}
    }))
}

// A chat completion with every field the client insists on, holding `answer` as its text.
fn chat_answering(answer: &Value) -> ResponseTemplate {
    ResponseTemplate::new(200).set_body_json(json!({
        "id": "chatcmpl-doctor",
        "object": "chat.completion",
        "created": 1_700_000_000_u32,
        "model": "gpt-4o-2024-08-06",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": answer.to_string()},
            "finish_reason": "stop"
        }],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
    }))
}

// An answer in the format the schema asks for.
fn a_valid_answer() -> Value {
    json!({"summary": "Connection test.", "unable_to_answer": true, "steps": []})
}

fn azure_rejects(status: u16, code: &str, message: &str) -> ResponseTemplate {
    ResponseTemplate::new(status)
        .set_body_json(json!({"error": {"code": code, "message": message}}))
}

// The mock Azure. Doctor has to ask for the embeddings once and for the chat once, and no
// more: that is checked when the server is dropped at the end of the test.
async fn azure(embeddings: ResponseTemplate, chat: ResponseTemplate) -> MockServer {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path(EMBEDDINGS_PATH))
        .and(query_param("api-version", API_VERSION))
        .and(header("api-key", API_KEY))
        .respond_with(embeddings)
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path(CHAT_PATH))
        .and(query_param("api-version", API_VERSION))
        .and(header("api-key", API_KEY))
        .respond_with(chat)
        .expect(1)
        .mount(&server)
        .await;
    server
}

// ---- the binary ----

// The binary with only the Qdrant address: no Azure setting and no provider chosen. It runs
// in an empty folder with an empty environment, so neither a .env file nor the variables of
// whoever runs the tests can change what it does.
fn bare(folder: &TempDir, qdrant_url: &str) -> Command {
    let mut command = assert_cmd::cargo::cargo_bin_cmd!("machinery-doc-query");
    command
        .current_dir(folder.path())
        .env_clear()
        .env("QDRANT_URL", qdrant_url);
    command
}

// The offline provider, which needs no Azure setting.
fn offline(folder: &TempDir, qdrant_url: &str, collection: &str) -> Command {
    let mut command = bare(folder, qdrant_url);
    command
        .env("QDRANT_COLLECTION", collection)
        .env("EMBEDDING_PROVIDER", "hash")
        .env("EMBEDDING_DIMENSIONS", VECTOR_SIZE.to_string());
    command
}

// The azure provider, with the mock as Azure and every setting in place.
fn with_azure(folder: &TempDir, azure: &MockServer, qdrant_url: &str, collection: &str) -> Command {
    let mut command = bare(folder, qdrant_url);
    command
        .env("AZURE_OPENAI_ENDPOINT", azure.uri())
        .env("AZURE_OPENAI_API_KEY", API_KEY)
        .env("AZURE_OPENAI_API_VERSION", API_VERSION)
        .env("AZURE_OPENAI_EMBEDDING_DEPLOYMENT", "emb-doc")
        .env("AZURE_OPENAI_CHAT_DEPLOYMENT", "chat-doc")
        .env("QDRANT_COLLECTION", collection)
        .env("EMBEDDING_PROVIDER", "azure")
        .env("EMBEDDING_DIMENSIONS", VECTOR_SIZE.to_string());
    command
}

fn stdout_of(assert: &Assert) -> String {
    String::from_utf8(assert.get_output().stdout.clone()).unwrap()
}

// The lines of the report about one check: they start with a tag of 6 characters, a space and
// then the name of the check.
fn lines_of<'a>(stdout: &'a str, name: &str) -> Vec<&'a str> {
    stdout
        .lines()
        .filter(|line| line.len() > 7 && line[7..].starts_with(name))
        .collect()
}

fn line_of<'a>(stdout: &'a str, name: &str) -> &'a str {
    lines_of(stdout, name)
        .first()
        .copied()
        .unwrap_or_else(|| panic!("no line about {name} in\n{stdout}"))
}

// The names of the checks in the order the report shows them: the first word after the tag of
// each line that has one (a hint starts with spaces).
fn names_in_order(stdout: &str) -> Vec<&str> {
    stdout
        .lines()
        .filter(|line| line.starts_with('['))
        .filter_map(|line| line.get(7..)?.split_whitespace().next())
        .collect()
}

// ---- Qdrant is down (no Docker needed) ----

#[test]
fn with_the_hash_provider_and_qdrant_down_only_qdrant_fails() {
    let folder = tempfile::tempdir().unwrap();

    let assert = offline(&folder, NO_QDRANT, "doctor_down")
        .arg("doctor")
        .assert()
        .code(1)
        .stderr(predicate::str::starts_with("Error: 1 check failed."));

    let stdout = stdout_of(&assert);
    assert_eq!(
        names_in_order(&stdout),
        ["Settings", "Qdrant", "Embeddings", "Chat"],
        "{stdout}"
    );
    assert!(
        line_of(&stdout, "Settings").starts_with("[ ok ]"),
        "{stdout}"
    );
    assert!(line_of(&stdout, "Qdrant").starts_with("[FAIL]"), "{stdout}");
    assert!(
        stdout.contains("hint: is Docker running? Start Qdrant with `docker compose up -d`"),
        "{stdout}"
    );
    assert!(
        line_of(&stdout, "Embeddings").starts_with("[skip]"),
        "{stdout}"
    );
    assert!(line_of(&stdout, "Chat").starts_with("[skip]"), "{stdout}");
    assert!(stdout.ends_with("1 check failed.\n"), "{stdout}");
}

// ---- settings that are missing or wrong (no Docker needed) ----

// Doctor shows everything that is missing in one run, not the first thing, and it checks what
// it can: Qdrant does not depend on the Azure settings.
#[test]
fn missing_settings_are_all_listed_and_qdrant_is_still_checked() {
    let folder = tempfile::tempdir().unwrap();

    let assert = bare(&folder, NO_QDRANT)
        .arg("doctor")
        .assert()
        .code(1)
        .stderr(predicate::str::starts_with("Error: 5 checks failed."));

    let stdout = stdout_of(&assert);
    let settings = lines_of(&stdout, "Settings");
    assert_eq!(settings.len(), 4, "{stdout}");
    assert_eq!(
        names_in_order(&stdout),
        [
            "Settings",
            "Settings",
            "Settings",
            "Settings",
            "Qdrant",
            "Embeddings",
            "Chat"
        ],
        "{stdout}"
    );
    assert!(
        settings.iter().all(|line| line.starts_with("[FAIL]")),
        "{stdout}"
    );
    for variable in [
        "AZURE_OPENAI_ENDPOINT",
        "AZURE_OPENAI_API_KEY",
        "AZURE_OPENAI_EMBEDDING_DEPLOYMENT",
        "AZURE_OPENAI_CHAT_DEPLOYMENT",
    ] {
        assert!(stdout.contains(variable), "{variable} is not in\n{stdout}");
    }
    assert!(line_of(&stdout, "Qdrant").starts_with("[FAIL]"), "{stdout}");
    for name in ["Embeddings", "Chat"] {
        let line = line_of(&stdout, name);
        assert!(line.starts_with("[skip]"), "{stdout}");
        assert!(line.contains("settings are missing"), "{stdout}");
    }
    assert!(stdout.ends_with("5 checks failed.\n"), "{stdout}");
}

// Nothing can be connected to a Qdrant URL that is no URL, so nothing else is run. The
// hash provider's two checks keep their own reasons.
#[test]
fn a_malformed_qdrant_url_fails_alone_and_the_other_checks_are_skipped() {
    let folder = tempfile::tempdir().unwrap();

    let assert = offline(&folder, "not a url", "doctor_url")
        .arg("doctor")
        .assert()
        .code(1)
        .stderr(predicate::str::starts_with("Error: 1 check failed."));

    let stdout = stdout_of(&assert);
    let settings = line_of(&stdout, "Settings");
    assert!(
        settings.starts_with("[FAIL]") && settings.contains("invalid Qdrant URL \"not a url\""),
        "{stdout}"
    );
    assert!(
        stdout.contains("hint: use the address of the Qdrant gRPC port"),
        "{stdout}"
    );
    let qdrant = line_of(&stdout, "Qdrant");
    assert!(
        qdrant.starts_with("[skip]") && qdrant.contains("has to be fixed first"),
        "{stdout}"
    );
    assert!(
        line_of(&stdout, "Embeddings").contains("hash provider"),
        "{stdout}"
    );
    assert!(
        line_of(&stdout, "Chat").contains("no chat model"),
        "{stdout}"
    );
    assert!(stdout.ends_with("1 check failed.\n"), "{stdout}");
}

// ---- Azure answers badly (no Docker needed: Qdrant is down in these) ----

// A key is never printed, not Azure's and not Qdrant's, whatever fails and whatever Azure
// quotes back.
#[tokio::test]
async fn no_key_is_ever_printed() {
    let folder = tempfile::tempdir().unwrap();
    let rejection = || {
        azure_rejects(
            401,
            "401",
            "Access denied due to an invalid subscription key",
        )
    };
    let azure = azure(rejection(), rejection()).await;

    let assert = with_azure(&folder, &azure, NO_QDRANT, "doctor_keys")
        .env("QDRANT_API_KEY", QDRANT_KEY)
        .arg("doctor")
        .assert()
        .code(1);

    let stdout = stdout_of(&assert);
    let stderr = String::from_utf8(assert.get_output().stderr.clone()).unwrap();
    for text in [&stdout, &stderr] {
        assert!(
            !text.contains(API_KEY),
            "the Azure key was printed:\n{text}"
        );
        assert!(
            !text.contains(QDRANT_KEY),
            "the Qdrant key was printed:\n{text}"
        );
    }
    for name in ["Embeddings", "Chat"] {
        let line = line_of(&stdout, name);
        assert!(
            line.starts_with("[FAIL]") && line.contains("invalid subscription key"),
            "{stdout}"
        );
    }
}

// One check failing does not stop the next one, and each Azure endpoint is asked exactly once
// (the mock checks that when it is dropped).
#[tokio::test]
async fn each_check_stands_on_its_own() {
    let folder = tempfile::tempdir().unwrap();
    let azure = azure(
        embeddings_of(usize::from(VECTOR_SIZE)),
        azure_rejects(401, "401", "Access denied"),
    )
    .await;

    let assert = with_azure(&folder, &azure, NO_QDRANT, "doctor_independent")
        .arg("doctor")
        .assert()
        .code(1)
        .stderr(predicate::str::starts_with("Error: 2 checks failed."));

    let stdout = stdout_of(&assert);
    assert!(
        line_of(&stdout, "Embeddings").starts_with("[ ok ]"),
        "{stdout}"
    );
    assert!(line_of(&stdout, "Chat").starts_with("[FAIL]"), "{stdout}");
    assert!(line_of(&stdout, "Qdrant").starts_with("[FAIL]"), "{stdout}");
}

// A deployment that makes vectors of another size than the collection needs: both numbers.
#[tokio::test]
async fn vectors_of_another_size_name_both_sizes_and_what_to_set() {
    let folder = tempfile::tempdir().unwrap();
    let azure = azure(embeddings_of(4), chat_answering(&a_valid_answer())).await;

    let assert = with_azure(&folder, &azure, NO_QDRANT, "doctor_size_azure")
        .arg("doctor")
        .assert()
        .code(1);

    let stdout = stdout_of(&assert);
    let line = line_of(&stdout, "Embeddings");
    assert!(
        line.starts_with("[FAIL]")
            && line.contains("makes vectors of 4 numbers, but EMBEDDING_DIMENSIONS is 8"),
        "{stdout}"
    );
    assert!(
        stdout.contains("hint: set EMBEDDING_DIMENSIONS=4"),
        "{stdout}"
    );
}

// A model that cannot do structured outputs: Azure says no to the request, and doctor says
// what the model has to be.
#[tokio::test]
async fn a_model_without_structured_outputs_gets_a_hint_about_them() {
    let folder = tempfile::tempdir().unwrap();
    let azure = azure(
        embeddings_of(usize::from(VECTOR_SIZE)),
        azure_rejects(
            400,
            "BadRequest",
            "response_format of type json_schema is not supported with this model",
        ),
    )
    .await;

    let assert = with_azure(&folder, &azure, NO_QDRANT, "doctor_no_schema")
        .arg("doctor")
        .assert()
        .code(1);

    let stdout = stdout_of(&assert);
    let line = line_of(&stdout, "Chat");
    assert!(
        line.starts_with("[FAIL]") && line.contains("did not answer"),
        "{stdout}"
    );
    assert!(stdout.contains("support structured outputs"), "{stdout}");
}

// Doctor does not wait for minutes or try again and again: the timeout of the run is shortened
// to --request-timeout-secs when that is shorter than 10 s, and it asks once, although
// --max-attempts is 5 by default. The mock counts the requests.
#[tokio::test]
async fn a_slow_azure_times_out_and_is_asked_once() {
    let folder = tempfile::tempdir().unwrap();
    let slow = embeddings_of(usize::from(VECTOR_SIZE)).set_delay(Duration::from_secs(3));
    let azure = azure(slow, chat_answering(&a_valid_answer())).await;

    let assert = with_azure(&folder, &azure, NO_QDRANT, "doctor_slow")
        .args(["doctor", "--request-timeout-secs", "1"])
        .assert()
        .code(1);

    let stdout = stdout_of(&assert);
    let line = line_of(&stdout, "Embeddings");
    assert!(
        line.starts_with("[FAIL]") && line.contains("timed out"),
        "{stdout}"
    );
}

// Azure can ask a client to wait before it tries again. doctor does not wait that long.
#[tokio::test]
async fn doctor_does_not_wait_as_long_as_azure_asks_it_to() {
    let folder = tempfile::tempdir().unwrap();
    let busy = ResponseTemplate::new(429)
        .insert_header("retry-after", "60")
        .set_body_json(json!({"error": {"message": "slow down", "type": "requests"}}));
    let azure = azure(busy, chat_answering(&a_valid_answer())).await;
    let started = std::time::Instant::now();

    let assert = with_azure(&folder, &azure, NO_QDRANT, "doctor_busy")
        .arg("doctor")
        .assert()
        .code(1);

    assert!(started.elapsed() < Duration::from_secs(30));
    let stdout = stdout_of(&assert);
    let line = line_of(&stdout, "Embeddings");
    assert!(line.contains("no answer within 10 s"), "{stdout}");
}

// ---- the local provider (no Docker needed: Qdrant is down in these) ----

// The local server. Doctor has to ask each model once and no more, which is checked when the
// server is dropped at the end of the test.
async fn local_ai(embeddings: ResponseTemplate, chat: ResponseTemplate) -> MockServer {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/embeddings"))
        .respond_with(embeddings)
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(chat)
        .expect(1)
        .mount(&server)
        .await;
    server
}

// The local provider, with the mock as the local server and no Azure setting at all.
fn with_local(folder: &TempDir, server: &MockServer) -> Command {
    let mut command = bare(folder, NO_QDRANT);
    command
        .env("EMBEDDING_PROVIDER", "local")
        .env("LOCAL_AI_URL", format!("{}/v1", server.uri()))
        .env("LOCAL_EMBEDDING_MODEL", "embed-local")
        .env("LOCAL_CHAT_MODEL", "chat-local")
        .env("EMBEDDING_DIMENSIONS", VECTOR_SIZE.to_string());
    command
}

#[test]
fn missing_local_settings_are_all_listed() {
    let folder = tempfile::tempdir().unwrap();

    let assert = bare(&folder, NO_QDRANT)
        .env("EMBEDDING_PROVIDER", "local")
        .arg("doctor")
        .assert()
        .code(1);

    let stdout = stdout_of(&assert);
    assert_eq!(lines_of(&stdout, "Settings").len(), 3, "{stdout}");
    for variable in ["LOCAL_AI_URL", "LOCAL_EMBEDDING_MODEL", "LOCAL_CHAT_MODEL"] {
        assert!(stdout.contains(variable), "{variable} is not in\n{stdout}");
    }
    assert!(!stdout.contains("AZURE_"), "{stdout}");
    for name in ["Embeddings", "Chat"] {
        let line = line_of(&stdout, name);
        assert!(line.contains("settings are missing"), "{stdout}");
    }
}

#[tokio::test]
async fn the_local_provider_needs_no_azure_setting_and_asks_its_own_models() {
    let folder = tempfile::tempdir().unwrap();
    let server = local_ai(
        embeddings_of(usize::from(VECTOR_SIZE)),
        chat_answering(&a_valid_answer()),
    )
    .await;

    // Qdrant is the one thing that is down.
    let assert = with_local(&folder, &server)
        .arg("doctor")
        .assert()
        .code(1)
        .stderr(predicate::str::starts_with("Error: 1 check failed."));

    let stdout = stdout_of(&assert);
    for (name, model) in [("Embeddings", "embed-local"), ("Chat", "chat-local")] {
        let line = line_of(&stdout, name);
        assert!(
            line.starts_with("[ ok ]") && line.contains(model),
            "{stdout}"
        );
    }
}

// The Azure settings may well still be in .env. Choosing local must not send anything to
// Azure: the documents are meant to stay at home, and Azure costs money.
#[tokio::test]
async fn choosing_local_never_calls_azure_even_when_azure_is_configured() {
    let folder = tempfile::tempdir().unwrap();
    let server = local_ai(
        embeddings_of(usize::from(VECTOR_SIZE)),
        chat_answering(&a_valid_answer()),
    )
    .await;
    let azure = MockServer::start().await;

    with_local(&folder, &server)
        .env("AZURE_OPENAI_ENDPOINT", azure.uri())
        .env("AZURE_OPENAI_API_KEY", API_KEY)
        .env("AZURE_OPENAI_EMBEDDING_DEPLOYMENT", "emb-doc")
        .env("AZURE_OPENAI_CHAT_DEPLOYMENT", "chat-doc")
        .arg("doctor")
        .assert()
        .code(1);

    let to_azure = azure.received_requests().await.unwrap();
    assert!(to_azure.is_empty(), "Azure was called: {to_azure:?}");
}

// As with Azure, doctor shortens the wait and asks once. That only works if the settings
// reach the local clients.
#[tokio::test]
async fn a_slow_local_server_times_out_and_each_model_is_asked_once() {
    let folder = tempfile::tempdir().unwrap();
    let slow = Duration::from_secs(3);
    let server = local_ai(
        embeddings_of(usize::from(VECTOR_SIZE)).set_delay(slow),
        chat_answering(&a_valid_answer()).set_delay(slow),
    )
    .await;

    let assert = with_local(&folder, &server)
        .args(["doctor", "--request-timeout-secs", "1"])
        .assert()
        .code(1);

    let stdout = stdout_of(&assert);
    for name in ["Embeddings", "Chat"] {
        let line = line_of(&stdout, name);
        assert!(
            line.starts_with("[FAIL]") && line.contains("timed out"),
            "{stdout}"
        );
    }
}

// A model that has to load first answers later than the 10 seconds Azure is given. This
// test takes that long.
#[tokio::test]
async fn doctor_waits_for_a_local_model_that_is_still_loading() {
    let folder = tempfile::tempdir().unwrap();
    let server = local_ai(
        embeddings_of(usize::from(VECTOR_SIZE)),
        chat_answering(&a_valid_answer()).set_delay(Duration::from_secs(11)),
    )
    .await;

    let assert = with_local(&folder, &server).arg("doctor").assert().code(1);

    let stdout = stdout_of(&assert);
    assert!(line_of(&stdout, "Chat").starts_with("[ ok ]"), "{stdout}");
}

#[test]
fn a_local_url_without_http_is_reported_and_the_model_checks_are_skipped() {
    let folder = tempfile::tempdir().unwrap();

    let assert = bare(&folder, NO_QDRANT)
        .env("EMBEDDING_PROVIDER", "local")
        .env("LOCAL_AI_URL", "localhost:8080/v1")
        .env("LOCAL_EMBEDDING_MODEL", "embed-local")
        .env("LOCAL_CHAT_MODEL", "chat-local")
        .arg("doctor")
        .assert()
        .code(1);

    let stdout = stdout_of(&assert);
    assert!(
        line_of(&stdout, "Settings").contains("invalid local AI URL"),
        "{stdout}"
    );
    for name in ["Embeddings", "Chat"] {
        let line = line_of(&stdout, name);
        assert!(
            line.starts_with("[skip]") && line.contains("local AI URL above"),
            "{stdout}"
        );
    }
}

// ---- against the throwaway Qdrant (Docker) ----

fn config_for(collection: &str) -> AppConfig {
    let args = ConnectionArgs {
        endpoint: None,
        api_key: None,
        api_version: API_VERSION.to_string(),
        embedding_deployment: None,
        chat_deployment: None,
        qdrant_url: qdrant_url().to_string(),
        qdrant_api_key: None,
        qdrant_collection: collection.to_string(),
        embedding_dimensions: VECTOR_SIZE,
        provider_kind: ProviderKind::Hash,
        request_timeout_secs: 5,
        max_attempts: 1,
        local_ai_url: None,
        local_chat_model: None,
        local_embedding_model: None,
    };
    AppConfig::new(args, AzureUse::Nothing).expect("a config without Azure")
}

fn store() -> QdrantStore {
    QdrantStore::connect(qdrant_url(), None).expect("a client")
}

// Everything in place: the collection holds the three passages of the fixture manuals, the
// mock Azure answers, and doctor says so and exits with 0.
#[tokio::test]
async fn with_everything_in_place_doctor_passes() {
    let folder = tempfile::tempdir().unwrap();
    let collection = "doctor_fine";
    offline(&folder, qdrant_url(), collection)
        .args(["ingest", "--input-dir"])
        .arg(fixtures_dir())
        .assert()
        .success();
    let azure = azure(
        embeddings_of(usize::from(VECTOR_SIZE)),
        chat_answering(&a_valid_answer()),
    )
    .await;

    let assert = with_azure(&folder, &azure, qdrant_url(), collection)
        .arg("doctor")
        .assert()
        .success()
        .stderr("");

    let stdout = stdout_of(&assert);
    for name in ["Settings", "Qdrant", "Embeddings", "Chat"] {
        assert!(line_of(&stdout, name).starts_with("[ ok ]"), "{stdout}");
    }
    assert!(
        line_of(&stdout, "Embeddings").contains("deployment \"emb-doc\""),
        "{stdout}"
    );
    assert!(
        line_of(&stdout, "Chat").contains("deployment \"chat-doc\""),
        "{stdout}"
    );
    assert_eq!(
        names_in_order(&stdout),
        ["Settings", "Qdrant", "Embeddings", "Chat"],
        "{stdout}"
    );
    let qdrant = line_of(&stdout, "Qdrant");
    assert!(
        qdrant.contains("reachable at http")
            && qdrant.contains("the collection \"doctor_fine\" holds 3 passages"),
        "{stdout}"
    );
    assert!(stdout.ends_with("All checks passed.\n"), "{stdout}");
}

// A collection that was never ingested is not a failure: the setup is right, there is only
// nothing to ask about yet.
#[tokio::test]
async fn a_collection_that_was_never_ingested_is_a_warning_and_exit_code_0() {
    let folder = tempfile::tempdir().unwrap();
    let azure = azure(
        embeddings_of(usize::from(VECTOR_SIZE)),
        chat_answering(&a_valid_answer()),
    )
    .await;

    let assert = with_azure(&folder, &azure, qdrant_url(), "doctor_never_ingested")
        .arg("doctor")
        .assert()
        .success()
        .stderr("");

    let stdout = stdout_of(&assert);
    let qdrant = line_of(&stdout, "Qdrant");
    assert!(
        qdrant.starts_with("[warn]")
            && qdrant.contains("the collection \"doctor_never_ingested\" does not exist yet"),
        "{stdout}"
    );
    assert!(
        stdout.contains("hint: run `machinery-doc-query ingest"),
        "{stdout}"
    );
    assert!(
        stdout.ends_with("All checks passed, with 1 warning.\n"),
        "{stdout}"
    );
}

// A collection that was built with vectors of another size cannot be asked with these.
#[tokio::test]
async fn a_collection_of_another_vector_size_fails_with_both_sizes() {
    let folder = tempfile::tempdir().unwrap();
    store()
        .ensure_collection("doctor_other_size", 4, false)
        .await
        .unwrap();
    let azure = azure(
        embeddings_of(usize::from(VECTOR_SIZE)),
        chat_answering(&a_valid_answer()),
    )
    .await;

    let assert = with_azure(&folder, &azure, qdrant_url(), "doctor_other_size")
        .arg("doctor")
        .assert()
        .code(1)
        .stderr(predicate::str::starts_with("Error: 1 check failed."));

    let stdout = stdout_of(&assert);
    let qdrant = line_of(&stdout, "Qdrant");
    assert!(
        qdrant.starts_with("[FAIL]")
            && qdrant.contains("holds vectors of 4 numbers, but EMBEDDING_DIMENSIONS is 8"),
        "{stdout}"
    );
    assert!(
        stdout.contains("hint: set EMBEDDING_DIMENSIONS=4, or ingest again with --recreate-collection to rebuild it with 8"),
        "{stdout}"
    );
}

#[tokio::test]
async fn an_empty_collection_is_a_warning() {
    store()
        .ensure_collection("doctor_empty", u64::from(VECTOR_SIZE), false)
        .await
        .unwrap();

    let check = check_qdrant(&config_for("doctor_empty")).await;

    assert_eq!(check.name, "Qdrant");
    assert_eq!(check.status, Status::Warn);
    assert!(
        check
            .message
            .ends_with("; the collection \"doctor_empty\" is empty"),
        "got {:?}",
        check.message
    );
    assert!(check.hint.is_some_and(|hint| hint.contains("ingest")));
}

#[tokio::test]
async fn one_passage_is_not_called_passages() {
    let collection = "doctor_one_passage";
    let store = store();
    store
        .ensure_collection(collection, u64::from(VECTOR_SIZE), false)
        .await
        .unwrap();
    let chunk = Chunk {
        source_file: PathBuf::from("boiler.pdf"),
        page_number: 1,
        chunk_index: 0,
        text: "Open the drain valve.".to_string(),
    };
    store
        .upsert_chunks(collection, &[chunk], &[vec![0.5; usize::from(VECTOR_SIZE)]])
        .await
        .unwrap();

    let check = check_qdrant(&config_for(collection)).await;

    assert_eq!(check.status, Status::Ok);
    assert!(
        check
            .message
            .ends_with("; the collection \"doctor_one_passage\" holds 1 passage"),
        "got {:?}",
        check.message
    );
}

// The server is up and only refuses the name, so sending the user to Docker would be a wrong
// diagnosis. The message has to say what could not be read.
#[tokio::test]
async fn a_collection_name_qdrant_refuses_is_not_blamed_on_docker() {
    let check = check_qdrant(&config_for("a/b")).await;

    assert_eq!(check.name, "Qdrant");
    assert_eq!(check.status, Status::Fail);
    assert!(check.message.contains("\"a/b\""), "got {:?}", check.message);
    assert!(
        !check.message.contains("cannot reach"),
        "got {:?}",
        check.message
    );
    assert!(
        check
            .hint
            .as_deref()
            .is_none_or(|hint| !hint.contains("Docker")),
        "got {:?}",
        check.hint
    );
}

// A collection with named vectors was made by another program: doctor says so and what to do.
#[tokio::test]
async fn a_collection_without_a_plain_vector_fails_with_a_hint() {
    let mut named = VectorsConfigBuilder::default();
    named.add_named_vector_params(
        "text",
        VectorParamsBuilder::new(u64::from(VECTOR_SIZE), Distance::Cosine),
    );
    client()
        .create_collection(CreateCollectionBuilder::new("doctor_named").vectors_config(named))
        .await
        .unwrap();

    let check = check_qdrant(&config_for("doctor_named")).await;

    assert_eq!(check.status, Status::Fail, "{check:?}");
    assert!(check.message.contains("has no plain vector"), "{check:?}");
    let hint = check.hint.unwrap_or_default();
    assert!(hint.contains("--recreate-collection"), "{hint}");
}
