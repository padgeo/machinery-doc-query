// Runs the real binary the way a user does: arguments and environment in, text and an
// exit code out. The tests about a Qdrant that is down need no Docker. The others share
// the throwaway container of tests/common, so each of them uses collections of its own.

mod common;

use std::path::{Path, PathBuf};

use assert_cmd::Command;
use common::{client, qdrant_url};
use machinery_doc_query::vector_store::qdrant::QdrantStore;
use predicates::prelude::*;
use qdrant_client::qdrant::ScrollPointsBuilder;
use rstest::rstest;
use tempfile::TempDir;

// Size of the vectors the hash provider makes in these tests.
const HASH_SIZE: u16 = 8;

fn fixtures_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/pdfs")
}

// The binary with exactly the settings given here. It runs in an empty folder with an
// empty environment, so neither a .env file nor the variables of whoever runs the
// tests can change what it does. It uses the hash provider, which needs no Azure setting.
fn machinery(folder: &TempDir, qdrant_url: &str, collection: &str) -> Command {
    let mut command = assert_cmd::cargo::cargo_bin_cmd!("machinery-doc-query");
    command
        .current_dir(folder.path())
        .env_clear()
        .env("QDRANT_URL", qdrant_url)
        .env("QDRANT_COLLECTION", collection)
        .env("EMBEDDING_PROVIDER", "hash")
        .env("EMBEDDING_DIMENSIONS", HASH_SIZE.to_string());
    command
}

// The binary with no Azure setting and no provider chosen: only what a test adds. Like
// `machinery`, it runs in an empty folder with an empty environment.
fn machinery_without_azure(folder: &TempDir, qdrant_url: &str) -> Command {
    let mut command = assert_cmd::cargo::cargo_bin_cmd!("machinery-doc-query");
    command
        .current_dir(folder.path())
        .env_clear()
        .env("QDRANT_URL", qdrant_url)
        .env("QDRANT_COLLECTION", "docs");
    command
}

// The three Azure settings that embeddings need.
fn with_the_embedding_settings(command: &mut Command) -> &mut Command {
    command
        .env(
            "AZURE_OPENAI_ENDPOINT",
            "https://placeholder.openai.azure.com",
        )
        .env("AZURE_OPENAI_API_KEY", "placeholder")
        .env("AZURE_OPENAI_EMBEDDING_DEPLOYMENT", "placeholder")
}

// Ingests tests/fixtures/pdfs with the real binary: two readable manuals (3 chunks in
// all) and one PDF without text, which is skipped.
fn ingest_fixtures(folder: &TempDir, collection: &str) {
    machinery(folder, qdrant_url(), collection)
        .args(["ingest", "--input-dir"])
        .arg(fixtures_dir())
        .assert()
        .success();
}

// The text of one chunk of the collection, read straight from Qdrant.
async fn a_stored_text(collection: &str) -> String {
    let response = client()
        .scroll(
            ScrollPointsBuilder::new(collection)
                .limit(1)
                .with_payload(true),
        )
        .await
        .expect("scroll the collection");
    response.result[0]
        .payload
        .get("text")
        .and_then(|value| value.as_str())
        .expect("the point has a text")
        .to_string()
}

// ---- Qdrant is down (no Docker needed) ----

// Nothing listens on port 1. The advice is the first thing printed, stdout stays empty
// (the client's own "Failed to obtain server version" line used to land there) and the
// exit code is 1.
#[test]
fn query_with_qdrant_down_says_so_and_prints_nothing_to_stdout() {
    let folder = tempfile::tempdir().unwrap();

    machinery(&folder, "http://127.0.0.1:1", "docs")
        .args(["query", "how do I drain the boiler?"])
        .assert()
        .code(1)
        .stdout("")
        .stderr(
            predicate::str::starts_with("Error: Cannot reach Qdrant at http://127.0.0.1:1")
                .and(predicate::str::contains("Is Docker running?")),
        );
}

// ingest asks before it reads a PDF or pays for an embedding, so there is no summary.
#[test]
fn ingest_with_qdrant_down_says_so_before_doing_any_work() {
    let folder = tempfile::tempdir().unwrap();

    machinery(&folder, "http://127.0.0.1:1", "docs")
        .args(["ingest", "--input-dir"])
        .arg(fixtures_dir())
        .assert()
        .code(1)
        .stdout("")
        .stderr(
            predicate::str::starts_with("Error: Cannot reach Qdrant at http://127.0.0.1:1")
                .and(predicate::str::contains("Is Docker running?")),
        );
}

// ---- which settings a command needs (no Docker needed) ----

// Nothing listens on port 1, so a command that got past its settings says it cannot reach
// Qdrant. One that did not says which setting is missing.
const GOT_PAST_THE_SETTINGS: &str = "Error: Cannot reach Qdrant at http://127.0.0.1:1";

// The offline provider makes its own vectors, so it needs nothing from Azure.
#[rstest]
#[case::ingest(&["ingest", "--input-dir", "manuals"])]
#[case::query(&["query", "how do I drain the boiler?"])]
fn the_hash_provider_needs_no_azure_setting(#[case] args: &[&str]) {
    let folder = tempfile::tempdir().unwrap();

    machinery_without_azure(&folder, "http://127.0.0.1:1")
        .env("EMBEDDING_PROVIDER", "hash")
        .args(args)
        .assert()
        .code(1)
        .stdout("")
        .stderr(predicate::str::starts_with(GOT_PAST_THE_SETTINGS));
}

// ingest embeds the passages and never asks the chat model.
#[test]
fn ingest_needs_no_chat_deployment() {
    let folder = tempfile::tempdir().unwrap();
    let mut command = machinery_without_azure(&folder, "http://127.0.0.1:1");

    with_the_embedding_settings(&mut command)
        .args(["ingest", "--input-dir", "manuals"])
        .assert()
        .code(1)
        .stdout("")
        .stderr(predicate::str::starts_with(GOT_PAST_THE_SETTINGS));
}

// Printing the passages asks for an embedding of the question and nothing else.
#[test]
fn query_retrieval_only_needs_no_chat_deployment() {
    let folder = tempfile::tempdir().unwrap();
    let mut command = machinery_without_azure(&folder, "http://127.0.0.1:1");

    with_the_embedding_settings(&mut command)
        .args(["query", "how do I drain the boiler?", "--retrieval-only"])
        .assert()
        .code(1)
        .stdout("")
        .stderr(predicate::str::starts_with(GOT_PAST_THE_SETTINGS));
}

// An answer is written by the chat model, so its deployment is needed. The advice names a
// flag that exists.
#[test]
fn an_answer_needs_the_chat_deployment() {
    let folder = tempfile::tempdir().unwrap();
    let mut command = machinery_without_azure(&folder, "http://127.0.0.1:1");

    with_the_embedding_settings(&mut command)
        .args(["query", "how do I drain the boiler?"])
        .assert()
        .code(1)
        .stdout("")
        .stderr(predicate::str::starts_with(
            "Error: missing azure_openai_chat_deployment: set the AZURE_OPENAI_CHAT_DEPLOYMENT environment variable, add it to .env or pass --chat-deployment",
        ));
}

// With nothing set, the first thing to fix is the endpoint.
#[test]
fn with_no_azure_setting_at_all_the_first_missing_one_is_the_endpoint() {
    let folder = tempfile::tempdir().unwrap();

    machinery_without_azure(&folder, "http://127.0.0.1:1")
        .args(["query", "how do I drain the boiler?"])
        .assert()
        .code(1)
        .stdout("")
        .stderr(predicate::str::starts_with(
            "Error: missing azure_openai_endpoint: set the AZURE_OPENAI_ENDPOINT environment variable, add it to .env or pass --endpoint",
        ));
}

// A variable that is set to nothing (AZURE_OPENAI_API_KEY= in a .env file) is not a key.
#[test]
fn a_blank_api_key_counts_as_missing() {
    let folder = tempfile::tempdir().unwrap();
    let mut command = machinery_without_azure(&folder, "http://127.0.0.1:1");

    with_the_embedding_settings(&mut command)
        .env("AZURE_OPENAI_API_KEY", "   ")
        .env("AZURE_OPENAI_CHAT_DEPLOYMENT", "placeholder")
        .args(["query", "how do I drain the boiler?"])
        .assert()
        .code(1)
        .stdout("")
        .stderr(predicate::str::starts_with(
            "Error: missing azure_openai_api_key: set the AZURE_OPENAI_API_KEY environment variable, add it to .env or pass --api-key",
        ));
}

// ---- input that clap refuses (no Docker needed) ----

// A usage error ends the command with exit code 2 before anything is connected. Nothing
// listens on port 1, so a command that got as far as Qdrant would complain about that
// instead, with exit code 1.
#[rstest]
#[case::top_k_of_zero(&["query", "how do I drain the boiler?", "--top-k", "0"])]
#[case::blank_question(&["query", "   "])]
fn input_clap_refuses_is_a_usage_error_before_anything_is_connected(#[case] args: &[&str]) {
    let folder = tempfile::tempdir().unwrap();

    machinery(&folder, "http://127.0.0.1:1", "docs")
        .args(args)
        .assert()
        .code(2)
        .stdout("")
        .stderr(
            predicate::str::starts_with("error: ")
                .and(predicate::str::contains("Cannot reach Qdrant").not()),
        );
}

// ---- keys in --help (no Docker needed) ----

// --help shows the name of an environment variable and, when it is set, its value. A key in the
// environment, or in a .env file (which is loaded first), must not be printed there.
#[rstest]
#[case::ingest(&["ingest", "--help"])]
#[case::query(&["query", "--help"])]
#[case::doctor(&["doctor", "--help"])]
fn help_does_not_print_the_keys_it_was_given(#[case] args: &[&str]) {
    let folder = tempfile::tempdir().unwrap();

    machinery(&folder, "http://127.0.0.1:1", "docs")
        .env("AZURE_OPENAI_API_KEY", "azure-secret-value")
        .env("QDRANT_API_KEY", "qdrant-secret-value")
        .args(args)
        .assert()
        .success()
        .stdout(
            predicate::str::contains("AZURE_OPENAI_API_KEY")
                .and(predicate::str::contains("QDRANT_API_KEY"))
                .and(predicate::str::contains("azure-secret-value").not())
                .and(predicate::str::contains("qdrant-secret-value").not()),
        );
}

// ---- against the throwaway Qdrant ----

// The stored text is the question, so it has the vector of the chunk it came from (the
// hash provider gives equal texts equal vectors) and that chunk comes first with a
// score of 1. The output is a header naming the provider, and then the results with
// nothing in between (the question is not echoed back). --retrieval-only keeps stderr
// empty: without it the hash provider says on stderr that it has no model to ask.
#[tokio::test]
async fn query_prints_the_stored_chunk_first_under_a_header_naming_the_provider() {
    let folder = tempfile::tempdir().unwrap();
    ingest_fixtures(&folder, "cli_exact");
    let text = a_stored_text("cli_exact").await;
    let first_line = text
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .expect("a chunk has text");

    let assert = machinery(&folder, qdrant_url(), "cli_exact")
        .args(["query", text.as_str(), "--retrieval-only"])
        .assert()
        .success()
        .stderr("");

    let stdout = String::from_utf8(assert.get_output().stdout.clone()).unwrap();
    let mut lines = stdout.lines().filter(|line| !line.is_empty());
    assert_eq!(lines.next(), Some("Provider: hash"));
    let header = lines.next().expect("a first result");
    assert!(
        header.starts_with("1. ") && header.ends_with(", score 1.00"),
        "got {header:?}"
    );
    let indented = format!("   {first_line}");
    assert_eq!(lines.next(), Some(indented.as_str()));
}

// The hash provider has no chat model. A query prints the passages on stdout as it did
// before there was a model, and a single line on stderr says why there is no answer.
#[tokio::test]
async fn query_with_the_hash_provider_prints_the_passages_and_a_note_on_stderr() {
    let folder = tempfile::tempdir().unwrap();
    ingest_fixtures(&folder, "cli_hash_note");

    let assert = machinery(&folder, qdrant_url(), "cli_hash_note")
        .args(["query", "how do I drain the boiler?"])
        .assert()
        .success()
        .stdout(predicate::str::starts_with("Provider: hash\n1. "));

    let stderr = String::from_utf8(assert.get_output().stderr.clone()).unwrap();
    assert_eq!(stderr.lines().count(), 1, "got {stderr:?}");
    assert!(stderr.contains("hash"), "got {stderr:?}");
}

// --top-k reaches the search: with 3 passages stored, asking for 1 prints one.
#[tokio::test]
async fn query_prints_no_more_passages_than_top_k_asks_for() {
    let folder = tempfile::tempdir().unwrap();
    ingest_fixtures(&folder, "cli_top_k");

    machinery(&folder, qdrant_url(), "cli_top_k")
        .args(["query", "how do I drain the boiler?", "--top-k", "1"])
        .assert()
        .success()
        .stdout(predicate::str::contains("\n1. ").and(predicate::str::contains("\n2. ").not()));
}

// The advice has to be the headline of the error, not the last line of a "Caused by" list.
#[test]
fn a_collection_that_was_never_ingested_is_explained_in_the_first_line_of_the_error() {
    let folder = tempfile::tempdir().unwrap();

    machinery(&folder, qdrant_url(), "cli_never_ingested")
        .args(["query", "how do I drain the boiler?"])
        .assert()
        .code(1)
        .stdout("")
        .stderr(predicate::str::starts_with(
            "Error: Collection \"cli_never_ingested\" does not exist. Run ingest first.",
        ));
}

// Nothing found is a normal answer: exit code 0 and a sentence, not an error.
#[tokio::test]
async fn an_empty_collection_is_a_normal_answer() {
    let folder = tempfile::tempdir().unwrap();
    QdrantStore::connect(qdrant_url(), None)
        .unwrap()
        .ensure_collection("cli_empty", u64::from(HASH_SIZE), false)
        .await
        .unwrap();

    machinery(&folder, qdrant_url(), "cli_empty")
        .args(["query", "how do I drain the boiler?", "--retrieval-only"])
        .assert()
        .success()
        .stdout(
            predicate::str::starts_with("Provider: hash")
                .and(predicate::str::contains("No matching passages found.")),
        )
        .stderr("");
}
