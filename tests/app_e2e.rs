// App against a real Qdrant in Docker (the shared throwaway container of tests/common): every
// test uses a collection of its own. Docker has to be running, and two `cargo test` runs must not
// overlap.

mod common;

use std::{path::PathBuf, sync::Arc};

use common::qdrant_url;
use machinery_doc_query::{
    ai::{hash_provider::HashProvider, provider::EmbeddingProvider},
    app::{App, Asked, HASH_NO_CHAT_NOTE},
    chunk::Chunk,
    cli::{ConnectionArgs, ProviderKind},
    config::AzureUse,
    vector_store::qdrant::QdrantStore,
};

const SIZE: u16 = 8;

const TEXTS: [&str; 3] = [
    "Open the drain valve slowly.",
    "Disconnect the mains before you open the cover.",
    "Fill the tank with clean water.",
];

// Settings for the hash provider, made by hand so that neither .env nor the environment of whoever
// runs the tests changes them.
fn hash_args(collection: &str) -> ConnectionArgs {
    ConnectionArgs {
        endpoint: None,
        api_key: None,
        api_version: "2024-08-01-preview".to_string(),
        embedding_deployment: None,
        chat_deployment: None,
        qdrant_url: qdrant_url().to_string(),
        qdrant_api_key: None,
        qdrant_collection: collection.to_string(),
        embedding_dimensions: SIZE,
        provider_kind: ProviderKind::Hash,
        request_timeout_secs: 120,
        max_attempts: 5,
        local_ai_url: None,
        local_embedding_model: None,
        local_chat_model: None,
    }
}

// Stores TEXTS in `collection` the way ingest does, with the vectors of the hash provider.
async fn stored(collection: &str) {
    let store = QdrantStore::connect(qdrant_url(), None).unwrap();
    let provider = HashProvider { dimensions: SIZE };
    let chunks: Vec<Chunk> = TEXTS
        .iter()
        .enumerate()
        .map(|(index, text)| Chunk {
            source_file: PathBuf::from("manual.pdf"),
            page_number: index + 1,
            chunk_index: index,
            text: text.to_string(),
        })
        .collect();
    let vectors = provider.embed(&TEXTS).await.unwrap();
    store
        .ensure_collection(collection, u64::from(SIZE), true)
        .await
        .unwrap();
    store
        .upsert_chunks(collection, &chunks, &vectors)
        .await
        .unwrap();
}

async fn hash_app(collection: &str) -> App {
    App::connect(hash_args(collection), AzureUse::Nothing)
        .await
        .unwrap()
}

fn passages(asked: Asked) -> (Vec<String>, Option<&'static str>) {
    let Asked::Passages { chunks, note } = asked else {
        panic!("expected the passages, got {asked:?}");
    };
    let texts = chunks.into_iter().map(|found| found.chunk.text).collect();
    (texts, note)
}

// The hash provider gives the same vector for the same text, so the passage whose exact text is
// asked comes first.
#[tokio::test]
async fn the_hash_provider_gives_the_passages_best_first_with_its_note() {
    stored("app_best_first").await;
    let app = hash_app("app_best_first").await;

    let asked = app.ask(TEXTS[1], 3, false).await.unwrap();

    let (texts, note) = passages(asked);
    assert_eq!(texts.len(), 3);
    assert_eq!(texts[0], TEXTS[1]);
    assert_eq!(note, Some(HASH_NO_CHAT_NOTE));
}

#[tokio::test]
async fn retrieval_only_gives_top_k_passages_and_no_note() {
    stored("app_top_k").await;
    let app = hash_app("app_top_k").await;

    let asked = app.ask(TEXTS[2], 2, true).await.unwrap();

    let (texts, note) = passages(asked);
    assert_eq!(texts.len(), 2);
    assert_eq!(texts[0], TEXTS[2]);
    assert_eq!(note, None);
}

#[tokio::test]
async fn a_collection_that_was_never_ingested_says_to_run_ingest() {
    let app = hash_app("app_never_ingested").await;

    let err = app.ask("anything", 3, false).await.unwrap_err();

    let chain = format!("{err:#}");
    assert!(
        chain.contains("does not exist. Run ingest first."),
        "got: {chain}"
    );
}

#[tokio::test]
async fn the_provider_kind_is_the_one_of_the_settings() {
    let app = hash_app("app_kind").await;

    assert!(matches!(app.provider_kind(), ProviderKind::Hash));
}

// What a web server does: one App, shared, answering requests that run at the same time on other
// threads. tokio::spawn only accepts it if the App and the future of ask are Send.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn one_app_answers_questions_asked_at_the_same_time() {
    stored("app_shared").await;
    let app = Arc::new(hash_app("app_shared").await);

    let tasks: Vec<_> = TEXTS
        .iter()
        .map(|text| {
            let app = Arc::clone(&app);
            tokio::spawn(async move { app.ask(text, 1, true).await })
        })
        .collect();

    for (task, text) in tasks.into_iter().zip(TEXTS) {
        let (texts, _) = passages(task.await.unwrap().unwrap());
        assert_eq!(texts, [text]);
    }
}
