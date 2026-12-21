// A mock Azure OpenAI for the tests that use the azure provider. It makes the embeddings with
// the hash provider (equal texts get equal vectors, so a question that is the text of a stored
// chunk finds that chunk first) and answers the chat requests with whatever a test has prepared.

use std::{
    future::Future,
    task::{Context, Poll, Waker},
};

use machinery_doc_query::ai::{hash_provider::HashProvider, provider::EmbeddingProvider};
use serde_json::{Value, json};
use wiremock::{
    Mock, MockServer, Request, Respond, ResponseTemplate,
    matchers::{header, method, path, query_param},
};

// Size of the vectors the hash provider makes in these tests.
pub const HASH_SIZE: u16 = 8;
pub const API_KEY: &str = "test-key";
pub const API_VERSION: &str = "2024-08-01-preview";
pub const EMBEDDINGS_PATH: &str = "/openai/deployments/emb-e2e/embeddings";
pub const CHAT_PATH: &str = "/openai/deployments/chat-e2e/chat/completions";

// The vectors of the hash provider. It never waits for anything, so one poll is enough, and
// a mock cannot block on a future anyway.
pub fn embed_now(texts: &[&str]) -> Vec<Vec<f32>> {
    let provider = HashProvider {
        dimensions: HASH_SIZE,
    };
    let mut embedding = std::pin::pin!(provider.embed(texts));
    match embedding
        .as_mut()
        .poll(&mut Context::from_waker(Waker::noop()))
    {
        Poll::Ready(vectors) => vectors.expect("the hash provider cannot fail"),
        Poll::Pending => unreachable!("the hash provider does not wait for anything"),
    }
}

// The embeddings API: one vector per input text, from the hash provider.
pub struct HashEmbeddings;

impl Respond for HashEmbeddings {
    fn respond(&self, request: &Request) -> ResponseTemplate {
        let body: Value = request.body_json().expect("the request body is JSON");
        let texts: Vec<&str> = match &body["input"] {
            Value::String(text) => vec![text.as_str()],
            Value::Array(texts) => texts
                .iter()
                .map(|text| text.as_str().expect("an input is a text"))
                .collect::<Vec<_>>(),
            other => panic!("unexpected input: {other}"),
        };
        let data: Vec<Value> = embed_now(&texts)
            .into_iter()
            .enumerate()
            .map(|(index, embedding)| {
                json!({"object": "embedding", "index": index, "embedding": embedding})
            })
            .collect();
        ResponseTemplate::new(200).set_body_json(json!({
            "object": "list",
            "model": "text-embedding-3-small",
            "data": data,
            "usage": {"prompt_tokens": 1, "total_tokens": 1}
        }))
    }
}

// A chat completion with every field the client insists on. `message` is the part that varies.
pub fn completion(message: Value) -> ResponseTemplate {
    ResponseTemplate::new(200).set_body_json(json!({
        "id": "chatcmpl-e2e",
        "object": "chat.completion",
        "created": 1_700_000_000_u32,
        "model": "gpt-4o-2024-08-06",
        "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
    }))
}

// The model follows the schema: its `content` is the answer, as JSON text.
pub fn model_says(answer: &Value) -> ResponseTemplate {
    completion(json!({"role": "assistant", "content": answer.to_string()}))
}

pub fn model_refuses(why: &str) -> ResponseTemplate {
    completion(json!({"role": "assistant", "content": null, "refusal": why}))
}

pub fn azure_rejects(status: u16, code: &str, message: &str) -> ResponseTemplate {
    ResponseTemplate::new(status)
        .set_body_json(json!({"error": {"code": code, "message": message}}))
}

// The mock Azure: the embeddings come from the hash provider and every chat request gets
// `chat` as its answer. `chat_requests` is how many of them the test expects. It is checked
// when the server is dropped at the end of the test, so 0 means "never asked".
pub async fn azure(chat: ResponseTemplate, chat_requests: u64) -> MockServer {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path(EMBEDDINGS_PATH))
        .and(query_param("api-version", API_VERSION))
        .and(header("api-key", API_KEY))
        .respond_with(HashEmbeddings)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path(CHAT_PATH))
        .and(query_param("api-version", API_VERSION))
        .and(header("api-key", API_KEY))
        .respond_with(chat)
        .expect(chat_requests)
        .mount(&server)
        .await;
    server
}
