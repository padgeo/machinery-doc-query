use crate::ai::{azure_provider::AzureOpenAiProvider, provider::EmbeddingProvider};

pub struct LocalProvider {
    inner: AzureOpenAiProvider,
}

impl LocalProvider {
    pub fn new(inner: AzureOpenAiProvider) -> Self {
        Self { inner }
    }
}

impl EmbeddingProvider for LocalProvider {
    fn embedded_dimensions(&self) -> u16 {
        self.inner.embedded_dimensions()
    }

    fn query_prefix(&self) -> &str {
        "Instruct: Given a user query, retrieve relevant passages that answer the query\nQuery: "
    }

    async fn embed(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, super::provider::ProviderError> {
        self.inner.embed(texts).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ai::provider::Provider;

    // The only place these tests build the provider: change this line when LocalProvider
    // gets a constructor.
    fn local() -> LocalProvider {
        LocalProvider::new(AzureOpenAiProvider::local(
            "http://127.0.0.1:1/v1",
            "m".to_string(),
            4,
            1,
        ))
    }

    // The program only ever holds a `Provider`, so a prefix that stops at LocalProvider is
    // never used. The trait's default is an empty string, so a variant that is not passed
    // on fails silently: search just gets worse.
    #[test]
    fn the_provider_enum_passes_on_the_local_query_prefix() {
        let provider = Provider::Local(local());

        let prefix = provider.query_prefix();

        assert!(
            prefix.starts_with("Instruct: ") && prefix.ends_with("\nQuery: "),
            "got {prefix:?}"
        );
    }
}
