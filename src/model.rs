//! Transformer-based Q&A model architecture.
//! Implements token embeddings, positional embeddings,
//! multi-layer transformer encoder, and output projection.

use burn::{
    module::Module,
    nn::{
        transformer::{TransformerEncoder, TransformerEncoderConfig, TransformerEncoderInput},
        Embedding, EmbeddingConfig, Linear, LinearConfig,
    },
    prelude::*,
};

/// Configuration for the Q&A transformer model
#[derive(Config, Debug)]
pub struct QAModelConfig {
    pub vocab_size: usize,
    pub d_model: usize,     // embedding dimension
    pub n_heads: usize,     // attention heads
    pub n_layers: usize,    // transformer layers (min 6)
    pub d_ff: usize,        // feed-forward dimension
    pub max_seq_len: usize, // max token sequence length
    pub dropout: f64,
}

impl QAModelConfig {
    /// Default configuration
    pub fn default_config(vocab_size: usize) -> Self {
    Self {
        vocab_size,
        d_model: 64,    // was 128, smaller
        n_heads: 4,
        n_layers: 6,
        d_ff: 128,      // was 256, smaller
        max_seq_len: 64,
        dropout: 0.0,   // was 0.1, disable dropout for small dataset
    }
}
}

/// The Q&A transformer model
#[derive(Module, Debug)]
pub struct QAModel<B: Backend> {
    token_embedding: Embedding<B>,
    position_embedding: Embedding<B>,
    transformer: TransformerEncoder<B>,
    output_projection: Linear<B>,
    max_seq_len: usize,
    d_model: usize,
}

impl<B: Backend> QAModel<B> {
    /// Initialize model from config
    pub fn new(config: &QAModelConfig, device: &B::Device) -> Self {
        let token_embedding = EmbeddingConfig::new(config.vocab_size, config.d_model)
            .init(device);

        let position_embedding = EmbeddingConfig::new(config.max_seq_len, config.d_model)
            .init(device);

        let transformer = TransformerEncoderConfig::new(
            config.d_model,
            config.d_ff,
            config.n_heads,
            config.n_layers,
        )
        .with_dropout(config.dropout)
        .init(device);

        let output_projection = LinearConfig::new(config.d_model, config.vocab_size)
            .init(device);

        Self {
            token_embedding,
            position_embedding,
            transformer,
            output_projection,
            max_seq_len: config.max_seq_len,
            d_model: config.d_model,
        }
    }

    /// Forward pass: token_ids -> logits over vocabulary
    pub fn forward(&self, token_ids: Tensor<B, 2, Int>) -> Tensor<B, 3> {
        let [batch_size, seq_len] = token_ids.dims();
        let device = token_ids.device();

        // Token embeddings
        let tok_emb = self.token_embedding.forward(token_ids); // [B, S, D]

        // Positional embeddings
        let positions = Tensor::<B, 1, Int>::arange(0..seq_len as i64, &device)
            .unsqueeze::<2>()                        // [1, S]
            .expand([batch_size, seq_len]);           // [B, S]
        let pos_emb = self.position_embedding.forward(positions); // [B, S, D]

        // Combine embeddings
        let x = tok_emb + pos_emb; // [B, S, D]

        // Transformer encoder
        let transformer_input = TransformerEncoderInput::new(x);
        let encoded = self.transformer.forward(transformer_input); // [B, S, D]

        // Project to vocabulary size
        self.output_projection.forward(encoded) // [B, S, vocab_size]
    }
}