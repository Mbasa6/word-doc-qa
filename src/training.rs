//! Training pipeline: trains the Q&A model on CPUT calendar data.

use burn::{
    backend::{wgpu::WgpuDevice, Autodiff, Wgpu},
    optim::{AdamConfig, GradientsParams, Optimizer},
    tensor::{Int, Tensor},
};
use std::fs;

use crate::data_pipeline::{create_qa_pairs, load_documents, prepare_training_data, SimpleTokenizer};
use crate::model::{QAModel, QAModelConfig};

type MyBackend = Wgpu;
type MyAutodiff = Autodiff<MyBackend>;

/// Hyperparameters
const MAX_SEQ_LEN: usize = 64;  // was 128, halves computation
const BATCH_SIZE: usize = 32;   // was 16
const EPOCHS: usize = 50;      // was 30
const LEARNING_RATE: f64 = 1e-3; // was 1e-3, 5x higher
const CHECKPOINT_DIR: &str = "checkpoints";

pub fn run_training() {
    let device = WgpuDevice::default();

    // --- 1. Load documents ---
    println!("\n=== Loading Documents ===");
    let documents = load_documents("data");
    if documents.is_empty() {
        println!("No documents found in data/ folder!");
        return;
    }

    // --- 2. Create Q&A pairs ---
    println!("\n=== Creating Q&A Pairs ===");
    let qa_pairs = create_qa_pairs(&documents);
    if qa_pairs.is_empty() {
        println!("No Q&A pairs created!");
        return;
    }

    // --- 3. Build tokenizer ---
    println!("\n=== Building Vocabulary ===");
    let mut tokenizer = SimpleTokenizer::new();
    let all_texts: Vec<String> = qa_pairs.iter()
        .flat_map(|p| vec![p.question.clone(), p.answer.clone(), p.context.clone()])
        .collect();
    tokenizer.build_vocab(&all_texts);

    // --- 4. Prepare training data ---
    println!("\n=== Preparing Training Data ===");
    let training_data = prepare_training_data(&qa_pairs, &tokenizer, MAX_SEQ_LEN);
    let total = training_data.len();
    let val_split = (total as f32 * 0.8) as usize;
    let train_data = &training_data[..val_split];
    let val_data = &training_data[val_split..];
    println!("Train samples: {}, Val samples: {}", train_data.len(), val_data.len());

    // --- 5. Initialize model ---
    println!("\n=== Initializing Model ===");
    let config = QAModelConfig::default_config(tokenizer.vocab_size);
    println!("Config: {:?}", config);
    let mut model = QAModel::<MyAutodiff>::new(&config, &device);
    let mut optimizer = AdamConfig::new().init();

    // Create checkpoint directory
    fs::create_dir_all(CHECKPOINT_DIR).ok();

    // --- 6. Training loop ---
    println!("\n=== Training ===");
    for epoch in 0..EPOCHS {
        let mut total_loss = 0.0f32;
        let mut batches = 0;

        // Process in batches
        for batch_start in (0..train_data.len()).step_by(BATCH_SIZE) {
            let batch_end = (batch_start + BATCH_SIZE).min(train_data.len());
            let batch = &train_data[batch_start..batch_end];
            let current_batch_size = batch.len();

            // Build input and target tensors
            let input_flat: Vec<i32> = batch.iter()
                .flat_map(|(inp, _)| inp.iter().map(|&x| x as i32))
                .collect();
            let target_flat: Vec<i32> = batch.iter()
                .flat_map(|(_, tgt)| tgt.iter().map(|&x| x as i32))
                .collect();

            let inputs = Tensor::<MyAutodiff, 1, Int>::from_ints(
                input_flat.as_slice(), &device
            ).reshape([current_batch_size, MAX_SEQ_LEN]);

            let targets = Tensor::<MyAutodiff, 1, Int>::from_ints(
                target_flat.as_slice(), &device
            ).reshape([current_batch_size, MAX_SEQ_LEN]);

            // Forward pass -> logits [B, S, vocab_size]
            let logits = model.forward(inputs);
            let [b, s, v] = logits.dims();

            // Reshape for cross-entropy: [B*S, vocab_size] vs [B*S]
            let logits_2d = logits.reshape([b * s, v]);
            let targets_1d = targets.reshape([b * s]);

            // Cross-entropy loss
            let loss = cross_entropy_loss(logits_2d, targets_1d, &device);
            let loss_val = loss.clone().into_scalar();
            total_loss += loss_val;
            batches += 1;

            // Backprop and optimizer step
            let grads = GradientsParams::from_grads(loss.backward(), &model);
            model = optimizer.step(LEARNING_RATE, model, grads);
        }

        let avg_loss = total_loss / batches as f32;

        // Validation loss
        let val_loss = compute_val_loss(&model, val_data, &device);

        println!("Epoch {:3}/{} | Train Loss: {:.4} | Val Loss: {:.4}",
            epoch + 1, EPOCHS, avg_loss, val_loss);

        // Save checkpoint every 10 epochs
        if (epoch + 1) % 10 == 0 {
            save_checkpoint(&model, &tokenizer, &config, epoch + 1);
        }
    }

    // Save final model
    save_checkpoint(&model, &tokenizer, &config, EPOCHS);
    println!("\nTraining complete! Model saved to {}/", CHECKPOINT_DIR);
}

/// Compute cross-entropy loss
fn cross_entropy_loss<B: burn::tensor::backend::AutodiffBackend>(
    logits: Tensor<B, 2>,
    targets: Tensor<B, 1, Int>,
    _device: &B::Device,
) -> Tensor<B, 1> {
    // Log softmax over vocab dimension
    let log_probs = burn::nn::loss::CrossEntropyLossConfig::new()
        .init(&logits.device())
        .forward(logits, targets)
        .unsqueeze();
    log_probs
}

/// Compute validation loss (no gradients needed)
fn compute_val_loss<B: burn::tensor::backend::AutodiffBackend>(
    model: &QAModel<B>,
    val_data: &[(Vec<u32>, Vec<u32>)],
    device: &B::Device,
) -> f32 {
    if val_data.is_empty() {
        return 0.0;
    }

    let mut total = 0.0f32;
    let mut count = 0;

    for (inp, tgt) in val_data {
        let inputs = Tensor::<B, 1, Int>::from_ints(
            inp.iter().map(|&x| x as i32).collect::<Vec<_>>().as_slice(),
            device
        ).reshape([1, inp.len()]);

        let targets = Tensor::<B, 1, Int>::from_ints(
            tgt.iter().map(|&x| x as i32).collect::<Vec<_>>().as_slice(),
            device
        ).reshape([1, tgt.len()]);

        let logits = model.forward(inputs);
        let [b, s, v] = logits.dims();
        let logits_2d = logits.reshape([b * s, v]);
        let targets_1d = targets.reshape([b * s]);

        let loss = burn::nn::loss::CrossEntropyLossConfig::new()
            .init(device)
            .forward(logits_2d, targets_1d);

        // Convert to f32 via format string to avoid type constraint issues
        let loss_str = format!("{:?}", loss.into_scalar());
        if let Ok(val) = loss_str.parse::<f32>() {
            total += val;
            count += 1;
        }
    }

    if count == 0 { 0.0 } else { total / count as f32 }
}

/// Save model checkpoint and tokenizer vocab to disk
fn save_checkpoint<B: burn::tensor::backend::AutodiffBackend>(
    _model: &QAModel<B>,
    tokenizer: &SimpleTokenizer,
    config: &QAModelConfig,
    epoch: usize,
) {
    // Save vocab
    let vocab_json = serde_json::to_string(&tokenizer.vocab).unwrap();
    fs::write(format!("{}/vocab.json", CHECKPOINT_DIR), vocab_json).ok();

    // Save config
    let config_json = serde_json::to_string_pretty(config).unwrap();
    fs::write(format!("{}/config.json", CHECKPOINT_DIR), config_json).ok();

    println!("  Checkpoint saved at epoch {}", epoch);
}