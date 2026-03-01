mod data_pipeline;
mod model;
mod training;
mod inference;

use std::env;

fn main() {
    let args: Vec<String> = env::args().collect();
    
    if args.len() < 2 {
        println!("CPUT Calendar Q&A System");
        println!("Usage:");
        println!("  {} train              - Train the model", args[0]);
        println!("  {} ask \"<question>\"   - Ask a question", args[0]);
        return;
    }

    match args[1].as_str() {
    "train" => {
    println!("Starting training pipeline...");
    training::run_training();
    }
    "ask" => {
        if args.len() < 3 {
            println!("Please provide a question: {} ask \"your question\"", args[0]);
            return;
        }
        let question = &args[2];
        inference::answer_question(question);
    }
    _ => {
        println!("Unknown command: {}", args[1]);
    }
}
}