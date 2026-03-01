//! Data pipeline: loads .docx files, extracts text, creates Q&A pairs,
//! and prepares data for training.

use docx_rs::*;
use std::collections::HashMap;
use std::fs;
use std::path::Path;

/// A single Q&A training example
#[derive(Debug, Clone)]
pub struct QAPair {
    pub question: String,
    pub answer: String,
    pub context: String,
}

/// Simple word-level tokenizer
pub struct SimpleTokenizer {
    pub vocab: HashMap<String, u32>,
    pub id_to_token: HashMap<u32, String>,
    pub vocab_size: usize,
}

impl SimpleTokenizer {
    /// Special token IDs
    pub const PAD_ID: u32 = 0;
    pub const UNK_ID: u32 = 1;
    pub const SEP_ID: u32 = 2;
    pub const CLS_ID: u32 = 3;

    pub fn new() -> Self {
        let mut vocab = HashMap::new();
        let mut id_to_token = HashMap::new();

        // Add special tokens
        vocab.insert("[PAD]".to_string(), 0);
        vocab.insert("[UNK]".to_string(), 1);
        vocab.insert("[SEP]".to_string(), 2);
        vocab.insert("[CLS]".to_string(), 3);
        id_to_token.insert(0, "[PAD]".to_string());
        id_to_token.insert(1, "[UNK]".to_string());
        id_to_token.insert(2, "[SEP]".to_string());
        id_to_token.insert(3, "[CLS]".to_string());

        Self {
            vocab,
            id_to_token,
            vocab_size: 4,
        }
    }

    /// Build vocabulary from text corpus
    pub fn build_vocab(&mut self, texts: &[String]) {
        for text in texts {
            for word in self.tokenize_text(text) {
                if !self.vocab.contains_key(&word) {
                    let id = self.vocab_size as u32;
                    self.vocab.insert(word.clone(), id);
                    self.id_to_token.insert(id, word);
                    self.vocab_size += 1;
                }
            }
        }
        println!("Vocabulary size: {}", self.vocab_size);
    }

    /// Split text into lowercase word tokens
    fn tokenize_text(&self, text: &str) -> Vec<String> {
        text.to_lowercase()
            .split(|c: char| !c.is_alphanumeric())
            .filter(|s| !s.is_empty())
            .map(|s| s.to_string())
            .collect()
    }

    /// Convert text to token IDs, with max_len padding/truncation
    pub fn encode(&self, text: &str, max_len: usize) -> Vec<u32> {
        let mut ids: Vec<u32> = vec![Self::CLS_ID];
        for word in self.tokenize_text(text) {
            let id = *self.vocab.get(&word).unwrap_or(&Self::UNK_ID);
            ids.push(id);
            if ids.len() >= max_len - 1 {
                break;
            }
        }
        ids.push(Self::SEP_ID);
        // Pad to max_len
        while ids.len() < max_len {
            ids.push(Self::PAD_ID);
        }
        ids
    }

    
    /// Convert token IDs back to text
    #[allow(dead_code)]
    pub fn decode(&self, ids: &[u32]) -> String {
        ids.iter()
            .filter(|&&id| id != Self::PAD_ID && id != Self::CLS_ID && id != Self::SEP_ID)
            .map(|id| self.id_to_token.get(id).cloned().unwrap_or("[UNK]".to_string()))
            .collect::<Vec<_>>()
            .join(" ")
    }
}

/// Extract plain text from a .docx file
/// Extract plain text from a .docx file, including table cells
/// Extract plain text from a .docx file by serializing to JSON and extracting text fields
pub fn extract_text_from_docx(path: &Path) -> Result<String, Box<dyn std::error::Error>> {
    let bytes = fs::read(path)?;
    let docx = read_docx(&bytes)?;
    
    // Serialize the whole document to JSON, then extract all "text" values
    let json = serde_json::to_value(&docx)?;
    let mut text = String::new();
    extract_text_from_json(&json, &mut text);
    Ok(text)
}

/// Recursively walk JSON and collect all string values under "text" keys
fn extract_text_from_json(value: &serde_json::Value, output: &mut String) {
    match value {
        serde_json::Value::Object(map) => {
            for (key, val) in map {
                if key == "text" {
                    if let serde_json::Value::String(s) = val {
                        if !s.trim().is_empty() {
                            output.push_str(s.trim());
                            output.push(' ');
                        }
                    }
                } else {
                    extract_text_from_json(val, output);
                }
            }
        }
        serde_json::Value::Array(arr) => {
            for item in arr {
                extract_text_from_json(item, output);
            }
        }
        _ => {}
    }
}

/// Load all .docx files from a directory
pub fn load_documents(data_dir: &str) -> Vec<(String, String)> {
    let mut documents = Vec::new();
    let path = Path::new(data_dir);
    
    if let Ok(entries) = fs::read_dir(path) {
        for entry in entries.flatten() {
            let file_path = entry.path();
            if file_path.extension().and_then(|e| e.to_str()) == Some("docx") {
                let name = file_path.file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("unknown")
                    .to_string();
                println!("Loading: {}", name);
                match extract_text_from_docx(&file_path) {
                    Ok(text) => {
                        println!("  Extracted {} characters", text.len());
                        documents.push((name, text));
                    }
                    Err(e) => println!("  Error loading {}: {}", name, e),
                }
            }
        }
    }
    documents
}

/// Represents a calendar event with its date
#[derive(Debug, Clone)]
pub struct CalendarEvent {
    pub date: String,   // e.g. "15 January 2024"
    pub event: String,  // e.g. "Higher Degrees Committee (09:00)"
}

/// Extract structured calendar events from document text
/// The calendar text flows as: month heading, then day numbers mixed with event names
pub fn extract_calendar_events(doc_text: &str, year: &str) -> Vec<CalendarEvent> {
    let mut events = Vec::new();
    let months = [
        "january", "february", "march", "april", "may", "june",
        "july", "august", "september", "october", "november", "december",
    ];

    let _text_lower = doc_text.to_lowercase();
    let tokens: Vec<&str> = doc_text
        .split_whitespace()
        .collect();

    let mut current_month = String::new();
    let mut current_day = String::new();
    let mut i = 0;

    while i < tokens.len() {
        let tok_lower = tokens[i].to_lowercase();

        // Detect month name
        if let Some(month) = months.iter().find(|&&m| tok_lower.starts_with(m)) {
            current_month = capitalize(month);
            current_day = String::new();
            i += 1;
            continue;
        }

        // Detect a day number (1-31) standing alone
        if let Ok(n) = tokens[i].trim_matches(|c: char| !c.is_numeric()).parse::<u32>() {
            if n >= 1 && n <= 31 && current_month != "" {
                current_day = n.to_string();
                i += 1;
                continue;
            }
        }

        // Collect multi-word event text until we hit a time pattern or next number
        if !current_month.is_empty() && !current_day.is_empty() {
            let mut event_words = Vec::new();

            while i < tokens.len() {
                let t = tokens[i];
                let t_lower = t.to_lowercase();

                // Stop collecting if we hit a new day number
                if let Ok(n) = t.trim_matches(|c: char| !c.is_numeric()).parse::<u32>() {
                    if n >= 1 && n <= 31 {
                        break;
                    }
                }

                // Stop if we hit a new month
                if months.iter().any(|&m| t_lower.starts_with(m)) {
                    break;
                }

                // Stop at day-of-week headers (these are column headers in the table)
                if ["sunday","monday","tuesday","wednesday","thursday","friday","saturday"]
                    .contains(&t_lower.as_str()) {
                    i += 1;
                    continue;
                }

                event_words.push(t);
                i += 1;

                // If we collected a time like (09:00) that ends an event
                if t.contains(":00)") || t.contains(":30)") {
                    break;
                }
            }

            let event_text = event_words.join(" ").trim().to_string();
            if !event_text.is_empty() && event_text.len() > 3 {
                events.push(CalendarEvent {
                    date: format!("{} {} {}", current_day, current_month, year),
                    event: event_text,
                });
            }
            continue;
        }

        i += 1;
    }

    // Deduplicate
    events.dedup_by(|a, b| a.event == b.event && a.date == b.date);
    events
}

fn capitalize(s: &str) -> String {
    let mut c = s.chars();
    match c.next() {
        None => String::new(),
        Some(f) => f.to_uppercase().to_string() + c.as_str(),
    }
}

/// Dynamically generate Q&A pairs from extracted calendar events
pub fn create_qa_pairs(documents: &[(String, String)]) -> Vec<QAPair> {
    let mut pairs = Vec::new();

    for (filename, text) in documents {
        let year = if filename.contains("2024") { "2024" }
                   else if filename.contains("2025") { "2025" }
                   else { "2026" };

        let events = extract_calendar_events(text, year);
        println!("  Extracted {} events from {}", events.len(), filename);

        // Count occurrences of recurring events
        let mut event_counts: std::collections::HashMap<String, Vec<String>> =
            std::collections::HashMap::new();

        for event in &events {
            let key = normalize_event_name(&event.event);
            event_counts.entry(key).or_default().push(event.date.clone());
        }

        // Generate Q&A for each unique event
        for (event_key, dates) in &event_counts {
            if dates.len() == 1 {
    pairs.push(QAPair {
        question: format!("When is {} in {}?", event_key, year),
        answer: format!("{} is on {}.", event_key, dates[0]),
        context: text.chars().take(512).collect(),
    });
    pairs.push(QAPair {
        question: format!("What date is {} in {}?", event_key, year),
        answer: format!("The date of {} in {} is {}.", event_key, year, dates[0]),
        context: text.chars().take(512).collect(),
    });
} else if event_key.to_uppercase().contains("START OF TERM") {
    // Split term starts individually instead of grouping them
    for (i, date) in dates.iter().enumerate() {
        let term_num = i + 1;
        pairs.push(QAPair {
            question: format!("When does Term {} start in {}?", term_num, year),
            answer: format!("Term {} starts on {} in {}.", term_num, date, year),
            context: text.chars().take(512).collect(),
        });
    } else {
                // Multiple occurrences — ask how many times
                let date_list = dates.join(", ");
                pairs.push(QAPair {
                    question: format!("How many times did {} occur in {}?", event_key, year),
                    answer: format!("{} occurred {} times in {} on the following dates: {}.",
                        event_key, dates.len(), year, date_list),
                    context: text.chars().take(512).collect(),
                });
                pairs.push(QAPair {
                    question: format!("When did {} meet in {}?", event_key, year),
                    answer: format!("{} met {} times in {}: {}.",
                        event_key, dates.len(), year, date_list),
                    context: text.chars().take(512).collect(),
                });
            }
        }

        // Always add public holidays (these are fixed by law, not by the doc)
        let holidays = [
            ("New Year's Day",    format!("1 January {}", year)),
            ("Human Rights Day",  format!("21 March {}", year)),
            ("Workers Day",       format!("1 May {}", year)),
            ("Youth Day",         format!("16 June {}", year)),
            ("Heritage Day",      format!("24 September {}", year)),
            ("Christmas Day",     format!("25 December {}", year)),
        ];
        for (holiday, date) in &holidays {
            pairs.push(QAPair {
                question: format!("When is {} in {}?", holiday, year),
                answer: format!("{} is on {}.", holiday, date),
                context: text.chars().take(512).collect(),
            });
        }
    }

    println!("Created {} Q&A pairs total", pairs.len());
    pairs
}

/// Clean up event text into a readable name
fn normalize_event_name(event: &str) -> String {
    // Remove time patterns like (09:00) but keep the full event name
    let cleaned = event
        .split('(')
        .next()
        .unwrap_or(event)
        .trim()
        .to_string();
    
    // Clean up extra whitespace
    cleaned.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Encode all Q&A pairs into token ID sequences for training
pub fn prepare_training_data(
    pairs: &[QAPair],
    tokenizer: &SimpleTokenizer,
    max_len: usize,
) -> Vec<(Vec<u32>, Vec<u32>)> {
    pairs.iter().map(|pair| {
        // Input: [CLS] question [SEP] context
        let input_text = format!("{} {} {}", pair.question, "[SEP]", pair.context);
        let input_ids = tokenizer.encode(&input_text, max_len);
        
        // Target: answer
        let target_ids = tokenizer.encode(&pair.answer, max_len);
        
        (input_ids, target_ids)
    }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tokenizer() {
        let mut tok = SimpleTokenizer::new();
        tok.build_vocab(&[
            "hello world".to_string(),
            "graduation ceremony".to_string(),
        ]);
        let ids = tok.encode("hello world", 10);
        assert_eq!(ids.len(), 10);
    }
}