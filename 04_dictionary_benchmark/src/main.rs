//! Dictionary Benchmark: tokenize 2.78M Ukrainian words × 4 scripts × 8 tokenizers.
//! Full Rust implementation for speed. Outputs CSV for analysis.

use rayon::prelude::*;
use std::collections::HashMap;
use std::fs;
use std::io::Write;
use std::path::Path;
use std::time::Instant;
use tokenizers::Tokenizer;

/// Ukrainian romanization systems (character-level mapping)
fn build_romanization_tables() -> HashMap<&'static str, HashMap<char, &'static str>> {
    let mut systems = HashMap::new();

    // KMU 55 (passport standard)
    let kmu: HashMap<char, &str> = [
        ('а', "a"), ('б', "b"), ('в', "v"), ('г', "h"), ('ґ', "g"),
        ('д', "d"), ('е', "e"), ('є', "ye"), ('ж', "zh"), ('з', "z"),
        ('и', "y"), ('і', "i"), ('ї', "yi"), ('й', "i"), ('к', "k"),
        ('л', "l"), ('м', "m"), ('н', "n"), ('о', "o"), ('п', "p"),
        ('р', "r"), ('с', "s"), ('т', "t"), ('у', "u"), ('ф', "f"),
        ('х', "kh"), ('ц', "ts"), ('ч', "ch"), ('ш', "sh"), ('щ', "shch"),
        ('ь', ""), ('ю', "yu"), ('я', "ya"), ('\'', ""),
    ].into_iter().collect();
    systems.insert("kmu_55", kmu);

    // DSTU 9112:2021 System A (diacritics)
    let dstu_a: HashMap<char, &str> = [
        ('а', "a"), ('б', "b"), ('в', "v"), ('г', "ğ"), ('ґ', "g"),
        ('д', "d"), ('е', "e"), ('є', "je"), ('ж', "ž"), ('з', "z"),
        ('и', "y"), ('і', "i"), ('ї', "ji"), ('й', "j"), ('к', "k"),
        ('л', "l"), ('м', "m"), ('н', "n"), ('о', "o"), ('п', "p"),
        ('р', "r"), ('с', "s"), ('т', "t"), ('у', "u"), ('ф', "f"),
        ('х', "x"), ('ц', "c"), ('ч', "č"), ('ш', "š"), ('щ', "šč"),
        ('ь', "j"), ('ю', "ju"), ('я', "ja"), ('\'', ""),
    ].into_iter().collect();
    systems.insert("dstu_a", dstu_a);

    // DSTU 9112:2021 System B (digraphs)
    let dstu_b: HashMap<char, &str> = [
        ('а', "a"), ('б', "b"), ('в', "v"), ('г', "gh"), ('ґ', "g"),
        ('д', "d"), ('е', "e"), ('є', "je"), ('ж', "zh"), ('з', "z"),
        ('и', "y"), ('і', "i"), ('ї', "ji"), ('й', "j"), ('к', "k"),
        ('л', "l"), ('м', "m"), ('н', "n"), ('о', "o"), ('п', "p"),
        ('р', "r"), ('с', "s"), ('т', "t"), ('у', "u"), ('ф', "f"),
        ('х', "kh"), ('ц', "c"), ('ч', "ch"), ('ш', "sh"), ('щ', "shch"),
        ('ь', "j"), ('ю', "ju"), ('я', "ja"), ('\'', ""),
    ].into_iter().collect();
    systems.insert("dstu_b", dstu_b);

    systems
}

fn romanize(word: &str, table: &HashMap<char, &str>) -> String {
    let mut result = String::with_capacity(word.len() * 2);
    for c in word.chars() {
        if let Some(replacement) = table.get(&c) {
            result.push_str(replacement);
        } else {
            result.push(c);
        }
    }
    result
}

fn strip_stress(text: &str) -> String {
    text.replace('\u{0301}', "")
}

fn is_cyrillic_word(word: &str) -> bool {
    word.len() >= 2
        && word.chars().all(|c| {
            matches!(c, 'а'..='я' | 'і' | 'ї' | 'є' | 'ґ' | '\'')
        })
}

struct TokenizerWrapper {
    name: String,
    inner: TokenizerKind,
}

enum TokenizerKind {
    HuggingFace(Tokenizer),
    Tiktoken(tiktoken_rs::CoreBPE),
}

impl TokenizerWrapper {
    fn count(&self, text: &str) -> usize {
        match &self.inner {
            TokenizerKind::HuggingFace(t) => {
                t.encode(text, false).map(|e| e.get_ids().len()).unwrap_or(0)
            }
            TokenizerKind::Tiktoken(t) => t.encode_ordinary(text).len(),
        }
    }
}

fn main() {
    let start = Instant::now();

    // Load dictionary
    let dict_path = "04_dictionary_benchmark/data/stress.txt";
    let alt_path = "03_optimization/data/stress.txt.gz"; // fallback name

    let raw = if Path::new(dict_path).exists() {
        fs::read_to_string(dict_path).expect("Failed to read dictionary")
    } else if Path::new(alt_path).exists() {
        fs::read_to_string(alt_path).expect("Failed to read dictionary")
    } else {
        eprintln!("Dictionary not found at {} or {}", dict_path, alt_path);
        std::process::exit(1);
    };

    let mut words: Vec<String> = raw
        .lines()
        .map(|l| strip_stress(l.trim()).to_lowercase())
        .filter(|w| !w.contains(' ') && is_cyrillic_word(w))
        .collect();
    words.sort();
    words.dedup();

    println!("Dictionary: {} unique words", words.len());

    // Build romanization tables
    let rom_tables = build_romanization_tables();

    // Load tokenizers
    let mut tokenizers: Vec<TokenizerWrapper> = Vec::new();

    // Tiktoken
    for (name, bpe_name) in [("cl100k_base", "cl100k_base"), ("o200k_base", "o200k_base")] {
        match tiktoken_rs::get_bpe_from_model(if bpe_name == "cl100k_base" {
            "gpt-3.5-turbo"
        } else {
            "gpt-4o"
        }) {
            Ok(bpe) => {
                tokenizers.push(TokenizerWrapper {
                    name: name.to_string(),
                    inner: TokenizerKind::Tiktoken(bpe),
                });
                println!("  Loaded: {} (tiktoken)", name);
            }
            Err(e) => eprintln!("  Failed {}: {}", name, e),
        }
    }

    // HuggingFace tokenizers (current models only, no legacy)
    let hf_paths = [
        ("llama4", "ua_token_optimizer/profiler/tokenizer_cache/llama4/tokenizer.json"),
        ("gemma4", "ua_token_optimizer/profiler/tokenizer_cache/gemma4/tokenizer.json"),
        ("qwen3.5", "ua_token_optimizer/profiler/tokenizer_cache/qwen3.5/tokenizer.json"),
        ("mistral", "ua_token_optimizer/profiler/tokenizer_cache/mistral/tokenizer.json"),
        ("grok", "ua_token_optimizer/profiler/tokenizer_cache/grok/tokenizer.json"),
    ];

    for (name, path) in &hf_paths {
        if Path::new(path).exists() {
            match Tokenizer::from_file(path) {
                Ok(t) => {
                    tokenizers.push(TokenizerWrapper {
                        name: name.to_string(),
                        inner: TokenizerKind::HuggingFace(t),
                    });
                    println!("  Loaded: {} (HF)", name);
                }
                Err(e) => eprintln!("  Failed {}: {}", name, e),
            }
        } else {
            eprintln!("  Not found: {} at {}", name, path);
        }
    }

    println!("\nTokenizers loaded: {}", tokenizers.len());
    println!("Scripts: cyrillic, kmu_55, dstu_a, dstu_b");
    println!("Total work: {} words × {} tokenizers × 4 scripts = {} encode ops\n",
        words.len(), tokenizers.len(), words.len() * tokenizers.len() * 4);

    // Prepare all script versions of the corpus as one big string
    let scripts: Vec<(&str, String)> = {
        let cyr = words.join(" ");
        let kmu = words.iter()
            .map(|w| romanize(w, rom_tables.get("kmu_55").unwrap()))
            .collect::<Vec<_>>()
            .join(" ");
        let dstu_a = words.iter()
            .map(|w| romanize(w, rom_tables.get("dstu_a").unwrap()))
            .collect::<Vec<_>>()
            .join(" ");
        let dstu_b = words.iter()
            .map(|w| romanize(w, rom_tables.get("dstu_b").unwrap()))
            .collect::<Vec<_>>()
            .join(" ");
        vec![
            ("cyrillic", cyr),
            ("kmu_55", kmu),
            ("dstu_a", dstu_a),
            ("dstu_b", dstu_b),
        ]
    };

    // Benchmark: count tokens for each script × tokenizer
    let mut results: Vec<(String, String, usize, usize, usize)> = Vec::new(); // (script, tokenizer, tokens, chars, bytes)

    for (script_name, text) in &scripts {
        let chars = text.chars().count();
        let bytes = text.len();

        for tok in &tokenizers {
            let t = Instant::now();
            let tokens = tok.count(text);
            let elapsed = t.elapsed();

            println!("  {:>10} × {:<12} = {:>14} tokens  ({:.2}s)",
                script_name, tok.name, tokens, elapsed.as_secs_f64());

            results.push((
                script_name.to_string(),
                tok.name.clone(),
                tokens,
                chars,
                bytes,
            ));
        }
    }

    // Write CSV results
    let out_path = "04_dictionary_benchmark/results/romanization_full.csv";
    let mut wtr = csv::Writer::from_path(out_path).expect("Failed to create CSV");
    wtr.write_record(["script", "tokenizer", "tokens", "chars", "bytes"]).unwrap();
    for (script, tok, tokens, chars, bytes) in &results {
        wtr.write_record(&[
            script.as_str(),
            tok.as_str(),
            &tokens.to_string(),
            &chars.to_string(),
            &bytes.to_string(),
        ]).unwrap();
    }
    wtr.flush().unwrap();

    // Print summary table
    println!("\n{}", "=".repeat(80));
    println!("RESULTS: 2.78M Ukrainian words × 4 scripts × {} tokenizers", tokenizers.len());
    println!("{}\n", "=".repeat(80));

    // Pivot: script × tokenizer
    let tok_names: Vec<&str> = tokenizers.iter().map(|t| t.name.as_str()).collect();
    print!("{:<12}", "");
    for t in &tok_names {
        print!(" {:>14}", t);
    }
    println!();

    let scripts_order = ["cyrillic", "kmu_55", "dstu_a", "dstu_b"];
    let mut cyrillic_vals: HashMap<String, usize> = HashMap::new();

    for script in &scripts_order {
        print!("{:<12}", script);
        for tok_name in &tok_names {
            let val = results.iter()
                .find(|(s, t, _, _, _)| s == script && t == *tok_name)
                .map(|(_, _, tokens, _, _)| *tokens)
                .unwrap_or(0);
            print!(" {:>14}", val);
            if *script == "cyrillic" {
                cyrillic_vals.insert(tok_name.to_string(), val);
            }
        }
        println!();
    }

    println!("\nChange vs Cyrillic:");
    for script in &["kmu_55", "dstu_a", "dstu_b"] {
        print!("{:<12}", script);
        for tok_name in &tok_names {
            let val = results.iter()
                .find(|(s, t, _, _, _)| s == *script && t == *tok_name)
                .map(|(_, _, tokens, _, _)| *tokens)
                .unwrap_or(0);
            let base = *cyrillic_vals.get(*tok_name).unwrap_or(&1);
            let pct = (val as f64 / base as f64 - 1.0) * 100.0;
            print!(" {:>+13.1}%", pct);
        }
        println!();
    }

    let elapsed = start.elapsed();
    println!("\nTotal time: {:.1}s", elapsed.as_secs_f64());
}
