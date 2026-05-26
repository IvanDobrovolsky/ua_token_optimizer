use pyo3::prelude::*;
use rayon::prelude::*;
use std::collections::HashMap;
use tokenizers::Tokenizer;

/// Single word's fragmentation profile across a tokenizer.
#[pyclass]
#[derive(Clone)]
struct WordProfile {
    #[pyo3(get)]
    word: String,
    #[pyo3(get)]
    freq: u64,
    #[pyo3(get)]
    chars: usize,
    #[pyo3(get)]
    bytes: usize,
    #[pyo3(get)]
    tokens: usize,
    #[pyo3(get)]
    tokens_per_char: f64,
    #[pyo3(get)]
    total_cost: u64, // freq * tokens
    #[pyo3(get)]
    token_pieces: Vec<String>,
}

/// Result of profiling an entire corpus.
#[pyclass]
#[derive(Clone)]
struct CorpusProfile {
    #[pyo3(get)]
    total_words: u64,
    #[pyo3(get)]
    unique_words: usize,
    #[pyo3(get)]
    total_tokens: u64,
    #[pyo3(get)]
    total_chars: u64,
    #[pyo3(get)]
    total_bytes: u64,
    #[pyo3(get)]
    avg_tokens_per_word: f64,
    #[pyo3(get)]
    words: Vec<WordProfile>,
}

/// Check if a character is Cyrillic (U+0400 - U+04FF).
fn is_cyrillic(c: char) -> bool {
    ('\u{0400}'..='\u{04FF}').contains(&c)
}

/// Extract Cyrillic words (4+ chars, lowercased) from text.
fn extract_words(text: &str) -> HashMap<String, u64> {
    let mut freq: HashMap<String, u64> = HashMap::new();
    let mut current = String::new();

    for c in text.chars() {
        if is_cyrillic(c) || c == '\'' || c == '\u{2019}' {
            current.push(c.to_lowercase().next().unwrap_or(c));
        } else {
            if current.chars().filter(|c| is_cyrillic(*c)).count() >= 4 {
                *freq.entry(current.clone()).or_insert(0) += 1;
            }
            current.clear();
        }
    }
    // Don't forget last word
    if current.chars().filter(|c| is_cyrillic(*c)).count() >= 4 {
        *freq.entry(current).or_insert(0) += 1;
    }

    freq
}

/// Profile a corpus against a tokenizer. This is the hot path — Rust makes it fast.
#[pyfunction]
fn profile_corpus(text: &str, tokenizer_path: &str, min_freq: u64) -> PyResult<CorpusProfile> {
    // Load tokenizer
    let tokenizer = Tokenizer::from_file(tokenizer_path)
        .map_err(|e| PyErr::new::<pyo3::exceptions::PyValueError, _>(format!("Failed to load tokenizer: {}", e)))?;

    // Extract word frequencies
    let word_freq = extract_words(text);

    // Filter by minimum frequency
    let words_to_profile: Vec<(String, u64)> = word_freq
        .into_iter()
        .filter(|(_, freq)| *freq >= min_freq)
        .collect();

    // Profile each word in parallel
    let profiles: Vec<WordProfile> = words_to_profile
        .par_iter()
        .map(|(word, freq)| {
            let encoding = tokenizer.encode(word.as_str(), false).unwrap();
            let tokens = encoding.get_ids().len();
            let pieces: Vec<String> = encoding.get_tokens().iter().map(|s| s.to_string()).collect();
            let chars = word.chars().count();
            let bytes = word.len(); // UTF-8 byte length

            WordProfile {
                word: word.clone(),
                freq: *freq,
                chars,
                bytes,
                tokens,
                tokens_per_char: tokens as f64 / chars as f64,
                total_cost: *freq * tokens as u64,
                token_pieces: pieces,
            }
        })
        .collect();

    // Compute totals
    let total_words: u64 = profiles.iter().map(|p| p.freq).sum();
    let total_tokens: u64 = profiles.iter().map(|p| p.total_cost).sum();
    let total_chars: u64 = profiles.iter().map(|p| p.chars as u64 * p.freq).sum();
    let total_bytes: u64 = profiles.iter().map(|p| p.bytes as u64 * p.freq).sum();
    let unique_words = profiles.len();
    let avg_tokens_per_word = if total_words > 0 {
        total_tokens as f64 / total_words as f64
    } else {
        0.0
    };

    // Sort by total_cost descending
    let mut sorted_profiles = profiles;
    sorted_profiles.sort_by(|a, b| b.total_cost.cmp(&a.total_cost));

    Ok(CorpusProfile {
        total_words,
        unique_words,
        total_tokens,
        total_chars,
        total_bytes,
        avg_tokens_per_word,
        words: sorted_profiles,
    })
}

/// Find words that could be optimized: high token count, potential for cheaper alternatives.
#[pyfunction]
fn find_expensive_words(
    text: &str,
    tokenizer_path: &str,
    min_tokens: usize,
    min_freq: u64,
    top_k: usize,
) -> PyResult<Vec<WordProfile>> {
    let profile = profile_corpus(text, tokenizer_path, min_freq)?;

    let expensive: Vec<WordProfile> = profile
        .words
        .into_iter()
        .filter(|w| w.tokens >= min_tokens)
        .take(top_k)
        .collect();

    Ok(expensive)
}

/// Compare token cost of a word across multiple tokenizers.
#[pyfunction]
fn compare_word(word: &str, tokenizer_paths: Vec<(String, String)>) -> PyResult<Vec<(String, usize, Vec<String>)>> {
    let mut results = Vec::new();

    for (name, path) in &tokenizer_paths {
        let tokenizer = Tokenizer::from_file(path)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyValueError, _>(format!("{}: {}", name, e)))?;
        let encoding = tokenizer.encode(word, false).unwrap();
        let tokens = encoding.get_ids().len();
        let pieces: Vec<String> = encoding.get_tokens().iter().map(|s| s.to_string()).collect();
        results.push((name.clone(), tokens, pieces));
    }

    Ok(results)
}

/// Suggest cheaper alternatives by testing synonyms against a tokenizer.
#[pyfunction]
fn find_cheaper_synonym(
    word: &str,
    synonyms: Vec<String>,
    tokenizer_path: &str,
) -> PyResult<Vec<(String, usize, i32)>> {
    let tokenizer = Tokenizer::from_file(tokenizer_path)
        .map_err(|e| PyErr::new::<pyo3::exceptions::PyValueError, _>(format!("Failed to load tokenizer: {}", e)))?;

    let original_tokens = tokenizer.encode(word, false).unwrap().get_ids().len();

    let mut results: Vec<(String, usize, i32)> = synonyms
        .par_iter()
        .map(|syn| {
            let syn_tokens = tokenizer.encode(syn.as_str(), false).unwrap().get_ids().len();
            let saving = original_tokens as i32 - syn_tokens as i32;
            (syn.clone(), syn_tokens, saving)
        })
        .filter(|(_, _, saving)| *saving > 0)
        .collect();

    results.sort_by(|a, b| b.2.cmp(&a.2));
    Ok(results)
}

#[pymodule]
fn ua_token_profiler(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(profile_corpus, m)?)?;
    m.add_function(wrap_pyfunction!(find_expensive_words, m)?)?;
    m.add_function(wrap_pyfunction!(compare_word, m)?)?;
    m.add_function(wrap_pyfunction!(find_cheaper_synonym, m)?)?;
    m.add_class::<WordProfile>()?;
    m.add_class::<CorpusProfile>()?;
    Ok(())
}
