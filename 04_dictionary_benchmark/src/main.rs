//! Dictionary Benchmark: tokenize word dictionaries across multiple scripts and tokenizers.
//! Supports: Ukrainian, Serbian, Kazakh, Azerbaijani, Uzbek, Mongolian.
//! Full Rust for speed. Outputs CSV per language.

use std::collections::HashMap;
use std::fs;
use std::io::Write;
use std::path::Path;
use std::time::Instant;
use tokenizers::Tokenizer;

// Ukrainian transliteration via uklatn crate (official DSTU 9112:2021 / KMU 55:2010)
use uklatn;

// Kazakh: Official 2021 Latin alphabet (approved by government decree)
// Source: github.com/talgautb/qazlatyn-db
fn kz_cyr_to_lat() -> HashMap<char, &'static str> {
    [
        ('а',"a"),('ә',"ä"),('б',"b"),('в',"v"),('г',"g"),('ғ',"ğ"),('д',"d"),
        ('е',"e"),('ё',"ö"),('ж',"j"),('з',"z"),('и',"i"),('й',"i"),('к',"k"),
        ('қ',"q"),('л',"l"),('м',"m"),('н',"n"),('ң',"ñ"),('о',"o"),('ө',"ö"),
        ('п',"p"),('р',"r"),('с',"s"),('т',"t"),('у',"u"),('ұ',"ū"),('ү',"ü"),
        ('ф',"f"),('х',"h"),('һ',"h"),('ц',"s"),('ч',"ch"),('ш',"ş"),('щ',"ş"),
        ('ъ',""),('ы',"y"),('і',"ı"),('ь',""),('э',"e"),('ю',"iu"),('я',"ıa"),
    ].into_iter().collect()
}

// Azerbaijani: Official Azerbaijani Latin↔Cyrillic (1991 Latin alphabet law)
// Source: Azerbaijani alphabet Wikipedia, verified against mozillaz/spellchecker
fn az_lat_to_cyr() -> HashMap<char, &'static str> {
    [
        ('a',"а"),('b',"б"),('c',"ҹ"),('ç',"ч"),('d',"д"),('e',"е"),('ə',"ә"),
        ('f',"ф"),('g',"ҝ"),('ğ',"ғ"),('h',"һ"),('x',"х"),('ı',"ы"),('i',"и"),
        ('j',"ж"),('k',"к"),('q',"г"),('l',"л"),('m',"м"),('n',"н"),('o',"о"),
        ('ö',"ө"),('p',"п"),('r',"р"),('s',"с"),('ş',"ш"),('t',"т"),('u',"у"),
        ('ü',"ү"),('v',"в"),('y',"ј"),('z',"з"),
    ].into_iter().collect()
}

// Uzbek: Official Latin alphabet (1993 law, 1995 revision)
// Source: u2b3k/uz-hunspell, verified against Uzbek alphabet Wikipedia
fn uz_cyr_to_lat() -> HashMap<char, &'static str> {
    [
        ('а',"a"),('б',"b"),('в',"v"),('г',"g"),('д',"d"),('е',"e"),('ё',"yo"),
        ('ж',"j"),('з',"z"),('и',"i"),('й',"y"),('к',"k"),('л',"l"),('м',"m"),
        ('н',"n"),('о',"o"),('п',"p"),('р',"r"),('с',"s"),('т',"t"),('у',"u"),
        ('ф',"f"),('х',"x"),('ц',"ts"),('ч',"ch"),('ш',"sh"),('щ',"sh"),
        ('ъ',""),('ы',"i"),('ь',""),('э',"e"),('ю',"yu"),('я',"ya"),
        ('ў',"o'"),('қ',"q"),('ғ',"g'"),('ҳ',"h"),
    ].into_iter().collect()
}

// Mongolian: NO official Latin standard exists. Using BGN/PCGN phonetic romanization.
// This is the weakest mapping — included as control group only.
// Source: BGN/PCGN romanization of Mongolian
fn mn_cyr_to_lat() -> HashMap<char, &'static str> {
    [
        ('а',"a"),('б',"b"),('в',"v"),('г',"g"),('д',"d"),('е',"ye"),('ё',"yo"),
        ('ж',"j"),('з',"z"),('и',"i"),('й',"i"),('к',"k"),('л',"l"),('м',"m"),
        ('н',"n"),('о',"o"),('ө',"ö"),('п',"p"),('р',"r"),('с',"s"),('т',"t"),
        ('у',"u"),('ү',"ü"),('ф',"f"),('х',"kh"),('ц',"ts"),('ч',"ch"),
        ('ш',"sh"),('щ',"sh"),('ъ',""),('ы',"y"),('ь',""),('э',"e"),
        ('ю',"yu"),('я',"ya"),
    ].into_iter().collect()
}

// Serbian: Official Gaj's Latin ↔ Vuk's Cyrillic (bijective 1:1 mapping, 30 letters)
// Digraphs lj→љ, nj→њ, dž→џ are single letters in both scripts.
// Source: Serbian Cyrillic alphabet, standardized 1818 (Vuk Karadžić)
fn sr_lat_to_cyr(word: &str) -> String {
    let map: HashMap<&str, &str> = [
        ("lj","љ"),("nj","њ"),("dž","џ"),
        ("a","а"),("b","б"),("v","в"),("g","г"),("d","д"),("đ","ђ"),
        ("e","е"),("ž","ж"),("z","з"),("i","и"),("j","ј"),("k","к"),
        ("l","л"),("m","м"),("n","н"),("o","о"),("p","п"),("r","р"),
        ("s","с"),("t","т"),("ć","ћ"),("u","у"),("f","ф"),("h","х"),
        ("c","ц"),("č","ч"),("š","ш"),
    ].into_iter().collect();
    let mut result = String::new();
    let chars: Vec<char> = word.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        if i + 1 < chars.len() {
            let di: String = chars[i..=i+1].iter().collect();
            if let Some(cyr) = map.get(di.as_str()) {
                result.push_str(cyr);
                i += 2;
                continue;
            }
        }
        let ch: String = chars[i..=i].iter().collect();
        if let Some(cyr) = map.get(ch.as_str()) {
            result.push_str(cyr);
        } else {
            result.push(chars[i]);
        }
        i += 1;
    }
    result
}

fn romanize(word: &str, table: &HashMap<char, &str>) -> String {
    let mut r = String::with_capacity(word.len() * 2);
    for c in word.chars() {
        if let Some(rep) = table.get(&c) { r.push_str(rep); } else { r.push(c); }
    }
    r
}

fn strip_stress(s: &str) -> String { s.replace('\u{0301}', "") }

// ============================================================
// Tokenizer loading
// ============================================================

enum TokKind {
    HF(Tokenizer),
    Tiktoken(tiktoken_rs::CoreBPE),
}

struct Tok { name: String, kind: TokKind }

impl Tok {
    fn count(&self, text: &str) -> usize {
        match &self.kind {
            TokKind::HF(t) => t.encode(text, false).map(|e| e.get_ids().len()).unwrap_or(0),
            TokKind::Tiktoken(t) => t.encode_ordinary(text).len(),
        }
    }
}

fn load_tokenizers() -> Vec<Tok> {
    let mut v = Vec::new();
    if let Ok(bpe) = tiktoken_rs::get_bpe_from_model("gpt-4o") {
        v.push(Tok { name: "o200k_base".into(), kind: TokKind::Tiktoken(bpe) });
        println!("  o200k_base OK");
    }
    let hf = [
        ("llama4", "ua_token_optimizer/profiler/tokenizer_cache/llama4/tokenizer.json"),
        ("gemma4", "ua_token_optimizer/profiler/tokenizer_cache/gemma4/tokenizer.json"),
        ("qwen3.5", "ua_token_optimizer/profiler/tokenizer_cache/qwen3.5/tokenizer.json"),
        ("mistral", "ua_token_optimizer/profiler/tokenizer_cache/mistral/tokenizer.json"),
        ("grok", "ua_token_optimizer/profiler/tokenizer_cache/grok/tokenizer.json"),
    ];
    for (name, path) in &hf {
        if let Ok(t) = Tokenizer::from_file(path) {
            v.push(Tok { name: name.to_string(), kind: TokKind::HF(t) });
            println!("  {} OK", name);
        } else {
            eprintln!("  {} MISSING at {}", name, path);
        }
    }
    v
}

// ============================================================
// Benchmark a language
// ============================================================

fn bench_lang(
    lang: &str,
    scripts: &[(&str, String)],
    toks: &[Tok],
    out_dir: &Path,
) {
    println!("\n=== {} ===", lang.to_uppercase());

    let mut wtr = csv::Writer::from_path(out_dir.join(format!("{}.csv", lang.to_lowercase())))
        .expect("csv create");
    wtr.write_record(["language", "script", "tokenizer", "tokens", "chars", "bytes"])
        .unwrap();

    // Header
    print!("{:<12}", "");
    for t in toks { print!(" {:>12}", t.name); }
    println!();

    let mut base: HashMap<String, usize> = HashMap::new();

    for (script_name, text) in scripts {
        print!("{:<12}", script_name);
        for t in toks {
            let start = Instant::now();
            let n = t.count(text);
            let elapsed = start.elapsed();

            if script_name == &scripts[0].0 { base.insert(t.name.clone(), n); }
            print!(" {:>12}", n);

            wtr.write_record(&[
                lang, script_name, &t.name,
                &n.to_string(), &text.chars().count().to_string(), &text.len().to_string(),
            ]).unwrap();
        }
        println!();
    }

    // Percentages
    if scripts.len() > 1 {
        for (script_name, text) in scripts.iter().skip(1) {
            print!("{:<12}", format!("Δ {}", script_name));
            for t in toks {
                let n = t.count(text);
                let b = *base.get(&t.name).unwrap_or(&1);
                let pct = (n as f64 / b as f64 - 1.0) * 100.0;
                print!(" {:>+11.1}%", pct);
            }
            println!();
        }
    }

    wtr.flush().unwrap();
}

// ============================================================
// Main
// ============================================================

fn main() {
    let start = Instant::now();
    let out_dir = Path::new("04_dictionary_benchmark/results");
    fs::create_dir_all(out_dir).ok();

    println!("Loading tokenizers...");
    let toks = load_tokenizers();
    println!("{} tokenizers loaded\n", toks.len());

    // --- Ukrainian ---
    let uk_raw = fs::read_to_string("03_optimization/data/stress.txt.gz")
        .or_else(|_| fs::read_to_string("04_dictionary_benchmark/data/stress.txt"))
        .expect("Ukrainian dictionary not found");
    let mut uk_words: Vec<String> = uk_raw.lines()
        .map(|l| strip_stress(l.trim()).to_lowercase())
        .filter(|w| !w.contains(' ') && w.len() >= 2 && w.chars().all(|c|
            matches!(c, 'а'..='я' | 'і' | 'ї' | 'є' | 'ґ' | '\'')))
        .collect();
    uk_words.sort(); uk_words.dedup();
    let uk_cyr = uk_words.join(" ");
    // Use uklatn crate for official Ukrainian romanization (DSTU 9112:2021, KMU 55:2010)
    let uk_kmu_t = uklatn::encode(&uk_cyr, uklatn::Table::Kmu55);
    let uk_da_t = uklatn::encode(&uk_cyr, uklatn::Table::Dstu9112A);
    let uk_db_t = uklatn::encode(&uk_cyr, uklatn::Table::Dstu9112B);
    println!("Ukrainian: {} words", uk_words.len());
    bench_lang("ukrainian", &[
        ("cyrillic", uk_cyr), ("kmu_55", uk_kmu_t),
        ("dstu_a", uk_da_t), ("dstu_b", uk_db_t),
    ], &toks, out_dir);

    // --- Serbian ---
    if let Ok(sr_raw) = fs::read_to_string("04_dictionary_benchmark/data/serbian_latin.txt") {
        let sr_lat_words: Vec<String> = sr_raw.lines().map(|l| l.trim().to_lowercase()).filter(|w| w.len() >= 2).collect();
        let sr_lat = sr_lat_words.join(" ");
        let sr_cyr: String = sr_lat_words.iter().map(|w| sr_lat_to_cyr(w)).collect::<Vec<_>>().join(" ");
        println!("\nSerbian: {} words", sr_lat_words.len());
        bench_lang("serbian", &[("latin", sr_lat), ("cyrillic", sr_cyr)], &toks, out_dir);
    }

    // --- Kazakh ---
    if let Ok(kz_raw) = fs::read_to_string("04_dictionary_benchmark/data/kazakh_cyrillic.txt") {
        let tab = kz_cyr_to_lat();
        let kz_cyr_words: Vec<String> = kz_raw.lines().map(|l| l.trim().to_lowercase()).filter(|w| w.len() >= 2).collect();
        let kz_cyr = kz_cyr_words.join(" ");
        let kz_lat: String = kz_cyr_words.iter().map(|w| romanize(w, &tab)).collect::<Vec<_>>().join(" ");
        println!("\nKazakh: {} words", kz_cyr_words.len());
        bench_lang("kazakh", &[("cyrillic", kz_cyr), ("latin", kz_lat)], &toks, out_dir);
    }

    // --- Azerbaijani ---
    if Path::new("/tmp/az_expanded.txt").exists() {
        let tab = az_lat_to_cyr();
        let az_raw = fs::read_to_string("/tmp/az_expanded.txt").unwrap();
        let mut az_lat_words: Vec<String> = az_raw.lines()
            .map(|l| l.trim().to_lowercase())
            .filter(|w| w.len() >= 2 && w.chars().all(|c| c.is_ascii_lowercase() || "çəğıöşü".contains(c)))
            .collect();
        az_lat_words.sort(); az_lat_words.dedup(); az_lat_words.truncate(500_000);
        let az_lat = az_lat_words.join(" ");
        let az_cyr: String = az_lat_words.iter().map(|w| romanize(w, &tab)).collect::<Vec<_>>().join(" ");
        println!("\nAzerbaijani: {} words", az_lat_words.len());
        bench_lang("azerbaijani", &[("latin", az_lat), ("cyrillic", az_cyr)], &toks, out_dir);
    }

    // --- Uzbek ---
    if Path::new("/tmp/uz_cyr_expanded.txt").exists() {
        let tab = uz_cyr_to_lat();
        let uz_raw = fs::read_to_string("/tmp/uz_cyr_expanded.txt").unwrap();
        let mut uz_cyr_words: Vec<String> = uz_raw.lines()
            .map(|l| l.trim().to_lowercase())
            .filter(|w| w.len() >= 2 && w.chars().all(|c|
                matches!(c, 'а'..='я' | 'ў' | 'қ' | 'ғ' | 'ҳ' | 'ё')))
            .collect();
        uz_cyr_words.sort(); uz_cyr_words.dedup(); uz_cyr_words.truncate(500_000);
        let uz_cyr = uz_cyr_words.join(" ");
        let uz_lat: String = uz_cyr_words.iter().map(|w| romanize(w, &tab)).collect::<Vec<_>>().join(" ");
        println!("\nUzbek: {} words", uz_cyr_words.len());
        bench_lang("uzbek", &[("cyrillic", uz_cyr), ("latin", uz_lat)], &toks, out_dir);
    }

    // --- Mongolian ---
    if Path::new("/tmp/mn_expanded.txt").exists() {
        let tab = mn_cyr_to_lat();
        let mn_raw = fs::read_to_string("/tmp/mn_expanded.txt").unwrap();
        let mut mn_cyr_words: Vec<String> = mn_raw.lines()
            .map(|l| l.trim().to_lowercase())
            .filter(|w| w.len() >= 2 && w.chars().all(|c|
                matches!(c, 'а'..='я' | 'ө' | 'ү' | 'ё')))
            .collect();
        mn_cyr_words.sort(); mn_cyr_words.dedup(); mn_cyr_words.truncate(500_000);
        let mn_cyr = mn_cyr_words.join(" ");
        let mn_lat: String = mn_cyr_words.iter().map(|w| romanize(w, &tab)).collect::<Vec<_>>().join(" ");
        println!("\nMongolian: {} words", mn_cyr_words.len());
        bench_lang("mongolian", &[("cyrillic", mn_cyr), ("latin", mn_lat)], &toks, out_dir);
    }

    println!("\nTotal time: {:.1}s", start.elapsed().as_secs_f64());
}
