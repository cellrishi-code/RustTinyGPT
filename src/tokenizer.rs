use std::collections::BTreeSet;
use std::fs;
use std::io::{self, BufRead, BufReader, Write};
use std::path::Path;

/// Common tokenizer interface so a future BPE tokenizer can replace `CharTokenizer`.
pub trait Tokenizer {
    fn vocab_size(&self) -> usize;
    fn encode(&self, text: &str) -> Vec<usize>;
    fn decode(&self, tokens: &[usize]) -> String;
    fn unk_id(&self) -> usize;
    fn name(&self) -> &str;
}

/// Character-level tokenizer with a reserved `<unk>` token at ID 0.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CharTokenizer {
    id_to_char: Vec<char>,
    char_to_id: Vec<(char, usize)>,
}

impl CharTokenizer {
    pub const UNK_TOKEN_ID: usize = 0;
    pub const UNK_REPLACEMENT: char = '\u{FFFD}';

    /// Builds a deterministic sorted vocabulary from a training corpus.
    /// ID 0 is reserved for `<unk>`; all distinct characters in `text`
    /// receive IDs `1..=N` in sorted Unicode scalar order.
    pub fn from_text(text: &str) -> Self {
        let mut unique_chars = BTreeSet::new();
        for ch in text.chars() {
            unique_chars.insert(ch);
        }

        let mut id_to_char = Vec::with_capacity(unique_chars.len() + 1);
        id_to_char.push(Self::UNK_REPLACEMENT);
        for ch in unique_chars {
            id_to_char.push(ch);
        }

        Self::from_id_to_char(id_to_char)
    }

    /// Reconstructs a `CharTokenizer` from an ordered list of characters (index 0 = `<unk>`).
    pub fn from_id_to_char(id_to_char: Vec<char>) -> Self {
        assert!(
            !id_to_char.is_empty(),
            "Vocabulary must contain at least the <unk> token"
        );
        let mut char_to_id = Vec::with_capacity(id_to_char.len().saturating_sub(1));
        for (idx, &ch) in id_to_char.iter().enumerate().skip(1) {
            char_to_id.push((ch, idx));
        }
        char_to_id.sort_by_key(|&(ch, _)| ch);
        Self {
            id_to_char,
            char_to_id,
        }
    }

    /// Looks up the token ID for a character, returning `UNK_TOKEN_ID` if unseen.
    #[inline]
    pub fn encode_char(&self, ch: char) -> usize {
        match self.char_to_id.binary_search_by_key(&ch, |&(c, _)| c) {
            Ok(pos) => self.char_to_id[pos].1,
            Err(_) => Self::UNK_TOKEN_ID,
        }
    }

    /// Returns the underlying ordered vocabulary slice (index 0 is `<unk>`).
    pub fn vocab_chars(&self) -> &[char] {
        &self.id_to_char
    }

    /// Saves the vocabulary to disk using an unambiguous codepoint format.
    pub fn save(&self, path: &Path) -> io::Result<()> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let mut file = fs::File::create(path)?;
        writeln!(file, "RUST_TINY_GPT_VOCAB_V1\tchar\t{}", self.id_to_char.len())?;
        for (id, &ch) in self.id_to_char.iter().enumerate() {
            if id == Self::UNK_TOKEN_ID {
                writeln!(file, "{}\tUNK", id)?;
            } else {
                writeln!(file, "{}\t{:X}", id, ch as u32)?;
            }
        }
        Ok(())
    }

    /// Loads a vocabulary file previously saved with `CharTokenizer::save`.
    pub fn load(path: &Path) -> io::Result<Self> {
        let file = fs::File::open(path)?;
        let reader = BufReader::new(file);
        let mut lines = reader.lines();

        let header = lines
            .next()
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "Empty vocab file"))??;
        let parts: Vec<&str> = header.split('\t').collect();
        if parts.len() != 3 || parts[0] != "RUST_TINY_GPT_VOCAB_V1" || parts[1] != "char" {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Invalid vocab header: {}", header),
            ));
        }
        let expected_len: usize = parts[2].parse().map_err(|_| {
            io::Error::new(io::ErrorKind::InvalidData, "Invalid vocab size in header")
        })?;

        let mut id_to_char = Vec::with_capacity(expected_len);
        for line_res in lines {
            let line = line_res?;
            if line.trim().is_empty() {
                continue;
            }
            let cols: Vec<&str> = line.split('\t').collect();
            if cols.len() != 2 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("Malformed vocab entry: {}", line),
                ));
            }
            let id: usize = cols[0].parse().map_err(|_| {
                io::Error::new(io::ErrorKind::InvalidData, "Invalid token ID in vocab")
            })?;
            if id != id_to_char.len() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Non-sequential token IDs in vocab",
                ));
            }
            if cols[1] == "UNK" {
                id_to_char.push(Self::UNK_REPLACEMENT);
            } else {
                let code = u32::from_str_radix(cols[1], 16).map_err(|_| {
                    io::Error::new(io::ErrorKind::InvalidData, "Invalid hex codepoint in vocab")
                })?;
                let ch = char::from_u32(code).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, "Invalid Unicode scalar in vocab")
                })?;
                id_to_char.push(ch);
            }
        }

        if id_to_char.len() != expected_len {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "Vocab length mismatch: expected {}, got {}",
                    expected_len,
                    id_to_char.len()
                ),
            ));
        }

        Ok(Self::from_id_to_char(id_to_char))
    }
}

impl Tokenizer for CharTokenizer {
    fn vocab_size(&self) -> usize {
        self.id_to_char.len()
    }

    fn encode(&self, text: &str) -> Vec<usize> {
        text.chars().map(|ch| self.encode_char(ch)).collect()
    }

    fn decode(&self, tokens: &[usize]) -> String {
        let mut out = String::with_capacity(tokens.len());
        for &id in tokens {
            if let Some(&ch) = self.id_to_char.get(id) {
                out.push(ch);
            } else {
                out.push(Self::UNK_REPLACEMENT);
            }
        }
        out
    }

    fn unk_id(&self) -> usize {
        Self::UNK_TOKEN_ID
    }

    fn name(&self) -> &str {
        "char"
    }
}
