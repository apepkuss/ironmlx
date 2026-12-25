//! Commit only complete units. Transport fragments are not prosodic boundaries.

#[derive(Debug, PartialEq)]
pub(super) struct Segment {
    pub text: String,
    pub pause_before_ms: u16,
}

#[derive(Default)]
pub(super) struct Text {
    pending: String,
    chars: usize,
    pause: u16,
}

fn is_han(ch: char) -> bool {
    ('\u{3400}'..='\u{9fff}').contains(&ch)
}

/// Han characters, kana and the punctuation that goes with them.
fn is_cjk(ch: char) -> bool {
    is_han(ch) || ('\u{3000}'..='\u{30ff}').contains(&ch) || ('\u{ff00}'..='\u{ffef}').contains(&ch)
}

impl Text {
    pub fn append(&mut self, delta: &str) -> Vec<Segment> {
        let mut out = Vec::new();
        for ch in delta.chars() {
            if ch == '\n' || ch == '\r' {
                self.commit(260, &mut out);
                self.pause = 260;
                continue;
            }
            // Require lookahead for ASCII stops: 3.5, 10.40, U.S., example.org.
            if ch.is_whitespace() && self.period_ends_sentence() {
                self.commit(180, &mut out);
            }
            if self.pending.is_empty()
                && (ch.is_whitespace() || "。！？!?，、；,;”’」』".contains(ch))
            {
                continue;
            }
            // ElevenLabs clients end every message with a space, also where
            // it splits Chinese text, which has no spaces between words.
            if is_cjk(ch) {
                let words = self.pending.trim_end();
                if words.len() < self.pending.len() && words.ends_with(is_cjk) {
                    let length = words.len();
                    self.chars -= self.pending[length..].chars().count();
                    self.pending.truncate(length);
                }
            }
            self.pending.push(ch);
            self.chars += 1;
            let pause = match ch {
                '。' | '！' | '？' | '!' | '?' => 180,
                '；' | ';' => 130,
                '，' if self.chars >= 48 => 85,
                // Don't break 1,000 or 10:30. Long unpunctuated English
                // input can still start at a whitespace boundary.
                _ if ch.is_whitespace()
                    && (self.chars >= 180
                        || (self.chars >= 72 && self.pending.trim_end().ends_with(','))) =>
                {
                    85
                }
                _ if self.chars >= 120 && is_han(ch) => 65,
                _ if self.chars >= 600 => 65,
                _ => continue,
            };
            self.commit(pause, &mut out);
        }
        out
    }

    /// The text ends with a period that ends a sentence unless more of the
    /// same word follows.
    pub fn pending_stop(&self) -> bool {
        self.period_ends_sentence()
            && !self
                .pending
                .trim_end_matches('.')
                .ends_with(|ch: char| ch.is_ascii_digit())
    }

    pub fn commit_stop(&mut self) -> Vec<Segment> {
        let mut out = Vec::new();
        self.commit(180, &mut out);
        out
    }

    fn period_ends_sentence(&self) -> bool {
        let Some(stem) = self.pending.strip_suffix('.') else {
            return false;
        };
        let word = stem.split_whitespace().next_back().unwrap_or_default();
        !(word.len() == 1 && word.as_bytes()[0].is_ascii_alphabetic()
            || matches!(
                word.to_ascii_lowercase().as_str(),
                "mr" | "mrs" | "dr" | "ms" | "prof" | "e.g" | "i.e"
            )
            || (word.contains('.') && word.split('.').all(|part| part.len() == 1)))
    }

    pub fn flush(&mut self) -> Vec<Segment> {
        let mut out = Vec::new();
        self.commit(110, &mut out);
        out
    }

    fn commit(&mut self, pause: u16, out: &mut Vec<Segment>) {
        let text = self.pending.trim();
        // Generated text holds list marks and emoji that have no sound.
        if text.contains(char::is_alphanumeric) {
            out.push(Segment {
                text: text.to_owned(),
                pause_before_ms: self.pause,
            });
            self.pause = pause;
        }
        self.chars = 0;
        self.pending.clear();
    }
}
