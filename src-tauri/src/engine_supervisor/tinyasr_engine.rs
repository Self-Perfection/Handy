//! TinyASR models (`.tzf`, <https://github.com/dkaraush/tinyasr>) in the worker.
//!
//! tinyasr is a pure-Rust recognizer with its own model format, so it doesn't
//! go through transcribe.cpp. It answers the same requests, though: a run over
//! a whole clip, and a live stream fed as the recording goes. The parent can't
//! tell the two engines apart, so the rest of Handy (live preview, language
//! setting, history) needs nothing of its own for it.
//!
//! A model is a `.tzf` file (gunzipped from the `.tzf.gz` tinyasr publishes).
//! It needs Silero VAD as ONNX, which it looks for next to the model as
//! `silero_vad.onnx`.

use std::io::{self, Write};
use std::path::Path;
use std::sync::mpsc;

use log::{debug, info};
use transcribe_cpp::{
    Capabilities, RunOptions, StreamText, StreamUpdate, TimestampKind, Transcript,
};

use super::protocol::{write_message, LoadedInfo, Request, Response};

/// Extension of a tinyasr model file.
pub const EXTENSION: &str = "tzf";
/// Silero VAD, as ONNX, expected next to the model.
const VAD_FILE: &str = "silero_vad.onnx";
/// Threads for the bigger steps of a pass. tinyasr's own measurements show
/// little gain beyond the performance cores; 4 covers most laptops.
const MAX_THREADS: usize = 4;

/// Whether `path` is a tinyasr model, by its extension.
pub fn is_tinyasr_model(path: &Path) -> bool {
    path.extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case(EXTENSION))
}

/// The languages a model's file name lists: tinyasr names its packs by them,
/// e.g. `en-ru-uk.tzf`. Only a hint for listing the model before it is loaded;
/// the loaded model reports its own.
pub fn languages_from_file_name(path: &Path) -> Vec<String> {
    path.file_stem()
        .and_then(|stem| stem.to_str())
        .map(|stem| {
            stem.split('-')
                .filter(|code| (2..=3).contains(&code.len()))
                .filter(|code| code.chars().all(|c| c.is_ascii_lowercase()))
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default()
}

pub struct TinyEngine {
    models: tinyasr::Models,
}

pub fn load(path: &Path) -> Result<(TinyEngine, LoadedInfo), String> {
    let asr = std::fs::read(path).map_err(|e| format!("Failed to read {}: {e}", path.display()))?;
    let vad_path = path.with_file_name(VAD_FILE);
    let vad = std::fs::read(&vad_path).map_err(|e| {
        format!(
            "tinyasr needs Silero VAD as {} next to the model: {e}",
            vad_path.display()
        )
    })?;
    let mut models = tinyasr::Models::load(tinyasr::Files {
        asr: &asr,
        vad: &vad,
    })
    .map_err(|e| format!("Failed to load tinyasr model: {e}"))?;
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(MAX_THREADS);
    models.set_threads(threads);

    let languages: Vec<String> = models.langs().iter().map(|l| l.to_string()).collect();
    info!(
        "tinyasr model loaded: {} (languages {:?}, {} threads, chunk {} ms)",
        path.display(),
        languages,
        threads,
        models.chunk_ms()
    );
    let info = LoadedInfo {
        arch: "tinyasr".to_string(),
        variant: String::new(),
        backend: "CPU".to_string(),
        device: "CPU".to_string(),
        device_uuid: None,
        on_gpu: false,
        capabilities: Capabilities {
            native_sample_rate: tinyasr::SAMPLE_RATE as i32,
            // With several, the model picks among them (see `langs_for`).
            supports_language_detect: languages.len() > 1,
            languages,
            translate_target_languages: Vec::new(),
            max_timestamp_kind: TimestampKind::Word,
            supports_translate: false,
            supports_streaming: true,
            supports_spec_decode: false,
            max_audio_ms: 0,
        },
        supports_initial_prompt: false,
        // It cuts long audio at pauses itself.
        supports_long_form: true,
        supports_vocabulary: false,
    };
    Ok((TinyEngine { models }, info))
}

impl TinyEngine {
    /// The languages to recognize in: the one asked for if the model has it,
    /// otherwise all of the model's (the model then picks the one it is surest
    /// of, at the cost of a full pass in each).
    fn langs_for(&self, language: Option<&str>) -> Vec<String> {
        let model_langs = self.models.langs();
        match language {
            Some(wanted) => {
                let base = wanted.split(['-', '_']).next().unwrap_or(wanted);
                model_langs
                    .iter()
                    .find(|code| {
                        code.eq_ignore_ascii_case(wanted) || code.eq_ignore_ascii_case(base)
                    })
                    .map(|code| vec![code.to_string()])
                    .unwrap_or_default()
            }
            None => Vec::new(),
        }
    }

    pub fn run(&self, pcm: &[f32], options: &RunOptions) -> Transcript {
        let langs = self.langs_for(options.language.as_deref());
        let langs: Vec<&str> = langs.iter().map(String::as_str).collect();
        let started = std::time::Instant::now();
        let mut transcription =
            tinyasr::Transcription::new(&self.models, pcm, &langs, tinyasr::DEFAULT_BEAM);
        let mut words = Vec::new();
        for piece in transcription.by_ref() {
            words.extend(piece);
        }
        debug!(
            "tinyasr run: {:.1} s of audio in {:.2} s",
            pcm.len() as f32 / tinyasr::SAMPLE_RATE as f32,
            started.elapsed().as_secs_f32()
        );
        transcript(&words, Some(transcription.lang().to_string()))
    }

    /// Serve requests against a live session until it is finalized or reset,
    /// as `worker::serve_stream` does for transcribe.cpp.
    pub(super) fn serve_stream(
        &self,
        options: &RunOptions,
        requests: &mpsc::Receiver<super::worker::Incoming>,
        output: &mut impl Write,
    ) -> io::Result<()> {
        let langs = self.langs_for(options.language.as_deref());
        let langs: Vec<&str> = langs.iter().map(String::as_str).collect();
        let mut session = tinyasr::Session::new(&self.models, &langs, Default::default());
        let mut state = StreamState::default();

        while let Ok(super::worker::Incoming { request, pcm }) = requests.recv() {
            let (response, done) = match request {
                Request::Feed => {
                    state.received += pcm.len();
                    let events = session.push(&pcm);
                    let changed = state.apply(events);
                    let update = state.update(changed, false);
                    let text = changed.then(|| state.text());
                    (Response::Fed { update, text }, false)
                }
                Request::Finalize { want_language } => {
                    let events = session.finish();
                    state.apply(events);
                    state.partial.clear();
                    let update = state.update(true, true);
                    (
                        Response::Finalized {
                            update,
                            text: state.text(),
                            language: want_language.then(|| session.lang().to_string()),
                        },
                        true,
                    )
                }
                Request::StreamReset => (Response::Ok, true),
                _ => (
                    Response::Error("a stream is active; finalize or reset it first".to_string()),
                    false,
                ),
            };
            write_message(output, &response, None)?;
            if done {
                break;
            }
        }
        Ok(())
    }
}

/// A live session's text as tinyasr reports it: final words, and the words
/// not final yet, which each partial replaces.
#[derive(Default)]
struct StreamState {
    committed: Vec<tinyasr::Word>,
    partial: Vec<tinyasr::Word>,
    received: usize,
    revision: i32,
}

impl StreamState {
    /// Applies a push's events; whether the text changed.
    fn apply(&mut self, events: Vec<tinyasr::Event>) -> bool {
        let mut changed = false;
        for event in events {
            match event {
                tinyasr::Event::Commit(words) => {
                    self.committed.extend(words);
                    changed = true;
                }
                tinyasr::Event::Replace(words) => {
                    self.committed = words;
                    changed = true;
                }
                tinyasr::Event::Partial { open, tail } => {
                    self.partial = open;
                    self.partial.extend(tail);
                    changed = true;
                }
                tinyasr::Event::Language(code) => debug!("tinyasr switched to '{}'", code),
                tinyasr::Event::Eou { .. } => {}
            }
        }
        changed
    }

    fn update(&mut self, changed: bool, is_final: bool) -> StreamUpdate {
        if changed {
            self.revision += 1;
        }
        let received_ms = (self.received as i64 * 1000) / tinyasr::SAMPLE_RATE as i64;
        StreamUpdate {
            result_changed: changed,
            is_final,
            revision: self.revision,
            input_received_ms: received_ms,
            audio_committed_ms: self
                .committed
                .last()
                .map(|w| (w.end * 1000.0) as i64)
                .unwrap_or(0),
            buffered_ms: 0,
            committed_changed: changed,
            tentative_changed: changed,
        }
    }

    fn text(&self) -> StreamText {
        let committed = join_words(&self.committed);
        let mut tentative = join_words(&self.partial);
        if !committed.is_empty() && !tentative.is_empty() && !self.partial[0].join {
            tentative.insert(0, ' ');
        }
        StreamText {
            full: format!("{committed}{tentative}"),
            committed,
            tentative,
        }
    }
}

/// Words as text: a space between them, except before a word that joins the
/// previous one (Chinese characters, Khmer syllables).
fn join_words(words: &[tinyasr::Word]) -> String {
    let mut text = String::new();
    for word in words {
        if !text.is_empty() && !word.join {
            text.push(' ');
        }
        text.push_str(&word.text);
    }
    text
}

fn transcript(words: &[tinyasr::Word], language: Option<String>) -> Transcript {
    let text = join_words(words);
    Transcript {
        raw_text: text.clone(),
        text,
        language,
        timestamp_kind: TimestampKind::Word,
        words: words
            .iter()
            .map(|w| transcribe_cpp::Word {
                t0_ms: (w.start * 1000.0) as i64,
                t1_ms: (w.end * 1000.0) as i64,
                text: w.text.clone(),
                ..Default::default()
            })
            .collect(),
        ..Default::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn languages_come_from_the_pack_name() {
        assert_eq!(
            languages_from_file_name(Path::new("/m/en-ru-uk.tzf")),
            vec!["en", "ru", "uk"]
        );
        assert_eq!(languages_from_file_name(Path::new("yue.tzf")), vec!["yue"]);
    }

    #[test]
    fn words_join_with_spaces_unless_marked() {
        let word = |text: &str, join| tinyasr::Word {
            text: text.to_string(),
            start: 0.0,
            end: 0.0,
            join,
        };
        assert_eq!(
            join_words(&[word("Привет,", false), word("мир.", false)]),
            "Привет, мир."
        );
        assert_eq!(join_words(&[word("你", false), word("好", true)]), "你好");
    }
}
