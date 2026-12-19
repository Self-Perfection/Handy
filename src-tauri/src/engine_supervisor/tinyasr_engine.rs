//! TinyASR models (`.tzf`, <https://github.com/dkaraush/tinyasr>) in the worker.
//!
//! tinyasr is a pure-Rust recognizer with its own model format, so it doesn't
//! go through transcribe.cpp. It answers the same requests, though: a run over
//! a whole clip, and a live stream fed as the recording goes. The parent can't
//! tell the two engines apart, so the rest of Handy (live preview, language
//! setting, history) needs nothing of its own for it.
//!
//! A model is a `.tzf` file, or the `.tzf.gz` tinyasr publishes, unpacked in
//! memory at load. It needs Silero VAD as ONNX, which it looks for next to the
//! model as `silero_vad.onnx` (or `.onnx.gz`). Both layouts work: the files
//! dropped into Handy's models folder, or a Hugging Face cache snapshot of
//! `TelegramMessenger/TinyASR` (`hf download TelegramMessenger/TinyASR
//! models/en-ru-uk.tzf.gz models/silero_vad.onnx.gz`).

use std::io::{self, Read, Write};
use std::path::Path;
use std::sync::mpsc;

use log::{debug, info};
use transcribe_cpp::{
    Capabilities, RunOptions, StreamText, StreamUpdate, TimestampKind, Transcript,
};

use super::protocol::{write_message, LoadedInfo, Request, Response};

/// Suffixes of a tinyasr model file: as published, and unpacked.
const SUFFIXES: [&str; 2] = [".tzf.gz", ".tzf"];
/// Silero VAD, as ONNX, expected next to the model (unpacked or not).
const VAD_FILES: [&str; 2] = ["silero_vad.onnx", "silero_vad.onnx.gz"];
/// [`LoadedInfo::arch`] of a tinyasr model.
pub const ARCH: &str = "tinyasr";
/// The Hugging Face repo tinyasr publishes its models in.
pub const HF_REPO: &str = "TelegramMessenger/TinyASR";
/// Threads for the bigger steps of a pass. tinyasr's own measurements show
/// little gain beyond the performance cores; 4 covers most laptops.
const MAX_THREADS: usize = 4;

/// The name of a tinyasr model file without its suffix (`en-ru-uk`), or
/// `None` if `file_name` isn't one.
pub fn model_stem(file_name: &str) -> Option<&str> {
    SUFFIXES
        .iter()
        .find_map(|suffix| file_name.strip_suffix(suffix))
        .filter(|stem| !stem.is_empty())
}

/// Whether `path` is a tinyasr model, by its name.
pub fn is_tinyasr_model(path: &Path) -> bool {
    path.file_name()
        .and_then(|name| name.to_str())
        .and_then(model_stem)
        .is_some()
}

/// The languages a model's file name lists: tinyasr names its packs by them,
/// e.g. `en-ru-uk.tzf`. Only a hint for listing the model before it is loaded;
/// the loaded model reports its own.
pub fn languages_from_file_name(path: &Path) -> Vec<String> {
    path.file_name()
        .and_then(|name| name.to_str())
        .and_then(model_stem)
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

/// A file's bytes, unpacked if its name ends in `.gz`.
fn read_file(path: &Path) -> Result<Vec<u8>, String> {
    let bytes =
        std::fs::read(path).map_err(|e| format!("Failed to read {}: {e}", path.display()))?;
    if !path
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("gz"))
    {
        return Ok(bytes);
    }
    let mut unpacked = Vec::new();
    flate2::read::GzDecoder::new(bytes.as_slice())
        .read_to_end(&mut unpacked)
        .map_err(|e| format!("Failed to unpack {}: {e}", path.display()))?;
    Ok(unpacked)
}

pub fn load(path: &Path) -> Result<(TinyEngine, LoadedInfo), String> {
    let asr = read_file(path)?;
    let vad_path = VAD_FILES
        .iter()
        .map(|name| path.with_file_name(name))
        .find(|candidate| candidate.is_file())
        .ok_or_else(|| {
            format!(
                "tinyasr needs Silero VAD as {} next to the model",
                path.with_file_name(VAD_FILES[0]).display()
            )
        })?;
    let vad = read_file(&vad_path)?;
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
        arch: ARCH.to_string(),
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
    /// The languages to recognize in: those asked for that the model has
    /// (`language` may list several, comma-separated, see
    /// [`spoken_language_hint`]), otherwise all of the model's. With several
    /// the model picks, for every sentence, the one it is surest of, at the
    /// cost of a full pass in each.
    fn langs_for(&self, language: Option<&str>) -> Vec<String> {
        let model_langs = self.models.langs();
        let model_langs: Vec<String> = model_langs.iter().map(|l| l.to_string()).collect();
        language
            .map(|wanted| matching_languages(wanted.split(','), &model_langs))
            .unwrap_or_default()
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

/// The model's codes for the `wanted` languages it has, in the model's
/// order. A regional code matches its base language (`zh-Hans` -> `zh`).
fn matching_languages<'a>(
    wanted: impl IntoIterator<Item = &'a str>,
    model_langs: &[String],
) -> Vec<String> {
    let wanted: Vec<&str> = wanted
        .into_iter()
        .map(str::trim)
        .filter(|code| !code.is_empty())
        .collect();
    model_langs
        .iter()
        .filter(|code| {
            wanted.iter().any(|w| {
                let base = w.split(['-', '_']).next().unwrap_or(w);
                code.eq_ignore_ascii_case(w) || code.eq_ignore_ascii_case(base)
            })
        })
        .cloned()
        .collect()
}

/// The language hint for a tinyasr model when Handy's language is Auto: the
/// languages the person speaks (`spoken_languages`, from onboarding) that the
/// model has, comma-separated. Otherwise a pack such as en-ru-uk would choose
/// among all three for every sentence and sometimes take one the person never
/// speaks. `None` when none match: the model then uses all of its own.
pub fn spoken_language_hint(spoken: &[String], model_langs: &[String]) -> Option<String> {
    let matching = matching_languages(spoken.iter().map(String::as_str), model_langs);
    (!matching.is_empty()).then(|| matching.join(","))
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
        assert_eq!(
            languages_from_file_name(Path::new("models/en-ru-uk.tzf.gz")),
            vec!["en", "ru", "uk"]
        );
        assert!(is_tinyasr_model(Path::new("a/fr-de.tzf.gz")));
        assert!(!is_tinyasr_model(Path::new("a/silero_vad.onnx.gz")));
        assert!(!is_tinyasr_model(Path::new(".tzf")));
    }

    #[test]
    fn auto_language_keeps_to_the_spoken_ones() {
        let model = vec!["en".to_string(), "ru".to_string(), "uk".to_string()];
        let spoken = |codes: &[&str]| codes.iter().map(|c| c.to_string()).collect::<Vec<_>>();
        assert_eq!(
            spoken_language_hint(&spoken(&["ru", "en"]), &model).as_deref(),
            Some("en,ru")
        );
        assert_eq!(
            spoken_language_hint(&spoken(&["en-US"]), &model).as_deref(),
            Some("en")
        );
        assert_eq!(spoken_language_hint(&spoken(&["ja"]), &model), None);
        assert_eq!(
            matching_languages("ru, uk".split(','), &model),
            vec!["ru", "uk"]
        );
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
