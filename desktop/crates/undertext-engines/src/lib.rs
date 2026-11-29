//! Model and device adapters for the subtitle pipeline.
//!
//! * `sherpa`:   Silero VAD, Parakeet-TDT recognizer, speaker embeddings (sherpa-onnx)
//! * `opus`:     Opus-MT draft translator on CTranslate2 (feature `opus-mt`)
//! * `llama`:    managed `llama-server` processes and the HTTP completion client
//! * `audio`:    WAV files, microphone / loopback capture, playback (cpal)
//! * `system_audio`: what the Mac plays (Core Audio process tap), alone or mixed with a microphone; audio routes
//! * `pipeline`: builds a ready-to-run `Engine` from an `AppConfig`

pub mod audio;
pub mod llama;
#[cfg(feature = "opus-mt")]
pub mod opus;
pub mod pipeline;
pub mod sherpa;
pub mod system_audio;
