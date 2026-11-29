//! Fixed IndexTTS 2.5 reference encoders. Model internals stay inside the crate.
mod campplus;
mod cfm;
mod codec;
mod conditioning;
mod gpt;
mod layers;
mod reference;
mod vocoder;
mod w2v;
pub use reference::{IndexTts25ReferenceEncoder, ReferenceConditioning};

mod model;
pub use model::{
    IndexTts25, IndexTts25Loader, INDEXTTS25_MAX_OUTPUT_FRAMES, INDEXTTS25_OUTPUT_SAMPLE_RATE_HZ,
};

/// Source snapshot revision of the embedded fixed resource profile.
pub fn source_revision() -> String {
    let profile: serde_json::Value =
        serde_json::from_str(include_str!("../../resources/indextts25/sources.json"))
            .expect("embedded resource lock");
    profile["source"]["revision"]
        .as_str()
        .expect("embedded resource lock source revision")
        .to_owned()
}

/// Whether `snapshot` carries the exact source configuration of the fixed
/// profile. IndexTTS configurations have no `model_type`, so routing uses this.
pub fn is_source_snapshot(snapshot: &std::path::Path) -> bool {
    snapshot.join("config.json").is_file()
        && IndexTts25ReferenceEncoder::check_config(snapshot).is_ok()
}
