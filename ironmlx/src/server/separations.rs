//! Binary single-stem and multipart/mixed multi-stem separation responses.
use super::{api_error::ApiError, diarizations::InputReservation};
use axum::{
    body::Bytes,
    http::{header, StatusCode},
    response::{IntoResponse, Response},
};
use ironmlx_audio::{
    bandit::{Stem, MAX_SECONDS, RATE},
    AudioIo, DecodeLimits, PcmBuffer,
};
use ironmlx_runtime::core::{
    engine_pool::{EnginePoolState, EngineVariant},
    separation_execution::{SeparationError, SeparationRequest},
};
use std::io::Write;

pub(super) fn parse_stems(field: &str, stems: &mut Vec<Stem>) -> Result<(), ApiError> {
    for value in field.split(',') {
        let stem = Stem::ALL
            .into_iter()
            .find(|s| s.name() == value.trim())
            .ok_or_else(|| {
                ApiError::invalid_request("invalid_value", "Expected speech, music or sfx")
                    .with_param(Some("stems".into()))
            })?;
        if stems.contains(&stem) {
            return Err(ApiError::invalid_request(
                "duplicate_parameter",
                "Each stem may only be requested once",
            ));
        }
        stems.push(stem);
    }
    Ok(())
}

// Keep admission and memory reservations through response delivery, including
// slow clients. On disconnect a running worker still owns its own references.
struct ResponseData {
    data: Vec<u8>,
    _reservation: InputReservation,
}
impl AsRef<[u8]> for ResponseData {
    fn as_ref(&self) -> &[u8] {
        &self.data
    }
}

fn encode(
    stems: &[Stem],
    tracks: &[PcmBuffer],
    wav: bool,
) -> ironmlx_audio::Result<(String, Vec<u8>)> {
    let boundary = uuid::Uuid::new_v4().simple().to_string();
    let multi = stems.len() > 1;
    let (mime, ext, bytes) = if wav {
        ("audio/wav", "wav", 2)
    } else {
        ("application/octet-stream", "f32le", 4)
    };
    let mut out = Vec::with_capacity(tracks.iter().map(|t| t.samples.len() * bytes + 512).sum());
    for (stem, pcm) in stems.iter().zip(tracks) {
        if multi {
            write!(out,"--{boundary}\r\nContent-Type: {mime}\r\nContent-Disposition: attachment; name=\"{0}\"; filename=\"{0}.{ext}\"\r\n\r\n",stem.name())?;
        }
        if wav {
            ironmlx_audio::io::write_wav(pcm, &mut out)?;
        } else {
            pcm.validate()?;
            for value in &pcm.samples {
                out.extend_from_slice(&value.to_le_bytes());
            }
        }
        if multi {
            out.extend_from_slice(b"\r\n");
        }
    }
    if multi {
        write!(out, "--{boundary}--\r\n")?;
    }
    Ok((
        if multi {
            format!("multipart/mixed; boundary={boundary}")
        } else {
            mime.to_string()
        },
        out,
    ))
}

pub(super) async fn execute(
    pool: EnginePoolState,
    model: String,
    file: Bytes,
    mut stems: Vec<Stem>,
    format: String,
    destination: Option<super::audio_files::Job>,
    input: InputReservation,
) -> Result<Response, ApiError> {
    let wav = match format.as_str() {
        "wav" => true,
        "pcm_f32le" => false,
        _ => {
            return Err(ApiError::invalid_request(
                "unsupported_response_format",
                "Expected wav or pcm_f32le",
            )
            .with_param(Some("response_format".into())))
        }
    };
    if stems.is_empty() {
        stems.extend(Stem::ALL);
    }
    if !pool
        .is_separation_model(&model)
        .await
        .map_err(ApiError::engine_resolution)?
    {
        return Err(ApiError::invalid_request(
            "model_task_mismatch",
            "Expected an audio separation model",
        )
        .with_param(Some("model".into())));
    }
    let (pcm, input) = tokio::task::spawn_blocking(move || {
        let limits = DecodeLimits {
            max_duration_seconds: MAX_SECONDS,
            max_encoded_bytes: 128 * 1024 * 1024,
            max_pcm_bytes: 256 * 1024 * 1024,
            ..Default::default()
        };
        ironmlx_audio::io::NativeAudioIo
            .decode(&file, &limits)
            .map(|pcm| (pcm, input))
    })
    .await
    .map_err(|e| ApiError::internal("audio_input_failed", e.to_string()))?
    .map_err(|e| ApiError::invalid_request("invalid_audio_input", e.to_string()))?;
    let channels = pcm.format.channels;
    let (_, lease) = pool
        .resolve_engine(Some(&model))
        .await
        .map_err(ApiError::engine_resolution)?;
    let EngineVariant::Separation(runtime) = lease.engine() else {
        return Err(ApiError::invalid_request(
            "model_task_mismatch",
            "Expected an audio separation model",
        ));
    };
    let runtime = runtime.clone();
    let tracks = runtime
        .separate(
            SeparationRequest {
                pcm,
                stems: stems.clone(),
                input_memory: input.memory.clone(),
                input_slot: input.slot.clone(),
            },
            lease,
        )
        .await
        .map_err(|e| match e {
            SeparationError::WrongEngine => {
                ApiError::invalid_request("model_task_mismatch", e.to_string())
            }
            SeparationError::Timeout => ApiError::from_status(
                StatusCode::GATEWAY_TIMEOUT,
                "separation_timeout",
                e.to_string(),
            ),
            SeparationError::Inference(_) => {
                ApiError::internal("separation_inference_failed", e.to_string())
            }
            _ => ApiError::service_unavailable("separation_unavailable", e.to_string()),
        })?;
    if let Some(job) = destination {
        let named = stems.iter().map(|s| s.name()).zip(tracks).collect();
        return super::audio_files::publish(job, named, wav, input).await;
    }
    tokio::task::spawn_blocking(move || {
        let (mime, data) = encode(&stems, &tracks, wav)
            .map_err(|e| ApiError::internal("separation_encoding_failed", e.to_string()))?;
        let body = Bytes::from_owner(ResponseData {
            data,
            _reservation: input,
        });
        let mut response = ([(header::CONTENT_TYPE, mime)], body).into_response();
        let headers = response.headers_mut();
        headers.insert("x-audio-sample-rate", RATE.into());
        headers.insert("x-audio-channels", channels.into());
        headers.insert(
            "x-audio-stems",
            stems
                .iter()
                .map(|s| s.name())
                .collect::<Vec<_>>()
                .join(",")
                .parse()
                .expect("fixed stem names"),
        );
        Ok(response)
    })
    .await
    .map_err(|e| ApiError::internal("separation_encoding_failed", e.to_string()))?
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn validates_requested_order_and_rejects_duplicates() {
        let mut stems = vec![];
        assert!(parse_stems("sfx, speech", &mut stems).is_ok());
        assert_eq!(stems, [Stem::Sfx, Stem::Speech]);
        for invalid in ["speech", "", "vocals", "../music"] {
            assert!(parse_stems(invalid, &mut stems).is_err());
        }
    }
    #[test]
    fn binary_formats_preserve_channel_order_and_part_names() {
        let pcm = PcmBuffer {
            format: ironmlx_audio::PcmFormat {
                sample_rate: RATE,
                channels: 2,
            },
            samples: vec![0.125, -0.25],
        };
        let (mime, data) = encode(&[Stem::Music], std::slice::from_ref(&pcm), false).unwrap();
        assert_eq!(mime, "application/octet-stream");
        assert_eq!(
            data,
            [0.125f32.to_le_bytes(), (-0.25f32).to_le_bytes()].concat()
        );
        let (mime, data) = encode(&[Stem::Music, Stem::Sfx], &[pcm.clone(), pcm], true).unwrap();
        let boundary = mime.split_once("boundary=").unwrap().1;
        let body = String::from_utf8_lossy(&data);
        assert!(body.ends_with(&format!("--{boundary}--\r\n")));
        assert_eq!(body.matches("RIFF").count(), 2);
        assert!(body.find("music.wav").unwrap() < body.find("sfx.wav").unwrap());
    }
}
