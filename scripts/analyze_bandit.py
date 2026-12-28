"""Score stereo outputs and profile FP16 GRU on the initial stereo window."""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_bandit import (
    CHUNK,
    RATE,
    SNAPSHOT,
    STEMS,
    Bandit,
    fixture,
    quality,
    rms,
    sha,
    snr,
)


def stereo(clean, folder):
    report = {}
    for hop in (1, 4):
        path = folder / f"hop-{hop}.npy"
        audio = np.load(path, mmap_mode="r")
        scores = []
        for i in range(audio.shape[2] // (12 * RATE)):
            part = i % 2
            start = part * 12 * RATE
            speech, music_ref, effects = clean[..., start : start + 12 * RATE]
            background = music_ref + effects
            window = audio[..., i * 12 * RATE : (i + 1) * 12 * RATE]
            bg = window[1] + window[2]
            error = bg - background
            silent = speech[0] == 0
            scores.append(
                {
                    "case": "center" if part == 0 else "left",
                    "background_side_snr_db": snr(
                        background[0] - background[1], bg[0] - bg[1]
                    ),
                    "background_error_vs_dialogue_db": float(
                        20 * np.log10(rms(error) / rms(speech))
                    ),
                    "speech_channel_correlation": float(np.corrcoef(window[0])[0, 1]),
                    "speech_stem_in_gaps_vs_background_db": float(
                        20
                        * np.log10(
                            rms(window[0][:, silent]) / rms(background[:, silent])
                        )
                    ),
                }
            )
        report[hop] = {"npy_sha256": sha(path), "scores": scores}
    return report


def precision(clean, folder, snapshot):
    model = Bandit(snapshot, half=True)
    ref = clean[..., :CHUNK]
    mix = ref.sum(axis=0)
    fp32 = np.load(folder / "first.npy")
    profiles = []
    for _ in range(4):
        profile = []
        prediction = model(mix, profile)
        profiles.append(profile)
    result = {
        "half_gru_profiles": profiles,
        "snr_vs_fp32_db": {
            name: snr(x, y) for name, x, y in zip(STEMS, fp32, prediction)
        },
        "fp32": quality(ref, fp32),
        "half_gru": quality(ref, prediction),
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("music", type=Path)
    parser.add_argument("folder", type=Path, help="Recorded --save directory")
    parser.add_argument("--snapshot", type=Path, default=SNAPSHOT)
    args = parser.parse_args()
    clean = fixture(args.music)
    data = {
        "stereo": stereo(clean, args.folder),
        "precision": precision(clean, args.folder, args.snapshot),
    }
    print(json.dumps(data, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
