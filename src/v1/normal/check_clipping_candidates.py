"""합성 v1 · 정상 — 최대 진폭이 큰 파일만 다시 열어 소리가 잘렸는지(clipping) 정밀하게 검사한다.
음성은 고치지 않고 결과만 저장한다.
"""

from __future__ import annotations

import csv
import wave
from itertools import groupby
from pathlib import Path

import numpy as np


# 1차 QC 결과와 normal 원본 WAV 위치
QC_CSV = Path(
    r"G:\내 드라이브\tts_dataset\synthetic_v1\metadata\normal_qc.csv"
)
AUDIO_DIR = Path(
    r"G:\내 드라이브\tts_dataset\synthetic_v1\audio\normal_energy"
)
OUT_CSV = Path(
    r"G:\내 드라이브\tts_dataset\synthetic_v1\metadata\clipping_check.csv"
)

# peak 근접값과 plateau 길이의 자동 검토 기준
PEAK_RATIO = 0.995
MIN_CONSECUTIVE_SAMPLES = 2
REVIEW_PLATEAU_MS = 30.0


def read_pcm_as_float(path: Path) -> tuple[int, np.ndarray]:
    """PCM WAV를 읽어 sample rate와 -1~1 float mono 신호를 반환한다."""
    with wave.open(str(path), "rb") as wf:
        channels = wf.getnchannels()
        sample_rate = wf.getframerate()
        sample_width = wf.getsampwidth()
        frames = wf.readframes(wf.getnframes())

    if sample_width == 1:
        audio = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sample_width == 2:
        audio = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    elif sample_width == 4:
        audio = np.frombuffer(frames, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"지원하지 않는 sample width: {sample_width}")

    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)

    return sample_rate, audio


def consecutive_run_lengths(mask: np.ndarray) -> list[int]:
    """True가 연속되는 모든 구간의 샘플 수를 반환한다."""
    return [
        sum(1 for _ in group)
        for is_true, group in groupby(mask)
        if is_true
    ]


def main() -> None:
    """peak 경고 파일만 읽어 연속 peak plateau를 측정하고 CSV로 저장한다."""
    with QC_CSV.open("r", encoding="utf-8-sig", newline="") as f:
        qc_rows = list(csv.DictReader(f))

    candidates = [
        row
        for row in qc_rows
        if "possible_clip_peak" in row["issues"]
    ]

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    output_rows: list[dict[str, object]] = []

    for row in candidates:
        filename = row["filename"]
        path = AUDIO_DIR / filename

        result: dict[str, object] = {
            "filename": filename,
            "sample_rate": "",
            "peak_abs": "",
            "threshold_abs": "",
            "near_peak_samples": "",
            "near_peak_ratio_pct": "",
            "runs_ge_2": "",
            "longest_run_samples": "",
            "longest_run_ms": "",
            "status": "",
            "issues": "",
        }

        try:
            sample_rate, audio = read_pcm_as_float(path)
            peak = float(np.max(np.abs(audio)))

            # 최고 peak의 99.5% 이상인 샘플을 near-peak로 표시
            threshold = peak * PEAK_RATIO
            near_peak_mask = np.abs(audio) >= threshold

            # 2개 이상 연속된 near-peak 구간만 plateau 후보로 계산
            all_runs = consecutive_run_lengths(near_peak_mask)
            plateau_runs = [
                length
                for length in all_runs
                if length >= MIN_CONSECUTIVE_SAMPLES
            ]

            longest_run = max(plateau_runs, default=0)
            longest_ms = (longest_run / sample_rate) * 1000.0
            near_peak_count = int(np.sum(near_peak_mask))
            near_peak_ratio = (near_peak_count / len(audio)) * 100.0

            # 30 ms 이상 평평한 peak 구간이 있으면 청취 검토 대상으로 표시
            issues: list[str] = []
            if longest_ms >= REVIEW_PLATEAU_MS:
                issues.append(
                    f"long_near_peak_plateau>={REVIEW_PLATEAU_MS}ms"
                )

            result.update(
                sample_rate=sample_rate,
                peak_abs=round(peak, 6),
                threshold_abs=round(threshold, 6),
                near_peak_samples=near_peak_count,
                near_peak_ratio_pct=round(near_peak_ratio, 6),
                runs_ge_2=len(plateau_runs),
                longest_run_samples=longest_run,
                longest_run_ms=round(longest_ms, 4),
                status="review" if issues else "pass",
                issues="; ".join(issues),
            )

        except Exception as exc:
            result["status"] = "fail"
            result["issues"] = f"{type(exc).__name__}: {exc}"

        output_rows.append(result)

    fields = [
        "filename",
        "sample_rate",
        "peak_abs",
        "threshold_abs",
        "near_peak_samples",
        "near_peak_ratio_pct",
        "runs_ge_2",
        "longest_run_samples",
        "longest_run_ms",
        "status",
        "issues",
    ]

    with OUT_CSV.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(output_rows)

    pass_count = sum(row["status"] == "pass" for row in output_rows)
    review_rows = [row for row in output_rows if row["status"] == "review"]
    fail_count = sum(row["status"] == "fail" for row in output_rows)

    print("=" * 78)
    print("[normal WAV clipping 정밀 검사 완료]")
    print("=" * 78)
    print(f"검사 대상: {len(output_rows)}")
    print(f"PASS: {pass_count}")
    print(f"REVIEW: {len(review_rows)}")
    print(f"FAIL: {fail_count}")
    print(f"결과 CSV: {OUT_CSV}")

    if review_rows:
        print()
        print("[REVIEW 파일]")
        for row in review_rows:
            print(
                f"{row['filename']} | "
                f"longest_plateau={row['longest_run_ms']} ms | "
                f"peak={row['peak_abs']}"
            )


if __name__ == "__main__":
    main()