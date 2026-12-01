"""합성 v1 · 천천히 — 목소리 3명과 문장 6개로 대표 청취 표본 18개를 고른다.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path


# 경로 설정

PROJECT_ROOT = Path(r"G:\내 드라이브\tts_dataset")
METADATA_DIR = PROJECT_ROOT / "synthetic_v1" / "metadata"

QC_REPORT_PATH = METADATA_DIR / "slow_normal_v1_qc_report.csv"
OUTPUT_PATH = METADATA_DIR / "slow_normal_v1_listening_qc_sample.csv"

SENTENCE_IDS = [1, 2, 3, 4, 5, 6]
TARGET_SPEAKER_COUNT = 3


# 파일명 정보 추출

def parse_output_filename(output_filename: str) -> tuple[str, int]:
    """파일 이름에서 목소리 번호와 문장 번호를 읽는다."""
    match = re.fullmatch(
        r"(spkS\d{3})__sent_(\d{2})__slow_normal_r085\.wav",
        output_filename,
    )

    if match is None:
        raise ValueError(f"unexpected_output_filename:{output_filename}")

    speaker_id = match.group(1)
    sentence_id = int(match.group(2))

    return speaker_id, sentence_id


# 대표 화자 선정

def select_representative_speakers(speaker_ids: list[str]) -> list[str]:
    """정렬한 목소리의 처음·가운데·끝 3명을 고른다."""
    unique_speakers = sorted(set(speaker_ids))

    if len(unique_speakers) < TARGET_SPEAKER_COUNT:
        raise ValueError(
            f"화자 수 부족: {len(unique_speakers)}명, "
            f"필요 화자 수: {TARGET_SPEAKER_COUNT}명"
        )

    indices = [0, len(unique_speakers) // 2, len(unique_speakers) - 1]

    return [unique_speakers[index] for index in indices]


# 청취 QC 표본 선정 및 CSV 저장

def main() -> None:
    """명령줄에서 실행하는 전체 과정."""
    if not QC_REPORT_PATH.exists():
        raise FileNotFoundError(f"QC report 없음: {QC_REPORT_PATH}")

    with QC_REPORT_PATH.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as f:
        qc_rows = list(csv.DictReader(f))

    pass_rows = [
        row
        for row in qc_rows
        if row["status"] == "PASS"
    ]

    if not pass_rows:
        raise ValueError("기술 QC PASS 파일이 없습니다.")

    indexed_rows: dict[tuple[str, int], dict] = {}
    speaker_ids = []

    for row in pass_rows:
        speaker_id, sentence_id = parse_output_filename(
            row["output_filename"]
        )

        indexed_rows[(speaker_id, sentence_id)] = row
        speaker_ids.append(speaker_id)

    selected_speakers = select_representative_speakers(speaker_ids)

    sample_rows = []

    for speaker_id in selected_speakers:
        for sentence_id in SENTENCE_IDS:
            key = (speaker_id, sentence_id)

            if key not in indexed_rows:
                raise ValueError(
                    f"필수 표본 없음: {speaker_id}, sent_{sentence_id:02d}"
                )

            qc_row = indexed_rows[key]

            sample_rows.append(
                {
                    "speaker_id": speaker_id,
                    "sentence_id": f"sent_{sentence_id:02d}",
                    "normal_filename": qc_row["normal_filename"],
                    "output_filename": qc_row["output_filename"],
                    "normal_path": qc_row["normal_path"],
                    "slow_normal_path": qc_row["slow_normal_path"],
                    "duration_ratio": qc_row["duration_ratio"],
                    "replay_ok": "",
                    "global_slowing_ok": "",
                    "no_local_prolongation": "",
                    "no_severe_artifact": "",
                    "final_judgment": "",
                    "notes": "",
                }
            )

    fieldnames = [
        "speaker_id",
        "sentence_id",
        "normal_filename",
        "output_filename",
        "normal_path",
        "slow_normal_path",
        "duration_ratio",
        "replay_ok",
        "global_slowing_ok",
        "no_local_prolongation",
        "no_severe_artifact",
        "final_judgment",
        "notes",
    ]

    with OUTPUT_PATH.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(sample_rows)

    print("=" * 78)
    print("[slow-normal v1 청취 QC 표본 선정 완료]")
    print("=" * 78)
    print(f"기술 QC PASS 파일: {len(pass_rows)}")
    print(f"선정 화자:         {', '.join(selected_speakers)}")
    print(f"선정 문장:         sent_01 ~ sent_06")
    print(f"청취 QC 표본 수:   {len(sample_rows)}")
    print(f"청취 기록지:       {OUTPUT_PATH}")


if __name__ == "__main__":
    main()