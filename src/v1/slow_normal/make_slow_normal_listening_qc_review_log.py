"""합성 v1 · 천천히 — 전체 청취에서 보류·실패로 판단한 파일을 적을 빈 기록표를 만든다.
"""

from __future__ import annotations

import csv
from pathlib import Path


# 경로 설정

PROJECT_ROOT = Path(r"G:\내 드라이브\tts_dataset")
METADATA_DIR = PROJECT_ROOT / "synthetic_v1" / "metadata"

OUTPUT_PATH = (
    METADATA_DIR / "slow_normal_v1_listening_qc_review_log.csv"
)


# CSV 헤더

FIELDNAMES = [
    "output_filename",
    "normal_filename",
    "review_status",
    "observed_position",
    "review_reason",
    "final_judgment",
    "notes",
]


# 빈 청취 QC 예외 기록지 생성

def main() -> None:
    """명령줄에서 실행하는 전체 과정."""
    if OUTPUT_PATH.exists():
        raise FileExistsError(
            "기존 review log가 있어 덮어쓰지 않았습니다: "
            f"{OUTPUT_PATH}"
        )

    with OUTPUT_PATH.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=FIELDNAMES,
        )
        writer.writeheader()

    print("=" * 78)
    print("[slow-normal v1 청취 QC 예외 기록지 생성 완료]")
    print("=" * 78)
    print(f"기록지 경로: {OUTPUT_PATH}")
    print("기록 대상: HOLD 또는 FAIL 파일만 직접 추가")
    print("PASS 파일: 별도 행 기록 불필요")
    print("주의: 기존 파일이 있으면 덮어쓰지 않습니다.")


if __name__ == "__main__":
    main()