"""합성 v1 · 에너지 — 점검에서 REVIEW로 표시된 짝의 원인을 원본 대비 에너지 변화로 요약한다.
"""

from __future__ import annotations

import csv
from pathlib import Path


QC_CSV = Path(
    r"G:\내 드라이브\tts_dataset\synthetic_v1\metadata\fade_qc_pairs.csv"
)


def main() -> None:
    """REVIEW pair의 원본 대비 에너지 변화 방향을 출력한다."""
    with QC_CSV.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    review_rows = [row for row in rows if row["status"] == "review"]

    print("=" * 78)
    print("[synthetic v1 fade QC REVIEW 원본 대비 변화 확인]")
    print("=" * 78)
    print(f"REVIEW pair 수: {len(review_rows)}")
    print()

    expected_shift_pass = 0
    expected_shift_fail = 0

    for row in review_rows:
        label = row["label"]
        normal_delta = float(row["normal_delta_db"])
        variant_delta = float(row["variant_delta_db"])
        shift = float(row["energy_delta_shift_db"])

        if label == "energy_fade_in":
            expected_direction = "shift > 0"
            shift_ok = shift > 0.0
        elif label == "energy_fade_out":
            expected_direction = "shift < 0"
            shift_ok = shift < 0.0
        else:
            expected_direction = "unknown"
            shift_ok = False

        if shift_ok:
            expected_shift_pass += 1
            verdict = "KEEP_CANDIDATE"
        else:
            expected_shift_fail += 1
            verdict = "LISTEN_REVIEW"

        print(
            f"{row['variant_filename']} | "
            f"label={label} | "
            f"strength={row['strength_db']} dB | "
            f"normal_delta={normal_delta:.3f} dB | "
            f"variant_delta={variant_delta:.3f} dB | "
            f"shift={shift:.3f} dB | "
            f"expected={expected_direction} | "
            f"{verdict}"
        )

    print()
    print("[요약]")
    print(f"원본 대비 기대 방향 shift 충족: {expected_shift_pass}")
    print(f"원본 대비 기대 방향 shift 미충족: {expected_shift_fail}")

    if expected_shift_fail == 0:
        print("판정: REVIEW pair는 모두 원본 대비 의도한 방향으로 변조되었습니다.")
    else:
        print(
            "판정: LISTEN_REVIEW 파일만 normal/variant를 비교 청취한 뒤 "
            "유지 또는 재생성을 결정하세요."
        )


if __name__ == "__main__":
    main()