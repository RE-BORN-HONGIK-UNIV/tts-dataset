"""합성 v1 · 정상 — 자동 점검에서 REVIEW로 표시된 파일의 원인을 항목별로 모아 보여 준다.
"""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path


QC_CSV = Path(
    r"G:\내 드라이브\tts_dataset\synthetic_v1\metadata\normal_qc.csv"
)


def main() -> None:
    """REVIEW 행을 읽어 사유별 개수와 상세 목록을 출력한다."""
    with QC_CSV.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    review_rows = [row for row in rows if row["status"] == "review"]

    issue_counts: Counter[str] = Counter()
    for row in review_rows:
        for issue in row["issues"].split(";"):
            issue = issue.strip()
            if issue:
                issue_counts[issue] += 1

    print("=" * 78)
    print("[normal WAV REVIEW 원인 집계]")
    print("=" * 78)
    print(f"REVIEW 파일 수: {len(review_rows)}")
    print()

    print("[사유별 개수]")
    for issue, count in issue_counts.most_common():
        print(f"- {issue}: {count}")

    print()
    print("[REVIEW 파일 상세]")
    for row in review_rows:
        print(
            f"{row['filename']} | "
            f"duration={row['duration_sec']}s | "
            f"rms={row['rms']} | "
            f"peak={row['peak_abs']} | "
            f"issues={row['issues']}"
        )


if __name__ == "__main__":
    main()