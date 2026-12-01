"""도구 · 에너지 — 이미 만든 음성에서 문장 전체의 음량 흐름(추세·기울기·범위)을 잰다.
음성을 새로 만들지 않으므로 API 크레딧을 쓰지 않는다.
"""

import os
import csv
import glob
import argparse

import numpy as np
import soundfile as sf

# 0. 설정
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_ROOT = os.path.join(REPO_ROOT, "data")
DEFAULT_DIR = os.path.join(DATA_ROOT, "_pilot_normal30")

# 스크리닝 결과 부적합 화자 (voice_name 기준)
EXCLUDED_VOICES = ["Buttaguy", "Jabbaba"]

FRAME_SEC = 0.025        # 프레임 창 길이
HOP_SEC = 0.010          # 프레임 간격
VOICED_RANGE_DB = 30.0   # 잠정값: 최대 dB 에서 이 범위 안이면 유성으로 본다
SMOOTH_SEC = 0.5         # 잠정값: 평활 이동평균 창 길이
TREND_PORTION = 0.25     # trend_db 에서 앞/뒤로 볼 비율

# 기존 swing_db 재현용 (비교 목적. s2 와 동일한 정의)
LEGACY_WIN_SEC = 0.05
LEGACY_HOP_SEC = 0.025
LEGACY_FLOOR_RATIO = 0.05          # 최대의 5% 미만 프레임 제거
LEGACY_CEILING_DB = 20 * np.log10(1 / LEGACY_FLOOR_RATIO)   # = 26.02 dB

EPS = 1e-10              # log(0) 방지


# 1. 프레임 분석
def frame_rms(y: np.ndarray, sr: int, win_sec: float, hop_sec: float) -> np.ndarray:
    """신호를 짧은 창으로 잘라 창마다 RMS(음량 크기)를 구한다."""
    win, hop = int(sr * win_sec), int(sr * hop_sec)
    if len(y) < win:
        return np.array([])
    n = 1 + (len(y) - win) // hop
    idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]   # (프레임 수, 창 길이)
    return np.sqrt(np.mean(y[idx] ** 2, axis=1))


def voiced_db_track(y: np.ndarray, sr: int):
    """말소리 구간의 dB 곡선과 프레임별 시각을 구한다."""
    rms = frame_rms(y, sr, FRAME_SEC, HOP_SEC)
    if len(rms) == 0:
        return np.array([]), np.array([])
    db = 20 * np.log10(rms + EPS)
    times = np.arange(len(db)) * HOP_SEC + FRAME_SEC / 2   # 프레임 중심 시각
    mask = db > (db.max() - VOICED_RANGE_DB)               # 무음(쉼) 프레임 제거
    return db[mask], times[mask]


# 2. 지표
def trend_db(db: np.ndarray) -> float:
    """뒤 25% 평균 dB - 앞 25% 평균 dB. 음수면 문장 끝으로 갈수록 작아진다."""
    if len(db) < 8:
        return float("nan")
    k = max(2, int(len(db) * TREND_PORTION))
    return float(np.mean(db[-k:]) - np.mean(db[:k]))


def slope_db_per_s(db: np.ndarray, times: np.ndarray) -> float:
    """실제 시각 기준으로 dB 변화 기울기(dB/초)를 구한다."""
    if len(db) < 8:
        return float("nan")
    return float(np.polyfit(times, db, 1)[0])


def env_range_db(db: np.ndarray) -> float:
    """평활한 dB 곡선의 최댓값과 최솟값 차이를 구한다."""
    n = int(round(SMOOTH_SEC / HOP_SEC))   # 0.5초 / 10ms = 50 프레임
    if len(db) < n + 2:
        return float("nan")                 # 클립이 평활 창보다 짧으면 측정 불가
    smooth = np.convolve(db, np.ones(n) / n, mode="valid")
    return float(smooth.max() - smooth.min())


def legacy_swing_db(y: np.ndarray, sr: int) -> float:
    """이전 파일럿의 swing_db를 비교용으로 다시 계산한다."""
    r = frame_rms(y, sr, LEGACY_WIN_SEC, LEGACY_HOP_SEC)
    if len(r) < 2:
        return float("nan")
    v = r[r > r.max() * LEGACY_FLOOR_RATIO]
    if len(v) < 2:
        return float("nan")
    return float(20 * np.log10(v.max() / v.min()))


def measure_file(path: str) -> dict:
    """음성 하나의 에너지 흐름 지표를 잰다."""
    y, sr = sf.read(path)
    if y.ndim > 1:
        y = y.mean(axis=1)            # 스테레오면 모노로
    y = y.astype(np.float64)
    db, times = voiced_db_track(y, sr)
    return {
        "duration_sec": round(len(y) / sr, 3),
        "voiced_ratio": round(len(db) / max(1, len(frame_rms(y, sr, FRAME_SEC, HOP_SEC))), 3),
        "trend_db": round(trend_db(db), 2),
        "slope_db_per_s": round(slope_db_per_s(db, times), 2),
        "env_range_db": round(env_range_db(db), 2),
        "legacy_swing_db": round(legacy_swing_db(y, sr), 2),
    }


# 3. 입력 읽기
def load_metadata(batch_dir: str) -> dict:
    """metadata.csv 가 있으면 파일명 -> 행 딕셔너리로 반환. 화자 이름·패턴 확인용."""
    path = os.path.join(batch_dir, "metadata.csv")
    if not os.path.exists(path):
        return {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        return {r.get("new_filename", ""): r for r in csv.DictReader(f)}


# 4. 요약 출력
METRICS = [
    ("trend_db",        "dB",   "뒤 25% - 앞 25%. 음수 = 작아짐"),
    ("slope_db_per_s",  "dB/s", "직선 기울기"),
    ("env_range_db",    "dB",   "0.5초 평활 곡선의 폭"),
    ("legacy_swing_db", "dB",   f"기존 지표. 천장 {LEGACY_CEILING_DB:.2f} dB"),
]


def describe(values):
    """값의 평균·표준편차·백분위를 구한다."""
    v = np.array([x for x in values if not np.isnan(x)])
    if len(v) == 0:
        return None
    return {
        "n": len(v), "mean": v.mean(), "sd": v.std(ddof=1) if len(v) > 1 else 0.0,
        "min": v.min(), "p5": np.percentile(v, 5), "p50": np.percentile(v, 50),
        "p95": np.percentile(v, 95), "max": v.max(),
    }


def print_summary(rows, label):
    """지표별 요약을 화면에 보여 준다."""
    print(f"\n[{label}]  클립 {len(rows)}개 / 화자 {len({r['speaker_id'] for r in rows})}명")
    print(f"  {'지표':<16} {'n':>3} {'평균':>7} {'표준편차':>7} {'최소':>7} "
          f"{'5%':>7} {'중위':>7} {'95%':>7} {'최대':>7}")
    print("  " + "-" * 80)
    for key, unit, _ in METRICS:
        d = describe([float(r[key]) for r in rows])
        if d is None:
            continue
        print(f"  {key:<16} {d['n']:>3} {d['mean']:>7.2f} {d['sd']:>7.2f} {d['min']:>7.2f} "
              f"{d['p5']:>7.2f} {d['p50']:>7.2f} {d['p95']:>7.2f} {d['max']:>7.2f}  {unit}")
    print()
    for key, unit, desc in METRICS:
        print(f"    {key:<16} {desc}")


def print_by_speaker(rows):
    """목소리별 평균을 화면에 보여 준다."""
    print("\n[화자별 평균]")
    print(f"  {'speaker':<8} {'voice_name':<14} {'n':>2} {'trend':>7} {'slope':>7} {'range':>7}")
    by = {}
    for r in rows:
        by.setdefault((r["speaker_id"], r["voice_name"]), []).append(r)
    for (spk, name), rs in sorted(by.items()):
        m = lambda k: np.nanmean([float(x[k]) for x in rs])
        print(f"  {spk:<8} {name:<14} {len(rs):>2} {m('trend_db'):>7.2f} "
              f"{m('slope_db_per_s'):>7.2f} {m('env_range_db'):>7.2f}")


def print_legacy_ceiling(rows):
    """기존 지표가 천장에 얼마나 붙어 있었는지 수치로 보여준다."""
    vals = [float(r["legacy_swing_db"]) for r in rows if not np.isnan(float(r["legacy_swing_db"]))]
    if not vals:
        return
    near = sum(1 for v in vals if v >= LEGACY_CEILING_DB - 1.0)
    print(f"\n[기존 swing_db 천장 확인]  천장 {LEGACY_CEILING_DB:.2f} dB 에서 1 dB 이내: "
          f"{near}/{len(vals)}개 ({100 * near / len(vals):.0f}%)")


# 5. 실행
FIELDS = ["new_filename", "speaker_id", "voice_name", "class", "pattern", "included",
          "duration_sec", "voiced_ratio", "trend_db", "slope_db_per_s", "env_range_db",
          "legacy_swing_db"]


def main():
    """명령줄에서 실행하는 전체 과정."""
    ap = argparse.ArgumentParser(description="문장 단위 에너지 엔벨로프 지표 측정")
    ap.add_argument("--dir", default=DEFAULT_DIR, help="측정할 배치 폴더 (audio/ 를 포함)")
    ap.add_argument("--exclude", nargs="*", default=EXCLUDED_VOICES,
                    help="통계에서 뺄 voice_name 목록")
    args = ap.parse_args()

    batch_dir = os.path.abspath(args.dir)
    wavs = sorted(glob.glob(os.path.join(batch_dir, "audio", "*.wav")))
    if not wavs:
        raise SystemExit(f"[오류] wav 없음: {os.path.join(batch_dir, 'audio')}")

    meta = load_metadata(batch_dir)
    excluded = {x.lower() for x in (args.exclude or [])}
    print(f"[측정] {batch_dir}")
    print(f"  wav {len(wavs)}개 / 제외 화자 {sorted(args.exclude or [])}")
    print(f"  설정: 프레임 {FRAME_SEC*1000:.0f}ms/{HOP_SEC*1000:.0f}ms, "
          f"유성 범위 {VOICED_RANGE_DB:.0f}dB(잠정), 평활 {SMOOTH_SEC}s(잠정)")

    rows = []
    for p in wavs:
        fn = os.path.basename(p)
        m = meta.get(fn, {})
        parts = fn[:-4].split("_")            # {class}_{speaker_id}_{gender}_{seq}
        name = m.get("voice_name", "")
        row = {
            "new_filename": fn,
            "speaker_id": m.get("speaker_id") or (parts[1] if len(parts) > 1 else ""),
            "voice_name": name,
            "class": m.get("class") or (parts[0] if parts else ""),
            "pattern": m.get("pattern", ""),
            "included": 0 if name.lower() in excluded else 1,
        }
        row.update(measure_file(p))
        rows.append(row)

    out = os.path.join(batch_dir, "envelope_metrics.csv")
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"  저장: {out}")

    inc = [r for r in rows if r["included"] == 1]
    exc = [r for r in rows if r["included"] == 0]
    if exc:
        print(f"  통계 제외: {len(exc)}개 ({', '.join(sorted({r['voice_name'] for r in exc}))})")

    print("\n" + "=" * 84)
    print(" 문장 단위 에너지 엔벨로프 분포")
    print("=" * 84)
    print_summary(inc, "사용 화자")

    # 에너지변동 배치처럼 pattern 이 기록돼 있으면 패턴별로도 요약한다
    patterns = sorted({r["pattern"] for r in inc if r["pattern"] and r["pattern"] != "none"})
    for pat in patterns:
        print_summary([r for r in inc if r["pattern"] == pat], f"pattern = {pat}")

    print_by_speaker(inc)
    print_legacy_ceiling(rows)

    print("\n" + "-" * 84)
    print(" 해석 방법")
    print("  - 정상군 trend_db 의 5% 값보다 더 작아지는 클립 -> fade_out 후보 영역")
    print("  - 정상군 trend_db 의 95% 값보다 더 커지는 클립 -> fade_in 후보 영역")
    print("  - 정상군 env_range_db 의 95% 값을 넘는 클립     -> swell / dip 후보 영역")
    print("  - 위 값은 분포 요약일 뿐 임계값이 아니다. 표본 수와 화자 수를 함께 보고 결정한다.")
    print("-" * 84)


if __name__ == "__main__":
    main()
