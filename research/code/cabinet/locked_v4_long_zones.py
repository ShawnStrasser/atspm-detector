"""Note 165: locked key v4 = v3 + long radar zones -> Other (user 2026-12-14 ruling, locked rows confirmed 2026-12-15).

LABELS ONLY: no model answer is read and nothing is scored.  v3 is left as it is.
84 rows: 62 drawn-long radar zones in D1/3/4/5, 7 in D14, 2B012 x4, 2B416 x8, 2B345 d18, 2B131 d10/d11.
Rows whose print writes 0-20 (2B539 d7/d8, 2C024 d5/d6) stay Presence.
function / function_v3 -> Other.  truth_v3 -> Other only where v3 had a truth; rows that were not scored stay not scored.
"""
import pandas as pd

from cab_common import DC_WORK, REPO

L = REPO / "research" / "labels"
SRC, DST = L / "function_labels_locked_v3.parquet", L / "function_labels_locked_v4.parquet"
CHG = L / "function_label_changes_locked_v4.csv"
EXTRA = {("2B012", d) for d in (2, 8, 16, 22)} | {("2B416", d) for d in (1, 7, 8, 9, 15, 21, 22, 23)} \
    | {("2B345", 18), ("2B131", 10), ("2B131", 11)}

K = pd.read_parquet(SRC)
lk = set(pd.read_csv(DC_WORK / "official/locked_v2.csv").DeviceId.astype(str).str.lower())
assert K.DeviceId.str.lower().isin(lk).all()
nm, det = K.DeviceName.astype(str), K.detector.astype(int)
radar = K.technology.astype("string").fillna("").str.contains("radar")
drawn = K.print_flags.astype("string").fillna("").str.contains("drawn_long|uncoded_long")
extra = pd.Series([(a, b) in EXTRA for a, b in zip(nm, det)], index=K.index)
hit = K.function.eq("Presence") & radar & ((drawn & nm.str[:2].isin(["01", "03", "04", "05", "14"])) | extra)
assert hit.sum() == 84 and (hit & extra).sum() == 15, (hit.sum(), (hit & extra).sum())
old = K.loc[hit, ["DeviceId", "DeviceName", "detector", "phase_target", "function", "truth_v3", "print_flags", "confidence_reason"]]
N = K.copy()
N.loc[hit, ["function", "function_v3"]] = "Other"
N.loc[hit & K.truth_v3.notna(), "truth_v3"] = "Other"
N["rule_v4"] = pd.Series(pd.NA, index=N.index, dtype="string")
N.loc[hit, "rule_v4"] = "long_radar_zone_other"
N["label_version"] = "locked_v4"
same = [c for c in K.columns if c != "label_version"]
assert N.loc[~hit, same].equals(K.loc[~hit, same])
N.to_parquet(DST, index=False)
old.rename(columns={"function": "old_function", "truth_v3": "old_truth"}).assign(
    new_function="Other", new_truth=N.truth_v3[hit]).to_csv(CHG, index=False)
print(len(N), "rows;", int(hit.sum()), "-> Other;", int((hit & K.truth_v3.notna()).sum()), "were scored")
