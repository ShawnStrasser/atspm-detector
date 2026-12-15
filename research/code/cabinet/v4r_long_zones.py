"""Note 165: label table v4r = v4q + the user's ruling of 2026-12-14 on long radar zones (labels only).

RULING: stop-bar Presence = a 20 ft zone at the stop bar.  A long radar zone is Other even when the print or the
controller codes it "P" / "Presence".  For radar this replaces the long-zone rulings of 2026-09-23
(fix_long_presence.py) and 2026-09-24 (fix_uncoded_zones.py rule A).  Loops and video do not change.

    python v4r_long_zones.py build    research/labels/function_labels_v4r.parquet + function_label_changes_v4r.csv
                                      from v4q and the change file function_label_corrections_user_v4r.csv
    python v4r_long_zones.py build1   research/labels/function_labels_v4r1.parquet + function_label_changes_v4r1.csv
                                      = v4r + function_label_corrections_user_v4r1.csv (user, 2026-12-14 evening: presence
                                      zones are 20 ft; a long zone that reaches the stop bar is Other too): 13 Other, 6 left out
    python v4r_long_zones.py build2   research/labels/function_labels_v4r2.parquet = v4r1 + the 21 print decisions the user agreed
                                      to on 2026-12-15: 19 left-out zones back as Presence (drawn 0-20), 13023 d31, d32 Other
    python v4r_long_zones.py check [TABLE]   assert that TABLE (default v4r) still carries the ruling on every listed row.
                                      RUN THIS ON EVERY LATER LABEL TABLE: no rule may flip these rows back.

Change file: one row per detector, keyed DeviceId + Detector; new_label 'Other' (497) or 'leave out' (164).
* Other: training label Other; scoring truth Other where the row had a scoring truth, none where it had none (the scored
  rows stay the same rows as under v4q, apart from the rows left out).
* leave out: not trained on, not scored.
* Both: source user_ruling, n1_model_decided False -- the print-vs-hand / "keep what the model agrees with" rules skip
  user_ruling rows, so an older model (which learned these very labels) can never decide them.
District, region and technology were used to choose the rows.  They are never model inputs.
"""
from __future__ import annotations

import sys

import pandas as pd

from cab_common import DC_WORK, REPO

LABD = REPO / "research" / "labels"
V4Q, V4R = LABD / "function_labels_v4q.parquet", LABD / "function_labels_v4r.parquet"
CORR, CHG = LABD / "function_label_corrections_user_v4r.csv", LABD / "function_label_changes_v4r.csv"
V4R1, CORR1, CHG1 = LABD / "function_labels_v4r1.parquet", LABD / "function_label_corrections_user_v4r1.csv", \
    LABD / "function_label_changes_v4r1.csv"
V4R2, CORR2, CHG2 = LABD / "function_labels_v4r2.parquet", LABD / "function_label_corrections_user_v4r2.csv", \
    LABD / "function_label_changes_v4r2.csv"
N_OTHER, N_OUT = 497, 164
LBL = ["function", "label_print_first", "label_print_agree", "label_print_first_train"]
EXC = ["exclude_train_score", "exclude_train_score_train"]
USE = ["train_use", "train_use_train", "train_use_validated"]


def corrections(path=CORR, n=(N_OTHER, N_OUT)) -> pd.DataFrame:
    c = pd.read_csv(path, encoding="utf-8-sig", dtype={"signal": str, "district": str})
    c["k"] = c.DeviceId.str.lower() + "|" + c.Detector.astype(int).astype(str)
    assert len(c) == sum(n) and c.k.is_unique
    assert c.new_label.value_counts().to_dict() == {"Other": n[0], "leave out": n[1]}
    return c


def key(d: pd.DataFrame) -> pd.Series:
    return d.DeviceId.str.lower() + "|" + d.detector.astype(int).astype(str)


def locked() -> set[str]:
    return set(pd.read_csv(DC_WORK / "official/locked_v2.csv").DeviceId.astype(str).str.lower())


def build(src=V4Q, dst=V4R, corr=CORR, chg=CHG, n=(N_OTHER, N_OUT), ver="v4r", rule="rule_v4r"):
    N_OTHER, N_OUT = n
    d, c = pd.read_parquet(src), corrections(corr, n)
    k = key(d)
    assert k.is_unique and not d.DeviceId.str.lower().isin(locked()).any()
    m = k.map(c.set_index("k").new_label)
    oth, out = m.eq("Other"), m.eq("leave out")
    assert int(oth.sum()) == N_OTHER and int(out.sum()) == N_OUT, "change list does not match the label table"
    hit = oth | out
    assert (d.loc[hit, "label_print_first_train"] == "Presence").all()
    nm = k.map(c.set_index("k").signal)
    assert (nm[hit] == d.DeviceName[hit]).all()
    tech = d.loc[hit, "technology"]
    assert (tech.isna() | tech.eq("radar")).all(), "a loop or video row is on the list"
    old = d.loc[hit, ["DeviceName", "DeviceId", "detector", "phase_target", "label_print_first_train", "truth_v3s", "source",
                      "n1_model_decided"]].copy()
    d[rule] = pd.Series(pd.NA, index=d.index, dtype="string")
    d.loc[oth, rule], d.loc[out, rule] = "long_radar_zone_other", "long_radar_zone_left_out"
    for col in LBL:
        d.loc[oth, col] = "Other"
    d.loc[oth & d.truth_v3s.notna(), "truth_v3s"] = "Other"
    for col in EXC:
        d.loc[out, col] = True
    for col in USE:
        d.loc[out, col] = False
    d.loc[out, "truth_v3s"] = None
    d.loc[hit, "source"] = "user_ruling"
    d.loc[hit, "source_agree"] = "user_ruling"
    d.loc[hit, "n1_model_decided"] = False
    d["label_version"] = ver
    d.to_parquet(dst, index=False)
    q = pd.read_parquet(src)                                   # nothing else may move
    rest = ~hit
    cols = [x for x in q.columns if x not in ("label_version", rule)]
    assert q.loc[rest, cols].astype("string").fillna("-").equals(
        pd.read_parquet(dst).loc[rest, cols].astype("string").fillna("-")), "a row off the list changed"
    ch = old.rename(columns={"label_print_first_train": "old_train_label", "truth_v3s": "old_truth", "source": "old_source",
                             "n1_model_decided": "old_n1_model_decided"})
    ch["new_train_label"] = d.loc[hit, "label_print_first_train"].where(~out[hit], None)
    ch["new_truth"] = d.loc[hit, "truth_v3s"]
    ch["k"] = k[hit]
    ch = ch.merge(c[[x for x in ["k", "district", "controller_name", "timing", "est_ft", "drawn_long", "new_label", "reason",
                                 "print_note", "ruling"] if x in c.columns]], on="k").drop(columns="k")
    ch.sort_values(["DeviceName", "detector"]).to_csv(chg, index=False, encoding="utf-8-sig")
    print(f"{ver}: {len(d):,} rows; Other {N_OTHER} (scored {int((oth & d.truth_v3s.notna()).sum())}), left out {N_OUT} "
          f"(were scored {int(old.truth_v3s[out[hit]].notna().sum())}); truth rows {int(q.truth_v3s.notna().sum())} -> "
          f"{int(d.truth_v3s.notna().sum())}; model-decided rows cleared {int(old.n1_model_decided.sum())}")
    check(dst)


def corr2() -> pd.DataFrame:
    c = pd.read_csv(CORR2, encoding="utf-8-sig", dtype={"signal": str, "district": str})
    c["k"] = c.DeviceId.str.lower() + "|" + c.Detector.astype(int).astype(str)
    assert c.k.is_unique and c.new_label.value_counts().to_dict() == {"Presence": 19, "Other": 2}
    return c


def build2():
    d, q, c = pd.read_parquet(V4R1), pd.read_parquet(V4Q), corr2()
    k = key(d)
    assert k.is_unique and (key(q) == k).all() and not d.DeviceId.str.lower().isin(locked()).any()
    m = k.map(c.set_index("k").new_label)
    hit, oth = m.notna(), m.eq("Other")
    assert hit.sum() == 21 and (k.map(c.set_index("k").signal)[hit] == d.DeviceName[hit]).all()
    assert (d.technology[hit].isna() | d.technology[hit].eq("radar")).all()
    old = d.loc[hit, ["DeviceName", "DeviceId", "detector", "phase_target", "label_print_first_train", "truth_v3s",
                      "exclude_train_score_train"]]
    for col in LBL + EXC + USE + ["truth_v3s"]:          # back to the v4q row (trained and scored as it was), then the label
        d.loc[hit, col] = q.loc[hit, col]
    assert (d.loc[hit, "label_print_first_train"] == "Presence").all()
    for col in LBL:
        d.loc[oth, col] = "Other"
    d.loc[oth & d.truth_v3s.notna(), "truth_v3s"] = "Other"
    d.loc[hit, ["source", "source_agree"]] = "user_ruling"
    d.loc[hit, "n1_model_decided"] = False
    d["rule_v4r2"] = m.map({"Presence": "print_0_20_presence", "Other": "box_before_tracks_other"}).astype("string")
    d["label_version"] = "v4r2"
    d.to_parquet(V4R2, index=False)
    old.assign(new_label=m[hit], new_truth=d.truth_v3s[hit]).to_csv(CHG2, index=False, encoding="utf-8-sig")
    print(f"v4r2: {len(d):,} rows; 19 Presence, 2 Other; truth rows {int(d.truth_v3s.notna().sum()):,}; "
          f"trained of the 21: {int((~d.exclude_train_score_train[hit].astype(bool)).sum())}")
    check(V4R2)


def check(path=V4R):
    """later, more specific user decisions win: rows of corr2 are judged by corr2 on v4r2 and later tables."""
    late = str(path).replace("\\", "/").rsplit("/", 1)[-1] not in (V4R.name, V4R1.name)
    skip = set(corr2().k) if late else set()
    _check(path, corrections().query("k not in @skip"))
    if late or "v4r1" in str(path):
        _check(path, corrections(CORR1, (14, 6)).query("k not in @skip"))
    if late:
        c, d = corr2(), pd.read_parquet(path)
        x = d.assign(k=key(d)).set_index("k").loc[c.k]
        assert (x.label_print_first_train.to_numpy() == c.new_label.to_numpy()).all()
        assert (x.truth_v3s.isna().to_numpy() | (x.truth_v3s == c.new_label.to_numpy()).to_numpy()).all()
        print(f"the 21 decisions of 2026-12-15 hold in {path}")


def _check(path, c):
    d = pd.read_parquet(path)
    x = d.assign(k=key(d)).set_index("k").loc[c.k]
    o = (c.new_label == "Other").to_numpy()
    assert (x.label_print_first_train[o] == "Other").all() and (x.label_print_first[o] == "Other").all()
    assert x.truth_v3s[o].dropna().eq("Other").all() and not x.exclude_train_score_train[o].any()
    assert x.exclude_train_score_train[~o].all() and x.exclude_train_score[~o].all() and x.truth_v3s[~o].isna().all()
    assert not x.n1_model_decided.any() and x.source.eq("user_ruling").all()
    print(f"ruling of 2026-12-14 holds on all {len(c)} listed detectors in {path}")


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build()
    elif sys.argv[1] == "build1":
        build(V4R, V4R1, CORR1, CHG1, (14, 6), "v4r1", "rule_v4r1")
    elif sys.argv[1] == "build2":
        build2()
    else:
        check(*(sys.argv[2:3] or [V4R]))
