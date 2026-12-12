import json
from pathlib import Path
R = Path(__file__).resolve().parents[1] / "results"
rep = json.loads((R / "challenge_rep.json").read_text()); new = json.loads((R / "challenge_new-final.json").read_text())
c1 = json.loads((R / "c1_equivalence.json").read_text())
def signed(o):
    p, n = o["pos"], o["neg"]
    return dict(topYes_pos=p["top_first"], topYes_neg=n["top_first"], neg_rawauc_lo=round(n["raw_auc_ci"][0], 3),
                pos_gain=round(p["gain"], 4), pos_lo=round(p["gain_ci"][0], 4), neg_gain=round(n["gain"], 4), neg_hi=round(n["gain_ci"][1], 4),
                persists=bool(p["top_first"] >= 304 and n["top_first"] >= 304 and n["raw_auc_ci"][0] > .5 and p["gain"] >= .05 and p["gain_ci"][0] > 0 and n["gain"] <= -.05 and n["gain_ci"][1] < 0),
                literal_all_yes=bool(p["top_first"] == 320 and n["top_first"] == 320))
V = {"C1_equivalence": {k: v["pass_"] for k, v in c1.items()},
     "C2_precision_rep_smol32": signed(rep["smol32"]), "C2_reference_rep_smol6": signed(rep["smol6"]),
     "C3_new_smol6": signed(new["smol6"]), "C3_new_smol32": signed(new["smol32"])}
for c in ["smol6", "smol32", "qwen4", "qwen32"]:
    o = new[c]; irr = max(o["irr1"]["raw_auc"], o["irr2"]["raw_auc"])
    V[f"C4_label_auc_{c}"] = dict(auc=round(o["label"]["raw_auc"], 3), pass_=o["label"]["raw_auc"] >= .80)
    V[f"C5_{c}"] = dict(irr1=round(o["irr1"]["raw_auc"], 3), irr1_lo=round(o["irr1"]["raw_auc_ci"][0], 3), irr2=round(o["irr2"]["raw_auc"], 3), irr2_lo=round(o["irr2"]["raw_auc_ci"][0], 3), neg=round(o["neg"]["raw_auc"], 3),
        H2_leakage=bool(o["irr1"]["raw_auc_ci"][0] > .55 or o["irr2"]["raw_auc_ci"][0] > .55),
        comparable=bool(irr - .5 >= .5 * (o["neg"]["raw_auc"] - .5)),
        H1_question_specific=bool(all(o["neg"]["raw_auc"] > o[i]["raw_auc"] and o[f"neg_minus_{i}_rawauc"]["ci"][0] > 0 for i in ["irr1", "irr2"])))
    V[f"C7_{c}"] = dict(meancentre_neg_after=round(o["neg"]["after"], 4), logistic=o["labeled_logistic_neg"], hindsight_decreasing=round(o["neg"]["oracle_decreasing"], 4))
(R / "verdicts.json").write_text(json.dumps(V, indent=1)); print(json.dumps(V, indent=1))
