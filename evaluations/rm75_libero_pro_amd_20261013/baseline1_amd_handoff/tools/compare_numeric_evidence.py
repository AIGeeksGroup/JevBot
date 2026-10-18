"""Compare two immutable 18-case collections offline; never grants acceptance."""
import argparse
import json
import math
from pathlib import Path

from handoff_common import read, sha, write
from b1_runtime_contract import STRICT_CONFIDENCE_ATOL, REPEAT_ATOL, validate_distribution


def ordered(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def load_collection(folder):
    folder = Path(folder).resolve()
    manifest = read(folder / "COLLECTION.json")
    if (folder / "COLLECTION_FAILED.json").exists():
        raise ValueError("A failed collection cannot be used as a complete comparison")
    if (manifest.get("status") != "DIAGNOSTIC_COLLECTION_COMPLETE_NOT_ACCEPTANCE"
            or manifest.get("http_requests") != 36
            or [r.get("case") for r in manifest.get("cases", [])] != list(range(18))):
        raise ValueError("Need all 18 original cases, each with first and repeat responses")
    rows = []
    for index, receipt in enumerate(manifest["cases"]):
        pair = []
        for which in ("first", "repeat"):
            file = folder / f"case_{index:02d}_{which}.json"
            if sha(file) != receipt[which + "_sha256"]:
                raise ValueError("Collection receipt hash changed: " + file.name)
            value = read(file)
            questions, answers = value["input"]["questions"], value["response"]["answers"]
            if list(questions) != list(answers):
                raise ValueError("Question/answer insertion order or count changed")
            for key, question in questions.items():
                answer = answers[key]
                if list(answer["probabilities"]) != list(question["criteria"]):
                    raise ValueError("Option insertion order changed")
                expected = validate_distribution(list(answer["probabilities"].values()), list(question["criteria"]))
                if answer["choice"] != expected["choice"] or abs(float(answer["confidence"]) - expected["confidence"]) > 1e-6:
                    raise ValueError("Native choice/confidence inconsistent with saved probabilities")
            pair.append(value)
        if ordered(pair[0]["input"]) != ordered(pair[1]["input"]):
            raise ValueError("First/repeat inputs changed")
        rows.append(pair)
    return manifest, rows


def flatten(value):
    if isinstance(value, list):
        return [n for part in value for n in flatten(part)]
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("Non-finite diagnostic tensor")
    return [value]


def delta(a, b):
    if len(a) != len(b):
        raise ValueError("Diagnostic shape/count changed")
    return max((abs(x-y) for x, y in zip(a, b)), default=0.)


def calibration(response):
    diagnostics=response.get('diagnostics', {})
    runs=diagnostics.get('runs', [])
    if not runs:return dict(available=False)
    temperature=float(diagnostics['runtime']['runtime']['calibration_temperature'])
    if not math.isfinite(temperature) or temperature <= 0:raise ValueError('Invalid calibration temperature')
    logits=[row for run in runs for row in run['readout_logits']]
    if len(logits) != len(response['answers']):raise ValueError('Readout/request row count differs')
    differences=[]
    for row,answer in zip(logits,response['answers'].values()):
        saved=list(answer['probabilities'].values());values=flatten(row[:len(saved)])
        if len(values) != len(saved):raise ValueError('Readout option count differs')
        scaled=[v/temperature for v in values];peak=max(scaled)
        exps=[math.exp(v-peak) for v in scaled];total=sum(exps)
        differences.append(delta([v/total for v in exps],saved))
    worst=max(differences)
    return dict(available=True,max_probability_delta=worst,consistent_with_float32_softmax=worst <= 1e-6,
                note='Independent arithmetic check, not a change to formal confidence thresholds')


def compare(reference, candidate):
    left, a = load_collection(reference)
    right, b = load_collection(candidate)
    if not left.get("input_sha256") or left["input_sha256"] != right.get("input_sha256"):
        raise ValueError("Pinned input-file digests differ")
    rows = []
    for index, (pa, pb) in enumerate(zip(a, b)):
        if ordered(pa[0]["input"]) != ordered(pb[0]["input"]):
            raise ValueError("Cross-platform input or insertion order changed at case " + str(index))
        first, repeat = (pa[0]["response"]["answers"], pb[0]["response"]["answers"]), (pa[1]["response"]["answers"], pb[1]["response"]["answers"])
        details = []
        for key in first[0]:
            x, y = first[0][key], first[1][key]
            legacy = pa[0]["input"]["expected_answers"][key]
            details.append(dict(question=key, choices=[x["choice"], y["choice"]],
                choice_match=x["choice"] == y["choice"],
                confidence_delta=abs(x["confidence"]-y["confidence"]),
                probability_max_delta=delta(list(x["probabilities"].values()), list(y["probabilities"].values())),
                legacy_choice_match=[x["choice"] == legacy["choice"], y["choice"] == legacy["choice"]],
                legacy_confidence_delta=[abs(x["confidence"]-legacy["confidence"]), abs(y["confidence"]-legacy["confidence"])],
                repeat_confidence_delta=[abs(first[n][key]["confidence"]-repeat[n][key]["confidence"]) for n in (0,1)],
                repeat_choice_match=[first[n][key]["choice"] == repeat[n][key]["choice"] for n in (0,1)]))
        runs = [p[0]["response"].get("diagnostics", {}).get("runs", []) for p in (pa, pb)]
        readout = dict(available=bool(runs[0] and len(runs[0]) == len(runs[1])))
        if readout["available"]:
            readout.update(input_fingerprints_equal=[x.get("readout_input_shape") == y.get("readout_input_shape")
                and x.get("readout_input_float32_sha256") == y.get("readout_input_float32_sha256") for x,y in zip(*runs)],
                logits_max_delta=max(delta(flatten(x["readout_logits"]), flatten(y["readout_logits"])) for x,y in zip(*runs)))
        encoded = [p[0]["response"].get("diagnostics", {}).get("input_runs", []) for p in (pa,pb)]
        readout['encoded_input_fingerprints_available']=bool(encoded[0] and encoded[1])
        readout['encoded_input_fingerprints_equal']=encoded[0] == encoded[1] if readout['encoded_input_fingerprints_available'] else None
        rows.append(dict(case=index, questions=details, readout=readout,
                         calibration=[calibration(p[n]['response']) for p in (pa,pb) for n in (0,1)]))
    questions = [q for row in rows for q in row["questions"]]
    matching = all(q["choice_match"] and q["confidence_delta"] <= STRICT_CONFIDENCE_ATOL
                   and all(q["repeat_choice_match"]) and max(q["repeat_confidence_delta"]) <= REPEAT_ATOL for q in questions)
    legacy = all(all(q["legacy_choice_match"]) and max(q["legacy_confidence_delta"]) <= STRICT_CONFIDENCE_ATOL for q in questions)
    return dict(status="DIAGNOSTIC_COMPARISON_COMPLETE_NOT_ACCEPTANCE", cases=rows,
        cross_platform_within_existing_confidence_tolerance=matching, both_match_legacy_golden=legacy,
        max_confidence_delta=max(q["confidence_delta"] for q in questions),
        max_probability_delta=max(q["probability_max_delta"] for q in questions),
        changed_choice_cases=[r["case"] for r in rows if any(not q["choice_match"] for q in r["questions"])],
        thresholds=dict(confidence=STRICT_CONFIDENCE_ATOL, repeat=REPEAT_ATOL),
        collection_sha256=[sha(Path(folder)/"COLLECTION.json") for folder in (reference,candidate)],
        health=[left.get("health"),right.get("health")], formal_authorized=False,
        note="Readout fingerprint differences locate divergence no later than the backbone output; they do not identify its first operator. Run the original full acceptance pipeline after a repair.")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--reference",required=True);parser.add_argument("--candidate",required=True)
    parser.add_argument("--output",required=True);args=parser.parse_args()
    output=Path(args.output)
    if output.exists():raise FileExistsError("Preserve the prior comparison; select a new output")
    result=compare(args.reference,args.candidate);write(output,result)
    print(json.dumps({k:result[k] for k in ("status","max_confidence_delta","changed_choice_cases","formal_authorized")}))


if __name__ == "__main__":main()
