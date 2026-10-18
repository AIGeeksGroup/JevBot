"""Capture all 18 native regressions. Drift never writes a passing cache proof."""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import urllib.error
import urllib.request
from handoff_common import limit_threads, read, write, sha
from b1_runtime_contract import context, compare_answers, STRICT_CONFIDENCE_ATOL, REPEAT_ATOL


def http_request(state, questions, timeout):
    body = json.dumps(dict(state=state, questions=questions, diagnostics=True), ensure_ascii=False, allow_nan=False).encode()
    request = urllib.request.Request('http://127.0.0.1:8899/decide', data=body, headers={'Content-Type':'application/json'})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode('utf-8', errors='replace')
        raise RuntimeError('Golden model HTTP '+str(exc.code)+': '+raw[:3000]) from exc


def run_suite(root, package, request=None):
    root, package = Path(root).resolve(), Path(package).resolve()
    request = request or http_request
    sys.path.insert(0, str(root))
    from baseline1_exact_query_cache import ExactQueryCache
    cases = read(package/'shared/model_golden_queries.json')['cases']
    if len(cases) != 18: raise RuntimeError('Expected 18 frozen golden cases')
    folder = root/'golden_model_validation'
    folder.mkdir(exist_ok=False)  # Never erase a prior fault or re-use a prior service.
    frozen = context(root, package)
    records = []
    report = dict(schema=2, status='RUNNING', context=frozen,
                  thresholds=dict(old_confidence=STRICT_CONFIDENCE_ATOL, repeat=REPEAT_ATOL),
                  cases=records, http_requests=0, cache_hits=0, new_robot_episodes=0)
    try:
        for index, item in enumerate(cases):
            raw = []
            def call(model, state, questions, timeout=120):
                answer = request(state, questions, timeout)
                raw.append(answer)
                write(folder/f'case_{index:02d}_http_{len(raw)}.json', answer)
                report['http_requests'] += 1
                return SimpleNamespace(choices={key:SimpleNamespace(**value) for key,value in answer['answers'].items()})
            cache = ExactQueryCache(call)
            first = cache('matilda-jev-fp4', item['state'], item['questions'], timeout=120)
            second = cache('matilda-jev-fp4', item['state'], item['questions'], timeout=120)
            repeat = call('matilda-jev-fp4', item['state'], item['questions'], timeout=120)
            describe = lambda response: {key:dict(choice=value.choice, confidence=value.confidence,
                         probabilities=value.probabilities) for key,value in response.choices.items()}
            a, b, c = map(describe, (first, second, repeat))
            receipt = dict(input=item, first=a, cached=b, repeat=c, context=frozen,
                           native_diagnostics=[response.get('diagnostics') for response in raw], not_formal_metrics=True)
            path = folder/f'case_{index:02d}.json'
            write(path, receipt)
            comparison = compare_answers(item, a, b, c)
            record = dict(case=index, receipt_sha256=sha(path), **comparison, **cache.summary())
            records.append(record)
            report['cache_hits'] += cache.hits
            write(root/'MODEL_NUMERIC_REPORT.json', report)
        if not all(row['passed'] for row in records):
            raise RuntimeError('Cross-platform numerical gate failed; all 18 receipts retained. No formal permission granted.')
        report['status'] = 'PASS'
        write(root/'MODEL_NUMERIC_REPORT.json', report)
        write(root/'cache_service_proof.json', report)
        return report
    except BaseException as exc:
        report.update(status='FAIL', error=type(exc).__name__+': '+str(exc), cases_examined=len(records))
        write(root/'MODEL_NUMERIC_REPORT.json', report)
        write(root/'MODEL_NUMERIC_FAILED.json', dict(error=report['error'], report_sha256=sha(root/'MODEL_NUMERIC_REPORT.json')))
        raise


def main():
    limit_threads()
    p=argparse.ArgumentParser();p.add_argument('--run-root',required=True);p.add_argument('--package',required=True)
    args=p.parse_args();root=Path(args.run_root).resolve();sys.path.insert(0,str(root))
    from baseline1_v3_integrity import verify_sources,verify_model,verify_official_code
    verify_sources(root);verify_official_code(root);verify_model(root)
    proof=run_suite(root,args.package)
    print(json.dumps(dict(status='PASS',golden_cases=len(proof['cases']),http_requests=proof['http_requests'],new_robot_episodes=0)))

if __name__=='__main__':main()
