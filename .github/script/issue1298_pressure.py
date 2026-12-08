#!/usr/bin/env python3
"""FLM#1298 pressure test: chat + Whisper + embeddings in one server, with model swaps.

usage: python issue1298_pressure.py --flm-bin FLM --out DIR [--seconds 600] [--threads 3]

1. reference: one server (chat model + -a 1 + -e 1); every request twice at temperature 0, answers
   must be identical; also per chat model, so later swaps have a reference.
2. hammer: --threads workers send chat / transcription / embedding requests in random order for
   --seconds, with chat requests rotating over --models (so the server swaps engines and releases the
   old one each time). Every answer must equal its reference.
3. the server's process memory is sampled after every swap round; it is printed, not judged.
"""
import argparse, json, os, random, subprocess, sys, threading, time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from npu_test.server import FlmServer  # noqa: E402

AUDIO = Path(__file__).parent / 'npu_test' / 'assets' / 'test_audio.mp3'
PROMPTS = ['List three primary colors, comma separated.',
           'Write one sentence about the moon. ' * 40 + 'Summarize the text above in five words.']


def mem_mb(pid):
    try:
        if os.name == 'nt':
            out = subprocess.run(['powershell', '-NoProfile', '-Command',
                                  f'(Get-Process -Id {pid}).PrivateMemorySize64'],
                                 capture_output=True, text=True, timeout=60).stdout.strip()
            return int(out) / 2**20
        for line in open(f'/proc/{pid}/status'):
            if line.startswith('VmRSS'):
                return int(line.split()[1]) / 1024
    except Exception:
        return None


def chat(c, model, prompt):
    r = c.chat(model, [{'role': 'user', 'content': prompt}], stream=False, temperature=0, max_tokens=48,
               chat_template_kwargs={'enable_thinking': False})
    return r.content


def asr(c):
    _, raw = c.post_multipart('/v1/audio/transcriptions', {'model': 'whisper-v3:turbo', 'temperature': '0'},
                              {'file': (AUDIO.name, AUDIO.read_bytes(), 'audio/mpeg')})
    body = json.loads(raw.decode('utf-8', 'replace'))
    if 'error' in body or 'text' not in body:
        raise RuntimeError('asr: ' + raw[:200].decode('utf-8', 'replace'))
    return body['text']


def embed(c):
    body = c.post_json('/v1/embeddings', {'model': 'embed-gemma:300m', 'input': ['red apple', 'blue sky']})
    return tuple(round(x, 4) for d in body['data'] for x in d['embedding'][:16])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--flm-bin', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--models', default='qwen3:0.6b,llama3.2:1b,gemma4-it:e2b,qwen3.5:0.8b')
    ap.add_argument('--seconds', type=float, default=600)
    ap.add_argument('--threads', type=int, default=3)
    a = ap.parse_args()
    models = a.models.split(',')
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    srv = FlmServer(a.flm_bin, name='issue1298', log_dir=out, args=[models[0], '-a', '1', '-e', '1'],
                    ready_timeout=900)
    srv.start()
    c, pid = srv.client, srv.proc.pid
    log = []
    try:
        print(f'started pid {pid}, mem {mem_mb(pid)} MB', flush=True)
        ref = {}
        jobs = [('asr', asr), ('embed', embed)]
        for m in models:
            for i, p in enumerate(PROMPTS):
                jobs.append((f'chat:{m}:{i}', lambda c, m=m, p=p: chat(c, m, p)))
        for name, fn in jobs:
            x, y = fn(c), fn(c)
            if x != y:
                print(f'FAIL reference not deterministic: {name}\n  {x!r}\n  {y!r}')
                return 1
            ref[name] = x
            print(f'ref {name}: {str(x)[:90]!r}', flush=True)
        log.append(('after reference', mem_mb(pid)))
        print(f'mem after reference: {log[-1][1]} MB', flush=True)

        # Chat requests go round the models in lock step so every round swaps engines once per model.
        stop = time.time() + a.seconds
        cnt, bad, lock = {}, [], threading.Lock()
        rnd = [0]

        def work(seed):
            r = random.Random(seed)
            while time.time() < stop and not bad:
                kind = r.choice(['chat', 'chat', 'asr', 'embed'])
                if kind == 'chat':
                    with lock:
                        m = models[(rnd[0] // 2) % len(models)]
                        rnd[0] += 1
                    name = f'chat:{m}:{r.randrange(len(PROMPTS))}'
                else:
                    name = kind
                fn = dict(jobs)[name]
                try:
                    got = fn(c)
                except Exception as e:  # noqa: BLE001
                    got = f'EXC {type(e).__name__}: {e}'
                with lock:
                    cnt[name] = cnt.get(name, 0) + 1
                    if got != ref[name]:
                        bad.append((name, got))

        def sampler():
            while time.time() < stop and not bad:
                time.sleep(30)
                log.append((f't+{int(a.seconds - (stop - time.time()))}s round {rnd[0] // 2}', mem_mb(pid)))
                print(f'mem {log[-1][0]}: {log[-1][1]} MB, requests {sum(cnt.values())}', flush=True)

        ts = [threading.Thread(target=work, args=(s,)) for s in range(a.threads)] + [threading.Thread(target=sampler)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        print('requests:', json.dumps(cnt, sort_keys=True))
        if srv.died(grace=1):
            print('FAIL server died\n' + srv.log_tail())
            return 1
        if bad:
            for name, got in bad[:5]:
                print(f'FAIL {name}: {str(got)[:300]!r}\n  ref {str(ref[name])[:300]!r}')
            return 1
        print(f'PASS {sum(cnt.values())} requests, {rnd[0] // 2} model swaps, all equal to reference')
        return 0
    finally:
        (out / 'memory.json').write_text(json.dumps(log, indent=1))
        srv.stop()


if __name__ == '__main__':
    sys.exit(main())
