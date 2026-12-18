#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""Long-generation soak for FastFlowLM chat models (issue #1449's workload), Python 3.9+ standard library only.

usage: longgen.py --flm-bin FLM --model TAG [--seconds 3600] [--concurrent-seconds 1200] [--max-tokens 12000]
                  [--ctx-len 92303] [--out DIR] [--serve-args="..."] [--stall 120]

One `flm serve TAG --ctx-len N` (no --quiet). Streamed requests of ~2K-token French documents with long thinking-on
replies, sampled like the report (temperature 0.6, top_p 0.95, top_k 20, presence_penalty 1.5), one after the other
for --seconds, then two at a time for --concurrent-seconds. Fails, and stops at once (no request is stacked on a
stuck NPU), on: no streamed chunk for --stall seconds, an HTTP error, a dead server, or a server log line that shows
an NPU run that did not complete / a fallback to the host / an XRT error. Prints RESULT PASS / FAIL; exit 1 on FAIL.
"""
import argparse, http.client, json, os, random, re, subprocess, sys, threading, time

DOCS = [
    "La Loire est le plus long fleuve de France. Elle prend sa source au mont Gerbier-de-Jonc, dans le Massif central, "
    "et se jette dans l'océan Atlantique à Saint-Nazaire. Son cours, long de plus de mille kilomètres, traverse des "
    "régions très différentes : des gorges étroites du Velay aux vastes plaines alluviales de l'Orléanais et de la "
    "Touraine. On la surnomme souvent le dernier fleuve sauvage d'Europe, car son lit n'a jamais été entièrement "
    "canalisé. Ses crues, parfois violentes, ont façonné les paysages et la vie des villages riverains, qui ont bâti "
    "des levées pour se protéger. Les châteaux de la Loire, construits pour la plupart à la Renaissance, témoignent de "
    "la présence de la cour royale dans la région aux quinzième et seizième siècles.",
    "La révolution industrielle a profondément transformé la société française au dix-neuvième siècle. Les chemins de "
    "fer ont relié les grandes villes, les usines textiles se sont multipliées dans le Nord et en Alsace, et les mines "
    "de charbon ont attiré des milliers de travailleurs venus des campagnes. Cette transformation a créé de nouvelles "
    "classes sociales, une bourgeoisie industrielle prospère et un prolétariat ouvrier aux conditions de vie souvent "
    "très dures. Les lois sociales sont apparues lentement : limitation du travail des enfants, droit de grève en 1864, "
    "reconnaissance des syndicats en 1884. Les écrivains, comme Zola dans Germinal, ont décrit cette réalité avec une "
    "précision qui a marqué durablement l'opinion publique.",
    "La photosynthèse est le processus par lequel les plantes, les algues et certaines bactéries convertissent "
    "l'énergie lumineuse en énergie chimique. Dans les chloroplastes, la chlorophylle absorbe surtout la lumière rouge "
    "et bleue. L'énergie captée permet de décomposer l'eau, ce qui libère de l'oxygène, et de produire des molécules "
    "riches en énergie, l'ATP et le NADPH. Ces molécules alimentent ensuite le cycle de Calvin, qui fixe le dioxyde de "
    "carbone de l'air pour fabriquer des sucres. Ce mécanisme est à la base de presque toutes les chaînes alimentaires "
    "et a façonné la composition de l'atmosphère terrestre depuis plus de deux milliards d'années.",
    "Une banque centrale fixe le taux directeur auquel elle prête aux banques commerciales. Lorsque l'inflation dépasse "
    "durablement sa cible, elle relève ce taux : le crédit devient plus cher, la demande ralentit et la hausse des prix "
    "finit par se modérer. À l'inverse, en période de récession, elle abaisse ses taux et peut acheter des titres sur les "
    "marchés pour soutenir l'activité. Ces décisions agissent avec retard, souvent de douze à dix-huit mois, ce qui "
    "oblige les responsables à anticiper l'évolution de l'économie. La crédibilité de l'institution est essentielle : "
    "si les ménages et les entreprises croient à la cible, leurs anticipations aident à la tenir.",
    "Le compilateur traduit un programme écrit dans un langage de haut niveau en instructions que le processeur peut "
    "exécuter. Il commence par une analyse lexicale, qui découpe le texte en jetons, puis une analyse syntaxique, qui "
    "construit un arbre représentant la structure du programme. Viennent ensuite l'analyse sémantique, qui vérifie les "
    "types et la portée des variables, et plusieurs passes d'optimisation sur une représentation intermédiaire : "
    "propagation des constantes, élimination du code mort, déroulement des boucles, allocation des registres. La "
    "dernière étape produit le code machine. Un bon compilateur doit être correct avant d'être rapide.",
    "Le marché du village se tient chaque samedi matin sur la place de l'église. Les maraîchers y vendent des légumes "
    "de saison, les fromagers proposent des tommes et des chèvres affinés dans des caves voisines, et le boulanger "
    "installe ses pains au levain sur une longue table en bois. Les habitants s'y retrouvent autant pour faire leurs "
    "courses que pour échanger des nouvelles. En hiver, on y trouve des courges, des choux et des pommes de garde ; au "
    "printemps, les premières asperges et les fraises arrivent. Le marché a survécu à l'ouverture d'un supermarché à "
    "l'entrée du bourg, grâce à la fidélité de ses clients et à la qualité de ses produits.",
    "Le réchauffement climatique modifie déjà les glaciers des Alpes. Depuis le milieu du dix-neuvième siècle, ils ont "
    "perdu plus de la moitié de leur volume, et la fonte s'est accélérée au cours des dernières décennies. Les "
    "conséquences sont multiples : diminution des réserves d'eau pour l'été, instabilité des parois rocheuses autrefois "
    "cimentées par le permafrost, transformation des paysages et de l'économie touristique. Les scientifiques mesurent "
    "chaque année le bilan de masse de plusieurs glaciers de référence, en comparant l'accumulation de neige en hiver "
    "et l'ablation en été, afin de suivre ces évolutions avec précision.",
    "La traduction automatique a beaucoup progressé grâce aux réseaux de neurones. Les premiers systèmes reposaient sur "
    "des règles écrites à la main, puis sur des modèles statistiques entraînés sur de grands corpus bilingues. Les "
    "modèles actuels apprennent des représentations continues des mots et des phrases, et un mécanisme d'attention leur "
    "permet de relier chaque mot produit aux parties pertinentes du texte source. Ils restent pourtant fragiles face aux "
    "expressions idiomatiques, aux noms propres rares et aux textes très techniques, et une relecture humaine demeure "
    "nécessaire pour les documents importants.",
]
TASKS = [
    "Rédige une analyse détaillée et structurée de ce document, en plusieurs parties, avec une introduction, un "
    "développement argumenté et une conclusion. Ajoute ensuite une liste de dix questions d'examen avec leurs réponses.",
    "Écris un long article de vulgarisation en français qui reprend chaque thème de ce document, l'explique à un "
    "lycéen, puis propose des exemples concrets et un glossaire de vingt termes.",
    "Résume chaque paragraphe de ce document, compare ensuite les thèmes entre eux, et termine par un plan de cours de "
    "huit séances avec les objectifs, les activités et l'évaluation de chaque séance.",
    "Traduis ce document en anglais, puis commente tes choix de traduction paragraphe par paragraphe et propose une "
    "version simplifiée en français facile.",
]
BAD = re.compile(r"did not (end|complete)|not completed|failed twice|on the host \(|destructed while|\[XRT\] ERROR|\*ERROR\*|SIGABRT|"
                 r"Aborted \(core|abort\(\)|terminate called|[Ss]egmentation fault|unhandled exception|npu_error")
# a client's hang-up after its stream ended (Windows: "connection was aborted by the software in your host machine")
# and the streamed text are not server faults
BENIGN = re.compile(r"Client connection lost|ChatCompletionChunk|Usage: ")
A = None


def document(seed):
    """~2K tokens of French: the paragraphs shuffled and repeated"""
    r = random.Random(seed)
    parts = []
    while sum(len(p) for p in parts) < 7600:
        ps = DOCS[:]
        r.shuffle(ps)
        parts += ps
    return f"Document {seed}.\n\n" + "\n\n".join(parts) + "\n\n" + r.choice(TASKS)


def ram_gb():
    try:
        if os.name == "nt":
            o = subprocess.run(["powershell", "-NoProfile", "-Command",
                                "(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory"],
                               capture_output=True, text=True, timeout=60).stdout
            return int(o.strip()) / 2**30
        return int(next(x for x in open("/proc/meminfo") if x.startswith("MemTotal")).split()[1]) / 2**20
    except Exception:  # noqa: BLE001
        return 0.0


def kernel_log():
    if os.name == "nt":
        return ""
    for cmd in (["dmesg", "-T"], ["journalctl", "-k", "-n", "400", "--no-pager"]):
        try:
            o = subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout
            if o:
                return "\n".join(x for x in o.splitlines() if "amdxdna" in x.lower() or "accel" in x.lower())[-6000:]
        except Exception:  # noqa: BLE001
            pass
    return "(no kernel log access)"


class Run:
    def __init__(self, port, log_path):
        self.port, self.log_path = port, log_path
        self.lock = threading.Lock()
        self.errors, self.done = [], []
        self.log_pos = 0
        self.stop = threading.Event()

    def fail(self, msg):
        with self.lock:
            self.errors.append(msg)
        print(f"  FAIL {msg}", flush=True)
        self.stop.set()

    def scan_log(self):
        """new server log lines; a bad one fails the run"""
        try:
            with open(self.log_path, "rb") as f:
                f.seek(self.log_pos)
                new = f.read().decode("utf-8", errors="replace")
                self.log_pos = f.tell()
        except OSError:
            return ""
        for line in new.splitlines():
            if BAD.search(line) and not BENIGN.search(line):
                self.fail(f"server log: {line.strip()[:240]}")
        return new

    def request(self, seed, who):
        body = {"model": A.model, "messages": [{"role": "user", "content": document(seed)}], "stream": True,
                "max_tokens": A.max_tokens, "temperature": 0.6, "top_p": 0.95, "top_k": 20, "presence_penalty": 1.5}
        t0 = last = time.time()
        n = 0
        # a request the server queued behind another (one generation at a time) waits up to --queue-wait for its first
        # chunk; from there on --stall applies (a stuck NPU stalls the request in flight, which the other worker sees)
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=A.queue_wait)
        try:
            conn.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
            resp = conn.getresponse()
            if resp.status != 200:
                self.fail(f"{who} seed {seed}: HTTP {resp.status} {resp.read()[:200]!r}")
                return
            finish = None
            # the response's socket (the connection gives it up when the response closes it)
            sk = conn.sock or getattr(getattr(resp.fp, "raw", None), "_sock", None)
            for line in resp:
                if self.stop.is_set():
                    return
                line = line.strip()
                if not line.startswith(b"data:"):
                    continue
                if sk is not None:
                    sk.settimeout(A.stall)
                    sk = None
                d = line[5:].strip()
                if d == b"[DONE]":
                    break
                ch = json.loads(d).get("choices") or []
                if ch:
                    delta = ch[0].get("delta", {})
                    if delta.get("content") or delta.get("reasoning_content"):
                        n += 1
                    finish = ch[0].get("finish_reason") or finish
                last = time.time()
            dt = time.time() - t0
            with self.lock:
                self.done.append((n, dt))
            print(f"  [{time.strftime('%H:%M:%S')}] {who} seed {seed}: {n} chunks in {dt:.0f} s "
                  f"({n / max(dt, 1e-9):.1f}/s) finish {finish}", flush=True)
        except (OSError, http.client.HTTPException) as e:
            self.fail(f"{who} seed {seed}: {e!r} after {time.time() - t0:.0f} s, {n} chunks, "
                      f"{time.time() - last:.0f} s since the last chunk")
        finally:
            conn.close()

    def phase(self, seconds, workers, seed0, server):
        end = time.time() + seconds

        def loop(w):
            seed = seed0 + 1000 * w
            while time.time() < end and not self.stop.is_set():
                self.request(seed, f"w{w}")
                seed += 1

        ts = [threading.Thread(target=loop, args=(w,), daemon=True) for w in range(workers)]
        [t.start() for t in ts]
        while any(t.is_alive() for t in ts):
            time.sleep(5)
            self.scan_log()
            if not server.alive():
                self.fail("server died")
            if self.stop.is_set():
                break
        for t in ts:   # a request in flight ends within --stall once stop is set
            t.join(A.stall + 30)
        self.scan_log()


def main():
    global A
    ap = argparse.ArgumentParser()
    ap.add_argument("--flm-bin", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--seconds", type=float, default=3600, help="one request at a time")
    ap.add_argument("--concurrent-seconds", type=float, default=1200, help="two requests at a time")
    ap.add_argument("--max-tokens", type=int, default=12000)
    ap.add_argument("--ctx-len", type=int, default=92303)
    ap.add_argument("--stall", type=float, default=120, help="seconds without a streamed chunk = a stuck NPU")
    ap.add_argument("--queue-wait", type=float, default=1800, help="seconds a queued request may wait for its first chunk")
    ap.add_argument("--min-ram-gb", type=float, default=60)
    ap.add_argument("--serve-args", default="")
    ap.add_argument("--out", default="longgen-out")
    ap.add_argument("--seed", type=int, default=1)
    A = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, os.path.dirname(here))  # .github/script, for npu_test
    from npu_test.server import FlmServer  # noqa: E402
    os.makedirs(A.out, exist_ok=True)
    gb = ram_gb()
    print(f"RAM {gb:.1f} GB", flush=True)
    if gb and gb < A.min_ram_gb:
        print(f"RESULT SKIP (RAM {gb:.0f} GB < {A.min_ram_gb:.0f} GB)", flush=True)
        return 0
    s = FlmServer(A.flm_bin, name="longgen-" + A.model.replace(":", "_"), log_dir=A.out, ready_timeout=1200,
                  args=[A.model, "--ctx-len", str(A.ctx_len)] + A.serve_args.split())
    s.start()
    r = Run(s.port, s.log_path)
    try:
        print(f"server {s.version} on {s.port}", flush=True)
        r.scan_log()
        if A.seconds > 0 and not r.stop.is_set():
            print(f"== one at a time, {A.seconds:.0f} s", flush=True)
            r.phase(A.seconds, 1, A.seed, s)
        if A.concurrent_seconds > 0 and not r.stop.is_set():
            print(f"== two at a time, {A.concurrent_seconds:.0f} s", flush=True)
            r.phase(A.concurrent_seconds, 2, A.seed + 500, s)
        log = open(s.log_path, encoding="utf-8", errors="replace").read()
        al = re.findall(r"acceptance length: ([0-9.]+)", log)
        low = len(re.findall(r"too low", log))
        chunks, secs = sum(n for n, _ in r.done), sum(t for _, t in r.done)
        print(f"requests {len(r.done)}, chunks {chunks}, decode time {secs:.0f} s, "
              f"acceptance lengths {al[-12:]}, 'too low' lines {low}", flush=True)
    finally:
        if r.errors:
            k = kernel_log()
            if k:
                print("== kernel log (amdxdna)\n" + k, flush=True)
            print("== server log tail\n" + s.log_tail(60), flush=True)
        s.stop()
    print("RESULT", "FAIL" if r.errors or not r.done else "PASS", flush=True)
    return 1 if r.errors or not r.done else 0


if __name__ == "__main__":
    sys.exit(main())
