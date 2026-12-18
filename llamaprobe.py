#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
llamaprobe - descobre, por combinação de batch, o maior contexto (-c) que cabe na VRAM
usando testes reais com llama-bench, mede quanto de VRAM sobra e compara pp/tg em
várias profundidades de KV. Opcionalmente calibra o -fitt equivalente.

Rode no tty, sem nada mais usando a GPU. Exemplo:

  python3 llamaprobe.py -m ~/models/Qwen3.5-9B-Q5_K_S.gguf \\
      --batches 256,512,640,1024 --margin 512 --ctx-max 131072 \\
      -- -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0

Tudo depois do "--" vai direto para o llama-bench (-ngl, -fa, -ctk, -ot, ...).
Cada teste é gravado em --out (JSONL); rodar o mesmo comando de novo retoma de onde parou.

Premissas (confira no seu build):
  * llama-bench aceita -d/--n-depth e usa n_ctx = n_prompt + n_gen + n_depth
  * llama-bench -o json devolve n_prompt, n_gen, avg_ts por teste
  * VRAM lida de /sys/class/drm/cardN/device/mem_info_vram_* (GPU AMD com amdgpu)
"""
import argparse
import csv
import glob
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
import traceback

MIB = 1024 * 1024


def rd(path):
    with open(path) as f:
        return f.read()


# --------------------------------------------------------------------------- GPU

class Gpu:
    def __init__(self, dev):
        self.dev = dev
        self.f_used = os.path.join(dev, "mem_info_vram_used")
        self.f_total = os.path.join(dev, "mem_info_vram_total")
        self.f_gtt = os.path.join(dev, "mem_info_gtt_used")
        self.f_mclk = os.path.join(dev, "pp_dpm_mclk")
        self.total = int(rd(self.f_total)) / MIB
        st = self._mclk_states()
        self.mclk_top = max(st, default=0)
        self.mclk_low = min(st, default=0)

    def used(self):
        return int(rd(self.f_used)) / MIB

    def gtt(self):
        try:
            return int(rd(self.f_gtt)) / MIB
        except (OSError, ValueError):
            return 0.0

    def _mclk_states(self):
        try:
            txt = rd(self.f_mclk)
        except OSError:
            return []
        return [int(m.group(1)) for m in re.finditer(r"(\d+)\s*[Mm][Hh][Zz]", txt)]

    def mclk_active(self):
        try:
            txt = rd(self.f_mclk)
        except OSError:
            return None
        m = re.search(r"(\d+)\s*[Mm][Hh][Zz]\s*\*", txt)
        return int(m.group(1)) if m else None


def find_gpu(override):
    if override:
        return Gpu(override)
    best = None
    for d in glob.glob("/sys/class/drm/card[0-9]*/device"):
        try:
            tot = int(rd(os.path.join(d, "mem_info_vram_total")))
        except (OSError, ValueError):
            continue
        if best is None or tot > best[0]:
            best = (tot, d)
    if not best:
        sys.exit("não achei mem_info_vram_total em /sys/class/drm (GPU AMD com amdgpu?). Use --drm-dev.")
    return Gpu(best[1])


def mclk_stuck(gpu, a, rec):
    """mclk travado: o estado ativo ficou no mais baixo durante o teste inteiro.
    Oscilar entre estados intermediários é normal e não gera aviso."""
    return bool(not a.no_mclk_warn and rec["mclk"] and gpu.mclk_low
                and gpu.mclk_top > gpu.mclk_low and rec["mclk"] <= gpu.mclk_low)


class Sampler(threading.Thread):
    """Amostra VRAM usada (pico), GTT e o mclk ativo enquanto o teste roda."""

    def __init__(self, gpu, dt=0.05):
        super().__init__(daemon=True)
        self.gpu, self.dt = gpu, dt
        self.stop_ev = threading.Event()
        self.peak = 0.0
        self.gtt_peak = 0.0
        self.mclk_max = 0

    def run(self):
        n = 0
        while not self.stop_ev.is_set():
            try:
                self.peak = max(self.peak, self.gpu.used())
                self.gtt_peak = max(self.gtt_peak, self.gpu.gtt())
                if n % 5 == 0:
                    m = self.gpu.mclk_active()
                    if m:
                        self.mclk_max = max(self.mclk_max, m)
            except (OSError, ValueError):
                pass
            n += 1
            self.stop_ev.wait(self.dt)

    def finish(self):
        self.stop_ev.set()
        self.join()


# ------------------------------------------------------------------------ runner

def crash_reason(err, rc):
    """Linha mais informativa do stderr de um llama-bench que caiu. Ignora frames de backtrace
    (libggml-base.so.1(ggml_abort+0x109) [0x7f...]); a causa costuma vir antes deles."""
    frame = re.compile(r"\+0x[0-9a-fA-F]+\)|\[0x[0-9a-fA-F]+\]|^#\d+\s")
    lines = [ln.strip() for ln in (err or "").splitlines() if ln.strip() and not frame.search(ln)]
    for pat in (r"out of memory|oom|device lost|failed to allocate|unable to allocate|alloc.*fail",
                r"GGML_ASSERT|assert",
                r"error|failed|abort"):
        hit = [ln for ln in lines if re.search(pat, ln, re.I)]
        if hit:
            ln = hit[0]
            ln = ln if len(ln) <= 100 else "…" + ln[-99:]  # a causa costuma estar no fim da linha
            return f"{ln} (rc={rc})"
    return f"rc={rc}"


def parse_rows(out):
    """Extrai pp e tg (t/s) do JSON do llama-bench."""
    pp = tg = None
    try:
        i = out.index("[")
        rows, _ = json.JSONDecoder().raw_decode(out[i:])
        for r in rows:
            n_p, n_g = r.get("n_prompt", 0), r.get("n_gen", 0)
            if n_g == 0 and n_p > 0:
                pp = r["avg_ts"]
            elif n_p == 0 and n_g > 0:
                tg = r["avg_ts"]
    except (ValueError, KeyError, TypeError):
        pass
    return pp, tg


class Runner:
    def __init__(self, a, extra, gpu):
        self.a, self.extra, self.gpu = a, extra, gpu
        self.cache = {}
        self.n = 0
        fp = "|".join([os.path.abspath(a.model), str(os.path.getsize(a.model)),
                       " ".join(extra), a.bench])
        self.fp = hashlib.sha1(fp.encode()).hexdigest()[:10]
        if os.path.exists(a.out) and not a.fresh:
            with open(a.out) as f:
                for line in f:
                    try:
                        r = json.loads(line)
                        self.cache[r["key"]] = r
                    except (ValueError, KeyError):
                        continue
        self.fh = open(a.out, "a")
        self.base = self.baseline()

    def baseline(self):
        vals = []
        for _ in range(5):
            vals.append(self.gpu.used())
            time.sleep(0.1)
        return min(vals)

    def wait_idle(self, tol=150, timeout=90):
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.gpu.used() <= self.base + tol:
                return True
            time.sleep(0.5)
        print(f"  ! VRAM não voltou ao repouso ({self.gpu.used():.0f} MiB); seguindo mesmo assim", flush=True)
        return False

    def say(self, r, cached=False):
        free = self.gpu.total - r["peak"]
        pp = f'{r["pp"]:.0f}' if r["pp"] is not None else "-"
        tg = f'{r["tg"]:.1f}' if r["tg"] is not None else "-"
        flag = f"  ⚠ mclk travado em {r['mclk']}MHz" if mclk_stuck(self.gpu, self.a, r) else ""
        line = (f'  [{r["b"]}/{r["ub"]}] ctx={r["ctx"]:>6} {r["mode"]:4} {r["status"]:7} '
                f'pico={r["peak"]:6.0f} livre={free:6.0f} MiB gtt+{r["gtt"]:.0f} pp={pp} tg={tg} '
                f'({r["secs"]:.0f}s){flag}')
        if r["status"] != "ok" and r.get("err"):
            line += f'  <{r["err"]}>'
        if cached:
            line += "  [cache]"
        print(line, flush=True)

    def probe(self, b, ub, n_ctx, mode, spill_ref=None):
        """mode 'mem': só tg curto (o preenchimento do KV exercita o prefill); 'perf': pp+tg."""
        a = self.a
        p, n = (0, 16) if mode == "mem" else (a.pp, a.tg)
        reps = a.reps if mode == "perf" else 1
        key = f"{self.fp}|{b}|{ub}|{n_ctx}|{mode}|{p}|{n}|{reps}"
        if key in self.cache:
            r = self.cache[key]
            if a.verbose:
                self.say(r, cached=True)
            return r
        depth = max(0, n_ctx - p - n)
        cmd = [a.bench, "-m", a.model, "-b", str(b), "-ub", str(ub),
               "-p", str(p), "-n", str(n), "-d", str(depth), "-r", str(reps),
               "-o", "json"] + self.extra
        if a.verbose:
            print("   $", " ".join(shlex.quote(c) for c in cmd), flush=True)
        self.wait_idle()
        used0, gtt0 = self.gpu.used(), self.gpu.gtt()
        smp = Sampler(self.gpu)
        smp.start()
        t0 = time.time()
        status, rc, out, err = "ok", 0, "", ""
        try:
            if spill_ref is not None and a.spill_mib > 0:
                # Durante a busca de memória, interrompe o bench assim que a GTT
                # exceder a referência do ctx mínimo + o limite de spill.
                proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                                        stderr=subprocess.PIPE, text=True)
                while True:
                    try:
                        out, err = proc.communicate(timeout=0.05)
                        rc = proc.returncode
                        break
                    except subprocess.TimeoutExpired:
                        current_gtt = self.gpu.gtt()
                        spill_now = max(0.0, current_gtt - gtt0) - spill_ref
                        if spill_now > a.spill_mib:
                            status = "spill"
                            # Garante que o pico registrado inclua a amostra que disparou.
                            smp.gtt_peak = max(smp.gtt_peak, current_gtt)
                            proc.terminate()
                            try:
                                out, err = proc.communicate(timeout=2)
                            except subprocess.TimeoutExpired:
                                proc.kill()
                                out, err = proc.communicate()
                            rc = proc.returncode
                            break
                        if time.time() - t0 >= a.timeout:
                            status, rc = "timeout", -1
                            proc.kill()
                            out, err = proc.communicate()
                            break
            else:
                try:
                    cp = subprocess.run(cmd, capture_output=True, text=True, timeout=a.timeout)
                    rc, out, err = cp.returncode, cp.stdout, cp.stderr
                except subprocess.TimeoutExpired:
                    status, rc = "timeout", -1
        finally:
            smp.finish()
        secs = time.time() - t0
        pp, tg = parse_rows(out)
        if status == "ok":
            need_pp = mode == "perf"
            if rc != 0 or tg is None or (need_pp and pp is None):
                status = "fail"
        errline = ""
        if status == "spill":
            excess = max(0.0, smp.gtt_peak - gtt0) - (spill_ref or 0.0)
            errline = f"GTT +{excess:.0f} MiB > --spill-mib {a.spill_mib:g}"
        elif status != "ok":
            errline = crash_reason(err, rc)
        rec = dict(key=key, b=b, ub=ub, ctx=n_ctx, mode=mode, status=status,
                   peak=round(smp.peak, 1), gtt=round(max(0.0, smp.gtt_peak - gtt0), 1),
                   mclk=smp.mclk_max, pp=pp, tg=tg, secs=round(secs, 1), err=errline)
        self.cache[key] = rec
        self.fh.write(json.dumps(rec) + "\n")
        self.fh.flush()
        if self.n == 0 and status == "ok" and smp.peak - used0 < 300:
            print("  ! quase nenhuma VRAM foi vista em uso: placa errada (--drm-dev) ou modelo fora da GPU?", flush=True)
        self.n += 1
        self.say(rec)
        return rec


# ------------------------------------------------------------------------ busca

def search(R, b, ub, margin, cap):
    """Maior n_ctx (múltiplo de --step) que roda sem falhar e com pico de VRAM <= total - margin.
    A memória é ~linear no ctx: usa secante aproximando por baixo (evita crash), alterna com
    bisseção quando já existe um ponto que falhou, e para quando o modelo linear diz que não
    cabe mais um passo."""
    a = R.a
    step = a.step
    limit = R.gpu.total - margin
    limit_eff = limit - (64 if margin == 0 else 0)  # sem margem pedida, deixa uma folga p/ o driver
    q = lambda x: int(x) // step * step
    top, lo = q(cap), q(a.ctx_min)
    recs = {}

    ref = [0.0]  # GTT já usada no ctx mínimo (pinned/CPU); só o crescimento acima disso é "despejo"

    def spill(r):
        return a.spill_mib > 0 and r["gtt"] - ref[0] > a.spill_mib

    def slow(r):
        return a.min_tg > 0 and (r["tg"] or 0) < a.min_tg

    def good(r):
        return r["status"] == "ok" and r["peak"] <= limit and not spill(r) and not slow(r)

    def go(ctx):
        r = recs[ctx] = R.probe(b, ub, ctx, "mem",
                                spill_ref=ref[0] if ctx != lo else None)
        if ctx != lo:
            if r["status"] == "spill" or (r["status"] == "ok" and spill(r)):
                print(f"      ↳ descartado: GTT +{r['gtt'] - ref[0]:.0f} MiB acima do ctx mínimo "
                      "(VRAM sendo despejada para a RAM?)", flush=True)
            elif r["status"] == "ok" and slow(r):
                print(f"      ↳ descartado: tg {r['tg']:.1f} < --min-tg {a.min_tg:g}", flush=True)
        return r

    def two_largest():
        # só pontos limpos: com despejo o pico de VRAM satura e estraga a reta
        return sorted((c, r["peak"]) for c, r in recs.items()
                      if r["status"] == "ok" and not spill(r))[-2:]

    def slope():
        pts = two_largest()
        if len(pts) == 2 and pts[1][0] > pts[0][0] and pts[1][1] > pts[0][1]:
            return (pts[1][1] - pts[0][1]) / (pts[1][0] - pts[0][0])
        return None

    go(lo)
    ref[0] = recs[lo]["gtt"]
    if not good(recs[lo]):
        return None, recs[lo], ref[0]
    good_ctx, bad_ctx, it, jumped = lo, None, 0, False
    nxt = min(q(a.start), top) if q(a.start) > lo else None
    while True:
        if bad_ctx is not None and bad_ctx - good_ctx <= step:
            break
        if bad_ctx is None and good_ctx >= top:
            break
        upper = bad_ctx - step if bad_ctx is not None else top
        if nxt is not None:
            cand, nxt = nxt, None
        else:
            cand, sl = None, slope()
            if sl and (bad_ctx is None or it % 2 == 0):
                c2, p2 = two_largest()[-1]
                aim = limit_eff - (0 if jumped else 96)  # 1º salto mira mais baixo
                cand = q(c2 + (aim - p2) / sl)
                jumped = True
            if cand is None:
                cand = min(top, good_ctx * 2) if bad_ctx is None else q((good_ctx + bad_ctx) / 2)
            it += 1
        cand = min(max(cand, good_ctx + step), upper)
        r = go(cand)
        if good(r):
            good_ctx = cand
            sl = slope()
            if sl and limit_eff - r["peak"] < sl * step:
                break  # o modelo linear diz que mais um passo não cabe
        else:
            bad_ctx = cand
    return good_ctx, recs[good_ctx], ref[0]


def perf(R, b, ub, ctx):
    a = R.a
    dmax = ctx - a.pp - a.tg
    if dmax < 0:
        return dmax, {}
    ds = sorted({d for d in a.depths if 0 <= d < dmax} | {dmax})
    return dmax, {d: R.probe(b, ub, d + a.pp + a.tg, "perf") for d in ds}


# ------------------------------------------------------------- calibração do -fitt

def fit_ctx(R, b, ub, X):
    """Sobe o llama-server só até o fit decidir; devolve o ctx que ele escolheu
    (10**9 = sem redução, 0 = não coube, None = não deu para saber)."""
    a = R.a
    cmd = [a.server, "-m", a.model, "-b", str(b), "-ub", str(ub), "-c", "0",
           "--port", str(a.port), "-fit", "on", "-fitt", str(int(X)), "-fitc", str(a.ctx_min)]
    cmd += shlex.split(a.server_extra)
    if a.verbose:
        print("   $", " ".join(shlex.quote(c) for c in cmd), flush=True)
    R.wait_idle()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    timer = threading.Timer(a.fit_timeout, proc.kill)
    timer.start()
    reduced, verdict = None, None
    try:
        for line in proc.stdout:
            m = re.search(r"context size reduced from (\d+) to (\d+)", line)
            if m:
                reduced = int(m.group(2))
            if "successfully fit params" in line:
                verdict = reduced if reduced else 10 ** 9
                break
            if re.search(r"failed to fit", line):
                verdict = 0
                break
    finally:
        timer.cancel()
        proc.kill()
        proc.wait()
    return verdict


def calibrate_fitt(R, b, ub, target_ctx, res=32, hi=2048):
    """Menor -fitt (MiB) com que o fit do llama-server escolhe ctx <= target_ctx."""
    n0 = fit_ctx(R, b, ub, 0)
    print(f"  fitt=0 -> ctx do fit = {n0}", flush=True)
    if not n0:
        return None
    if n0 <= target_ctx:
        return 0
    n_hi = fit_ctx(R, b, ub, hi)
    print(f"  fitt={hi} -> ctx do fit = {n_hi}", flush=True)
    if n_hi is None or n_hi > target_ctx:
        return f">{hi}"
    lo_x, hi_x = 0, hi
    while hi_x - lo_x > res:
        mid = (lo_x + hi_x) // 2 // 8 * 8
        n = fit_ctx(R, b, ub, mid)
        print(f"  fitt={mid} -> ctx do fit = {n}", flush=True)
        if n is None:
            return None
        if n <= target_ctx:
            hi_x = mid
        else:
            lo_x = mid
    return hi_x


# ------------------------------------------------------------------------- saída

def cell(rec, ref=0.0, a=None):
    if not rec:
        return "-"
    if rec["status"] != "ok":
        return "FALHOU"
    t = f'{rec["pp"]:.0f}/{rec["tg"]:.1f}'
    if a and a.spill_mib > 0 and rec["gtt"] - ref > a.spill_mib:
        t += " ⚠spill"
    return t


def table(rows, header):
    w = [max(len(str(x)) for x in col) for col in zip(header, *rows)]
    fmt = lambda r: "  ".join(str(x).ljust(w[i]) for i, x in enumerate(r))
    print(fmt(header))
    print("  ".join("-" * x for x in w))
    for r in rows:
        print(fmt(r))


def summary(R, rows):
    a, total = R.a, R.gpu.total
    if not rows:
        return
    depths = sorted(a.depths)
    header = ["b/ub", "ctx limite", "livre", f"ctx c/{a.margin:g}MiB", "livre", "fitt"]
    header += [f"pp/tg d={d}" for d in depths] + ["pp/tg @max"]
    body, csv_rows = [], []
    for r in rows:
        pf = r.get("perf", {})
        dmax = r.get("dmax")
        line = [f'{r["b"]}/{r["ub"]}',
                r["c0"] or "-", f'{r["free0"]:.0f}' if r["c0"] else "-",
                r["cm"] or "-", f'{r["freem"]:.0f}' if r["cm"] else "-",
                r.get("fitt", "-")]
        ref = r.get("gtt_ref", 0.0)
        line += [cell(pf.get(d), ref, a) if (dmax is not None and d < dmax) else "-" for d in depths]
        line += [cell(pf.get(dmax), ref, a) if dmax is not None else "-"]
        body.append(line)
        csv_rows.append(line)
    print("\n" + "=" * 78)
    print(f"VRAM total {total:.0f} MiB | pp={a.pp} tg={a.tg} | célula = pp t/s / tg t/s na profundidade d")
    table(body, header)
    print("\nFlags (empírico; -fit off porque o -c já está decidido):")
    for r in rows:
        if r["cm"]:
            s = f'  -c {r["cm"]} -b {r["b"]} -ub {r["ub"]} -fit off'
            if "fitt" in r and r["fitt"] != "-":
                s += f'      # ou, sem -c: -fitt {r["fitt"]}'
            print(s)
    done = [r for r in rows if r.get("perf") and r.get("dmax") in r["perf"]
            and r["perf"][r["dmax"]]["status"] == "ok"]
    if done:
        bt = max(done, key=lambda r: r["perf"][r["dmax"]]["tg"])
        bp = max(done, key=lambda r: r["perf"][r["dmax"]]["pp"])
        bc = max(done, key=lambda r: r["cm"])
        print(f'\nmelhor tg no ctx máximo: {bt["b"]}/{bt["ub"]} ({bt["perf"][bt["dmax"]]["tg"]:.1f} t/s)')
        print(f'melhor pp no ctx máximo: {bp["b"]}/{bp["ub"]} ({bp["perf"][bp["dmax"]]["pp"]:.0f} t/s)')
        print(f'maior contexto:          {bc["b"]}/{bc["ub"]} ({bc["cm"]})')
    if any("⚠spill" in str(c) for ln in body for c in ln):
        print("\n⚠ spill: a GTT cresceu bem acima do ctx mínimo nesses testes; a VRAM estourou e o driver "
              "jogou buffers na RAM (o tg despenca). Reduza o ctx ou aumente a margem.")
    low = [x for x in R.cache.values() if x["mode"] == "perf" and mclk_stuck(R.gpu, a, x)]
    if low:
        print(f"\n⚠ em {len(low)} teste(s) o mclk ficou travado no estado mais baixo ({R.gpu.mclk_low} MHz): "
              "tg/pp podem estar subestimados (veja pp_dpm_mclk e a taxa de atualização do monitor).")
    path = os.path.splitext(a.out)[0] + ".csv"
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(csv_rows)
    print(f"\nresumo em {path}; testes brutos em {a.out}")


def parse_batches(s):
    out = []
    for tok in s.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if ":" in tok:
            b, ub = tok.split(":")
            out.append((int(b), int(ub)))
        else:
            out.append((int(tok), int(tok)))
    return out


def main():
    argv = sys.argv[1:]
    extra = []
    if "--" in argv:
        i = argv.index("--")
        extra, argv = argv[i + 1:], argv[:i]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-m", "--model", required=True)
    ap.add_argument("--bench", default="llama-bench")
    ap.add_argument("--batches", default="512",
                    help="lista de -b (usa -ub igual) ou b:ub, ex.: 256,512,2048:512")
    ap.add_argument("--margin", type=float, default=512, help="VRAM livre mínima no pico, MiB (padrão 512)")
    ap.add_argument("--ctx-min", type=int, default=4096)
    ap.add_argument("--ctx-max", type=int, default=131072)
    ap.add_argument("--start", type=int, default=32768, help="2º ponto da busca (padrão 32768)")
    ap.add_argument("--step", type=int, default=2048, help="resolução da busca em tokens (múltiplo de 256)")
    ap.add_argument("--pp", type=int, default=2048, help="tokens de prompt no teste de desempenho")
    ap.add_argument("--tg", type=int, default=32, help="tokens gerados no teste de desempenho")
    ap.add_argument("--depths", default="0,8192,32768", help="profundidades de KV para comparar pp/tg")
    ap.add_argument("--reps", type=int, default=1, help="repetições no teste de desempenho")
    ap.add_argument("--spill-mib", type=float, default=256,
                    help="GTT acima do ctx mínimo (MiB) que conta como VRAM despejada na RAM; interrompe o bench ao exceder; 0 desliga")
    ap.add_argument("--min-tg", type=float, default=0,
                    help="tg mínimo (t/s) aceitável; abaixo disso o ctx é descartado (0 desliga)")
    ap.add_argument("--no-mclk-warn", action="store_true", help="não avisar sobre mclk travado")
    ap.add_argument("--skip-perf", action="store_true", help="só achar ctx/VRAM, sem medir pp/tg")
    ap.add_argument("--timeout", type=int, default=1800, help="segundos por teste")
    ap.add_argument("--out", default="llamaprobe.jsonl")
    ap.add_argument("--fresh", action="store_true", help="ignorar o cache de testes anteriores")
    ap.add_argument("--drm-dev", help="ex.: /sys/class/drm/card1/device")
    ap.add_argument("--server", help="caminho do llama-server: liga a calibração do -fitt")
    ap.add_argument("--server-extra", default="",
                    help='flags do llama-server SEM -ngl/-ot (o fit aborta se existirem), ex.: "-fa on -ctk q8_0 -ctv q8_0"')
    ap.add_argument("--port", type=int, default=8099)
    ap.add_argument("--fit-timeout", type=int, default=120)
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args(argv)
    a.depths = [int(x) for x in a.depths.split(",") if x.strip()]
    a.step = max(256, a.step // 256 * 256)

    if not os.path.exists(a.model):
        sys.exit(f"modelo não encontrado: {a.model}")
    if shutil.which(a.bench) is None and not os.path.exists(a.bench):
        sys.exit(f"llama-bench não encontrado: {a.bench} (use --bench)")
    gpu = find_gpu(a.drm_dev)
    R = Runner(a, extra, gpu)
    print(f"GPU {gpu.dev}: {gpu.total:.0f} MiB, em repouso {R.base:.0f} MiB usados, "
          f"mclk máx {gpu.mclk_top} MHz")
    if R.base > 300:
        print("  ! já há bastante VRAM em uso antes dos testes (desktop/outro processo?). O ideal é rodar no tty.")
    cfgs = parse_batches(a.batches)
    print(f"batches: {cfgs} | margem {a.margin:g} MiB | ctx {a.ctx_min}..{a.ctx_max} passo {a.step}")

    rows = []

    def run_cfg(b, ub, row):
        c0, r0, gref = search(R, b, ub, 0, a.ctx_max)
        if c0 is None:
            print(f"  nem o ctx mínimo ({a.ctx_min}) roda: {r0.get('err') or r0['status']}")
            return
        row.update(c0=c0, free0=R.gpu.total - r0["peak"], gtt_ref=gref)
        if a.margin > 0:
            cm, rm, _ = search(R, b, ub, a.margin, c0)
        else:
            cm, rm = c0, r0
        if cm is None:
            print(f"  com margem de {a.margin:g} MiB nem o ctx mínimo cabe")
            return
        row.update(cm=cm, freem=R.gpu.total - rm["peak"])
        print(f"  -> ctx limite {c0} (sobram {row['free0']:.0f} MiB) | "
              f"ctx com margem {cm} (sobram {row['freem']:.0f} MiB)", flush=True)
        if not a.skip_perf:
            row["dmax"], row["perf"] = perf(R, b, ub, cm)
        if a.server:
            print("  calibrando -fitt ...", flush=True)
            x = calibrate_fitt(R, b, ub, cm)
            row["fitt"] = "?" if x is None else x
            print(f"  -> -fitt {row['fitt']}", flush=True)

    try:
        for b, ub in cfgs:
            print(f"\n== batch {b}/{ub} ==", flush=True)
            row = dict(b=b, ub=ub, c0=None, cm=None, free0=0, freem=0)
            rows.append(row)
            try:
                run_cfg(b, ub, row)
            except Exception as e:  # bug ou erro inesperado: segue para o próximo batch
                print(f"  ! erro inesperado no batch {b}/{ub}: {type(e).__name__}: {e} "
                      "(seguindo para o próximo; o que já rodou está no cache)", flush=True)
                traceback.print_exc()
    except KeyboardInterrupt:
        print("\ninterrompido; resumo do que já terminou (rode de novo para retomar do cache)")
    finally:
        summary(R, rows)


if __name__ == "__main__":
    main()
