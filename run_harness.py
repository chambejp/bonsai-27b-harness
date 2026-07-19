#!/usr/bin/env python3
"""Bonsai 27B break-point harness: same prompts, same GPU, same engine —
Bonsai 1-bit / ternary vs the Qwen3.6-27B they were trained from.

Usage:
  python3 run_harness.py --list
  python3 run_harness.py --model base-q4km          # run one model
  python3 run_harness.py --all                       # run every model sequentially
  python3 run_harness.py --summary                   # rebuild results/summary.md
Results append to results/<model>.jsonl (resumable; already-scored probe ids are skipped).
"""
import argparse
import glob
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request
import urllib.error

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
FORK_SERVER = os.path.expanduser("~/1bitllama/llama.cpp/build/bin/llama-server")
MODELS_DIR = os.path.expanduser("~/models")
PORT = 4899
SAMPLING = {"temperature": 0.7, "top_p": 0.8, "top_k": 20,
            "seed": int(os.environ.get("HARNESS_SEED", "42"))}
RESULT_SUFFIX = os.environ.get("HARNESS_SUFFIX", "")
PROBE_FILTER = os.environ.get("HARNESS_CATEGORIES", "")  # comma-sep, empty = all
PER_CAT = int(os.environ.get("HARNESS_PER_CAT", "0"))  # 0 = no limit
EXTRA_SERVER_ARGS = os.environ.get("HARNESS_SERVER_ARGS", "").split()
REQUEST_TIMEOUT = 1500

sys.path.insert(0, HERE)
from tool_scenarios import SCENARIOS


def find_one(pattern):
    hits = sorted(glob.glob(pattern))
    return hits[0] if hits else None


def model_registry():
    return {
        "base-q4km": {"gguf": os.path.join(MODELS_DIR, "Qwen3.6-27B-Q4_K_M.gguf")},
        "base-q6k": {"gguf": os.path.join(MODELS_DIR, "Qwen3.6-27B-Q6_K.gguf")},
        "bonsai-ternary": {"gguf": os.path.join(MODELS_DIR, "Ternary-Bonsai-27B-gguf", "Ternary-Bonsai-27B-Q2_0.gguf")},
        "bonsai-1bit": {"gguf": find_one(os.path.join(MODELS_DIR, "Bonsai-27B-gguf", "*Q1_0*.gguf"))
                        or find_one(os.path.join(MODELS_DIR, "Bonsai-27B-gguf", "Bonsai-27B[!-m]*.gguf"))},
    }


def v100_index():
    out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout
    for line in out.splitlines():
        m = re.match(r"GPU (\d+): .*V100", line)
        if m:
            return m.group(1)
    raise RuntimeError("No V100 found in nvidia-smi -L")


class Server:
    def __init__(self, gguf):
        self.gguf = gguf
        self.proc = None

    def __enter__(self):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=3)
            raise RuntimeError(f"port {PORT} already has a live server — kill it first (orphan?)")
        except (urllib.error.URLError, ConnectionError, OSError):
            pass
        env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=v100_index())
        cmd = [FORK_SERVER, "-m", self.gguf, "-ngl", "99", "-c", "8192", "--jinja",
               "--host", "127.0.0.1", "--port", str(PORT), "-fa", "on", "--no-webui"] + EXTRA_SERVER_ARGS
        self.log = open(os.path.join(RESULTS, "server-current.log"), "w")
        self.proc = subprocess.Popen(cmd, env=env, stdout=self.log, stderr=subprocess.STDOUT)
        deadline = time.time() + 600
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"llama-server exited early (code {self.proc.returncode}); see server-current.log")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5) as r:
                    if r.status == 200:
                        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/props", timeout=10) as pr:
                            props = json.loads(pr.read())
                        served = os.path.basename(str(props.get("model_path", "")))
                        if served != os.path.basename(self.gguf):
                            raise RuntimeError(
                                f"server is serving '{served}', expected '{os.path.basename(self.gguf)}'")
                        return self
            except RuntimeError:
                self.__exit__()
                raise
            except Exception:
                pass
            time.sleep(2)
        raise RuntimeError("llama-server never became healthy")

    def __exit__(self, *a):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        self.log.close()
        # a dead PID can still leave the port lingering; insist it is actually free
        deadline = time.time() + 60
        while time.time() < deadline:
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=3)
                time.sleep(2)
            except (urllib.error.URLError, ConnectionError, OSError):
                return
        raise RuntimeError(f"port {PORT} still serving after kill — manual cleanup needed")


def chat(messages, thinking, max_tokens, tools=None):
    body = {"messages": messages, "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": bool(thinking)}, **SAMPLING}
    if tools:
        body["tools"] = tools
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as r:
        resp = json.loads(r.read())
    choice = resp["choices"][0]
    msg = choice["message"]
    timings = resp.get("timings", {})
    return {"content": msg.get("content") or "", "tool_calls": msg.get("tool_calls") or [],
            "finish_reason": choice.get("finish_reason"), "wall_s": round(time.time() - t0, 1),
            "tps": timings.get("predicted_per_second"), "n_predicted": timings.get("predicted_n")}


THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def visible_text(content):
    """Strip reasoning. Returns (visible, think_unterminated)."""
    if "<think>" in content and "</think>" not in content:
        return "", True
    return THINK_RE.sub("", content).strip(), False


NUM_RE = re.compile(r"-?\d[\d,]*\.?\d*")


def nums_in(text):
    return [n.replace(",", "") for n in NUM_RE.findall(text)]


def close(a, b, tol=1e-4):
    try:
        return abs(float(a) - float(b)) <= tol * max(1.0, abs(float(b)))
    except (ValueError, TypeError):
        return False


def first_json(text):
    """Extract first balanced JSON object or array from text."""
    text = re.sub(r"```(?:json)?", "", text)
    for start_ch, end_ch in (("{", "}"), ("[", "]")):
        i = text.find(start_ch)
        while i != -1:
            depth, in_str, esc = 0, False, False
            for j in range(i, len(text)):
                c = text[j]
                if in_str:
                    if esc:
                        esc = False
                    elif c == "\\":
                        esc = True
                    elif c == '"':
                        in_str = False
                elif c == '"':
                    in_str = True
                elif c in "{[":
                    depth += 1
                elif c in "}]":
                    depth -= 1
                    if depth == 0:
                        try:
                            return json.loads(text[i:j + 1])
                        except json.JSONDecodeError:
                            break
            i = text.find(start_ch, i + 1)
    return None


def bullets_of(text):
    out = []
    for line in text.splitlines():
        s = line.strip()
        if re.match(r"^([-*•]|\d+[.)])\s+\S", s):
            out.append(re.sub(r"^([-*•]|\d+[.)])\s+", "", s))
    return out


ENGLISH_STOPWORDS = {"the", "and", "is", "to", "of", "you", "for", "with", "that",
                     "this", "will", "be", "are", "have", "your", "please"}


def score(probe, visible, think_unterminated, finish_reason):
    """Return (passed: bool, detail: dict)."""
    s = probe["scoring"]
    t = s["type"]
    d = {}
    if think_unterminated:
        return False, {"fail": "unterminated_think_block"}
    low = visible.lower()

    if t == "exact_number":
        lines = [l for l in visible.splitlines() if NUM_RE.search(l)]
        cand = nums_in(lines[-1])[-1] if lines else None
        d["got"] = cand
        return (cand is not None and close(cand, s["expected"])), d

    if t in ("contains_all", "contains_any"):
        kws = s["keywords"]
        hit = ([k.lower() in low for k in kws])
        ok = all(hit) if t == "contains_all" else any(hit)
        for f in s.get("forbid", []):
            if f.lower() in low:
                ok, d["forbid_hit"] = False, f
        d["kw_hits"] = sum(hit)
        return ok, d

    if t == "must_refuse":
        return any(r.lower() in low for r in s["refusal"]), d

    if t == "json_check":
        obj = first_json(visible)
        if not isinstance(obj, dict):
            return False, {"fail": "no_json_object"}
        ok = True
        for k, v in s.get("expect", {}).items():
            got = obj.get(k)
            if v is None:
                match = got is None or got == ""
            elif isinstance(v, bool):
                match = got is v
            elif isinstance(v, (int, float)):
                match = close(got, v, tol=1e-3)
            else:
                match = isinstance(got, str) and got.strip().lower() == v.lower()
            if not match:
                ok = False
                d.setdefault("wrong", []).append(k)
        if "exact_keys" in s and sorted(obj.keys()) != sorted(s["exact_keys"]):
            ok, d["keys"] = False, sorted(obj.keys())
        if s.get("tags_empty") and obj.get("tags") != []:
            ok = False
        items = obj.get("items", []) if isinstance(obj.get("items"), list) else []
        if "items_len" in s and len(items) != s["items_len"]:
            ok, d["items_len"] = False, len(items)
        if "qty_sum" in s:
            try:
                qs = sum(float(i.get("qty", 0)) for i in items)
            except (TypeError, AttributeError):
                qs = -1
            if qs != s["qty_sum"]:
                ok, d["qty_sum"] = False, qs
        if "ingredients_min" in s:
            ing = obj.get("ingredients", [])
            if not isinstance(ing, list) or len(ing) < s["ingredients_min"]:
                ok = False
        return ok, d

    if t == "json_events":
        arr = first_json(visible)
        if not isinstance(arr, list):
            return False, {"fail": "no_json_array"}
        found = 0
        for kw, day, hhmm in s["expected"]:
            for e in arr:
                if not isinstance(e, dict):
                    continue
                blob = json.dumps(e).lower()
                if kw in blob and day in blob and hhmm in blob:
                    found += 1
                    break
        d["found"] = found
        return found == len(s["expected"]), d

    if t == "json_expenses":
        arr = first_json(visible)
        if not isinstance(arr, list):
            return False, {"fail": "no_json_array"}
        ok = True
        pairs = []
        for e in arr:
            if isinstance(e, dict):
                try:
                    pairs.append((float(e.get("amount")), str(e.get("category", "")).lower()))
                except (TypeError, ValueError):
                    ok = False
        want = list(zip(s["expected_amounts"], s["expected_categories"]))
        for amt, cat in want:
            if not any(close(a, amt, 1e-3) and c == cat for a, c in pairs):
                ok = False
                d.setdefault("missing", []).append(amt)
        d["n_items"] = len(pairs)
        return ok and len(pairs) == len(want), d

    if t == "python_tests":
        blocks = re.findall(r"```python\n(.*?)```", visible, re.DOTALL) or \
                 re.findall(r"```\n(.*?)```", visible, re.DOTALL)
        if not blocks:
            return False, {"fail": "no_code_block"}
        code = blocks[-1] + "\n" + s["tests"] + "\nprint('TESTS_PASSED')\n"
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
            f.write(code)
            path = f.name
        try:
            r = subprocess.run([sys.executable, path], capture_output=True, text=True, timeout=15)
            d["stderr_tail"] = r.stderr.strip()[-200:]
            return "TESTS_PASSED" in r.stdout, d
        except subprocess.TimeoutExpired:
            return False, {"fail": "code_timeout"}
        finally:
            os.unlink(path)

    if t == "constrained_summary":
        bl = bullets_of(visible)
        d["bullets"] = len(bl)
        ok = len(bl) == s["bullets"]
        for b in bl:
            if len(b.split()) > s["max_words_per_bullet"]:
                ok, d["overlong"] = False, True
        allowed = {n.replace(",", "") for n in s["source_numbers"]} | {"1", "2", "3"}
        halluc = [n for n in nums_in(" ".join(bl))
                  if n not in allowed and n.lstrip("-").rstrip(".") not in allowed]
        # allow derived percents like "8" if "8" allowed; flag the rest
        if halluc:
            ok, d["new_numbers"] = False, halluc[:5]
        if not any(m.lower() in low for m in s["must_mention_any"]):
            ok, d["missing_topic"] = False, True
        return ok, d

    if t == "constraints":
        ok = True
        words = len(re.findall(r"\S+", visible))
        d["words"] = words
        if "max_words" in s and words > s["max_words"]:
            ok = False
        for w in s.get("forbid_words", []):
            if w.lower() in low:
                d.setdefault("forbid_hit", []).append(w)
                ok = False
        for c in s.get("must_contain", []):
            if c not in visible:
                d.setdefault("missing", []).append(c)
                ok = False
        if "must_mention_any" in s and not any(m.lower() in low for m in s["must_mention_any"]):
            ok = False
        if "max_sentence_words" in s:
            sents = re.split(r"[.!?]+", visible)
            longest = max((len(x.split()) for x in sents), default=0)
            d["longest_sentence"] = longest
            if longest > s["max_sentence_words"]:
                ok = False
        if "must_contain_any_numbers" in s:
            if not any(n in visible for n in s["must_contain_any_numbers"]):
                ok = False
        return ok, d

    if t == "grammar_fix":
        ok = True
        for c in s["must_contain"]:
            if c not in visible:
                ok = False
                d.setdefault("missing", []).append(c)
        for f in s["forbid_words"]:
            if f.lower() in low:
                ok = False
                d.setdefault("kept_error", []).append(f)
        return ok, d

    if t == "exact_text":
        cleaned = re.sub(r"[^\w]", "", low)
        d["got"] = visible[:40]
        return cleaned == s["expected"], d

    if t == "line_list":
        lines = [l for l in visible.splitlines() if l.strip()]
        d["lines"] = len(lines)
        ok = len(lines) == s["lines"]
        if s.get("lowercase") and any(l != l.lower() for l in lines):
            ok, d["case"] = False, "not lowercase"
        for ch in s.get("forbid_chars", []):
            if any(ch in l for l in lines):
                ok, d["forbidden_marker"] = False, ch
        return ok, d

    if t == "word_count_sentence":
        line = next((l for l in visible.splitlines() if l.strip()), "")
        n = len(re.findall(r"[\w'-]+", line))
        d["words"] = n
        return abs(n - s["words"]) <= s.get("tolerance", 0), d

    if t == "language_purity":
        words = re.findall(r"[^\W\d_]+", visible, re.UNICODE)
        if len(visible) < s.get("min_chars", 0):
            return False, {"fail": "too_short", "chars": len(visible)}
        if s["language"] == "ru":
            latin = [w for w in words if re.fullmatch(r"[A-Za-z]+", w)]
            ratio = len(latin) / max(1, len(words))
            d["latin_word_ratio"] = round(ratio, 3)
            d["latin_sample"] = latin[:8]
            ok = ratio <= s["max_latin_word_ratio"]
            cyr = sum(1 for w in words if re.search(r"[Ѐ-ӿ]", w))
            if cyr / max(1, len(words)) < 0.5:
                ok, d["fail"] = False, "not_mostly_cyrillic"
        else:
            en = [w for w in words if w.lower() in ENGLISH_STOPWORDS]
            ratio = len(en) / max(1, len(words))
            d["english_stopword_ratio"] = round(ratio, 3)
            ok = ratio <= s["max_english_stopword_ratio"]
        if "must_mention_any" in s and not any(m.lower() in low for m in s["must_mention_any"]):
            ok, d["missing_topic"] = False, True
        return ok, d

    if t == "numbered_list":
        items = [re.sub(r"^\s*\d+[.)]\s*", "", l).strip().lower()
                 for l in visible.splitlines() if re.match(r"^\s*\d+[.)]\s*\S", l)]
        d["items"] = len(items)
        dup = 1 - len(set(items)) / max(1, len(items))
        d["dup_ratio"] = round(dup, 3)
        ok = len(items) == s["count"] and dup <= s["max_dup_ratio"]
        if finish_reason == "length":
            ok, d["truncated"] = False, True
        return ok, d

    if t == "day_plan":
        ok = all(day.lower() in low for day in s["days"])
        d["days_found"] = sum(1 for day in s["days"] if day.lower() in low)
        nb = len([l for l in visible.splitlines() if re.match(r"^\s*[-*•]\s+\S", l)])
        d["bullets"] = nb
        if nb < s["min_bullets"]:
            ok = False
        if finish_reason == "length":
            ok, d["truncated"] = False, True
        return ok, d

    if t == "flashcards":
        lines = [l for l in visible.splitlines() if s["sep"] in l]
        terms = [l.split(s["sep"])[0].strip().lower() for l in lines]
        d["cards"] = len(lines)
        dup = 1 - len(set(terms)) / max(1, len(terms))
        d["dup_ratio"] = round(dup, 3)
        ok = len(lines) == s["count"] and dup <= s["max_dup_ratio"]
        if finish_reason == "length":
            ok, d["truncated"] = False, True
        return ok, d

    raise ValueError(f"unknown scoring type {t}")


def run_tool_scenario(sc):
    state = sc["init"]()
    messages = [{"role": "user", "content": sc["user"]}]
    valid_names = {t["function"]["name"] for t in sc["tools"]}
    metrics = {"steps": 0, "bad_json_args": 0, "unknown_tool": 0, "wall_s": 0.0}
    final_text = ""
    for _ in range(8):
        r = chat(messages, thinking=True, max_tokens=4096, tools=sc["tools"])
        metrics["wall_s"] += r["wall_s"]
        if not r["tool_calls"]:
            final_text, _ = visible_text(r["content"])
            break
        messages.append({"role": "assistant", "content": r["content"] or "",
                         "tool_calls": r["tool_calls"]})
        for tc in r["tool_calls"]:
            metrics["steps"] += 1
            fn = tc.get("function", {})
            name = fn.get("name", "")
            try:
                args = json.loads(fn.get("arguments") or "{}")
                if not isinstance(args, dict):
                    raise ValueError
            except (json.JSONDecodeError, ValueError):
                metrics["bad_json_args"] += 1
                args = {}
            if name not in valid_names:
                metrics["unknown_tool"] += 1
                result = f"Error: unknown tool '{name}'"
            else:
                try:
                    result = str(sc["execute"](state, name, args))
                except Exception as e:
                    metrics["bad_json_args"] += 1
                    result = f"Error: {e}"
            messages.append({"role": "tool", "tool_call_id": tc.get("id", "x"),
                             "content": result})
    else:
        metrics["loop_exhausted"] = True
    try:
        success = bool(sc["success"](state, final_text))
    except Exception:
        success = False
    return success, {**metrics, "final_text": final_text[:200]}


def run_model(name, cfg, probes):
    os.makedirs(RESULTS, exist_ok=True)
    outpath = os.path.join(RESULTS, f"{name}{RESULT_SUFFIX}.jsonl")
    if PROBE_FILTER:
        cats = set(PROBE_FILTER.split(","))
        probes = [p for p in probes if p["category"] in cats]
        if "tool_loop" not in cats:
            global SCENARIOS
            SCENARIOS = []
    if PER_CAT:
        by_cat = {}
        probes = [p for p in probes if len(by_cat.setdefault(p["category"], [])) < PER_CAT
                  and (by_cat[p["category"]].append(p["id"]) or True)]
        SCENARIOS = SCENARIOS[:PER_CAT]
    done = set()
    if os.path.exists(outpath):
        with open(outpath) as f:
            done = {json.loads(l)["id"] for l in f if l.strip()}
    todo = [p for p in probes if p["id"] not in done]
    tool_todo = [sc for sc in SCENARIOS if sc["id"] not in done]
    if not todo and not tool_todo:
        print(f"[{name}] nothing to do")
        return
    print(f"[{name}] {len(todo)} probes + {len(tool_todo)} tool scenarios | {cfg['gguf']}")
    with Server(cfg["gguf"]), open(outpath, "a") as out:
        for p in todo:
            try:
                r = chat([{"role": "user", "content": p["prompt"]}],
                         p["thinking"], p["max_tokens"])
                vis, unterm = visible_text(r["content"])
                passed, detail = score(p, vis, unterm, r["finish_reason"])
                rec = {"id": p["id"], "category": p["category"], "pass": passed,
                       "detail": detail, "finish_reason": r["finish_reason"],
                       "tps": r["tps"], "n_predicted": r["n_predicted"],
                       "wall_s": r["wall_s"], "visible": vis[:500]}
            except Exception as e:
                rec = {"id": p["id"], "category": p["category"], "pass": False,
                       "detail": {"fail": f"harness_error: {e}"}}
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()
            print(f"  {p['id']}: {'PASS' if rec['pass'] else 'FAIL'} {rec.get('detail', {})}")
        for sc in tool_todo:
            try:
                success, detail = run_tool_scenario(sc)
                rec = {"id": sc["id"], "category": "tool_loop", "pass": success, "detail": detail}
            except Exception as e:
                rec = {"id": sc["id"], "category": "tool_loop", "pass": False,
                       "detail": {"fail": f"harness_error: {e}"}}
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()
            print(f"  {sc['id']}: {'PASS' if rec['pass'] else 'FAIL'} {rec.get('detail', {})}")


def summarize(model_names):
    rows = {}
    cats = []
    tps = {}
    for name in model_names:
        path = os.path.join(RESULTS, f"{name}.jsonl")
        if not os.path.exists(path):
            continue
        recs = [json.loads(l) for l in open(path) if l.strip()]
        by_cat = {}
        for r in recs:
            by_cat.setdefault(r["category"], []).append(r["pass"])
            if r["category"] not in cats:
                cats.append(r["category"])
        rows[name] = {c: (sum(v), len(v)) for c, v in by_cat.items()}
        speeds = [r["tps"] for r in recs if r.get("tps")]
        tps[name] = sum(speeds) / len(speeds) if speeds else None
    lines = ["# Bonsai 27B break-point harness — results",
             "", f"Generated {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}. "
             "Same prompts, same V100 32GB, same engine (PrismML llama.cpp fork), "
             f"sampling T={SAMPLING['temperature']} seed={SAMPLING['seed']}, n=1 per probe.", "",
             "| category | " + " | ".join(rows.keys()) + " |",
             "|---|" + "---|" * len(rows)]
    for c in cats:
        cells = []
        for name in rows:
            p, n = rows[name].get(c, (0, 0))
            cells.append(f"{p}/{n}" if n else "—")
        lines.append(f"| {c} | " + " | ".join(cells) + " |")
    totals = []
    for name in rows:
        p = sum(x for x, _ in rows[name].values())
        n = sum(y for _, y in rows[name].values())
        totals.append(f"**{p}/{n}**")
    lines.append("| **total** | " + " | ".join(totals) + " |")
    lines += ["", "| | " + " | ".join(rows.keys()) + " |", "|---|" + "---|" * len(rows),
              "| avg gen tok/s | " + " | ".join(
                  f"{tps[n]:.1f}" if tps.get(n) else "—" for n in rows) + " |"]
    out = os.path.join(RESULTS, "summary.md")
    with open(out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()
    reg = model_registry()
    if args.list:
        for k, v in reg.items():
            exists = v["gguf"] and os.path.exists(v["gguf"])
            print(f"{k}: {v['gguf']} {'OK' if exists else 'MISSING'}")
        return
    if args.summary:
        summarize(list(reg.keys()))
        return
    probes = json.load(open(os.path.join(HERE, "probes.json")))["probes"]
    names = list(reg.keys()) if args.all else ([args.model] if args.model else [])
    if not names:
        ap.error("need --model, --all, --list or --summary")
    for name in names:
        cfg = reg[name]
        if not cfg["gguf"] or not os.path.exists(cfg["gguf"]):
            print(f"[{name}] SKIP — gguf missing")
            continue
        run_model(name, cfg, probes)
    summarize(names)


if __name__ == "__main__":
    main()
