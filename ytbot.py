#!/usr/bin/env python3
"""
ytbot.py - channel engine, Component 1.
Python standard library only: no pip installs, no paid services, no secrets needed.

Commands
  selftest        offline tests of the calendar, duplicate guard, retries and logs
  plan            fill the rolling 30-day calendar (never edits existing entries)
  weekly          weekly roll-forward: mark missed slots, refill, write CALENDAR.md
  status          print calendar and ledger counts
  env-check       report runner CPU/RAM/disk and time a test video render (ffmpeg)
  verify-voices   fetch Piper voice MODEL_CARD files and check their licences
  gemini-check    (needs GEMINI_API_KEY) find a Gemini model that answers on the free tier

All state lives in ./data as plain JSON / JSONL files, committed back to the repo.
"""
import argparse
import datetime as dt
import hashlib
import json
import os
import platform
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "config.json"
WEEKDAYS = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]
LOCKED_STATES = {"uploading", "uploaded_private", "scheduled", "public"}
GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta"
VOICE_BASE = "https://huggingface.co/rhasspy/piper-voices/raw/main"


def data_dir():
    return Path(os.environ.get("YTBOT_DATA") or (ROOT / "data"))


def iso_now():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def get_today(arg=None):
    value = arg or os.environ.get("YTBOT_TODAY")
    if value:
        return dt.date.fromisoformat(value)
    return dt.datetime.now(dt.timezone.utc).date()


def load_json(path, default):
    """Missing file -> default. Corrupt file -> raise (never silently overwrite)."""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def append_jsonl(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(obj, ensure_ascii=False) + "\n")


def load_config():
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def emit_summary(markdown):
    """Print, and also show on the GitHub run page when running in Actions."""
    print(markdown)
    target = os.environ.get("GITHUB_STEP_SUMMARY")
    if target:
        with open(target, "a", encoding="utf-8") as fh:
            fh.write(markdown + "\n")


def log_task(task, status, detail="", **extra):
    append_jsonl(data_dir() / "tasks.jsonl",
                 {"ts": iso_now(), "task": task, "status": status, "detail": detail, **extra})


def log_error(task, message, transient, attempt=None, **extra):
    append_jsonl(data_dir() / "errors.jsonl",
                 {"ts": iso_now(), "task": task, "error": str(message)[:600],
                  "transient": transient, "attempt": attempt, **extra})


TRANSIENT_HTTP = {408, 425, 429, 500, 502, 503, 504}


class PermanentError(Exception):
    pass


def is_transient(exc):
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code in TRANSIENT_HTTP
    return isinstance(exc, (urllib.error.URLError, TimeoutError, ConnectionError))


def with_retries(fn, task, attempts=3, base_delay=2.0, sleep=time.sleep):
    for n in range(1, attempts + 1):
        try:
            return fn()
        except Exception as exc:
            transient = is_transient(exc)
            body = getattr(exc, "body_snippet", "")
            log_error(task, f"{type(exc).__name__}: {exc} {body}".strip(), transient, attempt=n)
            if not transient or n == attempts:
                raise
            sleep(base_delay * (2 ** (n - 1)) + random.uniform(0, 0.5))


def http_json(url, payload=None, headers=None, timeout=60):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    hdrs = {"Content-Type": "application/json", "User-Agent": "ytbot/1.0", **(headers or {})}
    req = urllib.request.Request(url, data=data, headers=hdrs, method="POST" if data else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        try:
            exc.body_snippet = exc.read().decode("utf-8", "replace")[:300]
        except Exception:
            exc.body_snippet = ""
        raise


def http_text(url, timeout=30):
    req = urllib.request.Request(url, headers={"User-Agent": "ytbot/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", "replace")


STOPWORDS = set("""
a an the of to in on for and or your you my our their it its is are was were be been do does did
how why what when where which who whom this that these those with without from by at as into
work works working explained actually really make makes made get gets getting use uses using
happen happens vs about than then so can could will would just
""".split())


def stem(word):
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def tokens(text):
    return {stem(w) for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS}


def topic_key(text):
    return hashlib.sha1("|".join(sorted(tokens(text))).encode()).hexdigest()[:12]


def too_similar(a, b, threshold):
    if not a or not b:
        return False
    inter = len(a & b)
    if inter == 0:
        return False
    return inter / len(a | b) >= threshold or a <= b or b <= a


def find_duplicate(topic, known_topics, threshold):
    mine = tokens(topic)
    for other in known_topics:
        if too_similar(mine, tokens(other), threshold):
            return other
    return None


def ledger_path():
    return data_dir() / "ledger.json"


def load_ledger():
    return load_json(ledger_path(), {"version": 1, "items": {}, "sha256": {}})


def ledger_claim_upload(item_id, topic, sha256, threshold=0.6):
    """Call BEFORE uploading. Returns (ok, reason). Safe to call twice: second call is refused."""
    ledger = load_ledger()
    item = ledger["items"].get(item_id)
    if item and item["status"] in LOCKED_STATES:
        return False, f"{item_id} is already '{item['status']}'"
    owner = ledger["sha256"].get(sha256)
    if owner and owner != item_id:
        return False, f"identical video file already registered to {owner}"
    for other_id, other in ledger["items"].items():
        if other_id != item_id and other["status"] in LOCKED_STATES:
            if too_similar(tokens(topic), tokens(other["topic"]), threshold):
                return False, f"topic too similar to already-uploaded '{other['topic']}' ({other_id})"
    ledger["items"][item_id] = {"topic": topic, "topic_key": topic_key(topic), "sha256": sha256,
                                "status": "uploading", "youtube_id": None, "updated_at": iso_now()}
    ledger["sha256"][sha256] = item_id
    save_json(ledger_path(), ledger)
    return True, "claimed"


def ledger_mark(item_id, status, youtube_id=None):
    ledger = load_ledger()
    if item_id not in ledger["items"]:
        raise PermanentError(f"unknown ledger item {item_id}")
    ledger["items"][item_id]["status"] = status
    ledger["items"][item_id]["updated_at"] = iso_now()
    if youtube_id:
        ledger["items"][item_id]["youtube_id"] = youtube_id
    save_json(ledger_path(), ledger)


def ledger_release(item_id):
    """Manual escape hatch for an upload that crashed half way. Check YouTube Studio first."""
    ledger = load_ledger()
    item = ledger["items"].get(item_id)
    if not item or item["status"] != "uploading":
        raise PermanentError(f"{item_id} is not in 'uploading' state")
    ledger["sha256"].pop(item["sha256"], None)
    del ledger["items"][item_id]
    save_json(ledger_path(), ledger)


def parse_ideas(text):
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.S).strip()
    raw = json.loads(text)
    if isinstance(raw, dict):
        raw = raw.get("ideas") or raw.get("topics") or []
    ideas = []
    for item in raw:
        if isinstance(item, str):
            item = {"topic": item}
        if not isinstance(item, dict):
            continue
        topic = str(item.get("topic", "")).strip()
        if 8 <= len(topic) <= 110 and tokens(topic):
            ideas.append({"topic": topic, "angle": str(item.get("angle") or "").strip() or None})
    return ideas


def gemini_generate(key, model, prompt, attempts=2):
    url = f"{GEMINI_BASE}/models/{model}:generateContent"
    body = {"contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.9, "responseMimeType": "application/json"}}
    resp = with_retries(lambda: http_json(url, body, {"x-goog-api-key": key}),
                        f"gemini.generate.{model}", attempts=attempts)
    return resp["candidates"][0]["content"]["parts"][0]["text"]


def gemini_discover(key, hint):
    data = with_retries(lambda: http_json(f"{GEMINI_BASE}/models?pageSize=200",
                                          headers={"x-goog-api-key": key}), "gemini.list_models")
    names = []
    for m in data.get("models", []):
        name = m.get("name", "").replace("models/", "")
        low = name.lower()
        if "generateContent" not in m.get("supportedGenerationMethods", []) or hint not in low:
            continue
        if any(bad in low for bad in ("image", "tts", "live", "audio", "embed", "robot", "computer")):
            continue
        names.append(name)
    stable = sorted([n for n in names if not any(t in n for t in ("preview", "exp"))], reverse=True)
    other = sorted([n for n in names if n not in stable], reverse=True)
    return (stable + other)[:6]


def gemini_text(prompt, cfg):
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        raise PermanentError("GEMINI_API_KEY is not set")
    cache_path = data_dir() / "gemini_model.json"
    cache = load_json(cache_path, {})
    tried = []
    candidates = [cache["model"]] if cache.get("model") else []
    for attempt_round in (0, 1):
        for model in candidates:
            if model in tried:
                continue
            tried.append(model)
            try:
                text = gemini_generate(key, model, prompt)
                save_json(cache_path, {"model": model, "verified_at": iso_now()})
                return text
            except Exception as exc:
                log_task("gemini.model_failed", "skipped", f"{model}: {type(exc).__name__}")
        if attempt_round == 0:
            candidates = gemini_discover(key, cfg["gemini"]["model_hint"])
    raise PermanentError(f"no Gemini model answered (tried: {', '.join(tried) or 'none'})")


def gemini_ideas(cfg, pillar, avoid):
    prompt = (
        f"You plan explainer videos for a faceless English YouTube channel called "
        f"{cfg['channel']['name']}. Content pillar: {pillar} - {cfg['pillar_descriptions'][pillar]}.\n"
        f"Suggest {cfg['gemini']['ideas_per_call']} NEW video topics. Each is ONE specific mechanism "
        f"of an everyday thing, phrased like 'How X works' or 'Why X happens'. They must differ from "
        f"each other and from this list: {json.dumps(avoid[-60:])}.\n"
        f"No brand names, no real people, no politics, no medical, legal or financial advice.\n"
        f"Return ONLY a JSON array of objects with keys 'topic' and 'angle' "
        f"(angle = one sentence on what makes the explanation distinctive)."
    )
    return parse_ideas(gemini_text(prompt, cfg))


def calendar_path():
    return data_dir() / "calendar.json"


def load_calendar():
    return load_json(calendar_path(), {"version": 1, "entries": []})


def known_topics(cal, ledger):
    live = [e["topic"] for e in cal["entries"] if e["status"] not in ("missed", "dropped")]
    return live + [i["topic"] for i in ledger["items"].values()]


def pillars_by_need(entries, pillars):
    counts = {p: 0 for p in pillars}
    for e in entries:
        if e["status"] not in ("missed", "dropped") and e["pillar"] in counts:
            counts[e["pillar"]] += 1
    return sorted(pillars, key=lambda p: (counts[p] / pillars[p], p))


def pick_idea(cfg, pillar, known, pool, use_gemini):
    thr = cfg["dedupe"]["jaccard_threshold"]
    mode = cfg["gemini"]["mode"] if use_gemini else "off"
    order = ["gemini", "seed"] if mode == "first" else ["seed", "gemini"] if mode == "topup" else ["seed"]
    for source in order:
        if source == "seed":
            candidates = [{"topic": t, "angle": None} for t in cfg["seed_topics"].get(pillar, [])]
        else:
            if not os.environ.get("GEMINI_API_KEY", "").strip():
                continue
            if pillar not in pool:
                try:
                    pool[pillar] = gemini_ideas(cfg, pillar, known)
                    log_task("gemini.ideas", "ok", f"{pillar}: {len(pool[pillar])} ideas")
                except Exception as exc:
                    pool[pillar] = []
                    log_error("gemini.ideas", f"{type(exc).__name__}: {exc}", is_transient(exc))
            candidates = pool[pillar]
        for idea in candidates:
            if not tokens(idea["topic"]):
                continue
            if find_duplicate(idea["topic"], known, thr):
                continue
            return {**idea, "source": source}
    return None


def make_entry(date, slot, pillar, idea, cfg):
    topic = idea["topic"].strip()
    fmt = cfg["formats"][slot]
    return {
        "id": f"{date.isoformat()}-{slot}",
        "date": date.isoformat(),
        "weekday": WEEKDAYS[date.weekday()],
        "format": slot,
        "target_length": fmt["target"],
        "pillar": pillar,
        "topic": topic,
        "topic_key": topic_key(topic),
        "working_title": topic[0].upper() + topic[1:],
        "angle": idea.get("angle") or fmt["angle"],
        "publish_at_utc": f"{date.isoformat()}T{cfg['schedule']['publish_time_utc']}:00Z",
        "status": "planned",
        "source": idea["source"],
        "created_at": iso_now(),
    }


def plan(cfg, today, use_gemini=True):
    sched = cfg["schedule"]
    start = today + dt.timedelta(days=sched["start_offset_days"])
    end = start + dt.timedelta(days=sched["horizon_days"] - 1)
    cal, ledger = load_calendar(), load_ledger()
    have = {e["id"] for e in cal["entries"]}
    pool, added, unfilled = {}, [], []
    day = start
    while day <= end:
        slot = sched["weekly_slots"].get(WEEKDAYS[day.weekday()])
        if slot and f"{day.isoformat()}-{slot}" not in have:
            known = known_topics(cal, ledger)
            idea, chosen = None, None
            for pillar in pillars_by_need(cal["entries"], cfg["pillars"]):
                idea = pick_idea(cfg, pillar, known, pool, use_gemini)
                if idea:
                    chosen = pillar
                    break
            if idea is None:
                unfilled.append(f"{day.isoformat()}-{slot}")
                log_error("plan", f"no unused topic available for {day.isoformat()}-{slot}", False)
            else:
                entry = make_entry(day, slot, chosen, idea, cfg)
                cal["entries"].append(entry)
                have.add(entry["id"])
                added.append(entry)
        day += dt.timedelta(days=1)
    cal["entries"].sort(key=lambda e: e["id"])
    cal["updated_at"] = iso_now()
    save_json(calendar_path(), cal)
    log_task("plan", "ok", f"added {len(added)}, unfilled {len(unfilled)}", window=f"{start}..{end}")
    return added, unfilled, (start, end)


def roll_forward(today):
    cal = load_calendar()
    missed = 0
    for e in cal["entries"]:
        if e["status"] == "planned" and dt.date.fromisoformat(e["date"]) < today:
            e["status"] = "missed"
            missed += 1
    save_json(calendar_path(), cal)
    return missed


def render_calendar_md(cfg, today):
    cal = load_calendar()
    upcoming = [e for e in cal["entries"] if e["date"] >= today.isoformat()]
    week_end = (today + dt.timedelta(days=7)).isoformat()

    def table(rows):
        out = ["| Date | Day | Format | Pillar | Working title | Status |", "|---|---|---|---|---|---|"]
        for e in rows:
            title = e["working_title"].replace("|", "/")
            out.append(f"| {e['date']} | {e['weekday']} | {e['format']} | {e['pillar']} | {title} | {e['status']} |")
        return out

    lines = [f"# {cfg['channel']['name']} - content calendar", "",
             f"Updated {iso_now()} (today, UTC: {today})", "",
             "## Next 7 days", ""]
    lines += table([e for e in upcoming if e["date"] < week_end]) + ["", "## Full rolling plan", ""]
    lines += table(upcoming)
    missed = sum(1 for e in cal["entries"] if e["status"] == "missed")
    lines += ["", f"Missed slots so far: {missed}"]
    (data_dir() / "CALENDAR.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def analyze_model_card(text):
    low = text.lower()
    license_lines = [ln.strip(" *-") for ln in text.splitlines() if "licen" in ln.lower()]
    flags = []
    if "lessac" in low or "blizzard" in low:
        flags.append("trained on or derived from Lessac/Blizzard 2013 data (research / non-commercial terms)")
    if re.search(r"cc[ -]?by[ -]?nc|non-?commercial|research only", low):
        flags.append("non-commercial licence text found")
    if flags:
        return {"verdict": "FLAG", "license_lines": license_lines, "notes": flags}
    if not license_lines:
        return {"verdict": "REVIEW", "license_lines": [], "notes": ["no licence line in the card - read it yourself"]}
    joined = " ".join(license_lines).lower()
    notes = []
    if re.search(r"fine-?\s?tuned from", low):
        notes.append("fine-tuned from another voice - check that voice's source data too")
    if "public domain" in joined or "cc0" in joined:
        return {"verdict": "REVIEW" if notes else "PASS", "license_lines": license_lines, "notes": notes}
    if re.search(r"cc[ -]?by[ -]?(4|3|2)", joined) and "sa" not in joined.replace("by 4.0", ""):
        return {"verdict": "REVIEW" if notes else "ATTRIBUTION", "license_lines": license_lines,
                "notes": notes + ["CC BY: credit the dataset and Piper in the video description"]}
    return {"verdict": "REVIEW", "license_lines": license_lines, "notes": notes + ["licence needs a human decision"]}


def cmd_verify_voices(cfg, args):
    results = []
    for cand in cfg["voice"]["candidates"]:
        url = f"{VOICE_BASE}/{cand['path']}/MODEL_CARD"
        try:
            text = with_retries(lambda: http_text(url), "voices.fetch",
                                cfg["retry"]["attempts"], cfg["retry"]["base_delay_seconds"])
            res = analyze_model_card(text)
            res["excerpt"] = text[:700]
        except Exception as exc:
            res = {"verdict": "REVIEW", "license_lines": [], "notes": [f"could not fetch: {exc}"], "excerpt": ""}
        results.append({"id": cand["id"], "url": url, "checked_at": iso_now(), **res})
    save_json(data_dir() / "voice_licenses.json", results)
    lines = ["## Piper voice licence check", "", "| Voice | Verdict | Licence lines / notes |", "|---|---|---|"]
    for r in results:
        detail = "; ".join(r["license_lines"] + r["notes"]).replace("|", "/")
        lines.append(f"| {r['id']} | **{r['verdict']}** | {detail} |")
    selected = next((r for r in results if r["id"] == cfg["voice"]["selected"]), None)
    ok = bool(selected) and selected["verdict"] in ("PASS", "ATTRIBUTION")
    lines += ["", f"Selected voice: `{cfg['voice']['selected']}` -> " + ("OK to use." if ok else "NOT cleared. Do not use it yet.")]
    emit_summary("\n".join(lines))
    log_task("verify-voices", "ok" if ok else "needs_review", cfg["voice"]["selected"])
    return 0 if ok else 2


def cmd_env_check():
    info = {"checked_at": iso_now(), "python": sys.version.split()[0], "platform": platform.platform(),
            "cpus": os.cpu_count()}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal"):
                info["ram_gb"] = round(int(line.split()[1]) / 1048576, 1)
    except OSError:
        pass
    info["disk_free_gb"] = round(shutil.disk_usage("/").free / 1e9, 1)
    ffmpeg = shutil.which("ffmpeg")
    info["ffmpeg"] = None
    if ffmpeg:
        info["ffmpeg"] = subprocess.run([ffmpeg, "-version"], capture_output=True, text=True).stdout.splitlines()[0]
        seconds = 20
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "bench.mp4"
            cmd = [ffmpeg, "-y", "-loglevel", "error",
                   "-f", "lavfi", "-i", f"testsrc2=size=1920x1080:rate=30:duration={seconds}",
                   "-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}",
                   "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
                   "-c:a", "aac", "-shortest", str(out)]
            t0 = time.time()
            proc = subprocess.run(cmd, capture_output=True, text=True)
            elapsed = time.time() - t0
            if proc.returncode == 0:
                info["bench_seconds_for_20s_1080p"] = round(elapsed, 1)
                info["bench_estimate_minutes_for_8min_video"] = round(elapsed * (480 / seconds) / 60, 1)
            else:
                info["bench_error"] = proc.stderr[:300]
    save_json(data_dir() / "env_report.json", info)
    lines = ["## Runner and rendering check", ""] + [f"- **{k}**: {v}" for k, v in info.items()]
    lines += ["", "Note: the benchmark uses a synthetic test pattern. Real animated scenes cost more, so treat the "
              "8-minute estimate as a lower bound. The real render test comes in Component 3."]
    if not ffmpeg:
        lines.append("\nffmpeg not installed here. The workflow installs it for this task.")
    emit_summary("\n".join(lines))
    log_task("env-check", "ok")
    return 0


def cmd_plan(cfg, args, weekly=False):
    today = get_today(args.today)
    missed = roll_forward(today) if weekly else 0
    added, unfilled, (start, end) = plan(cfg, today)
    render_calendar_md(cfg, today)
    lines = [f"## {'Weekly update' if weekly else 'Plan'} for {cfg['channel']['name']}", "",
             f"- Window: {start} to {end}", f"- New entries: {len(added)}",
             f"- Missed slots marked: {missed}", f"- Slots left unfilled (no unique topic): {len(unfilled)}"]
    sources = {}
    for e in added:
        sources[e["source"]] = sources.get(e["source"], 0) + 1
    if sources:
        lines.append(f"- Topic sources: {sources}")
    lines += ["", "Open `data/CALENDAR.md` in the repo to read the calendar."]
    emit_summary("\n".join(lines))
    log_task("weekly" if weekly else "plan", "ok", f"added {len(added)}")
    return 1 if unfilled else 0


def cmd_status(cfg, args):
    cal, ledger = load_calendar(), load_ledger()
    by_status = {}
    for e in cal["entries"]:
        by_status[e["status"]] = by_status.get(e["status"], 0) + 1
    errors = data_dir() / "errors.jsonl"
    n_err = sum(1 for _ in open(errors, encoding="utf-8")) if errors.exists() else 0
    emit_summary(f"Calendar entries: {len(cal['entries'])} {by_status}\n"
                 f"Ledger items: {len(ledger['items'])}\nLogged errors (all time): {n_err}")
    return 0


def cmd_gemini_check(cfg, args):
    try:
        text = gemini_text('Reply with the JSON array ["ok"] and nothing else.', cfg)
        cache = load_json(data_dir() / "gemini_model.json", {})
        emit_summary(f"Gemini works on this key. Model in use: {cache.get('model')}. Reply: {text.strip()[:80]}")
        return 0
    except Exception as exc:
        emit_summary(f"Gemini check FAILED: {exc}. The system still works without Gemini (seed topics).")
        return 2


LJSPEECH_CARD = """# Model card for ljspeech (high)
* Language: en_US (English, United States)
## Dataset
* URL: https://keithito.com/LJ-Speech-Dataset/
* License: public domain
## Training
Trained from scratch for 1000 epochs on medium quality settings using the LJ Speech dataset."""
LESSAC_LIKE_CARD = """# Model card for lessac (medium)
## Dataset
* URL: https://www.cstr.ed.ac.uk/projects/blizzard/2013
* License: mit
## Training
Trained from scratch."""
CC_BY_CARD = "# Model card\n## Dataset\n* License: CC BY 4.0\n## Training\nTrained from scratch."


def cmd_selftest():
    cfg = load_config()
    cfg["gemini"]["mode"] = "off"
    results = []

    def check(name, cond, detail=""):
        results.append((name, bool(cond), detail))

    old_data, old_key = os.environ.get("YTBOT_DATA"), os.environ.pop("GEMINI_API_KEY", None)
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["YTBOT_DATA"] = tmp
        thr = cfg["dedupe"]["jaccard_threshold"]
        seeds = [t for lst in cfg["seed_topics"].values() for t in lst]
        clashes = []
        for i, a in enumerate(seeds):
            for b in seeds[i + 1:]:
                if too_similar(tokens(a), tokens(b), thr):
                    clashes.append((a, b))
        check("seed topics are mutually unique", not clashes, str(clashes[:3]))
        check("every seed topic has usable keywords", all(tokens(t) for t in seeds))

        today = dt.date(2026, 12, 14)
        added, unfilled, (start, end) = plan(cfg, today)
        expected = sum(1 for n in range(30)
                       if WEEKDAYS[(start + dt.timedelta(days=n)).weekday()] in cfg["schedule"]["weekly_slots"])
        check("plan fills every scheduled slot", len(added) == expected and not unfilled,
              f"added {len(added)} expected {expected}")
        check("window is exactly 30 days", (end - start).days == 29)
        cal = load_calendar()
        topics = [e["topic"] for e in cal["entries"]]
        check("no duplicate ids", len({e["id"] for e in cal["entries"]}) == len(cal["entries"]))
        dup = any(too_similar(tokens(a), tokens(b), thr) for i, a in enumerate(topics) for b in topics[i + 1:])
        check("no duplicate topics in calendar", not dup)
        check("formats match weekday slots", all(
            cfg["schedule"]["weekly_slots"][e["weekday"]] == e["format"] for e in cal["entries"]))
        counts = {}
        for e in cal["entries"]:
            counts[e["pillar"]] = counts.get(e["pillar"], 0) + 1
        check("pillars are balanced", max(counts.values()) - min(counts.values()) <= 1, str(counts))
        again, _, _ = plan(cfg, today)
        check("re-running plan adds nothing", len(again) == 0)
        before = {e["id"]: e["topic"] for e in cal["entries"]}
        later = today + dt.timedelta(days=7)
        missed = roll_forward(later)
        added2, _, _ = plan(cfg, later)
        cal2 = load_calendar()
        after = {e["id"]: e["topic"] for e in cal2["entries"]}
        check("roll-forward marks past planned slots missed", missed > 0, f"missed {missed}")
        check("roll-forward adds only new days", 0 < len(added2) < len(before))
        check("existing entries never change", all(after[k] == v for k, v in before.items()))
        render_calendar_md(cfg, later)
        check("CALENDAR.md written", (Path(tmp) / "CALENDAR.md").exists())
        check("near-duplicate rejected",
              find_duplicate("How inflation actually works", ["How inflation works"], thr) is not None)
        check("different topic accepted",
              find_duplicate("How credit cards make money", ["How credit scores are calculated"], thr) is None)
        ok1, _ = ledger_claim_upload("v1", "How GPS finds your location", "aaa")
        ok2, why2 = ledger_claim_upload("v1", "How GPS finds your location", "aaa")
        ok3, why3 = ledger_claim_upload("v2", "How rainbows form", "aaa")
        ok4, why4 = ledger_claim_upload("v3", "How GPS actually finds your location", "bbb")
        check("first upload claim succeeds", ok1)
        check("same id cannot upload twice", not ok2, why2)
        check("identical file under new id refused", not ok3, why3)
        check("same topic under new id refused", not ok4, why4)
        ledger_release("v1")
        ok5, _ = ledger_claim_upload("v1", "How GPS finds your location", "aaa")
        check("manual release allows a retry", ok5)
        ledger_mark("v1", "uploaded_private", "YT123")
        ok6, why6 = ledger_claim_upload("v1", "How GPS finds your location", "aaa")
        check("uploaded video cannot be claimed again", not ok6, why6)
        calls = {"n": 0}

        def flaky():
            calls["n"] += 1
            if calls["n"] < 3:
                raise urllib.error.URLError("temporary network failure")
            return "ok"

        check("transient failure retried then succeeds",
              with_retries(flaky, "selftest.flaky", 3, 0, sleep=lambda s: None) == "ok" and calls["n"] == 3)
        pcalls = {"n": 0}

        def broken():
            pcalls["n"] += 1
            raise PermanentError("bad request")

        try:
            with_retries(broken, "selftest.broken", 3, 0, sleep=lambda s: None)
        except PermanentError:
            pass
        check("permanent failure not retried", pcalls["n"] == 1)
        err_file = Path(tmp) / "errors.jsonl"
        check("errors are logged", err_file.exists() and len(err_file.read_text().splitlines()) >= 3)
        check("tasks are logged", (Path(tmp) / "tasks.jsonl").exists())
        check("gemini JSON parser handles code fences",
              len(parse_ideas('```json\n[{"topic":"How a zipper works","angle":"teeth"}]\n```')) == 1)
        check("gemini parser drops junk", parse_ideas('["x", {"topic": ""}]') == [])
        check("voice check: public domain card passes", analyze_model_card(LJSPEECH_CARD)["verdict"] == "PASS")
        check("voice check: Blizzard-derived card flagged", analyze_model_card(LESSAC_LIKE_CARD)["verdict"] == "FLAG")
        check("voice check: CC BY needs attribution", analyze_model_card(CC_BY_CARD)["verdict"] == "ATTRIBUTION")
        check("voice check: no licence line -> review", analyze_model_card("# card\nnothing here")["verdict"] == "REVIEW")

    if old_data is None:
        os.environ.pop("YTBOT_DATA", None)
    else:
        os.environ["YTBOT_DATA"] = old_data
    if old_key is not None:
        os.environ["GEMINI_API_KEY"] = old_key
    failed = [r for r in results if not r[1]]
    lines = ["## Self-test", ""] + [f"- {'PASS' if ok else 'FAIL'}: {name}" + (f" ({d})" if d and not ok else "")
                                    for name, ok, d in results]
    lines += ["", f"**{len(results) - len(failed)}/{len(results)} passed**"]
    emit_summary("\n".join(lines))
    return 1 if failed else 0


def main():
    parser = argparse.ArgumentParser(description="Channel engine (Component 1)")
    parser.add_argument("command", choices=["selftest", "plan", "weekly", "status", "env-check",
                                            "verify-voices", "gemini-check"])
    parser.add_argument("--today", help="override today's date (YYYY-MM-DD), for testing")
    args = parser.parse_args()
    if args.command == "selftest":
        return cmd_selftest()
    cfg = load_config()
    try:
        if args.command == "plan":
            return cmd_plan(cfg, args)
        if args.command == "weekly":
            return cmd_plan(cfg, args, weekly=True)
        if args.command == "status":
            return cmd_status(cfg, args)
        if args.command == "env-check":
            return cmd_env_check()
        if args.command == "verify-voices":
            return cmd_verify_voices(cfg, args)
        if args.command == "gemini-check":
            return cmd_gemini_check(cfg, args)
    except Exception as exc:
        log_error(args.command, f"{type(exc).__name__}: {exc}", is_transient(exc))
        log_task(args.command, "failed", str(exc)[:300])
        raise
    return 0


if __name__ == "__main__":
    sys.exit(main())
