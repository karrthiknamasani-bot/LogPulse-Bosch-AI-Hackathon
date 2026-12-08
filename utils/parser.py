"""
Stage 2: OpenStack log parser.

Two real line formats (inspected from the files, not assumed):

LogHub OpenStack (Du et al.):
  nova-api.log.1.2017-05-16_13:53:08 2017-05-16 00:00:00.008 25746 INFO nova.osapi_compute.wsgi.server
  [req-... user project - - -] 10.11.10.1 "GET /v2/.../servers/detail HTTP/1.1" status: 200 len: 1893 time: 0.2477829
  -> log file, date, time, pid, level, component, request context, content.  HAS timestamps.

Kalaki et al.:
  INFO nova.compute.claims [None req-... admin admin] [instance: 1176...] Claim successful on node parisaserver
  -> level, component, request context, content.  NO timestamps, NO pid, NO log-file/service name.

Event templates: AIT templates/OpenStack_templates.csv (92 templates, event_id = line number, 1-based),
the same IDs used by the AIT preprocessed sequences. Lines are matched in file order, first match wins
(the same rule as AIT's openstack_parse.py with early stopping).
"""
import re

import pandas as pd

UUID = r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
# Same instance-id locations that AIT's openstack_parse.py checks, in the same order
INSTANCE_RES = [re.compile(p + "(" + UUID + ")") for p in (
    r"\[instance: ", r" for instance ", r"/servers/", r" domain id: ", r"/instances/",
    r" Instance ", r" Conflict updating instance ", r" consumer ")]

LOGHUB_RE = re.compile(
    r"^(?P<log_file>\S+\.log\S*)\s+(?P<date>\d{4}-\d{2}-\d{2})\s+(?P<time>\d{2}:\d{2}:\d{2}\.\d+)\s+"
    r"(?P<pid>\d+)\s+(?P<level>[A-Z]+)\s+(?P<component>\S+)\s+(?:\[(?P<context>[^\]]*)\]\s*)?(?P<content>.*)$")
KALAKI_RE = re.compile(
    r"^\s*(?P<level>DEBUG|INFO|WARNING|ERROR|CRITICAL|TRACE)\s+(?P<component>\S+)\s+"
    r"(?:\[(?P<context>(?:None )?req-[^\]]*)\]\s*)?(?P<content>.*)$")

API_RE = re.compile(r'"(?P<method>GET|POST|PUT|DELETE|PATCH|HEAD) [^"]*" status: (?P<status>\d{3}) len: \d+ time: (?P<latency>\d+\.\d+)')
TOOK_RE = re.compile(r"Took (?P<sec>\d+\.\d+) seconds to (?P<what>build instance|spawn the instance on the hypervisor|"
                     r"destroy the instance on the hypervisor|deallocate network for instance)")
TOOK_NAME = {"build instance": "build_seconds", "spawn the instance on the hypervisor": "spawn_seconds",
             "destroy the instance on the hypervisor": "destroy_seconds",
             "deallocate network for instance": "deallocate_network_seconds"}

FIELD_DOCS = {
    "dataset": "kalaki or loghub - which OpenStack version the line came from",
    "line_no": "line number inside its source file (1-based)",
    "source_file": "original file name",
    "file_label": "Normal / Anomaly from the source file (ground truth; used ONLY for evaluation)",
    "scenario": "failure scenario of the source file (ground truth; evaluation only)",
    "timestamp": "date + time from the line (LogHub only; empty for Kalaki - not available in the data)",
    "pid": "process id (LogHub only)",
    "service": "OpenStack service from the log file name, e.g. nova-api (LogHub only)",
    "level": "log level: INFO / WARNING / ERROR ...",
    "component": "Python logger / component, e.g. nova.compute.manager",
    "request_id": "OpenStack request id req-... if present",
    "instance_id": "VM instance UUID found in the line (used to group lines into sequences)",
    "event_id": "AIT template id (1..92); 0 = no template matched",
    "event_template": "template text with <*> for variable parts",
    "params": "variable values extracted from the template, joined with ' | '",
    "api_method / api_status / api_latency_s": "HTTP method, status code and response time from nova-api lines",
    "build_seconds / spawn_seconds / ...": "durations reported by nova itself in 'Took X seconds to ...' lines",
    "content": "original message text (preserved unchanged)",
}


class TemplateMatcher:
    def __init__(self, template_path):
        self.templates = []
        with open(template_path, encoding="utf-8") as f:
            for i, line in enumerate(f, start=1):
                t = line.rstrip("\n")
                parts = t.split("<*>")
                rx = re.compile("(.*?)".join(re.escape(p) for p in parts) + "$", re.DOTALL)
                lits = sorted([p for p in parts if p.strip()], key=len, reverse=True)
                self.templates.append((i, t, rx, lits[0] if lits else ""))
        self.n = len(self.templates)

    def match(self, text):
        for eid, t, rx, lit in self.templates:
            if lit and lit not in text:
                continue
            m = rx.search(text)
            if m:
                return eid, t, [g for g in m.groups() if g is not None]
        return 0, "", []


def find_instance(line):
    for rx in INSTANCE_RES:
        m = rx.search(line)
        if m:
            return m.group(1)
    return ""


def parse_line(line, fmt):
    rx = LOGHUB_RE if fmt == "loghub" else KALAKI_RE
    m = rx.match(line)
    return m.groupdict() if m else None


def parse_file(path, fmt, matcher, label="", scenario="", log=None):
    """Parse one file. Returns (rows, stats). Malformed lines are counted, never crash the run."""
    rows, stats = [], {"file": path.name, "lines": 0, "blank": 0, "malformed": 0, "continuation": 0,
                       "parsed": 0, "template_matched": 0}
    with open(path, encoding="utf-8", errors="replace") as f:
        for n, raw in enumerate(f, start=1):
            stats["lines"] += 1
            line = raw.rstrip("\n")
            if not line.strip():
                stats["blank"] += 1
                continue
            d = parse_line(line, fmt)
            if d is None:
                # e.g. traceback lines without level/component. Keep count, keep text in report samples.
                if line.startswith((" ", "\t", "Traceback")):
                    stats["continuation"] += 1
                else:
                    stats["malformed"] += 1
                continue
            content = d["content"].strip()
            eid, tmpl, params = matcher.match(content)
            r = {
                "dataset": fmt, "line_no": n, "source_file": path.name, "file_label": label, "scenario": scenario,
                "timestamp": f"{d['date']} {d['time']}" if fmt == "loghub" else "",
                "pid": d.get("pid", "") or "",
                "service": d["log_file"].split(".log")[0] if fmt == "loghub" else "",
                "level": d["level"], "component": d["component"],
                "request_id": (re.search(r"req-[0-9a-f\-]{36}", d.get("context") or "") or [""])[0]
                if d.get("context") else "",
                "instance_id": find_instance(line),
                "event_id": eid, "event_template": tmpl, "params": " | ".join(params)[:300],
                "api_method": "", "api_status": "", "api_latency_s": "",
                "content": content,
            }
            a = API_RE.search(content)
            if a:
                r["api_method"], r["api_status"], r["api_latency_s"] = a["method"], a["status"], a["latency"]
            t = TOOK_RE.search(content)
            if t:
                r[TOOK_NAME[t["what"]]] = t["sec"]
            rows.append(r)
            stats["parsed"] += 1
            stats["template_matched"] += int(eid > 0)
            if log and stats["lines"] % 50000 == 0:
                log.info(f"  {path.name}: {stats['lines']:,} lines processed")
    return rows, stats


def to_frame(rows):
    df = pd.DataFrame(rows)
    for c in ("build_seconds", "spawn_seconds", "destroy_seconds", "deallocate_network_seconds"):
        if c not in df:
            df[c] = pd.NA
    df["timestamp"] = pd.to_datetime(df["timestamp"].replace("", pd.NA), errors="coerce")
    for c in ("api_latency_s", "build_seconds", "spawn_seconds", "destroy_seconds", "deallocate_network_seconds"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["api_status"] = pd.to_numeric(df["api_status"], errors="coerce").astype("Int64")
    return df
