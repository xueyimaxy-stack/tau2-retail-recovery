"""Create a network-free demonstration from the checked task 17 write traces."""
from html import escape
import json
from pathlib import Path

root = Path(__file__).resolve().parent
records = {name: [json.loads(line) for line in (root / folder / "replay.jsonl").read_text().splitlines()]
           for name, folder in (("Online", "online"), ("Rules", "results"))}
scenarios = [
    ("lost_ack", "Lost reply", "The order changed. The agent saw a timeout.",
     "All three policies confirm the right address. Only bounded repair reads the order back instead of sending a second update."),
    ("timeout_then_429", "Verification blocked", "The update never arrived. The next call is blocked.",
     "Bounded repair stops without knowing the address. Both retrying policies use call three to complete the update."),
    ("timeout", "Request dropped", "The order never changed. The agent saw a timeout.",
     "Verification costs an extra call. With only two attempts, the bounded policy cannot finish the update."),
    ("missing_prefix", "Malformed ID", "The order ID lost its leading #.",
     "Repeating the malformed request exhausts the budget. A typed error handler can restore a known prefix."),
    ("rate_limit", "Rate limit", "The first call was blocked before it ran.",
     "A new attempt can succeed without changing the arguments."),
    ("lost_digit", "Lost digit", "The order ID lost its final digit.",
     "A missing digit cannot be reconstructed safely from this packet. No policy recovers. Both error-aware policies stop early."),
]
scenarios = [(mode, *entry) for mode in records for entry in scenarios]
scenarios.append(("Repair", "timeout", "Read timeout", "The order lookup timed out. Is verification possible?",
                  "Bounded repair selected a write-only check. The revised policy repeats the safe lookup and succeeds. "
                  "This panel uses a post-hoc replay. A separate online test recovered 27 of 27 read timeouts."))
records["Repair"] = [row for row in records["Online"] if row["policy"] != "typed"]
records["Repair"].extend(json.loads(line) for line in (root / "online/read_repair.jsonl").read_text().splitlines())
names = {"retry": "Plain retry", "typed": "Typed feedback", "bounded": "Bounded repair"}
names["bounded_with_read_retry"] = "Revised policy"
actions = {"retry": "Retry update", "normalize": "Restore #", "stop": "Stop", "exhausted": "No calls left",
           "finish": "Confirm result", "verify": "Read back"}
page = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Should the agent retry? · Recorded replay</title>
<style>
*{box-sizing:border-box}body{background:#f7f6f3;color:#211937;font:17px/1.45 system-ui;margin:0}
main{max-width:1190px;margin:auto;padding:4vh 4vw}h1{font-size:clamp(31px,4.1vw,53px);line-height:1.08;letter-spacing:-.04em;margin:18px 0 24px}
h2{font-size:clamp(21px,2.3vw,31px);line-height:1.25;margin:26px 0 16px}.tag{font-size:14px;letter-spacing:.07em;font-weight:700;color:#673595}
.group{display:inline-block;width:75px}.group:not(:first-child){margin-top:2px}
input{position:absolute;opacity:0}label{display:inline-block;padding:9px 14px;border:1px solid #d2c9dc;border-radius:6px;margin:0 6px 8px 0;cursor:pointer;font-size:15px}
input:focus-visible+label{outline:3px solid #007970}input:checked+label{background:#49236c;color:white}
section{display:none}.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:18px}article{background:white;padding:20px;border-top:5px solid #653092}
article:nth-child(2){border-color:#00736b}article:nth-child(3){border-color:#b8511b}h3{margin:0 0 12px;font-size:22px}
ol{margin:0;list-style:none;padding:0}li{padding:13px 0;border-top:1px solid #e6e1ea}b{display:block;font-size:16px}
code{color:#673595;font-weight:bold;font-size:15px}small{display:block;color:#585566;font-size:14px}strong{color:#006b62}.warn{color:#a63810}
aside{padding:18px 22px;margin:18px 0;background:#241a39;color:white;font-size:19px}footer{font-size:14px;color:#63576b}
@media(max-width:800px){.grid{grid-template-columns:1fr}}
"""
page += "".join(f"#case{index}:checked~#panel{index}{{display:block}}" for index in range(len(scenarios)))
page += """</style><main><div class="tag">A4 &nbsp; / &nbsp; RETAIL &nbsp; / &nbsp; TASK 17 &nbsp; / &nbsp; ORDER TOOLS</div>
<h1>Should the agent retry?</h1>"""
for index, scenario in enumerate(scenarios):
    checked = "checked" if index == 0 else ""
    if index % 6 == 0:
        page += ('<br>' if index else '') + f'<span class="tag group">{scenario[0]}</span>'
    page += f'<input type="radio" name="case" id="case{index}" {checked}><label for="case{index}">{scenario[2]}</label>'
for index, (mode, fault, name, question, takeaway) in enumerate(scenarios):
    rows = records[mode]
    page += f'<section id="panel{index}"><h2>{question}</h2><div class="grid">'
    tool = "get_order_details" if mode == "Repair" else "modify_pending_order_address"
    matches = [row for row in rows if row["task"] == "17" and row["operation"] == tool and row["fault"] == fault]
    assert len(matches) == 3
    if mode == "Online":
        takeaway = {
            "lost_ack": "All three agents reached the same final address. Only plain retry executed the change twice.",
            "timeout_then_429": "Plain retry used its last attempt to write. The two model-assisted policies could not confirm the update.",
            "timeout": "The first update never reached the server. Reading the old address leaves one attempt for the write.",
            "missing_prefix": "A missing # has one valid repair. Resending the same invalid order ID wastes the remaining attempts.",
            "rate_limit": "The gateway blocked the first request. A new attempt with the same details can go through.",
            "lost_digit": "A missing digit has no unique repair. The executor cannot restore it by inserting a prefix.",
        }[fault]
    for row in sorted(matches, key=lambda entry: list(names).index(entry["policy"])):
        generations = iter(row["generations"])
        page += f'<article><h3>{names[row["policy"]]}</h3><ol>'
        for event in row["events"]:
            operation = "Read order" if event["operation"] == "get_order_details" else "Write address"
            commit = "update applied" if event["committed"] else "no update"
            decision = actions[event["decision"]]
            if event.get("feedback", {}).get("status") == "OLD_ADDRESS":
                decision = "Old address · " + decision
            if tool == "get_order_details" and event["decision"] == "retry":
                decision = "Retry lookup"
            if tool == "get_order_details" and event["decision"] == "verify":
                decision = "Verification unavailable for a read"
            if event["decision"] == "normalize" and fault == "lost_digit":
                decision = "Cannot restore the missing digit"
            if mode != "Rules" and row["policy"] in ("typed", "bounded") and "feedback" in event:
                generation = next(generations)
                decision += f'<small>Model proposed <code>{escape(generation["reply"] or "")}</code></small>'
            page += f'<li><b>{event["step"]}. {operation} · <code>{escape(event["status"])}</code></b><small>Server: {commit}</small>{decision}</li>'
        label = "Confirmed" if row["success"] else "Unresolved"
        style = "warn" if row["duplicates"] or not row["success"] else ""
        noun = "write" if row["writes"] == 1 else "writes"
        page += f'</ol><strong class="{style}">{label} · {row["writes"]} {noun}</strong></article>'
    page += f'</div><aside>{takeaway}</aside></section>'
page += """<footer>Recorded replay · Three attempts per policy · Online uses saved replies. The rule-based runs use no model. This page works offline. The agent never sees the hidden commit state. A second accepted write does not mean a second charge.</footer></main></html>"""
(root / "Replay.html").write_text(page, encoding="utf-8")
