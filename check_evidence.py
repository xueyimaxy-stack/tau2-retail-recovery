"""Check the optional dialogue guard against the pinned catalog and retained observations."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from tau2.data_model.message import AssistantMessage, ToolMessage
from experiment import ROOT, get_db, write_table
from research.evidence import catalog, cents, compare_prices, observed, revise


def check_catalog():
    products = get_db().products
    rows = []
    for product in products.values():
        record = product.model_dump(mode="json")
        facts = catalog(record)
        available = [item for item in product.variants.values() if item.available]
        expected_price = min((item.price for item in available), default=None)
        assert facts["available"] == len(available)
        assert sorted(item.item_id for item in available if item.price == expected_price) == facts["lowest_ids"]
        assert (round(expected_price * 100) if available else None) == facts["price_cents"]
        assert catalog(record, {"__missing__": "no match"})["available"] == 0
        rows.append({"name": product.name, "total": len(product.variants),
                     "in_stock": facts["available"], "lowest_cents": facts["price_cents"]})
    assert len(rows) == 50
    print("Catalog checks:", len(rows), "products.", sum(item["in_stock"] < item["total"] for item in rows),
          "would be overcounted if stock were ignored.")
    return sorted(rows, key=lambda row: row["name"])


def trace_checks(source):
    observations = []
    for filename in sorted(source.glob("retail_*_baseline.json")):
        task = json.loads(filename.read_text())["result"]
        history = []
        for message in task["messages"]:
            if message["role"] == "assistant":
                reply = AssistantMessage.model_validate(message)
                products, offer = observed(history)
                revised = revise(history, reply)
                for call in reply.tool_calls or []:
                    if call.name not in ("modify_pending_order_items", "exchange_delivered_order_items"):
                        continue
                    for check in compare_prices(products, offer, call.arguments.get("new_item_ids", [])):
                        if check["decision"] == "hold":
                            assert not revised.tool_calls
                        observations.append({"task": task["task_id"], "type": "price", **check})
                if not reply.tool_calls and revised.content != reply.content:
                    observations.append({"task": task["task_id"], "type": "count", "before": reply.content[:130],
                                         "after": revised.content[:170]})
                history.append(reply)
            elif message["role"] == "tool":
                history.append(ToolMessage.model_validate(message))
    return observations


def test_blocks():
    product = {"name": "Test", "product_id": "1", "variants": {
        "a": {"price": 19.99, "available": True, "item_id": "a", "options": {"size": "L"}},
        "b": {"price": 10, "available": False, "item_id": "b", "options": {"size": "S"}}}}
    offer = "| Item | New price |\n| Test | $19.99 |"
    assert catalog(product, {"size": "L"})["lowest_ids"] == ["a"]
    assert catalog(product, {"size": "S"})["lowest_ids"] == []
    assert compare_prices([product], offer, ["a"])[0]["decision"] == "allow"
    assert compare_prices([product], offer.replace("19.99", "18.00"), ["a"])[0]["decision"] == "hold"
    assert compare_prices([product], offer.replace("19.99", "10.00"), ["b"])[0]["decision"] == "hold"
    assert compare_prices([product], "No readable table", ["b"]) == []
    assert cents("1,234.56") == 123456
    history = [SimpleNamespace(content=json.dumps(product), role="tool", error=False)]
    answer = AssistantMessage(role="assistant", content="We currently have **2** Test variants.")
    assert "1 in-stock" in revise(history, answer).content


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Optional raw exports to reproduce the trace audit")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    test_blocks()
    rows = check_catalog()
    if args.out:
        args.out.mkdir(exist_ok=True, parents=True)
        write_table(args.out / "inventory.csv", rows)
    if args.source:
        observations = trace_checks(args.source)
        if args.out:
            (args.out / "guard.json").write_text(json.dumps(observations, ensure_ascii=False, indent=2) + "\n")
        print("Matched observations:", len(observations))
        print([entry for entry in observations if entry.get("decision") != "allow"])


if __name__ == "__main__":
    main()
