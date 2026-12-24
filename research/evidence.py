"""Optional local checks for explicit product counts and confirmed item prices."""
from decimal import Decimal
import json
import re


def cents(value):
    amount = Decimal(str(value).replace(",", "")) * 100
    if not amount.is_finite() or amount < 0 or amount != amount.to_integral_value():
        raise ValueError("Not a nonnegative cent amount")
    return int(amount)


def catalog(product, constraints=None):
    candidates = []
    for item in product["variants"].values():
        if item["available"] is not True:
            continue
        if all(item["options"].get(field) == required for field, required in (constraints or {}).items()):
            candidates.append((cents(item["price"]), item["item_id"]))
    candidates.sort()
    return {"available": len(candidates), "price_cents": candidates[0][0] if candidates else None,
            "lowest_ids": [item for price, item in candidates if price == candidates[0][0]]}


def quoted_prices(text):
    prices = {}
    heading = None
    for line in text.splitlines():
        if not line.strip().startswith("|"):
            heading = None
            continue
        cells = [cell.strip().replace("*", "") for cell in line.strip().strip("|").split("|")]
        lower = [cell.lower() for cell in cells]
        if "item" in lower and "new price" in lower:
            heading = lower.index("item"), lower.index("new price")
        elif heading is not None and max(heading) < len(cells):
            name, value = cells[heading[0]], cells[heading[1]]
            if re.fullmatch(r"\$[\d,]+\.\d{2}", value):
                prices.setdefault(name.casefold(), set()).add(cents(value[1:]))
    return {name: next(iter(values)) for name, values in prices.items() if len(values) == 1}


def compare_prices(products, proposal, new_ids):
    prices = quoted_prices(proposal)
    decisions = []
    for product in products:
        name = product["name"]
        quoted = prices.get(name.casefold())
        if quoted is None:
            continue
        for item_id in new_ids:
            item = product["variants"].get(item_id)
            if item:
                actual = cents(item["price"])
                decisions.append({"product": name, "quoted": quoted, "chosen": actual,
                                  "decision": "allow" if actual == quoted and item["available"] is True else "hold"})
    return decisions


def observed(history):
    by_product, proposal = {}, ""
    for message in history:
        content = message.content or ""
        if message.role == "assistant" and content and not message.tool_calls:
            proposal = content
        if message.role != "tool" or message.error:
            continue
        try:
            value = json.loads(content)
        except (ValueError, TypeError):
            continue
        if isinstance(value, dict) and {"product_id", "variants", "name"} <= value.keys():
            by_product[value["product_id"]] = value
    return list(by_product.values()), proposal


def revise(history, response):
    products, proposal = observed(history)
    if response.tool_calls:
        for call in response.tool_calls:
            if call.name not in ("modify_pending_order_items", "exchange_delivered_order_items"):
                continue
            for check in compare_prices(products, proposal, call.arguments.get("new_item_ids", [])):
                if check["decision"] == "hold":
                    body = (f"The {check['product']} variant does not match the price or availability I quoted. "
                            "I have held this batch of changes. May I review the available options with you?")
                    return response.model_copy(update={"content": body, "tool_calls": None})
        return response
    text = response.content or ""
    for product in products:
        count = catalog(product)["available"]
        pattern = (r"(?i)\b(?:we (?:currently )?have|there are(?: currently)?)\s+\**(\d+)\**\s+"
                   + re.escape(product["name"]) + r"\s+(?:variants|options)\b(?: \(options\))?(?: available)?\**")
        def replace_count(match):
            if int(match[1]) == count or int(match[1]) != len(product["variants"]):
                return match[0]
            return (f"We have {count} in-stock {product['name']} options "
                    f"({len(product['variants'])} variants in the full catalog)")
        text = re.sub(pattern, replace_count, text)
    return response.model_copy(update={"content": text}) if text != response.content and text else response
