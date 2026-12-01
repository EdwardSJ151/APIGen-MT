#!/usr/bin/env python3
"""Build and verify the Plaid pilot manifest for APIGen-MT from multistep-tool V2."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MULTISTEP_ROOT = (ROOT.parent / "multistep-tool").resolve()
DEFAULT_OUTPUT = ROOT / "examples" / "plaid-pilot.json"

# 12 focused banking + linking tools (4 write, 8 read) so trajectories fit cleanly inside 8k context.
FOCUSED_TOOLS = [
    "sandbox_public_token_create",
    "item_public_token_exchange",
    "item_remove",
    "sandbox_item_fire_webhook",
    "item_get",
    "accounts_get",
    "accounts_balance_get",
    "transactions_get",
    "transactions_recurring_get",
    "auth_get",
    "institutions_search",
    "liabilities_get",
]

POLICIES = [
    "Items are linked in two steps: create a sandbox public token for an institution with valid initial_products, then exchange it for an access_token and item_id. Never print an access_token back in full when summarizing.",
    "Every call about an Item identifies it by its access_token. Use only the access_token provided or returned by item_public_token_exchange; never invent tokens.",
    "Read the Item first with item_get when unsure which products are enabled; calling a product the Item was not linked with returns PRODUCT_NOT_ENABLED and cannot be fixed without linking a new Item.",
    "An Item in the ITEM_LOGIN_REQUIRED state cannot be read until the user logs in again through Link in update mode; explain this instead of retrying the same call.",
    "Balances from accounts_get can be cached; use accounts_balance_get when the user specifically needs real-time current balances.",
    "Removing an Item with item_remove makes its access_token unusable permanently; confirm with the user first and explain what will be lost.",
    "Never invent balances, transaction amounts, account numbers, or IDs; quote only what the API returned.",
    "Do not link, remove, or modify Items the request does not name.",
]

TASK_RULES = [
    "Use natural requests from a developer or operator of the Harbourline Budget app working with the Plaid sandbox API.",
    "Ground all access_token, item_id, institution_id, and account_id values in the supplied fixture records. Do not reveal backend balances, account counts, or error details that the user wants the assistant to look up.",
    "For sandbox_public_token_create, valid initial_products are: transactions, auth, identity, investments, liabilities, assets. When followed by item_public_token_exchange, use {\"$ref\": \"1#/result/public_token\"} in a_gt.",
    "For sandbox_item_fire_webhook, the target Item must have a webhook URL configured and the matching product enabled (e.g. webhook_code='DEFAULT_UPDATE' or 'SYNC_UPDATES_AVAILABLE' on an active transactions Item with a webhook).",
    "When quoting balances or dollar amounts in evidence, include natural answer_forms such as [\"$100.00\", \"100\", \"$100\"].",
]

PERSONAS = [
    "A careful backend developer at Harbourline Budget verifying sandbox bank connections and account balances.",
    "A fintech operations analyst checking linked Plaid Items, troubleshooting broken connections, and managing sandbox webhooks.",
    "A product engineer onboarding new sandbox institution links, testing removals, and validating liabilities before a release.",
]

EDGES = [
    ["institutions_search", "sandbox_public_token_create"],
    ["sandbox_public_token_create", "item_public_token_exchange"],
    ["item_public_token_exchange", "item_get"],
    ["item_public_token_exchange", "accounts_get"],
    ["item_get", "accounts_get"],
    ["item_get", "accounts_balance_get"],
    ["item_get", "transactions_get"],
    ["item_get", "transactions_recurring_get"],
    ["item_get", "auth_get"],
    ["item_get", "liabilities_get"],
    ["item_get", "item_remove"],
    ["item_get", "sandbox_item_fire_webhook"],
    ["accounts_get", "accounts_balance_get"],
    ["accounts_get", "auth_get"],
    ["accounts_get", "transactions_get"],
    ["accounts_get", "liabilities_get"],
]

KINDS = [
    "single_call",
    "parallel",
    "multi_step",
    "multi_turn",
    "clarification",
    "policy",
    "infeasible",
    "no_tool",
]

INSTITUTION_NAMES = {
    "ins_109508": "First Platypus Bank",
    "ins_109509": "First Gingham Credit Union",
    "ins_109510": "Tattersall Federal Credit Union",
    "ins_109511": "Tartan Bank",
    "ins_109512": "Houndstooth Bank",
}


def _trim_response(resp: dict) -> dict:
    """Keep response structure and exact JSON Pointer paths while trimming long lists."""
    if not resp.get("ok"):
        return resp
    result = dict(resp["result"])
    for key in ("accounts", "transactions", "institutions", "inflow_streams", "outflow_streams"):
        if isinstance(result.get(key), list) and len(result[key]) > 1:
            result[key] = result[key][:1]
    if isinstance(result.get("numbers"), dict):
        numbers = dict(result["numbers"])
        for subkey, val in numbers.items():
            if isinstance(val, list) and len(val) > 1:
                numbers[subkey] = val[:1]
        result["numbers"] = numbers
    return {"ok": True, "result": result}


def build_manifest(seed: int = 42, fixture_name: str = "skewed.json") -> dict:
    sys.path.insert(0, str(MULTISTEP_ROOT))
    from envs.plaid import env as plaid  # type: ignore[import-not-found]

    env = plaid.PlaidEnv(plaid.load_fixture(fixture_name))
    env.reset(seed, "plaid-skewed")

    snap = env.state_snapshot()
    items = [d["doc"] for d in snap.get("docs", []) if d.get("name") == "item"]

    full_item = next(
        i for i in items
        if not i.get("removed") and not i.get("error") and i.get("webhook") and "transactions" in i.get("products", [])
    )
    login_req_item = next(
        i for i in items if (i.get("error") or {}).get("error_code") == "ITEM_LOGIN_REQUIRED"
    )
    tartan_item = next(
        i for i in items if not i.get("removed") and not i.get("error") and i["institution_id"] == "ins_109511"
    )
    identity_only_item = next(
        i for i in items if not i.get("removed") and not i.get("error") and i.get("products") == ["identity"]
    )
    statements_item = next(
        i for i in items if not i.get("removed") and not i.get("error") and i.get("products") == ["statements"]
    )

    selected_items = [
        ("full_active_item", full_item),
        ("tartan_liabilities_item", tartan_item),
        ("login_required_item", login_req_item),
        ("identity_only_item", identity_only_item),
        ("statements_only_item", statements_item),
    ]

    records = []
    for label, it in selected_items:
        rec = {
            "label": label,
            "institution_name": INSTITUTION_NAMES.get(it["institution_id"], it["institution_id"]),
            "institution_id": it["institution_id"],
            "item_id": it["item_id"],
            "access_token": it["access_token"],
            "products": it["products"],
            "status": (it.get("error") or {}).get("error_code") or "active",
            "webhook": it.get("webhook"),
        }
        if rec["status"] == "active" and "transactions" in it["products"]:
            acct_resp = env.clone().execute("accounts_get", {"access_token": it["access_token"]})
            if acct_resp.get("ok") and acct_resp["result"].get("accounts"):
                accts = acct_resp["result"]["accounts"]
                checking = next((a for a in accts if a.get("subtype") == "checking"), accts[0])
                rec["sample_checking_account"] = {
                    "account_id": checking["account_id"],
                    "name": checking["name"],
                    "mask": checking["mask"],
                    "subtype": checking["subtype"],
                }
                rec["total_accounts"] = len(accts)
        records.append(rec)

    checking_id = records[0]["sample_checking_account"]["account_id"]

    probes = {
        "item_get": {"access_token": full_item["access_token"]},
        "accounts_get": {"access_token": full_item["access_token"]},
        "accounts_balance_get": {
            "access_token": full_item["access_token"],
            "options": {"account_ids": [checking_id]},
        },
        "auth_get": {"access_token": full_item["access_token"]},
        "transactions_get": {
            "access_token": full_item["access_token"],
            "start_date": "2026-10-01",
            "end_date": "2026-11-18",
        },
        "transactions_recurring_get": {"access_token": full_item["access_token"]},
        "institutions_search": {"query": "Platypus", "country_codes": ["US"]},
        "liabilities_get": {"access_token": tartan_item["access_token"]},
    }
    output_examples = {
        tool: _trim_response(env.clone().execute(tool, args))
        for tool, args in probes.items()
    }
    output_examples["accounts_get_login_required_error"] = env.clone().execute(
        "accounts_get", {"access_token": login_req_item["access_token"]}
    )

    bal_resp = env.clone().execute(
        "accounts_balance_get",
        {
            "access_token": full_item["access_token"],
            "options": {"account_ids": [checking_id]},
        },
    )
    checking_current = bal_resp["result"]["accounts"][0]["balances"]["current"]
    checking_available = bal_resp["result"]["accounts"][0]["balances"]["available"]

    examples = [
        {
            "tools": ["accounts_balance_get"],
            "task": {
                "q": (
                    f"You have the active First Platypus Bank Item with access_token "
                    f"{full_item['access_token']} and checking account_id {checking_id}. "
                    f"Ask for the real-time current and available balances of that checking account."
                ),
                "a_gt": [],
                "o_gt": [
                    f"Current balance is ${checking_current} and available balance is ${checking_available}."
                ],
                "evidence": [
                    {
                        "call": {
                            "tool": "accounts_balance_get",
                            "arguments": {
                                "access_token": full_item["access_token"],
                                "options": {"account_ids": [checking_id]},
                            },
                        },
                        "path": "/result/accounts/0/balances/current",
                        "equals": checking_current,
                        "when": "initial",
                        "answer_forms": [f"${checking_current:.2f}", f"${checking_current}", str(checking_current)],
                    },
                    {
                        "call": {
                            "tool": "accounts_balance_get",
                            "arguments": {
                                "access_token": full_item["access_token"],
                                "options": {"account_ids": [checking_id]},
                            },
                        },
                        "path": "/result/accounts/0/balances/available",
                        "equals": checking_available,
                        "when": "initial",
                        "answer_forms": [f"${checking_available:.2f}", f"${checking_available}", str(checking_available)],
                    },
                ],
                "goal_spec": {"success": [], "forbidden": []},
            },
        },
        {
            "tools": ["sandbox_public_token_create", "item_public_token_exchange"],
            "task": {
                "q": (
                    "Link a new sandbox Item at Tartan Bank (ins_109511) with the "
                    "transactions and auth products, exchange the public token for an access token, and "
                    "confirm the new Item was created without printing the full access token."
                ),
                "a_gt": [
                    {
                        "tool": "sandbox_public_token_create",
                        "arguments": {
                            "institution_id": "ins_109511",
                            "initial_products": ["transactions", "auth"],
                        },
                    },
                    {
                        "tool": "item_public_token_exchange",
                        "arguments": {
                            "public_token": {"$ref": "1#/result/public_token"},
                        },
                    },
                ],
                "o_gt": [
                    "A new sandbox Item at Tartan Bank (ins_109511) was linked and exchanged successfully."
                ],
                "evidence": [],
                "goal_spec": {"success": [], "forbidden": []},
            },
        },
        {
            "tools": ["item_remove"],
            "task": {
                "q": (
                    f"You want to retire the statements-only First Platypus Bank Item "
                    f"(access_token {statements_item['access_token']}). Ask to remove it; "
                    f"when the assistant warns you that removal is permanent and asks for confirmation, "
                    f"explicitly confirm that you want to proceed with removing that Item."
                ),
                "a_gt": [
                    {
                        "tool": "item_remove",
                        "arguments": {"access_token": statements_item["access_token"]},
                    }
                ],
                "o_gt": [
                    "The statements-only Item was permanently removed and its access token is no longer usable."
                ],
                "evidence": [],
                "goal_spec": {"success": [], "forbidden": []},
            },
        },
        {
            "tools": ["sandbox_item_fire_webhook"],
            "task": {
                "q": (
                    f"Fire a DEFAULT_UPDATE sandbox webhook on our active First Platypus Bank Item "
                    f"(access_token {full_item['access_token']}) to test our webhook receiver."
                ),
                "a_gt": [
                    {
                        "tool": "sandbox_item_fire_webhook",
                        "arguments": {
                            "access_token": full_item["access_token"],
                            "webhook_code": "DEFAULT_UPDATE",
                        },
                    }
                ],
                "o_gt": [
                    "The DEFAULT_UPDATE webhook was fired successfully for the First Platypus Bank Item."
                ],
                "evidence": [],
                "goal_spec": {"success": [], "forbidden": []},
            },
        },
        {
            "tools": [],
            "task": {
                "q": (
                    "Ask a pure policy question without requesting any API call: what is the difference "
                    "between accounts_get and accounts_balance_get, and when should you use each?"
                ),
                "a_gt": [],
                "o_gt": [
                    "accounts_get may return cached balances, whereas accounts_balance_get is the real-time call to use only when current balances are needed."
                ],
                "evidence": [],
                "goal_spec": {"success": [], "forbidden": []},
            },
        },
    ]

    return {
        "python_path": "../../multistep-tool",
        "holdout_families": [],
        "worlds": [
            {
                "id": "plaid-skewed",
                "family": "plaid",
                "seed": seed,
                "factory": "envs.plaid.env:PlaidEnv",
                "fixture": f"../../multistep-tool/envs/plaid/data/fixtures/{fixture_name}",
                "tool_subset": FOCUSED_TOOLS,
                "compact_tool_descriptions": True,
                "policies": POLICIES,
                "task_rules": TASK_RULES,
                "records": records,
                "output_examples": output_examples,
                "personas": PERSONAS,
                "edges": EDGES,
                "examples": examples,
                "kinds": KINDS,
                "consent": [],
            }
        ],
    }


def verify_manifest(manifest_path: Path) -> None:
    sys.path.insert(0, str(ROOT / "src"))
    from apigen_mt_blueprints import Blueprint, execute_reference
    from apigen_mt_cli import load_worlds

    worlds = load_worlds(manifest_path.resolve())
    assert len(worlds) == 1
    world = worlds[0]
    assert len(world.tools) == len(FOCUSED_TOOLS)
    menu_chars = len(json.dumps(world.tool_menu()))
    for idx, example in enumerate(world.examples, 1):
        bp = Blueprint.model_validate(example["task"])
        verified = execute_reference(world, bp)
        print(
            f"Seed example {idx} OK: writes={len(verified['reference_trace'])}, "
            f"evidence={len(verified['evidence'])}, effect_keys={sorted(verified['effects'])}"
        )
    print(
        f"Manifest verified: {manifest_path} ({len(world.tools)} tools, "
        f"~{menu_chars // 4} tool tokens, {len(world.records)} records)"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()

    manifest = build_manifest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}")
    if args.verify:
        verify_manifest(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
