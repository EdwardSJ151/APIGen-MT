"""Replace filler text ("d", "a", "x", "d2"...) in the generator's inputs with realistic phrases, and check every change by replay.

The fillers come from the recorded flows the graphs were built from: a field the author had to fill to get a call through was filled with a throwaway
letter. A plan that copies one cannot be met by a user (nobody says "description d"), so the episode fails on state. This rewrites them where the
generator reads them: runs/v1/deps (skeleton templates), runs/v1/probe (tool arguments and setup steps) and configs/v1_recipes.json (hand recipes).
The mapping is deterministic: the same env, tool, field and filler always give the same phrase. A tool whose replayed call fails with the new text keeps
its old value everywhere.

    python scripts/hand_pass/refill.py [--env ENV ...] [--dry-run]
"""
import argparse
import copy
import json
import os
import re
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "src"))
os.chdir(os.path.join(REPO, "src"))
import warnings  # noqa: E402

warnings.filterwarnings("ignore")
from v1_deps import CONTENT_KEYS, fresh_world, instantiate, run_skeleton  # noqa: E402
from v1_envs import load_config, multistep_root, run_step, unique_keys  # noqa: E402

CONFIG = load_config()
ROOT = multistep_root(CONFIG)
RUNS = os.path.join(REPO, CONFIG["runs_dir"])
RECIPES = os.path.join(REPO, "configs", "v1_recipes.json")
FILLER = re.compile(r"[a-z]\d?")

# One hand-written value per (env, tool, field, filler): the text suits what the tool creates, and search terms match people and groups the worlds hold.
# `ft_hybrid`'s name "q" is a query-parameter identifier, not text, and is left alone.
MAP = {
    ("a004_drive", "drive_comments_create", "content", "a"): "Please double-check the totals in the second table.",
    ("a004_drive", "drive_files_create", "description", "d"): "Notes from the weekly planning call",
    ("a012_letta", "create_archive", "description", "d"): "Archive for the support team's long-term notes",
    ("a012_letta", "create_folder", "description", "d"): "Folder for onboarding documents",
    ("a012_letta", "create_group", "description", "d"): "Group of agents that handle billing questions",
    ("a012_letta", "modify_source", "description", "x"): "Source for the product handbook",
    ("a013_mem0", "add_memory_memories_post", "content", "x"): "I prefer morning meetings and a vegetarian lunch.",
    ("a015_zulip", "edit_draft", "content", "x"): "Reminder: the planning meeting moved to Thursday at 10.",
    ("a015_zulip", "edit_saved_snippet", "title", "x"): "Weekly standup template",
    ("a015_zulip", "update_scheduled_message", "content", "x"): "Reminder: the release notes are due on Friday.",
    ("a018_medusa", "post_price_lists", "description", "d"): "Prices for wholesale customers",
    ("a018_medusa", "post_products", "description", "d"): "Soft cotton hoodie with a front pocket",
    ("a018_medusa", "post_shipping_options", "description", "r"): "Prepaid return shipping for customers",
    ("a019_zammad", "create_ticket_article", "subject", "n2"): "Follow-up on the delivery question",
    ("a019_zammad", "post_http_logs", "content", "x"): "Webhook delivered, response 200",
    ("a020_seafile", "put_api_v2_1_repos_repo_id_repo_tags", "name", "a"): "urgent",
    ("a020_seafile", "put_api_v2_1_repos_repo_id_repo_tags", "name", "b"): "archive",
    ("a023_jira", "add_security_level", "description", "l"): "Visible to the support team only",
    ("a023_jira", "clone_field_association_scheme", "description", "c"): "Copy of the field layout used by the service desk projects",
    ("a023_jira", "copy_workflow", "description", "c"): "Copy of the standard support workflow",
    ("a023_jira", "create_component", "description", "c"): "Handles requests coming from the web form",
    ("a023_jira", "create_custom_field", "description", "d"): "Records how the customer prefers to be contacted",
    ("a023_jira", "create_dashboard", "description", "d"): "Overview of open requests for the support team",
    ("a023_jira", "create_field_association_scheme", "description", "d"): "Field layout for the service desk projects",
    ("a023_jira", "create_issue_security_scheme", "description", "a"): "Visible to the reporter only",
    ("a023_jira", "create_issue_security_scheme", "description", "b"): "Visible to the support team",
    ("a023_jira", "create_issue_security_scheme", "description", "d"): "Controls who can see sensitive requests",
    ("a023_jira", "create_issue_security_scheme", "description", "s"): "Visible to staff only",
    ("a023_jira", "create_issue_type", "description", "d"): "Used for customer onboarding requests",
    ("a023_jira", "create_notification_scheme", "description", "d"): "Notifies assignees and reporters about changes",
    ("a023_jira", "create_permission_scheme", "description", "d"): "Permissions for the service desk team",
    ("a023_jira", "create_plan_only_team", "name", "x"): "Platform planning team",
    ("a023_jira", "create_priority_scheme", "description", "d"): "Priorities for the customer support projects",
    ("a023_jira", "create_project", "description", "d"): "Project for tracking customer requests",
    ("a023_jira", "create_project_role", "description", "d"): "Handles weekend escalations",
    ("a023_jira", "create_project_role", "description", "r"): "Reviews requests before they are closed",
    ("a023_jira", "create_resolution", "description", "d"): "Resolved with a workaround",
    ("a023_jira", "create_screen", "description", "d"): "Screen used when a request is first logged",
    ("a023_jira", "create_statuses", "description", "d"): "Waiting for the customer to reply",
    ("a023_jira", "create_version", "description", "v"): "Release for the spring cycle",
    ("a023_jira", "create_workflow_scheme", "description", "d"): "Workflow scheme for the support projects",
    ("a023_jira", "create_workflows", "description", "d"): "Workflow for handling customer returns",
    ("a023_jira", "duplicate_plan", "name", "x"): "Q3 planning copy",
    ("a023_jira", "find_bulk_assignable_users", "query", "a"): "Bruno",
    ("a023_jira", "find_groups", "query", "a"): "support",
    ("a023_jira", "find_users", "query", "a"): "Ana",
    ("a023_jira", "find_users_for_picker", "query", "a"): "Bruno",
    ("a023_jira", "update_custom_field", "description", "d2"): "Records how the customer prefers to be contacted, including chat",
    ("a023_jira", "update_dashboard", "description", "d2"): "Overview of open requests, updated for the new quarter",
    ("a023_jira", "update_field_association_scheme", "description", "e"): "Field layout revised for the new project structure",
    ("a023_jira", "update_issue_type", "description", "d2"): "Used for onboarding and renewal requests",
    ("a023_jira", "update_permission_scheme", "description", "d2"): "Permissions revised after the access review",
    ("a023_jira", "update_resolution", "description", "d2"): "Resolved after a configuration change",
    ("a023_jira", "update_screen", "description", "d2"): "Screen used when a request is first logged or reopened",
    ("a023_jira", "update_security_level", "description", "x"): "Visible to the support team and managers",
    ("a023_jira", "update_workflow_scheme", "description", "d2"): "Workflow scheme updated for the new support projects",
    ("a023_jira", "update_workflows", "description", "d2"): "Workflow for customer returns, now with a review step",
    ("a023_jira", "validate_create_workflows", "description", "d"): "Workflow for handling customer returns",
    ("e042_trakt_tv", "search_recent_add", "query", "a"): "The Expanse",
    ("digitalocean_platform", "projects_update", "description", "d"): "Staging environment for the web team",
    ("digitalocean_platform", "projects_update_default", "description", "d"): "Default project for shared resources",
}
unmapped = set()


def phrase(env_id, tool, key, original):
    found = MAP.get((env_id, tool, key, original))
    if found is None and env_id == "bunq_banking" and key == "description":          # the bunq tool names are long: matched by their stem
        if tool.startswith("create_draft_payment_for_user"):
            found = "Rent for December"
        elif "payment_auto_allocate" in tool:
            found = "Weekly savings transfer"
        elif "translink" in tool:
            found = "Payment for the March invoice"
    if found is None:
        unmapped.add((env_id, tool, key, original))
    return found


def fix(node, env_id, tool, key=""):
    """The same structure with every filler in a text field replaced; the count of replacements."""
    if isinstance(node, dict):
        out, n = {}, 0
        for k, v in node.items():
            out[k], more = fix(v, env_id, node.get("tool", tool) if k == "args" else tool, k)
            n += more
        return out, n
    if isinstance(node, list):
        if len(node) == 2 and isinstance(node[0], str) and isinstance(node[1], dict):          # a setup step: [tool, args]
            args, n = fix(node[1], env_id, node[0], "")
            return [node[0], args], n
        out, n = [], 0
        for v in node:
            fixed, more = fix(v, env_id, tool, key)
            out.append(fixed)
            n += more
        return out, n
    if isinstance(node, str) and key.lower() in CONTENT_KEYS and FILLER.fullmatch(node):
        new = phrase(env_id, tool, key, node)
        return (new, 1) if new else (node, 0)
    return node, 0


def replays(env_id, base, recipe, args, tool):
    env = base.clone()
    for i, (call, call_args) in enumerate(recipe or []):
        if not run_step(env, call, unique_keys(copy.deepcopy(call_args), f"r{i}")).get("ok"):
            return False
    return bool(run_step(env, tool, unique_keys(copy.deepcopy(args), "t")).get("ok"))


def skeleton_ok(env_id, steps):
    import random
    try:
        return run_skeleton(ROOT, CONFIG, env_id, instantiate(steps, {}, random.Random(1)), diff=False)[0]
    except Exception:
        return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", action="append")
    parser.add_argument("--dry-run", action="store_true")
    options = parser.parse_args()
    hand = json.load(open(RECIPES))
    summary = []
    for env_id in options.env or list(CONFIG["envs"]):
        probe_path, deps_path = os.path.join(RUNS, "probe", f"{env_id}.json"), os.path.join(RUNS, "deps", f"{env_id}.json")
        probe, graph = json.load(open(probe_path)), json.load(open(deps_path))
        base = None
        changed, reverted, count = {}, [], 0
        for name, tool in probe["tools"].items():
            if not tool.get("reachable"):
                continue
            new = {"args": tool.get("args"), "alts": tool.get("alts"), "recipe": tool.get("recipe")}
            fixed, n = fix(new, env_id, name)
            if n:
                changed[name] = (fixed, n)
        for name, entry in hand.get(env_id, {}).items():
            fixed, n = fix(entry, env_id, name)
            if n:
                changed.setdefault(name, (None, 0))
                changed[name] = (changed[name][0], changed[name][1] + n)
        # check the probe calls and the hand recipes by replay; a tool whose new text fails keeps the old one in every file
        if changed:
            base = fresh_world(ROOT, CONFIG, env_id)
        for name, (fixed, n) in list(changed.items()):
            ok = True
            if fixed and fixed["args"] is not None:
                ok = replays(env_id, base, fixed["recipe"], fixed["args"], name)
            hand_entry = hand.get(env_id, {}).get(name)
            if ok and hand_entry and hand_entry.get("args") is not None:
                new_hand, _ = fix(hand_entry, env_id, name)
                ok = replays(env_id, base, new_hand.get("recipe"), new_hand["args"], name)
            node = graph["tools"].get(name)
            if ok and node and node.get("template"):
                new_template, _ = fix(node["template"], env_id, name)
                if skeleton_ok(env_id, node["template"]):
                    ok = skeleton_ok(env_id, new_template)
            if not ok:
                reverted.append(name)
                del changed[name]
        # write
        for name in changed:
            fixed, _ = changed[name]
            if fixed:
                for field in ("args", "alts", "recipe"):
                    if fixed[field] is not None:
                        probe["tools"][name][field] = fixed[field]
            if name in hand.get(env_id, {}):
                hand[env_id][name], _ = fix(hand[env_id][name], env_id, name)
            node = graph["tools"].get(name)
            if node:
                for form in ("template", "template_world"):
                    if node.get(form):
                        node[form], _ = fix(node[form], env_id, name)
        for name, node in graph["tools"].items():            # templates of tools without a probe entry of their own (their own goal is a setup chain)
            if name in changed:
                continue
            for form in ("template", "template_world"):
                if node.get(form):
                    new_steps, n = fix(node[form], env_id, name)
                    if n and (not node.get("template") or skeleton_ok(env_id, node["template"]) == skeleton_ok(env_id, fix(node["template"], env_id, name)[0])):
                        node[form] = new_steps
                        count += n
        count += sum(n for _, n in changed.values())
        summary.append((env_id, len(changed), count, reverted))
        print(f"{env_id}: {len(changed)} tools changed, {count} literals, kept old text for {reverted}", flush=True)
        if not options.dry_run:
            json.dump(probe, open(probe_path, "w"), indent=1, sort_keys=True, default=str)
            json.dump(graph, open(deps_path, "w"), indent=1, sort_keys=True)
    if not options.dry_run:
        json.dump(hand, open(RECIPES, "w"), indent=1)
    print("total literals", sum(c for _, _, c, _ in summary))
    print("left unchanged (no hand-written value):", sorted(unmapped))


if __name__ == "__main__":
    main()
