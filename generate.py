#!/usr/bin/env python3
"""
Generate Automation Script  /  Generate Prompts
================================================
Unified entry point for the autonomous pipeline.

USAGE:
    python generate.py <scenario_name> [options]

EXAMPLES:
    # Run the AIS download scenario — generate NovaAct script (default)
    python generate.py ais_download

    # Use the NovaAct act() framework (default)
    python generate.py ais_download --novaact

    # Use explicit Playwright framework
    python generate.py ais_download --playwright

    # Dry run — skip vision walk, generate code from existing walk data
    python generate.py ais_download --no-walk

    # NEW: Generate structured prompts JSON + push to Postgres (no script)
    python generate.py quantuvis --prompts

    # NEW: Generate prompts without re-running the browser walk
    python generate.py quantuvis --prompts --no-walk

    # List available scenarios
    python generate.py --list

    # Show help
    python generate.py --help

HOW IT WORKS (script mode — default):
    1. Loads the scenario config from configs/<scenario>.json
    2. Resolves the goal with real values from .env
    3. Opens a browser via NovaAct
    4. Claude autonomously decides each action from screenshots
    5. Records element details at each step
    6. Passes everything to Claude for final NovaAct script generation
    7. Saves the generated script to generated_scripts/

HOW IT WORKS (--prompts mode):
    1-5. Same vision walk as above
    6. Passes element_details to Claude to generate structured prompts JSON
       (matching the format of prompts.py — system_prompt + user_prompt per stage)
    7. Saves prompts to prompts/<scenario_id>.json
    8. Upserts to documentai.scenario_prompts in Postgres

ADDING NEW SCENARIOS:
    1. Copy configs/TEMPLATE.json -> configs/your_scenario.json
    2. Fill in the goal, credentials, hints, prompt_stages, etc.
    3. Register in utils/scenario_loader.py SCENARIO_REGISTRY (one line)
    4. Add credentials to .env
    5. Run: python generate.py your_scenario
       OR:   python generate.py your_scenario --prompts
"""

import sys
import os

# Add src and utils to path
_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_ROOT, "src"))
sys.path.insert(0, os.path.join(_ROOT, "utils"))

from utils.scenario_loader import load_scenario, list_scenarios
from bedrock_agent_script_generator import (
    build_system_prompt,
    build_user_prompt,
    call_bedrock,
    clean_generated_code,
    print_element_details_summary,
)
from prompt_generator import run_prompt_generation


def _print_help():
    print(__doc__)
    print("Available scenarios:")
    for name in list_scenarios():
        print(f"  {name}")


def main():
    args = sys.argv[1:]

    # Help
    if not args or "--help" in args or "-h" in args:
        _print_help()
        return

    # List
    if "--list" in args or "-l" in args:
        print("Available scenarios:")
        for name in list_scenarios():
            print(f"  {name}")
        return

    # Parse scenario name (first positional arg or --scenario=)
    scenario   = None
    framework  = "novaact_act"  # Default: use nova.act()
    fetch_dom  = True
    gen_prompts = False          # --prompts mode

    for arg in args:
        if arg.startswith("--scenario="):
            scenario = arg.split("=", 1)[1]
        elif arg.startswith("--framework="):
            framework = arg.split("=", 1)[1]
        elif arg in ("--novaact", "--novaact-act", "-n"):
            framework = "novaact_act"
        elif arg in ("--playwright", "--novaact-playwright", "-p"):
            framework = "novaact_playwright"
        elif arg in ("--no-walk", "--skip-walk"):
            fetch_dom = False
        elif arg == "--prompts":
            gen_prompts = True
        elif not arg.startswith("-"):
            scenario = arg

    if not scenario:
        print("Error: Scenario name required.\n")
        _print_help()
        sys.exit(1)

    available = list_scenarios()
    if scenario not in available:
        print(f"Error: Unknown scenario '{scenario}'")
        print(f"Available: {', '.join(available)}")
        sys.exit(1)

    # ---------------------------------------------------------------
    mode_label = "PROMPT GENERATOR" if gen_prompts else "SCRIPT GENERATOR"
    print("=" * 65)
    print(f"  AUTONOMOUS {mode_label}")
    print("=" * 65)
    print(f"  Scenario  : {scenario}")
    if not gen_prompts:
        print(f"  Framework : {framework}")
    print(f"  Output    : {'Prompts JSON + Postgres' if gen_prompts else 'NovaAct Python script'}")
    print(f"  Walk      : {'ENABLED' if fetch_dom else 'DISABLED (--no-walk)'}")
    print("=" * 65)

    # ---------------------------------------------------------------
    # Step 1: Load scenario + run autonomous vision walk
    # ---------------------------------------------------------------
    print("\n[1/3] Loading scenario and running autonomous vision walk...")
    print("      Claude will observe the browser and decide each action autonomously.\n")

    try:
        inputs = load_scenario(scenario, fetch_dom=fetch_dom, framework=framework)
    except Exception as e:
        print(f"\n[ERROR] Failed to load scenario '{scenario}': {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

    # ---------------------------------------------------------------
    # Step 2: Summarize the walk results
    # ---------------------------------------------------------------
    print("\n[2/3] Vision walk complete. Summarizing results...")
    element_details = inputs.get("element_details", [])
    print_element_details_summary(element_details)

    total_steps = len(element_details)
    completed = any(
        e.get("task_complete") or e.get("action_type") == "done"
        for e in element_details
    )
    print(f"\n  Steps executed : {total_steps}")
    print(f"  Task complete  : {completed}")
    print(f"  Framework      : {inputs.get('automation_framework', 'novaact_act')}")

    # ---------------------------------------------------------------
    # Step 3: Generate prompts OR NovaAct script
    # ---------------------------------------------------------------
    if gen_prompts:
        # ── PROMPTS MODE ────────────────────────────────────────────
        print("\n[3/3] Generating structured prompts JSON with Claude...")

        output_path = run_prompt_generation(inputs)

        print("\n" + "=" * 65)
        print("  SUCCESS - Prompts Generated")
        print("=" * 65)
        print(f"  Scenario  : {scenario}")
        print(f"  JSON file : {output_path}")
        print(f"  DB table  : documentai.scenario_prompts")
        print(f"\n  Fetch from DB  : python utils/db_utils.py")
        print(f"  Load in code   : from utils.db_utils import fetch_scenario_prompts")
        print("=" * 65)

    else:
        # ── SCRIPT MODE (existing behaviour) ────────────────────────
        print("\n[3/3] Generating NovaAct automation script with Claude...")

        automation_framework = inputs.get("automation_framework", "novaact_act")
        system_prompt = build_system_prompt(automation_framework)
        user_content  = build_user_prompt(inputs)

        raw_output  = call_bedrock(system_prompt, user_content)
        script_code = clean_generated_code(raw_output)

        output_path = inputs["output_script_path"]
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(script_code)

        print("\n" + "=" * 65)
        print("  SUCCESS - Script Generated")
        print("=" * 65)
        print(f"  Scenario  : {scenario}")
        print(f"  Framework : {automation_framework}")
        print(f"  Output    : {output_path}")
        print(f"  Lines     : {len(script_code.splitlines())}")
        print(f"\n  Run with  : python {output_path}")
        print("=" * 65)


if __name__ == "__main__":
    main()
