"""
Scenario Loader
===============
Loads automation scenarios from JSON config files in configs/.

Usage:
    # Load by name and run the full autonomous vision walk
    from utils.scenario_loader import load_scenario
    inputs = load_scenario("ais_download", framework="novaact_act")

    # Load config only (no vision walk)
    from utils.scenario_loader import get_scenario_config
    config = get_scenario_config("ais_download")

    # List all available scenarios
    from utils.scenario_loader import list_scenarios
    for name in list_scenarios():
        print(name)

ADDING A NEW SCENARIO:
    1. Copy configs/TEMPLATE.json -> configs/your_scenario.json
    2. Fill in every field (goal, env_vars, hints, etc.)
    3. Add one line here in SCENARIO_REGISTRY:
           "your_scenario": "configs/your_scenario.json",
    4. Add credentials to .env
    5. Run: python generate.py your_scenario
"""

import os
import sys
from typing import Dict, Any, Optional, List

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

# ---------------------------------------------------------------------------
# Scenario Registry
# ---------------------------------------------------------------------------
# Map scenario name -> JSON config path (relative to project root)
#
# To add a new scenario, add ONE line here:
#   "your_scenario": "configs/your_scenario.json",

SCENARIO_REGISTRY: Dict[str, str] = {
    "ais_download": "configs/ais_download.json",
    "quantuvis":    "configs/quantuvis.json",
    "wisconsin":    "configs/wisconsin.json",
    "conduent_nd":  "configs/conduent_nd.json",
    "ct_dssmap":    "configs/ct_dssmap.json",

    # Add more scenarios below:
    # "bank_statement":   "configs/bank_statement.json",
    # "gst_filing":       "configs/gst_filing.json",
}

# Project root (parent of utils/)
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def list_scenarios() -> List[str]:
    """Returns a sorted list of all registered scenario names."""
    return sorted(SCENARIO_REGISTRY.keys())


def get_scenario_config(scenario_name: str):
    """
    Loads and returns the ScenarioConfig for a scenario WITHOUT running a vision walk.

    Parameters
    ----------
    scenario_name : str
        Name of the scenario (e.g., "ais_download")

    Returns
    -------
    ScenarioConfig instance

    Raises
    ------
    ValueError          - scenario not registered
    FileNotFoundError   - JSON config file missing
    """
    from agent_inputs_base import ScenarioConfig

    _validate_scenario_name(scenario_name)
    abs_path = _config_abs_path(scenario_name)
    return ScenarioConfig.from_json(abs_path)


def load_scenario(
    scenario_name: str,
    fetch_dom: bool = True,
    framework: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Loads a scenario config and optionally runs the autonomous vision walk.

    Parameters
    ----------
    scenario_name : str
        Name of the scenario (e.g., "ais_download")
    fetch_dom : bool
        Whether to open a browser, run the autonomous walk, and collect element details.
        Set False for dry-run / config inspection.
    framework : str, optional
        Override the framework defined in the JSON config.
        Values: "novaact_act" | "novaact_playwright"
        Aliases: "novaact" -> "novaact_act", "playwright" -> "novaact_playwright"

    Returns
    -------
    dict with keys:
        scenario_name, target_url, goal, navigation_steps, vision_nav_steps,
        page_metadata, output_script_path, env_vars, constants,
        automation_framework, screenshots_dir, inputs_instance,
        dom_structure_text, element_details, scenario_config
    """
    _validate_scenario_name(scenario_name)

    from agent_inputs_base import ScenarioConfig
    from dom_inspector import run_autonomous_vision_walk, format_autonomous_walk_for_agent

    abs_path = _config_abs_path(scenario_name)
    config = ScenarioConfig.from_json(abs_path)

    effective_framework = _resolve_framework(framework, config.get_framework())
    print(f"\n  [loader] Scenario : {config.name}")
    print(f"  [loader] Framework: {effective_framework}")
    print(f"  [loader] Goal     : {config.get_goal_with_tokens()[:100]}...")

    resolved_goal = config.get_goal()

    inputs: Dict[str, Any] = {
        "scenario_name":        scenario_name,
        "target_url":           config.get_target_url(),
        "goal":                 resolved_goal,
        "navigation_steps":     resolved_goal,   # kept for script-generator compat
        "vision_nav_steps":     [],
        "page_metadata":        config.get_page_metadata(),
        "output_script_path":   config.get_output_script_path(),
        "env_vars":             config.get_env_vars_mapping(),
        "constants":            config.get_constants_mapping(),
        "automation_framework": effective_framework,
        "screenshots_dir":      config.get_screenshots_dir(),
        "inputs_instance":      config,
        "dom_structure_text":   None,
        "element_details":      [],
        "scenario_config":      config,
        # Script-only notes: instructions for the code generator that were intentionally
        # withheld from the vision walk (e.g. "actually click Download and upload to S3")
        "script_notes":         config.get_script_notes(),
    }

    if fetch_dom:
        print(f"\n  [loader] Running autonomous vision walk ...")
        try:
            element_details = run_autonomous_vision_walk(
                start_url=config.get_target_url(),
                goal=resolved_goal,
                screenshots_dir=config.get_screenshots_dir(),
                site_hints=config.get_all_vision_walk_hints(),
                edge_cases=config.get_edge_cases(),
                credential_resolver=config.get_credential_resolver(),
                credentials=config.get_credential_tokens_with_values(),
                max_steps=config.get_max_steps(),
                walk_pattern_cap=config.get_walk_pattern_cap(),
                mfa_config=config.get_mfa_config(),
            )
            inputs["element_details"]    = element_details
            inputs["dom_structure_text"] = format_autonomous_walk_for_agent(element_details)

            completed = any(
                e.get("task_complete") or e.get("action_type") == "done"
                for e in element_details
            )
            print(f"  [loader] Walk complete. {len(element_details)} steps. "
                  f"Task complete: {completed}")
        except Exception as e:
            print(f"  [loader] WARNING: Vision walk failed: {e}")
            import traceback
            traceback.print_exc()

    return inputs


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _has_json_config(scenario_name: str) -> bool:
    """Returns True if the scenario has a registered, existing JSON config."""
    if scenario_name not in SCENARIO_REGISTRY:
        return False
    return os.path.exists(_config_abs_path(scenario_name))


def _config_abs_path(scenario_name: str) -> str:
    return os.path.join(_PROJECT_ROOT, SCENARIO_REGISTRY[scenario_name])


def _validate_scenario_name(scenario_name: str):
    if scenario_name not in SCENARIO_REGISTRY:
        raise ValueError(
            f"Unknown scenario: '{scenario_name}'. "
            f"Available: {', '.join(list_scenarios())}"
        )
    abs_path = _config_abs_path(scenario_name)
    if not os.path.exists(abs_path):
        raise FileNotFoundError(
            f"Config file not found for scenario '{scenario_name}': {abs_path}"
        )


def _resolve_framework(override: Optional[str], default: str) -> str:
    """Normalises framework name and applies override."""
    framework = override or default or "novaact_act"
    aliases = {
        "novaact":    "novaact_act",
        "act":        "novaact_act",
        "playwright": "novaact_playwright",
    }
    return aliases.get(framework.lower(), framework.lower())


def get_scenario_from_env(default: str = "ais_download") -> str:
    """Gets the scenario name from AGENT_SCENARIO env var, or returns default."""
    return os.getenv("AGENT_SCENARIO", default)


if __name__ == "__main__":
    print("Available scenarios:")
    for name in list_scenarios():
        print(f"  {name}")
    print("\nTo run a scenario:")
    print("  python generate.py ais_download")
