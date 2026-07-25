"""
Agent Inputs - JSON Scenario Config
=====================================
Defines ScenarioConfig, the single way to configure a scenario.

Load from a JSON file in configs/:
    config = ScenarioConfig.from_json("configs/ais_download.json")

To create a new scenario:
    1. Copy configs/TEMPLATE.json -> configs/your_scenario.json
    2. Fill in all fields
    3. Add one entry to SCENARIO_REGISTRY in utils/scenario_loader.py
    4. Run: python generate.py your_scenario
"""

import os
import json
import re
from typing import Dict, List, Any, Optional

# ---------------------------------------------------------------------------
# Infrastructure env vars shared by every scenario.
# These are automatically included in every ScenarioConfig's env_vars mapping
# so individual JSON configs only need to list their scenario-specific vars.
# ---------------------------------------------------------------------------
BASE_ENV_VARS: Dict[str, str] = {
    "NOVA_ACT_API_KEY":   "NovaAct API key",
    "NOVA_ACCESS_KEY":    "AWS access key (for S3)",
    "NOVA_SECRET_KEY":    "AWS secret key (for S3)",
    "AWS_DEFAULT_REGION": "AWS region",
}


# ---------------------------------------------------------------------------
# Scenario Config
# ---------------------------------------------------------------------------

class ScenarioConfig:
    """
    Loads a scenario from a JSON config file in configs/.

    JSON fields:
      scenario_id          : str   - unique identifier
      name                 : str   - human-readable name
      description          : str   - one-sentence description
      target_url_env       : str   - env var name for URL (optional)
      target_url_default   : str   - default URL
      goal_template        : str   - goal with {TOKEN} placeholders
      credential_tokens    : dict  - TOKEN_NAME -> description
      site_hints           : list  - hints sent to BOTH the vision walk AND the script
                                     generator (general page quirks, popups, etc.)
      vision_hints         : list  - hints sent ONLY to the vision walk.
                                     Use for walk-time shortcuts, e.g. "don't click
                                     the Download button to save time - just inspect it".
                                     These are intentionally hidden from the script
                                     generator so they don't affect the generated code.
      script_notes         : list  - instructions sent ONLY to the script generator.
                                     Use to describe what the final script must do
                                     differently from what the vision walk did, e.g.
                                     "the script MUST click Download Package and upload
                                     the result to S3". These override/supplement the
                                     element details captured during the walk.
      env_vars             : dict  - ENV_VAR -> label (for generated script docs)
      constants            : dict  - constant_name -> "env:VAR:default" or plain value
      output_script_path   : str   - where to write the generated script
      screenshots_dir      : str   - where to save screenshots
      max_steps            : int   - safety limit for autonomous walk (default 35)
      framework            : str   - "novaact_act" | "novaact_playwright"
      code_generation_task : str   - extra instructions for code generator
      edge_cases           : dict  - optional edge case code templates
      mfa                  : dict  - optional MFA config; shape:
                                     { "site_tag": "...",
                                       "fetch_query":  "...",   (optional)
                                       "delete_query": "..." }  (optional)
    """

    def __init__(self, data: dict, config_path: str = ""):
        self._data = data
        self._config_path = config_path
        self._validate()

    @classmethod
    def from_json(cls, config_path: str) -> "ScenarioConfig":
        """Load a ScenarioConfig from a JSON file."""
        abs_path = os.path.abspath(config_path)
        if not os.path.exists(abs_path):
            raise FileNotFoundError(
                f"Scenario config not found: {abs_path}"
            )
        with open(abs_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(data, config_path=abs_path)

    def _validate(self):
        required = ["scenario_id", "goal_template", "target_url_default"]
        for field in required:
            if field not in self._data:
                raise ValueError(
                    f"Scenario config missing required field: '{field}'"
                )

    # ------------------------------------------------------------------
    # Core accessors
    # ------------------------------------------------------------------

    @property
    def scenario_id(self) -> str:
        return self._data["scenario_id"]

    @property
    def name(self) -> str:
        return self._data.get("name", self.scenario_id)

    def get_target_url(self) -> str:
        """Resolves target URL from env var or default."""
        env_var = self._data.get("target_url_env", "")
        if env_var:
            url = os.getenv(env_var, self._data["target_url_default"])
        else:
            url = self._data["target_url_default"]
        return url

    def get_goal(self) -> str:
        """
        Resolves the goal_template by substituting {TOKEN} placeholders
        with actual env var values. Credentials are embedded as their
        real values so the autonomous agent can perform login actions.
        """
        template = self._data.get("goal_template", "")
        return self._resolve_template(template)

    def get_goal_with_tokens(self) -> str:
        """
        Returns the goal_template with tokens replaced by masked values
        for display/logging purposes.
        """
        template = self._data.get("goal_template", "")
        result = self._resolve_url_in_template(template)
        # Keep credential tokens visible as token names (not values) for logging
        return result

    def get_credential_tokens(self) -> Dict[str, str]:
        """Returns credential token name -> description mapping."""
        return self._data.get("credential_tokens", {})

    def get_dynamic_vars(self) -> Dict[str, Dict[str, str]]:
        """
        Returns all non-infrastructure env_vars defined in the config as a dict
        keyed by variable name, with their description and resolved runtime value.

        Used by the prompt generator so the LLM knows:
          • Which values in the vision walk are dynamic (change per run).
          • What {{placeholder}} name to embed in act[] steps.
          • What the actual value was during the walk (for context).
          • Whether the field is optional (may be absent at runtime).

        A variable is treated as OPTIONAL when ANY of the following are true:
          1. Its config default value is an empty string "".
          2. Its description contains one of: "optional", "if provided",
             "if present", "may or may not", "leave empty".
          3. The spec array has a third element that is the string "optional".

        Optional variables tell the prompt generator to emit conditional keys
        (act_<field>, act_search_with_<field>, act_search_without_<field>)
        so the production system can handle both the with- and without-value cases.

        Example return value for quantuvis:
            {
                "PROGRAM_FILTER":   {"description": "...", "value": "MNH",       "placeholder": "{{PROGRAM_FILTER}}",  "is_optional": False},
                "CALENDAR_PERIOD":  {"description": "...", "value": "Last Year",  "placeholder": "{{CALENDAR_PERIOD}}",  "is_optional": False},
                "CALENDAR_QUARTER": {"description": "...", "value": "Q4",         "placeholder": "{{CALENDAR_QUARTER}}", "is_optional": False},
            }

        Excludes infrastructure vars (NOVA_ACT_API_KEY, NOVA_ACCESS_KEY, etc.)
        and credential tokens — those are handled separately.
        """
        _OPTIONAL_KEYWORDS = ("optional", "if provided", "if present",
                               "may or may not", "leave empty")

        raw = self._data.get("env_vars", {})
        cred_keys = set(self.get_credential_tokens().keys())
        infra_keys = set(BASE_ENV_VARS.keys())

        result: Dict[str, Dict] = {}
        for var_name, spec in raw.items():
            if var_name.startswith("_"):
                continue
            if var_name in cred_keys or var_name in infra_keys:
                continue

            if isinstance(spec, list):
                description = spec[0]
                default_val = spec[1] if len(spec) >= 2 else ""
                # Explicit third-element flag
                explicit_optional = (len(spec) >= 3 and str(spec[2]).lower() == "optional")
            else:
                description = str(spec)
                default_val = ""
                explicit_optional = False

            # Resolve the actual runtime value (env var → config default → empty)
            resolved = os.getenv(var_name, default_val)

            # Determine optionality
            desc_lower = description.lower()
            is_optional = (
                explicit_optional
                or default_val == ""
                or any(kw in desc_lower for kw in _OPTIONAL_KEYWORDS)
            )

            result[var_name] = {
                "description":  description,
                "value":        resolved,
                "placeholder":  "{{" + var_name + "}}",
                "is_optional":  is_optional,
            }

        return result

    def get_site_hints(self) -> List[str]:
        """
        Returns hints that are sent to BOTH the vision walk and the script generator.
        Use for general page quirks (unexpected popups, known UI oddities, etc.)
        that both the walk agent and the generated script need to be aware of.
        """
        return self._data.get("site_hints", [])

    def get_vision_hints(self) -> List[str]:
        """
        Returns hints that are sent EXCLUSIVELY to the vision walk agent.
        These are intentionally hidden from the script generator.

        Use for walk-time shortcuts or constraints that only apply during the
        exploration phase, e.g.:
          - "Do not click the Download Package button - just inspect its DOM details
            and move on to logout. Clicking triggers a multi-minute download."

        The script generator never sees these, so it can independently decide how
        to handle the same elements in the generated script (e.g. actually download).
        """
        return self._data.get("vision_hints", [])

    def get_all_vision_walk_hints(self) -> List[str]:
        """
        Returns the combined hints to send to the vision walk:
        site_hints (universal) + vision_hints (walk-only).
        """
        return self.get_site_hints() + self.get_vision_hints()

    def get_script_notes(self) -> List[str]:
        """
        Returns notes that are sent EXCLUSIVELY to the script generator.
        These are intentionally hidden from the vision walk.

        Use to describe what the final generated script must do, especially when
        it differs from what the vision walk did for efficiency reasons, e.g.:
          - "The generated script MUST click the Download Package button and wait
            for the browser download to complete, then upload the file to S3."

        The vision walk never sees these, so the walk can still skip slow steps
        while the generated script faithfully implements the full workflow.
        """
        return self._data.get("script_notes", [])

    def get_env_vars_mapping(self) -> Dict[str, str]:
        """
        Returns env var -> label mapping for generated script documentation.

        Always starts with BASE_ENV_VARS (shared infra credentials) then merges
        the scenario-specific vars on top. Scenario values override base if the
        same key appears in both (rare, but possible).

        Handles both formats:
          "ENV_VAR": "label"              -> returns label as-is
          "ENV_VAR": ["label", "default"] -> returns label only (default used in constants)
        """
        result = dict(BASE_ENV_VARS)  # start with shared infra vars
        raw = self._data.get("env_vars", {})
        for var_name, spec in raw.items():
            if var_name.startswith("_"):
                continue  # skip comment keys
            if isinstance(spec, list):
                result[var_name] = spec[0]  # first element is the label
            else:
                result[var_name] = str(spec)
        return result

    def get_constants_mapping(self) -> Dict[str, str]:
        """
        Returns script constants derived from env_vars entries that have defaults.

        An env_vars entry of the form:
            "ENV_VAR": ["label", "default_value"]
        produces the Python constant:
            ENV_VAR = os.getenv("ENV_VAR", r"default_value")

        Simple string entries ("ENV_VAR": "label") produce no constant.

        This replaces the old separate 'constants' section - there is no more
        duplication between env_vars and constants.
        """
        raw = self._data.get("env_vars", {})
        resolved = {}
        for var_name, spec in raw.items():
            if var_name.startswith("_"):
                continue  # skip comment keys
            if isinstance(spec, list) and len(spec) >= 2:
                # ["label", "default"] -> embedded constant with raw-string default
                # Use r"..." so Windows paths (backslashes) and URLs are safe
                default = spec[1]
                resolved[var_name] = f'os.getenv("{var_name}", r"{default}")'
        return resolved

    def get_output_script_path(self) -> str:
        return self._data.get("output_script_path", "generated_scripts/output.py")

    def get_screenshots_dir(self) -> str:
        return self._data.get("screenshots_dir", "screenshots")

    def get_max_steps(self) -> int:
        """
        Returns the maximum number of autonomous walk steps before stopping.
        Optional in JSON config - defaults to 35 if not specified.
        """
        return int(self._data.get("max_steps", 35))

    def get_loop_pattern(self) -> Optional[Dict[str, Any]]:
        """
        Returns the loop_pattern config when the scenario has a repeating
        per-item workflow (e.g. select row → download × N, for every row in
        a list).

        Accepts two JSON shapes — use whichever is convenient:

        Simple string (description only, default 2 walk iterations):
            "loop_pattern": "invoice selection and downloading electronic and PDF"

        Object (description + custom iteration count):
            "loop_pattern": {
                "description":        "invoice selection and downloading electronic and PDF",
                "walk_sample_iterations": 2
            }

        Fields:
            description           : A short, high-level description of what
                                    repeats per item — does not need to list
                                    individual steps.  The model infers full
                                    UI details from the walk screenshots.
            walk_sample_iterations: How many full iterations the vision walk
                                    captures before stopping.  The walk only
                                    needs enough to record all selectors — the
                                    generated prompt handles the full runtime
                                    loop.  Default: 2.  Setting to 1 is valid
                                    when the site consistently has exactly one
                                    item and you still want loop-style output.

        Returns None when loop_pattern is not configured.
        """
        raw = self._data.get("loop_pattern")
        if not raw:
            return None

        # Normalise: string → {"description": ..., "walk_sample_iterations": 2}
        if isinstance(raw, str):
            return {"description": raw.strip(), "walk_sample_iterations": 2}

        if isinstance(raw, dict):
            raw.setdefault("walk_sample_iterations", 2)
            return raw

        return None

    def get_walk_pattern_cap(self) -> int:
        """
        Returns the walk iteration cap derived from loop_pattern.walk_sample_iterations.
        Returns 0 when loop_pattern is not configured (cap disabled).
        """
        lp = self.get_loop_pattern()
        if lp:
            return int(lp.get("walk_sample_iterations", 2))
        return 0

    def get_mfa_config(self) -> Optional[Dict[str, Any]]:
        """
        Returns the MFA config block when the scenario requires multi-factor
        authentication after the initial credential login.

        JSON shape (minimal — only site_tag required):
            "mfa": {
                "site_tag": "conduent_nd"
            }

        JSON shape (full — override queries when the API structure differs):
            "mfa": {
                "site_tag":     "conduent_nd",
                "fetch_query":  "query MyQuery { getLatestAccessCode(...) { accessCode } }",
                "delete_query": "mutation MyMutation { deleteLatestAccessCode(...) }"
            }

        Fields
        ------
        site_tag     : [required] Identifier used by the MFA system.  Passed to
                       fetch_mfa_code() / delete_mfa_code() in mfa_utils.py.
        fetch_query  : [optional] Custom GraphQL query to retrieve the code.
                       Defaults to the standard getLatestAccessCode template.
        delete_query : [optional] Custom GraphQL mutation to clear the code
                       after use.  Defaults to deleteLatestAccessCode template.

        What is static vs dynamic
        -------------------------
        The API URL is a constant in utils/mfa_utils.py (same for all scenarios).
        Only site_tag is truly per-scenario; the query strings are optional
        overrides for edge cases where the query shape differs from the default.

        Returns None when MFA is not configured for this scenario.
        """
        mfa = self._data.get("mfa")
        if not mfa or not isinstance(mfa, dict):
            return None
        if not mfa.get("site_tag"):
            raise ValueError(
                f"Scenario '{self.scenario_id}': 'mfa' block is present but "
                "missing required field 'site_tag'."
            )
        return mfa

    def get_framework(self) -> str:
        """Returns 'novaact_act' or 'novaact_playwright'."""
        fw = self._data.get("framework", "novaact_act")
        # Normalize legacy names
        if fw in ("novaact", "act"):
            return "novaact_act"
        if fw in ("playwright",):
            return "novaact_playwright"
        return fw

    def get_code_generation_task(self) -> str:
        """Returns the task description for the code generator."""
        task = self._data.get("code_generation_task", "")
        if not task:
            task = self._data.get("goal_template", "")
        return self._resolve_template(task)

    def get_page_metadata(self) -> Dict[str, Any]:
        """Returns metadata dict compatible with the code generator."""
        return {
            "site_name":      self.name,
            "login_url":      self.get_target_url(),
            "automation_approach": f"Autonomous NovaAct ({self.get_framework()})",
            "scenario_id":    self.scenario_id,
            # Only site_hints (universal) go to the script generator, NOT vision_hints
            "site_hints":     self.get_site_hints(),
            "notes":          self.get_site_hints(),
            "credential_tokens": list(self.get_credential_tokens().keys()),
        }

    def get_edge_cases(self) -> List[str]:
        """
        Returns edge cases as a plain list of natural language strings.

        Accepts two formats from the JSON config:

        NEW (recommended) - plain list of strings:
            "edge_cases": [
                "After login a dual login dialog may appear - click Login Here to dismiss it",
                "A cookie banner may appear - click Accept All if visible"
            ]

        LEGACY - dict of structured objects (still supported for backward compat):
            "edge_cases": { "dual_login": { "name": ..., "code_template": ... } }

        Both formats are normalised to a plain list of strings here.
        """
        raw = self._data.get("edge_cases", [])

        # New format: already a list of strings
        if isinstance(raw, list):
            return [str(item) for item in raw if str(item).strip()]

        # Legacy format: dict with structured objects - extract descriptions
        if isinstance(raw, dict):
            items = []
            for ec_id, ec_data in raw.items():
                if isinstance(ec_data, dict):
                    # Build a natural language description from the structured fields
                    parts = []
                    if ec_data.get("name"):
                        parts.append(ec_data["name"])
                    if ec_data.get("description"):
                        parts.append(ec_data["description"])
                    if ec_data.get("handling"):
                        parts.append(f"Handle by: {ec_data['handling']}")
                    items.append(" - ".join(parts) if parts else ec_id)
                else:
                    items.append(str(ec_data))
            return items

        return []

    def get_edge_case_templates(self) -> Dict[str, Any]:
        """
        Returns edge cases in the legacy structured format expected by
        bedrock_agent_script_generator for backward compatibility with
        legacy Python scenarios.

        For JSON-based scenarios the edge cases are plain strings and
        are injected directly into the prompt via get_edge_cases().
        This method returns an empty dict for JSON-based scenarios
        to avoid the old code_template injection path.
        """
        raw = self._data.get("edge_cases", [])

        # New format is a plain list - handled directly in build_user_prompt,
        # not via the legacy template system
        if isinstance(raw, list):
            return {}

        # Legacy dict format - keep the old structured path working
        result = {}
        for ec_id, ec_data in raw.items():
            if isinstance(ec_data, dict) and not ec_data.get("required", True) is False:
                result[ec_id] = {
                    "name":               ec_data.get("name", ec_id),
                    "description":        ec_data.get("description", ""),
                    "detection_strategy": ec_data.get("detection", ""),
                    "handling_strategy":  ec_data.get("handling", ""),
                    "inject_after_step":  None,
                    "required":           ec_data.get("required", True),
                    "code_template_novaact":    ec_data.get("code_template", ""),
                    "code_template_playwright": ec_data.get("code_template", ""),
                }
        return result

    def get_credential_resolver(self):
        """
        Returns a callable that resolves a credential token to its real value.
        Used by the autonomous walk to substitute {TOKEN} in type actions.
        """
        tokens = list(self.get_credential_tokens().keys())

        def resolve(token_name: str) -> Optional[str]:
            if token_name in tokens:
                val = os.getenv(token_name)
                if val is None:
                    print(f"  [config] WARNING: env var '{token_name}' not set")
                return val
            return None

        return resolve

    def get_credential_tokens_with_values(self) -> Dict[str, dict]:
        """
        Returns a dict of credential token info for the autonomous agent's context.

        Format:
            {
                "QUANTUVIS_USERNAME": {
                    "description": "Quantuvis login username/email",
                    "preview":     "user@e..."   # first 6 chars only, never full password
                },
                "QUANTUVIS_PASSWORD": {
                    "description": "Quantuvis login password",
                    "preview":     ""            # passwords are never previewed
                }
            }

        The agent uses this to intelligently match credential tokens to form fields
        without the goal template needing to explicitly reference each token.
        Passwords are never revealed - only a short prefix of non-password tokens.
        """
        token_descriptions = self.get_credential_tokens()  # {TOKEN: description}
        result = {}

        # Keywords that indicate a token holds a password/secret (never previewed)
        _secret_keywords = ("password", "secret", "pin", "token", "key", "otp", "auth")

        for token, description in token_descriptions.items():
            is_secret = any(kw in token.lower() or kw in description.lower()
                            for kw in _secret_keywords)
            val = os.getenv(token, "")
            preview = "" if is_secret or not val else val[:6] + "..."
            result[token] = {
                "description": description,
                "preview":     preview,
            }

        return result

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _resolve_template(self, template: str) -> str:
        """
        Resolves a template string by substituting {TOKEN} with real env var values.
        Falls back to the default value from env_vars array entries if the env var is unset.
        """
        result = self._resolve_url_in_template(template)

        def replace_token(m):
            token = m.group(1)
            # 1. Try real env var value first
            val = os.getenv(token)
            if val is not None:
                return val
            # 2. Fall back to default from env_vars array entry
            spec = self._data.get("env_vars", {}).get(token)
            if isinstance(spec, list) and len(spec) >= 2:
                return spec[1]
            return m.group(0)  # Leave unreplaced if no default found

        result = re.sub(r"\{([A-Z0-9_]+)\}", replace_token, result)
        return result

    def _resolve_url_in_template(self, template: str) -> str:
        """Resolves {LOGIN_URL} and {TARGET_URL} in template."""
        url = self.get_target_url()
        result = template.replace("{LOGIN_URL}", url)
        result = result.replace("{TARGET_URL}", url)
        return result

    def __repr__(self) -> str:
        return f"ScenarioConfig(id={self.scenario_id!r}, name={self.name!r})"
