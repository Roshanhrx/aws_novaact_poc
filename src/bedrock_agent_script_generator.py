"""
Bedrock Agent Script Generator
================================
Uses Amazon Bedrock (Claude claude-sonnet-4-6) to generate automation scripts
based on scenario-specific inputs.

This is a GENERIC module that works with any scenario by loading scenario-specific
configurations through the scenario_loader.

The generated script can use either:
  - NovaAct + explicit Playwright commands (playwright framework)
  - NovaAct act() method for natural language automation (novaact framework)

Vision-based approach
---------------------
The script generator works with element details collected during a live browser
vision walk. The vision walk:
  1. Opens the real browser via NovaAct.
  2. For each navigation step, takes a screenshot and asks Bedrock (vision) which
     pixel coordinate to click.
  3. After each successful click, records the DOM element found at that coordinate.
  4. Passes the collected element details to the final code-generation prompt.

This means the script generator only needs the element details - no manual
selector research required.
"""

import os
import sys
import json
import base64
import glob
import boto3
from dotenv import load_dotenv

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.scenario_loader import load_scenario, get_scenario_from_env

load_dotenv()

# ---------------------------------------------------------------------------
# AWS / Bedrock config (reads from .env)
# ---------------------------------------------------------------------------
AWS_ACCESS_KEY_ID     = os.getenv("NOVA_ACCESS_KEY")
AWS_SECRET_ACCESS_KEY = os.getenv("NOVA_SECRET_KEY")
AWS_REGION            = os.getenv("AWS_DEFAULT_REGION", "us-east-1")
MODEL_ID              = os.getenv("BEDROCK_MODEL_ID", "us.anthropic.claude-sonnet-4-6")


def build_system_prompt(automation_framework: str = "novaact_playwright") -> str:
    """
    Builds the system prompt based on the automation framework being used.
    
    Parameters
    ----------
    automation_framework : str
        "novaact_playwright" - Use explicit Playwright commands
        "novaact_act" - Use NovaAct's act() method with natural language
    """
    
    if automation_framework == "novaact_act":
        return """You are an expert Python automation engineer specializing in browser automation.
Your task is to generate a complete, runnable Python script that uses:
  1. Amazon Nova Act (nova_act library) as the session manager
  2. NovaAct's act() method for ALL browser interactions using natural language

CRITICAL RULE - NO PLAYWRIGHT COMMANDS:
You MUST use ONLY nova.act("natural language") for all browser interactions.
DO NOT write any Playwright commands like:
  X nova.page.locator()
  X page.click()
  X page.fill()
  X page.press_sequentially()
  X locator.click()
  X Any Playwright selector or interaction method

PURPOSE OF ELEMENT DETAILS:
The element details from the vision walk are provided to help you write BETTER act() prompts.
Use them to understand:
  - What text appears on buttons/fields
  - What placeholders fields have
  - What labels are near elements
  - The context of where elements appear

Then use this information to write CLEAR, SPECIFIC act() commands.

EXAMPLE - How to Use Element Details:

Element details show:
  Step 1: Input field with placeholder="PAN/ Aadhaar/ Other User ID"
  
WRONG (Using Playwright):
```python
pan_locator = nova.page.locator("#panAdhaarUserId")
pan_locator.click()
pan_locator.press_sequentially(INCOME_TAX_PAN, delay=50)
```

CORRECT (Using act() with context from element details):
```python
nova.act(f"Type {INCOME_TAX_PAN} into the input field with placeholder 'PAN/ Aadhaar/ Other User ID'")
```

ANOTHER EXAMPLE:

Element details show:
  Step 3: Checkbox with id="passwordCheckBox-input", label="Please confirm your secure access message"

WRONG (Using Playwright):
```python
checkbox_locator = nova.page.locator("#passwordCheckBox-input")
checkbox_locator.click()
```

CORRECT (Using act() with context from element details):
```python
nova.act("Check the checkbox labeled 'Please confirm your secure access message'")
```

GOLDEN RULES:
1. EVERY browser interaction MUST use nova.act()
2. NEVER use page.locator(), page.click(), or any Playwright selector methods
3. Use element details to write specific, descriptive act() prompts
4. UI labels are fine to hardcode in act() strings (button names, field labels, column headers).
   BUT runtime VALUES that come from env vars MUST use the Python variable — never the literal string.
5. act() calls should be self-contained and descriptive

DYNAMIC VALUES RULE — CRITICAL:
The vision walk was performed with SPECIFIC runtime values.
These values will be DIFFERENT for other clients or future runs.
EVERY value that comes from an environment variable MUST be referenced via its Python variable.
Steps to follow:
  1. Read the ENVIRONMENT VARIABLES section carefully before writing any act() call.
  2. For each value you saw in the walk,
     check if it matches the resolved value of any env var listed.
  3. If it matches → use the Python variable: f"...'{ FILTER}'..."
  4. If it does not match any env var → it is a fixed UI label, safe to hardcode.
Never write a string literal for something the user configures via .env.

WHAT TO USE ACT() FOR (All Browser Interactions):
* Clicking: nova.act("Click the Submit button")
* Typing: nova.act(f"Type {value} into the email field")
* Selecting: nova.act("Select 'Option A' from the dropdown")
* Checking: nova.act("Check the terms checkbox")

WHAT TO USE PYTHON FOR (Non-Browser Operations):
* Waits: nova.page.wait_for_timeout()
* URL checks: nova.page.url
* Page waits: nova.page.wait_for_load_state()
* File operations: download.save_as(), shutil.move()
* S3 upload: boto3

IMPORTANT: DO NOT include screenshot logic in the generated script. Screenshots are only
needed during the vision walk phase, not during script execution.

NOVAACT INITIALIZATION:
- Use: `with NovaAct(starting_page=url, nova_act_api_key=api_key) as nova:`
- DO NOT add parameters like downloads_dir, headless, etc.
- NovaAct only accepts: starting_page and nova_act_api_key

DOWNLOAD HANDLING:
```python
with nova.page.expect_download(timeout=60000) as download_info:
    nova.act("Click the Download button for PDF")  # <- act() for clicking
download = download_info.value
download.save_as(temp_path)  # <- Python for saving
shutil.move(temp_path, final_path)  # <- Python for moving
```

MULTI-SELECT / SELECT-ALL PATTERN:
When the goal requires selecting ALL items from a list (e.g. all Labeler IDs, all rows,
all checkboxes), use this pattern:
```python
# 1. Try clicking a "Select All" checkbox or button first
nova.act("If there is a 'Select All' checkbox or toggle at the top of the list, click it")
nova.page.wait_for_timeout(1500)

# 2. Verify selection happened - look for count badge or checked state
nova.act("Confirm all items are selected by checking for a selection count or checked checkboxes")
```
NEVER loop over individual items when a "Select All" option likely exists.

STRUCTURE:
- Include all imports: os, sys, io, pathlib, shutil, boto3, dotenv, nova_act
- Add UTF-8 encoding fix at top
- Use environment variables for credentials
- Include proper error handling with try/except
- DO NOT create screenshots directory
- DO NOT take screenshots during execution
- Add main() function with `if __name__ == "__main__"` guard
- Output ONLY the Python code - no markdown, no code fences, no explanation
- CRITICAL: Use ONLY ASCII characters in ALL output. Do NOT use Unicode characters like:
  * Box-drawing: - = (use hyphens/equals instead of box chars)
  * Arrows: -> <- (use ASCII arrows, not Unicode arrows)
  * Checkmarks/crosses: [OK] [FAIL] (not checkmark/X emojis)
  * Ellipsis: ... (three dots, not ellipsis character)
  * Em-dash: - (single hyphen, not em-dash)
  * Bullets: * (asterisk, not bullet character)
  Windows console (cp1252) cannot display Unicode and will crash the script.

REMEMBER: The entire point of this scenario is to use act() for all browser interactions.
If you find yourself writing page.locator() or any Playwright selector code, STOP and
rewrite it as an act() call instead.
"""
    
    else:  # novaact_playwright (default)
        return """You are an expert Python automation engineer specializing in browser automation.
Your task is to generate a complete, runnable Python script that uses:
  1. Amazon Nova Act (nova_act library) as the session manager
  2. Python Playwright (sync API) for all browser interactions - page.*, locator.*, etc.

IMPORTANT: DO NOT include screenshot logic in the generated script. Screenshots are only
needed during development/debugging, not during normal script execution. Focus on efficiently
completing the task without capturing screenshots.

STRICT RULES:
- Use nova_act.NovaAct as a context manager: `with NovaAct(starting_page=url, nova_act_api_key=...) as nova:`
- Use `page = nova.page` to get the Playwright page object.
- NEVER use nova.act() or .act() calls FOR MAIN FLOW. All main automation steps must be explicit Playwright code.
- EXCEPTION: Edge case handlers (dual login, cookie consent, etc.) SHOULD use nova.act() because they
  don't have element details from the vision walk. These edge cases are clearly marked in the templates.
- Use environment variables for credentials - load with python-dotenv.
- Use explicit waits. For page load: use "load" NOT "networkidle" - government
  portals keep persistent connections open and networkidle hangs forever.
    page.wait_for_load_state("load", timeout=30000)
- Wait for elements to be enabled before clicking - Playwright's wait_for() does
  NOT accept 'enabled' as a state. Poll is_enabled() manually:
    locator.wait_for(state="visible")
    for _ in range(50):
        if locator.is_enabled(): break
        page.wait_for_timeout(200)
- Prefer robust selectors in this priority order:
    1. page.get_by_placeholder("...")
    2. page.locator('button:has-text("...")')  or  page.locator('[name="..."]')
    3. page.locator("#id")
    4. page.locator("css selector from element details")
- URL CONFIRMATION: After navigation, always confirm the right page loaded with
  wait_for_url("**/expected-path**", timeout=30000) or wait_for_load_state().
- NEVER use page.wait_for_function() to check window.location.hash or window.location.href
  after a login/navigation event on SPA apps. The JS evaluation context is destroyed during
  navigation and the function will timeout. Instead use:
    page.wait_for_load_state("load", timeout=60000)
    for _ in range(150):
        if "/login" not in page.url: break
        page.wait_for_timeout(200)
- Add try/except with meaningful error messages and a screenshot on failure.
- Save screenshots at key steps using page.screenshot().
- Include a main() function and `if __name__ == "__main__": main()` guard.
- Add a module-level docstring describing what the script does.
- Output ONLY the Python code - no markdown, no code fences, no explanation text.
- CRITICAL: Use ONLY ASCII characters in ALL output. Do NOT use Unicode characters like:
  * Box-drawing: - = (use hyphens/equals instead of box chars)
  * Arrows: -> <- (use ASCII arrows, not Unicode arrows)
  * Checkmarks/crosses: [OK] [FAIL] (not checkmark/X emojis)
  * Ellipsis: ... (three dots, not ellipsis character)
  * Em-dash: - (single hyphen, not em-dash)
  * Bullets: * (asterisk, not bullet character)
  Windows console (cp1252) cannot display Unicode and will crash the script.

TYPING RULE (critical - applies to EVERY text input field without exception):
- ALWAYS use this exact pattern for every input field:
    locator.click()                              # 1. focus
    page.wait_for_timeout(300)                   # 2. let Angular settle
    locator.click(click_count=3)                 # 3. select all pre-filled content
    page.wait_for_timeout(200)                   # 4. brief pause
    locator.press_sequentially(value, delay=60)  # 5. type key by key
    page.wait_for_timeout(800)                   # 6. let validators run after typing
- click(click_count=3) before typing is REQUIRED - Angular forms often have stale/dirty
  state in the field. Without clearing it first, the portal returns
  "Request is not authenticated" because the value includes unexpected characters.
- IMPORTANT: triple_click() does NOT exist in Playwright Python API. Always use
  click(click_count=3) instead. Never write triple_click().
- NEVER use locator.fill() for any user-visible input field.
- Reason: fill() sets value programmatically (equivalent to paste), bypassing JavaScript
  keydown/keyup/input/change events. Many sites - especially Angular/React portals - use
  these events to enable buttons, validate input, or detect bot behaviour. press_sequentially()
  fires every keystroke event exactly as a real user would.

ANGULAR PASSWORD PAGE RULE (critical - prevents "Request is not authenticated"):
- The password page is an Angular reactive form. It has THREE conditions that must ALL be
  true before the Continue button becomes enabled and can be submitted without error:
    1. The "Secure Access Message" checkbox is ticked
    2. The password field has been typed into (not filled/pasted)
    3. Angular's form validators have finished running after the last keystroke
- The ONLY safe sequence is:
    a) wait_for_url("**/login/password**") + wait for "Secure Access Message" label visible
    b) wait_for_timeout(2000) - Angular form binding settle time
    c) tick checkbox -> wait_for_timeout(1500)
    d) type password with the 6-step pattern above (including the final 800ms wait)
    e) poll Continue button is_enabled() with up to 60 x 200 ms before clicking
- NEVER click Continue before is_enabled() returns True - the form will submit in an
  invalid state and the portal returns "Request is not authenticated".

TILE / CARD SELECTION RULE:
- When a page contains multiple sibling tiles or cards (e.g. a TIS tile and an AIS tile),
  NEVER use has_text="Annual Information Statement" alone - the page heading may also match.
- Always disambiguate using BOTH a positive match AND a negative exclusion, or use the
  BEST_SELECTOR from the element details which was captured by clicking the exact element.

MODAL DOWNLOAD ROW RULE:
- When a modal contains multiple rows that each have a "Download" button, NEVER use
  locator("button").filter(has_text="Download") without a position qualifier.
- ALWAYS use Playwright's .nth(N) method on the locator chain to pick by index:
    modal.locator("button").filter(has_text="Download").nth(0)   # first row
- Always wrap the click in expect_download() BEFORE clicking, not after.

SELECTOR SOURCE:
- Use selectors from the ELEMENT DETAILS section. These were captured by a live
  vision-based browser session that actually clicked each element - they are ground truth.
  IMPORTANT: The element details were queried BEFORE each click, so they describe the
  element that was about to be clicked, not whatever appeared at that coordinate after
  a possible page navigation. Trust them as the authoritative source for selectors.
- Prefer PLAYWRIGHT_CALL over BEST_SELECTOR when both are available.
- When using BEST_SELECTOR (especially a long nth-child path), prefer #id or [name=...]
  selectors first, then class+role selectors, then the full nth-child path.
- ALWAYS append .first to any locator("#id") call - Angular portals frequently
  render the same id on multiple component instances. The element details section
  will flag ambiguous selectors with [AMBIGUOUS: N matches - use .first]; strip
  that annotation and append .first when using those selectors in code.

STRICT MODE VIOLATION RULE (critical - prevents "resolved to N elements" errors):
- Playwright's strict mode means every locator must resolve to EXACTLY ONE element.
  If a locator can match more than one element the call throws a strict mode violation.
- Common causes:
    * button:has-text("Continue") - there may be a main Continue button PLUS a
      notification-popup Continue button both visible on the page at the same time.
    * locator("#mat-dialog button:nth-of-type(1)") - CSS pseudo-classes like nth-of-type
      are NOT valid in Playwright locators; they resolve to all matching elements.
    * Angular portals routinely stamp the same id on multiple dynamically-rendered
      component instances, so locator("#someId") can match 2+ elements.
- AMBIGUOUS SELECTOR FLAG: The element details below were verified live against the
  page. If a BEST_SELECTOR line contains "[AMBIGUOUS: N matches - use .first]" it
  means the selector matched N elements. You MUST strip the flag text and append
  .first to make it unique:
      # BEST_SELECTOR: #dropdownMenuButton  [AMBIGUOUS: 2 matches - use .first]
      # Correct usage:
      page.locator("#dropdownMenuButton").first
- ALWAYS write one of these safe patterns when there is any doubt:
    * Append .first to any id-based locator (safe even when unique):
        page.locator("#someId").first
    * Combine a CSS class/attribute selector with has-text:
        page.locator("button.large-button-primary").filter(has_text="Continue")
    * Use the BEST_SELECTOR from element details (strip [AMBIGUOUS...] flag if present)
    * Use get_by_role with an exact name:
        page.get_by_role("button", name="Continue", exact=True).first
    * Use .nth(N) only when there is a genuine ordered list (e.g. download rows)
- GOLDEN RULE: whenever you use an id-based locator (locator("#something")), always
  append .first as a safety measure - it is a no-op when the id is unique and
  prevents strict mode violations when it is not.
"""


def _load_screenshots_from_folder(folder: str) -> list:
    """
    Loads all PNG/JPG images from the specified folder and returns them as
    a list of base64-encoded image content blocks for the Bedrock Messages API.
    Images are sorted by filename so they appear in a predictable order.
    """
    image_blocks = []
    patterns = [
        os.path.join(folder, "*.png"),
        os.path.join(folder, "*.jpg"),
        os.path.join(folder, "*.jpeg"),
    ]
    image_paths = []
    for pattern in patterns:
        image_paths.extend(glob.glob(pattern))
    image_paths = sorted(image_paths)

    for path in image_paths:
        ext = os.path.splitext(path)[1].lower()
        media_type = "image/jpeg" if ext in (".jpg", ".jpeg") else "image/png"
        try:
            with open(path, "rb") as f:
                data = base64.b64encode(f.read()).decode("utf-8")
            filename = os.path.basename(path)
            image_blocks.append({
                "type": "text",
                "text": f"[Screenshot: {filename}]",
            })
            image_blocks.append({
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": media_type,
                    "data": data,
                },
            })
        except Exception as e:
            print(f"  [screenshots] WARNING: Could not load {path}: {e}")

    if image_blocks:
        print(f"  [screenshots] Loaded {len(image_paths)} image(s) from '{folder}/'.")
    else:
        print(f"  [screenshots] No images found in '{folder}/' - sending text-only prompt.")

    return image_blocks


def build_user_prompt(inputs: dict) -> list:
    """
    Builds the user message content list for the Bedrock Messages API.

    Supports both:
    - Autonomous walk results (inputs["goal"] present) - new path
    - Legacy step-based results (inputs["navigation_steps"] present) - old path

    Screenshots captured during the walk are always attached as vision inputs.
    """
    env_vars  = inputs.get("env_vars", {})
    constants = inputs.get("constants", {})
    automation_framework = inputs.get("automation_framework", "novaact_act")

    # Show each env var with its resolved runtime value so Claude can recognise
    # "Last Year" / "MNH" / "Q4" in the walk and map them back to the variable.
    # env_vars dict is {VAR_NAME: description_label}. Credentials are masked.
    _CRED_KEYWORDS = ("password", "secret", "key", "token", "api_key", "pat")
    def _env_line(var_name: str, description: str) -> str:
        is_cred = any(kw in var_name.lower() for kw in _CRED_KEYWORDS)
        runtime_val = os.getenv(var_name, "")
        if is_cred or not runtime_val:
            return f"  {var_name:<28}  {description}"
        return f"  {var_name:<28}  {description}  [runtime value: '{runtime_val}']"

    env_block = "\n".join(
        _env_line(var_name, description) for var_name, description in env_vars.items()
    ) if env_vars else "  (see navigation steps for credential env var names)"

    const_block = "\n".join(
        f"  {name} = {expr}" for name, expr in constants.items()
    ) if constants else ""

    element_details_text = inputs.get("dom_structure_text") or (
        "Element details not available - use role/placeholder-based selectors from the screenshots."
    )

    # Prefer goal (autonomous path) over navigation_steps (legacy path)
    goal_text = inputs.get("goal") or inputs.get("navigation_steps", "")
    scenario_name = inputs.get("scenario_name", "automation")

    # Build edge case section
    # Supports two paths:
    #   New path: get_edge_cases() returns plain list of natural language strings
    #   Legacy path: get_edge_case_templates() returns structured dict with code_template
    edge_case_templates_text = ""
    inputs_instance = inputs.get("inputs_instance")

    # Build script-specific notes section (instructions that override the vision walk behavior)
    script_notes_text = ""
    script_notes = inputs.get("script_notes", [])
    if not script_notes and inputs_instance and hasattr(inputs_instance, "get_script_notes"):
        script_notes = inputs_instance.get_script_notes()
    if script_notes:
        script_notes_text = (
            "\n\n=== SCRIPT-SPECIFIC NOTES - HIGHEST PRIORITY - READ BEFORE ELEMENT DETAILS ===\n"
            "The following instructions describe what the GENERATED SCRIPT must do.\n"
            "They may differ from what the vision walk did (the walk sometimes skips or\n"
            "shortcuts steps to save time). The generated script must follow THESE notes,\n"
            "not blindly mirror the vision walk actions.\n\n"
        )
        for i, note in enumerate(script_notes, 1):
            script_notes_text += f"  {i}. {note}\n"
        script_notes_text += (
            "\nIf a note says to perform an action (e.g. click a button, download a file)\n"
            "that was only 'inspected' or skipped during the vision walk, the generated\n"
            "script MUST include code to actually perform that action.\n"
            "=== END OF SCRIPT-SPECIFIC NOTES ===\n"
        )

    if inputs_instance and hasattr(inputs_instance, "get_edge_cases"):
        edge_cases_list = inputs_instance.get_edge_cases()
        if edge_cases_list:
            edge_case_templates_text = "\n\n=== CONDITIONAL EDGE CASES - MUST HANDLE IN GENERATED SCRIPT ===\n"
            edge_case_templates_text += "The following situations may not occur every time but the generated script\n"
            edge_case_templates_text += "MUST include conditional handling for each one using nova.act().\n"
            edge_case_templates_text += "Use try/except blocks and nova.act() with conditional instructions.\n\n"
            for i, ec_text in enumerate(edge_cases_list, 1):
                edge_case_templates_text += f"  {i}. {ec_text}\n"
            edge_case_templates_text += "\nFor each edge case above, add a try/except block at the appropriate\n"
            edge_case_templates_text += "point in the script that uses nova.act() with a conditional instruction,\n"
            edge_case_templates_text += "e.g.: nova.act(\"If [condition] is visible, [action]. If not, do nothing.\")\n"

    # Legacy path: structured templates with explicit code (for Python-class scenarios)
    if inputs_instance and hasattr(inputs_instance, "get_edge_case_templates"):
        edge_templates = inputs_instance.get_edge_case_templates()
        if edge_templates:
            edge_case_templates_text += "\n\n=== LEGACY EDGE CASE CODE TEMPLATES ===\n"
            template_key = "code_template_novaact"
            for edge_id, template in edge_templates.items():
                if not template.get("required", True):
                    continue
                edge_case_templates_text += f"\n{'-'*60}\n"
                edge_case_templates_text += f"EDGE CASE: {template['name']}\n"
                edge_case_templates_text += f"Description: {template['description']}\n"
                edge_case_templates_text += f"Detection: {template['detection_strategy']}\n"
                edge_case_templates_text += f"Handling: {template['handling_strategy']}\n"
                edge_case_templates_text += f"\nCode to include:\n"
                edge_case_templates_text += template.get(template_key, "# No template available\n")
                edge_case_templates_text += "\n"
            
            edge_case_templates_text += f"\n{'='*70}\n"
            edge_case_templates_text += "IMPORTANT: These edge case handlers MUST be included in the generated\n"
            edge_case_templates_text += "script at the specified injection points, even though they may not have\n"
            edge_case_templates_text += "appeared during the vision walk. They ensure the script handles real-world\n"
            edge_case_templates_text += "scenarios that occur in production but may not have been encountered during\n"
    # Determine whether we have autonomous walk results or legacy step results
    is_autonomous = bool(inputs.get("goal"))
    walk_type_label = "AUTONOMOUS VISION WALK" if is_autonomous else "VISION WALK"

    text_content = f"""Generate a Python automation script for the following task.

=== SCENARIO: {scenario_name} ===

=== TARGET URL ===
{inputs['target_url']}

=== AUTOMATION GOAL ===
{goal_text}

=== PAGE METADATA ===
{json.dumps(inputs.get('page_metadata', {}), indent=2)}
{script_notes_text}
=== ELEMENT DETAILS FROM {walk_type_label} ===
{"The following element details were discovered by an AUTONOMOUS vision agent." if is_autonomous else "The following element details were captured by a step-by-step vision walk."}
{"The agent was given a high-level goal and decided every action itself - no pre-written steps." if is_autonomous else "For each step, a screenshot was taken and a vision model identified the coordinate to click."}
For each step the agent clicked a coordinate and then recorded the REAL DOM element
found at that exact coordinate using document.elementFromPoint().

USE THESE ELEMENT DETAILS to write precise nova.act() prompts or Playwright selectors.
The element text, placeholder, aria-label, and BEST_SELECTOR fields tell you exactly
what each interactive element looks like - use them in your automation code.

SELECTOR RULES:
1. Prefer BEST_SELECTOR when it starts with '#' (id) or has [name=] / [formcontrolname=].
2. PLAYWRIGHT_CALL shows the recommended Playwright locator - use it verbatim.
3. For 'n/a' selectors use the element description and screenshots to derive selectors.
4. NEVER invent selectors not derivable from element details or screenshots.

{element_details_text}

{edge_case_templates_text}

=== REFERENCE SCREENSHOTS ===
The images attached below are real screenshots taken during the vision walk,
one per automation step. Use them to visually confirm element positions,
understand page layout, and cross-check the element details above.

=== ENVIRONMENT VARIABLES AVAILABLE ===
Each line: VAR_NAME  description  [runtime value: '<value used during the vision walk>']
If a value you saw in the walk matches a [runtime value] shown here, you MUST use the
Python variable in all nova.act() calls — NEVER the literal string.
{env_block}

=== RUNTIME CONSTANTS (embed these in the generated script) ===
{const_block}

=== OUTPUT REQUIREMENTS ===
  - Output file: {inputs['output_script_path']}
  - Must be complete, self-contained, and runnable with: python {inputs['output_script_path']}
  - Include all imports at the top (os, sys, io, time, shutil, pathlib, boto3, dotenv, nova_act).
  - Add Windows UTF-8 console fix right after imports:
      import io
      sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
      sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")
  - Use nova.act() for ALL browser interactions (clicking, typing, selecting dropdowns).
  - Use plain Python for: file operations, S3 upload (boto3), waiting (page.wait_for_timeout).
  - Include an upload_to_s3(local_path, bucket, key_prefix) function using boto3
    with NOVA_ACCESS_KEY / NOVA_SECRET_KEY credentials that prints the full S3 URI.
  - Use Playwright's `with nova.page.expect_download() as dl_info:` for file downloads.
  - Create the local download directory with os.makedirs(exist_ok=True) before saving downloads.
    Use whichever env var constant represents the download directory (e.g.LOCAL_DOWNLOAD_DIR, LOCAL_PDF_DIR).
  - Add main() function with `if __name__ == "__main__": main()` guard.
  - CRITICAL: Use ONLY ASCII characters in all output (no Unicode box-drawing, arrows, emojis).
"""

    content_blocks = [{"type": "text", "text": text_content}]

    # Attach screenshots from the vision walk
    screenshots_dir = inputs.get("screenshots_dir", "screenshots")
    content_blocks.extend(_load_screenshots_from_folder(screenshots_dir))

    return content_blocks


def call_bedrock(system_prompt: str, user_content: list, max_retries: int = 3) -> str:
    """
    Calls Amazon Bedrock using invoke_model_with_response_stream.

    Streaming avoids the 60-second boto3 read timeout that invoke_model hits on
    large prompts. Retries up to max_retries times on network/timeout errors.
    """
    from botocore.config import Config
    import time as _time

    client = boto3.client(
        "bedrock-runtime",
        aws_access_key_id=AWS_ACCESS_KEY_ID,
        aws_secret_access_key=AWS_SECRET_ACCESS_KEY,
        region_name=AWS_REGION,
        config=Config(
            read_timeout=600,
            connect_timeout=10,
            retries={"max_attempts": 1},
        ),
    )

    body = {
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": 64000,
        "system": system_prompt,
        "messages": [{"role": "user", "content": user_content}],
    }

    print(f"\n[Bedrock] Invoking model: {MODEL_ID}")
    print("[Bedrock] Sending prompt with element details + vision screenshots ...")
    print("[Bedrock] Streaming response (large output - may take 30-90 s) ...")

    last_exc = None
    for attempt in range(1, max_retries + 1):
        if attempt > 1:
            wait_s = 2 ** attempt
            print(f"\n[Bedrock] Retry {attempt}/{max_retries} in {wait_s}s ...")
            _time.sleep(wait_s)

        try:
            response = client.invoke_model_with_response_stream(
                modelId=MODEL_ID,
                contentType="application/json",
                accept="application/json",
                body=json.dumps(body),
            )

            chunks = []
            input_tokens = output_tokens = "?"
            for event in response["body"]:
                chunk = json.loads(event["chunk"]["bytes"])
                chunk_type = chunk.get("type", "")

                if chunk_type == "content_block_delta":
                    delta = chunk.get("delta", {})
                    if delta.get("type") == "text_delta":
                        text_piece = delta.get("text", "")
                        chunks.append(text_piece)
                        if len("".join(chunks)) % 500 < len(text_piece):
                            print(".", end="", flush=True)

                elif chunk_type == "message_delta":
                    usage = chunk.get("usage", {})
                    output_tokens = usage.get("output_tokens", output_tokens)

                elif chunk_type == "message_start":
                    usage = chunk.get("message", {}).get("usage", {})
                    input_tokens = usage.get("input_tokens", input_tokens)

            print()
            print(f"[Bedrock] Done. Input tokens: {input_tokens}, Output tokens: {output_tokens}")
            return "".join(chunks)

        except Exception as exc:
            last_exc = exc
            print(f"\n[Bedrock] Attempt {attempt} failed: {type(exc).__name__}: {exc}")
            if attempt == max_retries:
                raise RuntimeError(
                    f"[Bedrock] All {max_retries} attempts failed. Last error: {exc}"
                ) from exc


def clean_generated_code(raw: str) -> str:
    """
    Strips markdown code fences if the model wrapped the output in them.
    """
    raw = raw.strip()
    if raw.startswith("```"):
        lines = raw.splitlines()
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        raw = "\n".join(lines)
    return raw.strip()


def print_element_details_summary(element_details: list) -> None:
    """
    Prints a focused summary of the element details collected during the vision walk.
    """
    if not element_details:
        print("  [!] No element details available - agent will infer selectors from screenshots.")
        return

    print(f"\n{'-'*70}")
    print(f"  ELEMENT DETAILS FROM VISION WALK  ({len(element_details)} step(s))")
    print(f"{'-'*70}")

    for entry in element_details:
        step_num = entry.get("step", "?")
        ctx      = entry.get("page_context", "")
        el       = entry.get("element")
        at       = entry.get("clicked_at")
        skipped  = entry.get("skipped", False)
        error    = entry.get("error")

        status = "SKIP" if skipped else ("FAIL" if error else "OK  ")
        coord  = f"({at['x']},{at['y']})" if at else "n/a"
        tag    = f"<{el['tag']}>" if el else "?"
        sel    = el['selector'] if el else "n/a"

        print(f"\n  Step {step_num:2d} [{status}] [{ctx}]")
        print(f"    Clicked: {coord}  ->  {tag}  selector: {sel}")
        if el and el.get("text"):
            print(f"    Text: {el['text'][:60]}")
        if error:
            print(f"    Error: {error[:80]}")

    print(f"\n{'-'*70}")
    print("  ^ These element details will be sent to the Bedrock code-gen agent.")
    print(f"{'-'*70}\n")


def main():
    import sys

    print("=" * 60)
    print("BEDROCK AGENT - AUTONOMOUS VISION SCRIPT GENERATOR")
    print("=" * 60)

    # Determine which scenario and framework to use
    # Parse --scenario=<name> and --framework=<type> from argv
    args = sys.argv[1:]
    scenario_name = next((a.split("=", 1)[1] for a in args if a.startswith("--scenario=")), None)
    if not scenario_name:
        scenario_name = get_scenario_from_env("ais_download")
    framework = next((a.split("=", 1)[1] for a in args if a.startswith("--framework=")), None)
    if not framework:
        framework = os.getenv("AUTOMATION_FRAMEWORK", "novaact_act")

    print(f"\n[Scenario] Using: {scenario_name}")
    print(f"[Framework] Using: {framework}")
    print(f"           (set via --scenario=<name> --framework=<type>)")
    print(f"           (or AGENT_SCENARIO / AUTOMATION_FRAMEWORK env vars)")

    # Step 1: Load scenario and run the autonomous vision walk
    try:
        inputs = load_scenario(scenario_name, fetch_dom=True, framework=framework)
    except Exception as e:
        print(f"\n[ERROR] Failed to load scenario '{scenario_name}': {e}")
        print("\nAvailable scenarios:")
        from utils.scenario_loader import list_scenarios
        for s in list_scenarios():
            print(f"  - {s}")
        print("\nTip: Add a JSON config to configs/ for new scenarios.")
        sys.exit(1)

    # Step 2: Print element details summary
    print("\n[VISION WALK RESULTS]")
    print_element_details_summary(inputs.get("element_details", []))

    # Step 3: Build prompts
    automation_framework = inputs.get("automation_framework", "novaact_act")
    print(f"\n[Code Generation] Framework: {automation_framework}")

    system_prompt = build_system_prompt(automation_framework)
    user_content  = build_user_prompt(inputs)

    # Step 4: Call Bedrock for final code generation
    raw_output = call_bedrock(system_prompt, user_content)

    # Step 5: Clean and save the generated script
    script_code = clean_generated_code(raw_output)
    output_path = inputs["output_script_path"]

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(script_code)
    
    print(f"\n[Output] Generated script saved to: {output_path}")
    print(f"         Total lines: {len(script_code.splitlines())}")
    print(f"         Automation framework: {automation_framework}")
    
    print("\n" + "=" * 60)
    print(f"To run the generated script:")
    print(f"  python {output_path}")
    print("=" * 60)


if __name__ == "__main__":
    import io as _io
    import sys as _sys

    _log_path = os.path.join(os.path.abspath(os.path.dirname(__file__) or "."), "generator_run.log")
    _log_fh   = open(_log_path, "w", encoding="utf-8", buffering=1)

    class _Tee:
        def __init__(self, *streams): self._s = streams
        def write(self, d):
            for s in self._s:
                try: s.write(d); s.flush()
                except Exception: pass
        def flush(self):
            for s in self._s:
                try: s.flush()
                except Exception: pass
        @property
        def encoding(self): return getattr(self._s[0], "encoding", "utf-8")
        @property
        def errors(self):   return getattr(self._s[0], "errors", "replace")

    _real_stdout = _sys.stdout
    _real_stderr = _sys.stderr
    _sys.stdout  = _Tee(_real_stdout, _log_fh)
    _sys.stderr  = _Tee(_real_stderr, _log_fh)

    try:
        main()
    finally:
        _sys.stdout = _real_stdout
        _sys.stderr = _real_stderr
        _log_fh.close()
