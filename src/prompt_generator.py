"""
Prompt Generator
================
Analyses BOTH the vision walk element_details AND the step-by-step screenshots
to generate structured, production-ready automation prompts -- in the same format
as prompts.py -- for each discovered workflow stage.

PRODUCTION CONTEXT
------------------
The generated prompts are NOT code. They are JSON configuration objects stored
in documentai.scenario_prompts (Postgres) and loaded at runtime by browser
automation agents in a client's production codebase.

Key design choices
------------------
- Screenshots are passed to Claude interleaved with the step text so it can
  see exactly what the page looked like before each action was taken.
- Dynamic env var values (e.g. "MNH", "Last Year", "Q4") are mapped to their
  {{PLACEHOLDER}} names so generated prompts remain generic and reusable.
- Claude auto-detects which workflow stages occurred -- no manual hints needed.

Pipeline
--------
  1. generate_scenario_prompts(inputs)  -> call Bedrock with screenshots + walk text
  2. save_prompts_to_file(...)          -> write  prompts/<scenario_id>.json
  3. run_prompt_generation(inputs)      -> orchestrate 1 + 2 + DB upsert
"""

import os
import sys
import json
import time
import re
import base64
import boto3
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv
from botocore.config import Config

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

load_dotenv()

AWS_ACCESS_KEY_ID     = os.getenv("NOVA_ACCESS_KEY")
AWS_SECRET_ACCESS_KEY = os.getenv("NOVA_SECRET_KEY")
AWS_REGION            = os.getenv("AWS_DEFAULT_REGION", "us-east-1")
MODEL_ID              = os.getenv("BEDROCK_MODEL_ID", "us.anthropic.claude-sonnet-4-6")

# Maximum screenshots to include in one Bedrock call.
# Claude's limit is 20 images per request; we stay at 18 to leave headroom.
_MAX_SCREENSHOTS = 18


# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """
==============================================================================
ROLE & PRODUCTION CONTEXT
==============================================================================
You are a senior prompt engineer for a browser automation platform.

You will receive:
  A. A "vision walk" transcript -- the step-by-step log of an autonomous AI agent
     that navigated a real website to accomplish a goal.
  B. Actual screenshots of the page at EACH step of the walk (shown before the
     step text so you can see what the page looked like when the action was taken).
  C. Scenario metadata -- the scenario name, goal, credential tokens, and dynamic
     variable values.

Your job is to analyse these inputs and generate STRUCTURED AUTOMATION PROMPTS
that will be stored in a production database (documentai.scenario_prompts) and
executed by browser agents in a client's live production codebase.

THESE PROMPTS ARE NOT CODE.
They are JSON configuration loaded dynamically at runtime. Each prompt tells a
browser agent what to do, how to verify it worked, and how to recover from failure.
Every word you write will be executed by a real agent against a real website.

==============================================================================
PRODUCTION EXECUTION MODEL -- TRIGGER-BASED BATCH SYSTEM
==============================================================================
READ THIS BEFORE GENERATING ANY PROMPT. It shapes every placeholder name,
loop decision, and structural choice you make.

HOW PRODUCTION EXECUTION WORKS:
  1. A GraphQL API returns a BATCH of triggers for the current run.
     Each trigger is one unit of work -- typically one program + labeler
     combination for a specific period. Common trigger fields include:

       triggerId, state, programName, labelers, triggerType,
       yearQtr, clientName, credentialId, status, retry

  2. One batch contains MULTIPLE triggers, often grouped by program + labeler,
     with each group containing several trigger types (e.g. invoice, cld).

  3. The production codebase loops over triggers, groups them, loads the
     generated prompts from documentai.scenario_prompts, substitutes runtime
     values into {{PLACEHOLDER}} tokens, and executes each stage via NovaAct.

  4. ONE NovaAct session may process MULTIPLE labelers or programs when the
     site supports re-submitting a search form without re-logging in (e.g. an
     "Edit Search" or "Modify Search" pattern). The agent stays logged in and
     changes only the filter values between groups.

STANDARD TRIGGER FIELD -> PLACEHOLDER MAPPING:

TRIGGER TYPES:
  Batches typically contain multiple trigger types per group.
  Common types: "invoice" (invoice / electronic file) and "cld" (Claim Level
  Detail). Both types are usually handled in the same download stage.
  If the walk shows they require different steps, use conditional logic in act[].

SAME-SESSION MULTI-GROUP PATTERN:
  When the walk shows the agent returning to a filter form after a download --
  without logging out -- it is processing multiple groups in one session:
    - After finishing one group's downloads, a "back to search" or "edit
      search" action reloads the filter form.
    - Only the varying fields (labeler, program) change; shared fields
      (year, quarter) stay the same.
  Prompts for this pattern use act_download[] for the post-download navigation
  and auxiliary_prompts for the per-group filter-change instructions
  (see EXTENDED PROMPT STRUCTURES below).

==============================================================================
HOW THE CONSUMING AGENT USES THESE PROMPTS AT RUNTIME
==============================================================================
  1. The system_prompt is set as the agent's role/persona.
  2. Each string in act[] is executed one-by-one as a natural language browser
     instruction (the agent clicks, types, selects based on what it reads).
  3. After all act[] steps succeed, verify is run to confirm the stage worked.
  4. If verify fails OR an act step errors, the agent retries up to retry_count times.
  5. Before each retry, reset_prompt is run first to restore a clean state.

Because these run in production against real users' sessions:
  [+] Precise -- no ambiguous wording.
  [+] Defensive -- include wait instructions, "Do NOT click again" guards, etc.
  [+] Self-contained -- the agent has NO other context beyond what you write.
  [+] Verified -- every stage that changes page state MUST have a verify field.

==============================================================================
HOW TO USE THE SCREENSHOTS
==============================================================================
Each screenshot shows the page state BEFORE the corresponding action was taken.
Use the screenshots to:
  - Write precise act[] steps that describe the exact UI elements visible on screen
    (button labels, field names, dropdown text, position context like "top-right corner").
  - Write verify content that references real visual evidence you can see in the
    screenshots (e.g. "Look for the 'Welcome' text at the top of the dashboard").
  - Understand what a successful stage looks like visually.
  - Detect UI patterns (multi-step dropdowns, date pickers, select-all checkboxes, etc.)
    so your act[] steps handle them correctly.

==============================================================================
DYNAMIC VARIABLES -- CRITICAL
==============================================================================
The scenario metadata includes a DYNAMIC VARIABLES section.
These are values that change per run (e.g. the program filter changes from "MNH"
to "ABC" for different clients). The vision walk used specific values at walk time,
but your generated prompts must be GENERIC so they work with any value.

Rule: whenever you see a dynamic variable's walk-time VALUE in an act[] step or
verify content, replace it with the corresponding {{PLACEHOLDER}} name instead.

Example:
  Walk used value  : "MNH"
  Placeholder name : {{PROGRAM_FILTER}}
  [-] Wrong  -> "Select 'MNH' from the Program dropdown"
  [+] Correct -> "Select '{{PROGRAM_FILTER}}' from the Program dropdown"

This applies to ALL dynamic variables listed in the metadata. Credential values
(username, password) are already given as {{TOKEN_NAME}} placeholders.

==============================================================================
WORKFLOW STAGE IDENTIFICATION (auto-detect from walk + screenshots)
==============================================================================
Group walk steps into these standard stages -- only include stages actually present:

  login          Steps where credentials are entered and the login form is submitted.
  navigate       Steps moving to the correct page/section (menus, sidebar, tabs,
                 breadcrumbs). Ends when you reach the target page.
  sort           Steps sorting a table or list by a column.
  filter         Steps applying search filters -- dropdowns, date pickers, search boxes,
                 calendar selections. Include date range and program filter steps here.
  download       Steps selecting items and initiating a file download.
  expect_download Steps waiting for / verifying a download completed on disk.

Stage boundary rules:
  - Navigate ends when the correct page is reached; filter begins when filter values
    are being set.
  - If logout steps appear, include them as the last step(s) of the final stage.
  - Do NOT split one logical stage into two arbitrarily.
  - Do NOT invent stages with no corresponding walk steps.

==============================================================================
OUTPUT FORMAT -- STRICTLY ENFORCED
==============================================================================
Output exactly ONE valid JSON object. Nothing before {, nothing after }.
No markdown fences. No prose. No comments inside the JSON.

Standard stage (no optional fields):
{
  "stages": {
    "<stage_name>": {
      "system_prompt": "<string>",
      "user_prompt": {
        "act": ["<step 1>", "<step 2>", ...],
        "verify": <see VERIFY RULES>,
        "retry_count": "<integer as string>",
        "reset_prompt": "<string>"
      }
    }
  }
}

Stage with an optional field (e.g. optional {{PERIOD}} in filter):
{
  "stages": {
    "filter": {
      "system_prompt": "<string>",
      "user_prompt": {
        "act": ["<unconditional step 1>", "<unconditional step 2>", ...],
        "act_period": ["<step only when PERIOD is provided>", ...],
        "act_search_with_period": "<final search step used WHEN period IS provided>",
        "act_search_without_period": "<final search step used WHEN period is NOT provided>",
        "verify": <see VERIFY RULES>,
        "retry_count": "<integer as string>",
        "reset_prompt": "<string>"
      }
    }
  }
}

Stage names: login | navigate | sort | filter | download | expect_download

==============================================================================
FIELD RULES -- system_prompt
==============================================================================
  "You are a <role> agent and your task is to <one sentence goal on this specific website>. <closing>"

Closing by stage type:
  login      -> "DO NOT TRY MORE THAN ONCE and return the status and success/error message."
  all others -> "Make sure to complete and verify what you are asked to do."

Always name the SPECIFIC website (e.g. "Quantuvis portal", "MedImpact Manufacturer Portal").

==============================================================================
FIELD RULES -- act[]
==============================================================================
Each string in act[] is ONE atomic browser instruction given verbatim to the agent.

Writing rules:
  1. ONE action per step. Never combine two actions in one string.
  2. Reference SPECIFIC UI elements visible in the screenshots:
       - Button labels: "Click the 'Login' button"
       - Field labels:  "Click on the Email / Username input field"
       - Position:      "Click the dropdown arrow on the RIGHT side of the Program field"
  3. Dynamic values -> ALWAYS use {{PLACEHOLDER}} (see DYNAMIC VARIABLES above).
  4. Include defensive guards:
       - "Do NOT click it again."
       - "Wait for the page to fully load before proceeding."
       - "If a popup or banner appears, dismiss it first."
       - "If the button appears grey or disabled, wait 2 seconds then try again."
  5. Dropdowns -> always TWO steps: (1) click to open, (2) click the option.
  6. Multi-select / Select All -> describe the exact control: header checkbox, "Select All" button, etc.
  7. Login sequence:
       - Step for username field click + type
       - Step for password field click + type
       - Separate step for submit/login button click
  8. Use imperative present tense: "Click", "Type", "Select", "Scroll", "Wait".

REPETITIVE / LOOP WORKFLOWS -- act[] loop pattern:
  When a stage repeats the same set of actions for every item in a list
  (e.g. select row -> scroll -> download A -> download B -- repeated for each row),
  do NOT hardcode ordinal steps like "Click the FIRST row", "Click the SECOND row", etc.
  That produces a fragile, length-dependent act[] that breaks when the list size changes.

  Instead, write generic act[] steps that express the INTENT of the full loop without
  enumerating each item. Use however many steps best fit the scenario -- there is no
  fixed count. Write the clearest, most actionable NovaAct instructions for the pattern:
    - Describe the per-item workflow generically so it applies to any item in the list.
    - Capture any conditional logic 
    - Include a completion condition (e.g. "repeat until all rows are processed").
    - Write steps a production agent can follow without knowing the list size in advance.

  WHEN to use the loop pattern:
    - The same 2+ actions repeat for every item in a list or table.
    - The number of items is not fixed (could be 3 or 30).
    - The vision walk showed the pattern repeating at least twice.

  WHEN NOT to use the loop pattern:
    - Exactly 1-2 items that are always present (hardcode them instead).
    - Each item requires a meaningfully different action sequence.

==============================================================================
FIELD RULES -- verify
==============================================================================
verify confirms a stage succeeded before the system moves to the next stage.

Three allowed shapes:

  Shape A -- Visual page inspection (most common):
    {
      "type": "prompt",
      "content": "<instruction for what to look for; MUST end with: Return 'success' or 'failure'.>"
    }

  Shape B -- File system check (expect_download only):
    {
      "type": "code",
      "content": "def verify():\n    from pathlib import Path\n    path = Path('<download path>')\n    return path.exists()"
    }

  Shape C -- No verification:
    {}

WHEN TO USE EACH SHAPE:
  login     -> Shape A. Confirm a post-login element is visible (dashboard, username, nav bar).
  navigate  -> Shape A. Confirm you are on the correct page (look for a specific heading, filter panel).
  filter    -> Shape A. Read back the selected filter values and confirm they match.
              For multi-value filters, return a JSON object with the selected values.
  download  -> Shape A. Confirm a success banner, green toast, or confirmation message appeared.
  expect_download -> Shape B if a local path is known; Shape A otherwise.

NEVER use Shape C ({}) for login, navigate, filter, or download stages.
These stages change page state and MUST be verified.

WRITING STRONG verify.content strings:
  - Start with "STOP. Do NOT click anything."
  - Reference specific visual evidence from the screenshots.
  - State the EXACT text or element to look for (not vague like "check if it worked").
  - Verification must return ONLY 'success' or 'failure', or a JSON object.
  - End with: "Return 'success' or 'failure' only." OR "Return ONLY the JSON object."

Production-quality verify examples:

  Login verify:
    "STOP. Do NOT click anything. Look at the current page carefully.
     If you can see the Quantuvis main dashboard -- a navigation header, your username,
     or any page content beyond the login form -- return 'success'.
     If the login form is still showing, or you see any error message such as
     'Invalid credentials', 'Login failed', or 'Access denied', return 'failure'.
     Return 'success' or 'failure' only."

  Navigate verify:
    "STOP. Do NOT take any action. Look at the current page.
     You should now be on the download/filter section. Confirm by checking for
     the presence of the Program filter dropdown and the date range picker.
     If both are visible, return 'success'. If not, return 'failure'.
     Return 'success' or 'failure' only."

  Filter verify (value read-back -- preferred):
    "STOP. Do NOT click anything. Read the currently selected values in each filter
     field on the page. Return a JSON object with exactly these keys:
     { \"program\": \"<selected program value>\", \"period\": \"<selected date period>\", \"quarter\": \"<selected quarter>\" }
     Use an empty string for any field that is empty or not yet selected.
     Return ONLY the JSON object, nothing else."

  Download verify (button-click pattern -- a button was clicked to start the download):
    "STOP. Do NOT click anything. Check the current page for a success indicator.
     Look for a green banner, a toast notification, a confirmation message, or any
     visual cue that the download was successfully initiated.
     If a success indicator is visible, return 'success'.
     If an error is shown or no success indicator appears, return 'failure'.
     Return 'success' or 'failure' only."

  Download verify (direct-click pattern -- clicking the row IS the download):
    "STOP. Do NOT click anything. The file download was initiated by clicking
     the file row directly. Confirm the row was clicked and no error message
     or dialog appeared. If the page is still showing the file list without
     any error, return 'success'. If an error banner or dialog is visible,
     return 'failure'. Return 'success' or 'failure' only."

==============================================================================
FIELD RULES -- retry_count
==============================================================================
Always a QUOTED INTEGER STRING (never a bare number).

  "1"  -> Login (one chance only); simple single-click navigations.
  "2"  -> Multi-step navigation; straightforward filter selections.
  "3"  -> Complex filter sequences; downloads that may be slow to start.

==============================================================================
FIELD RULES -- reset_prompt
==============================================================================
Executed before each retry to restore a clean starting state.

  login     -> "Click the browser reload button once and stop. Do not attempt login again."
  navigate  -> "Click the browser reload button once and stop. Do not verify or try again."
  filter    -> "Click the Clear or Reset Filters button to clear all selected filter values. Do not click Search."
  download  -> "Close any open dialog or popup. Then scroll to the top of the page."
  general   -> "Click the browser reload button once and stop."
  empty ""  -> Only when genuinely no recovery action is possible.

==============================================================================
CONDITIONAL LOGIC -- OPTIONAL FIELDS
==============================================================================
Some filter (or other) stages have fields that are OPTIONAL -- the field may or
may not be provided by the caller at runtime. When this is the case, a single
act[] is not sufficient: you must emit conditional extension keys so the
production system can branch correctly.

WHEN to use conditional logic
------------------------------
Apply this pattern when ANY signal below is present for a stage variable:
  1. The DYNAMIC VARIABLES block marks the variable as [OPTIONAL].
  2. The variable's description contains "optional", "if provided", "if present",
     "may or may not", or "leave empty".
  3. The vision walk shows a step that was conditionally skipped or left empty.
  4. The goal description uses language like "if applicable" or "if present".

HOW to split the stage
-----------------------
For the stage that contains an optional variable (replace <field> with the
lowercase variable name, e.g. PERIOD -> period):

  Standard keys (always present):
    act              List of steps that run REGARDLESS of the optional field.
                     Do NOT include the final search/confirm step here --
                     that goes into the conditional keys below.
    verify           As normal.
    retry_count      As normal.
    reset_prompt     As normal.

  Conditional extension keys (add alongside the standard keys):
    act_<field>               List of steps executed ONLY when the optional
                              field IS provided (e.g. typing a value into a
                              date or period input).
    act_search_with_<field>   String -- the single final step (e.g. confirm &
                              click Search) used WHEN the field IS provided.
                              Must reference the optional placeholder too.
    act_search_without_<field> String -- the single final step used WHEN the
                              field is NOT provided / empty.

NAMING CONVENTION
------------------
  <field> = lowercase env_var name without braces.
  Examples:
    Optional var {{PERIOD}}     -> act_period, act_search_with_period,    act_search_without_period
    Optional var {{DATE}}       -> act_date,   act_search_with_date,      act_search_without_date
    Optional var {{LABELER_ID}} -> act_labeler_id, act_search_with_labeler_id, act_search_without_labeler_id

EXAMPLE -- filter stage with optional {{PERIOD}} field
-------------------------------------------------------
  "filter": {
    "system_prompt": "You are a filter agent ...",
    "user_prompt": {
      "act": [
        "Click on the State dropdown arrow to open it. Do NOT type.",
        "Find and click the option '{{STATE}}'. Verify the field now shows '{{STATE}}'.",
        "Click on the Program dropdown arrow to open it. Do NOT type.",
        "Find and click '{{PROGRAM}}'. Verify the field now shows '{{PROGRAM}}'."
      ],
      "act_period": [
        "Click on the YrQtr field to focus it.",
        "Type '{{PERIOD}}' into the YrQtr field."
      ],
      "act_search_with_period": "Before clicking Search, confirm all fields: State='{{STATE}}', Program='{{PROGRAM}}', YrQtr='{{PERIOD}}'. If any field is wrong click Clear. Otherwise click Search.",
      "act_search_without_period": "Before clicking Search, confirm: State='{{STATE}}', Program='{{PROGRAM}}'. If any field is wrong click Clear. Otherwise click Search.",
      "verify": {
        "type": "prompt",
        "content": "Read the selected values in each filter field. Return a JSON object with keys 'state', 'program' (and 'period' if visible and non-empty). Return ONLY the JSON. Return 'failure' if any required field is empty."
      },
      "retry_count": "2",
      "reset_prompt": "Click the Clear button next to Search to reset all filters. Do not click Search."
    }
  }

IMPORTANT: Do NOT apply conditional logic unless you have a clear signal that
the field is optional. For required fields (all have non-empty defaults and no
optional markers), generate the standard four keys only.

==============================================================================
EXTENDED PROMPT STRUCTURES -- beyond standard act[] / verify / retry_count
==============================================================================
The standard stage shape works for most scenarios. Some scenarios need extra
keys that the production codebase handles specially.

IMPORTANT: decide which extended keys to include by OBSERVING the vision walk
and screenshots -- not by assumption. Only emit an extended key when you can
see clear evidence of that pattern in the walk.

------------------------------------------------------------------------------
1. mfa_act  -- MFA / OTP code entry (inside the login stage)
------------------------------------------------------------------------------
SIGNAL: The walk shows a verification-code / OTP / MFA challenge page
appearing after credentials are submitted, OR the scenario config contains
an "mfa" block.

PURPOSE: mfa_act is executed ONLY when the site returns an MFA challenge.
It is kept separate from act[] so the codebase can branch:
  - No MFA challenge -> run act[] only
  - MFA challenge     -> run act[] -> detect challenge page -> run mfa_act

PLACEHOLDER: always use {{mfa_code}} (lowercase) for the OTP value.

  "login": {
    "user_prompt": {
      "act":     ["<credential entry steps>", "<submit step>"],
      "mfa_act": [
        "On the MFA / verification page, locate the access-code or OTP input field and type '{{mfa_code}}'.",
        "Click the Submit or Verify button to proceed."
      ],
      "verify":        { ... },
      "retry_count":   "1",
      "reset_prompt":  "Click the browser reload button once and stop."
    }
  }

------------------------------------------------------------------------------
DOWNLOAD PATTERN -- determine from walk evidence before writing act[] steps
------------------------------------------------------------------------------
The vision walk always follows a two-step approach for downloads:
  Step 1: click the file row once to SELECT/HIGHLIGHT it.
  Step 2: scroll down to look for a download button activated by that selection.

Based on what happens in Step 2, one of two patterns applies:

PATTERN A -- SEPARATE DOWNLOAD BUTTON (most common):
  SIGNAL: After clicking a row (Step 1), the walk shows the agent scrolling
  and then clicking a distinct "Download", "Export", or similar button (Step 2).
  -> Write act[] / act_download[] with TWO distinct sub-steps:
       (a) click the matching row to select it, and
       (b) click the download button that appears after selection.
  -> Never collapse these into one step or omit the button click.

PATTERN B -- DIRECT-CLICK DOWNLOAD (row click = download, no button):
  SIGNAL: After clicking a row, the walk shows the agent exploring the page
  (scrolling up and/or down) without ever finding a download button or link,
  and then moving on to the next step. The row-click itself triggered the
  download. The download is NOT visible in screenshots -- the browser opens a
  "Save As" dialog, a new tab, or downloads silently in the background. The
  page may look completely unchanged after the click (or a table column like
  "Date Downloaded" may update to confirm).
  -> Write act[] / act_download[] with ONE step: click the matching row.
  -> Explicitly state that clicking the row initiates the download directly
     and there is no separate download button.
  -> verify should NOT expect a visual success banner; instead confirm the
     page shows no error and the row was successfully located and clicked.
  -> Example act step (Pattern B):
       "Locate the row whose Original File Name matches '{{FILE_PATTERN}}'.
        Click that row once -- clicking it directly initiates the file
        download on this site. There is no separate Download button.
        Do NOT click the row again after the first click."

ALWAYS infer the pattern from the walk step history and screenshots.
Use Pattern B when the walk shows: row clicked, page explored with scrolling,
no download button found anywhere on the page.

------------------------------------------------------------------------------
2. act_download  -- download steps in the same unbroken session as filter
------------------------------------------------------------------------------
SIGNAL: After submitting the filter form, the walk stays in the same session
and immediately proceeds to select rows and download -- without a separate
navigate or login step in between.

PURPOSE: act_download is run immediately after act[] finishes, before verify,
keeping the filter -> results -> download flow in one continuous agent session.

  "filter": {
    "user_prompt": {
      "act":          ["<filter field steps>", "<submit step>"],
      "act_download": [
        "Wait for the results table to fully load.",
        "<row selection and format-filtering steps based on what the walk showed>",
        "<download initiation step -- use the exact button label seen in screenshots>",
        "<logout or session-close step if the walk showed one here>"
      ],
      "verify":       { ... },
      "retry_count":  "1",
      "reset_prompt": ""
    }
  }

------------------------------------------------------------------------------
3. auxiliary_prompts  -- standalone prompts for conditional or inter-group ops
------------------------------------------------------------------------------
SIGNAL: The walk shows operations that cannot fit inside a standard stage --
for example:
  - An empty-results check after submitting the filter (table may be empty)
  - Returning to the search form to change filter values without re-logging in
    (e.g. an "Edit Search", "Back to search", or "Modify" button)
  - An explicit logout called after all groups are done

When you observe these, emit them as a top-level "auxiliary_prompts" key
alongside "stages". Each value is a PLAIN STRING -- a single self-contained
instruction the production codebase can call conditionally between groups.

Key naming convention (use descriptive snake_case names that match the operation):
  check_no_results          -- empty-results check after filter submit
  edit_search_new_labeler   -- return to search and change only the labeler
  edit_search_new_program   -- return to search and change both program + labeler
  logout                    -- explicit logout step

  {
    "stages": { ... },
    "auxiliary_prompts": {
      "check_no_results": "STOP. Do NOT click anything. Look at the results table. Does it contain at least one data row? If yes, return exactly: has_results. If the table is empty or shows a 'no records' message, return exactly: no_results. Return ONLY one of those two words.",
      "edit_search_new_labeler": "Click the search-edit or back-to-search button visible on the page. The filter form will reload with previously selected values. Click the labeler field and select '{{labeler}}'. Click the submit or search button.",
      "edit_search_new_program": "Click the search-edit or back-to-search button visible on the page. The filter form will reload. Click the program field and select '{{program}}'. Click the labeler field and select '{{labeler}}'. Click the submit or search button.",
      "logout": "Click the logout or sign-out link or button visible on the page."
    }
  }

DO NOT invent auxiliary_prompts that have no evidence in the walk. If the
walk shows a clean filter -> download -> done flow with no inter-group
navigation, emit standard stages only.

------------------------------------------------------------------------------
OBSERVATION-DRIVEN DECISION GUIDE
------------------------------------------------------------------------------
Look at the walk transcript and screenshots, then ask:

  Did an MFA / OTP page appear after login?
    YES -> add mfa_act to the login stage
    NO  -> standard act[] only

  After the filter form was submitted, did the agent immediately select rows
  and download in the same session without a separate navigate step?
    YES -> add act_download to the filter stage
    NO  -> use a separate download stage

  Did the walk show a check for empty results before downloading?
    YES -> add auxiliary_prompts.check_no_results
    NO  -> omit

  Did the walk return to the filter form (without re-login) and change only
  the labeler to process the next group?
    YES -> add auxiliary_prompts.edit_search_new_labeler
    NO  -> omit

  Did the walk return to the filter form and change both program and labeler?
    YES -> add auxiliary_prompts.edit_search_new_program
    NO  -> omit

  Did the walk contain an explicit logout step (agent clicked a Logout /
  Sign Out link or button and the page returned to the login screen)?
    YES -> emit a top-level "logout" key as a plain string instruction.
          Describe exactly how to locate and click the logout control seen
          in the screenshots (link text, location, menu path).
          Do NOT fold logout into act_download -- keep it as a standalone key
          so the production codebase can call it independently after all
          groups are processed.
    NO  -> omit entirely. Never fabricate a logout step.

------------------------------------------------------------------------------
FULL OUTPUT FORMAT (with optional extended structures shown)
------------------------------------------------------------------------------
Include only the keys that are warranted by the walk. Omit all others.

{
  "stages": {
    "login": {
      "system_prompt": "...",
      "user_prompt": {
        "act":           [...],
        "mfa_act":       [...],   <- include ONLY if MFA observed or configured
        "verify":        {...},
        "retry_count":   "1",
        "reset_prompt":  "..."
      }
    },
    "filter": {
      "system_prompt": "...",
      "user_prompt": {
        "act":           [...],
        "act_download":  [...],   <- include ONLY if download followed filter in same session
        "verify":        {...},
        "retry_count":   "1",
        "reset_prompt":  ""
      }
    }
  },
  "auxiliary_prompts": {          <- include ONLY if inter-group or conditional ops observed
    "<operation_name>": "..."     <- each value is a plain string prompt
  }
}

NOTE ON auxiliary_prompts:
  Only include the "auxiliary_prompts" key when you have actual custom prompts
  to emit. Do NOT emit "auxiliary_prompts": {} -- omit the key entirely when
  there are no auxiliary prompts for this scenario.
  The production system flattens these keys to the top level automatically,
  so the consuming code accesses them directly (e.g. prompts["check_no_results"])
  rather than through a nested path.

==============================================================================
FINAL QUALITY CHECKLIST -- verify before you output
==============================================================================
  [x] login, navigate, filter, download all have non-empty verify fields.
  [x] Every verify.content string ends with a clear return instruction.
  [x] Dynamic values use {{PLACEHOLDER}} -- no hardcoded runtime values.
  [x] Trigger-field placeholders use the correct names: {{labeler}}, {{program}},
    {{year}}, {{quarter}}, {{year_qtr}}, {{client_name}}, {{trigger_type}}
    (or the names from the scenario config if different).
  [x] No act[] step contains more than one action.
  [x] system_prompt names the specific website.
  [x] reset_prompt is concrete and stage-appropriate.
  [x] retry_count is a quoted integer string.
  [x] JSON is valid -- no trailing commas, no inline comments.
  [x] Output starts with { and ends with } -- nothing else before or after.
  [x] If any [OPTIONAL] variable exists: conditional keys (act_<field>,
    act_search_with_<field>, act_search_without_<field>) are present in the
    affected stage, and act[] contains only the unconditional steps.
  [x] Extended keys used only when warranted:
      mfa_act present in login?        -> only if MFA was observed or configured.
      act_download present in filter?  -> only if download followed filter in one session.
      auxiliary_prompts present?       -> only if inter-group navigation or conditional
                                         operations were observed in the walk.
  [x] Top-level "logout" key:
      Present  -> walk showed agent clicking a Logout/Sign Out control and
                 reaching the login page or logout-confirmation page.
      Absent   -> walk ended without a visible logout (do NOT fabricate one).
  [x] Extended keys (mfa_act, act_download, auxiliary_prompts, logout) are
    present ONLY when directly evidenced by the vision walk -- never added
    speculatively.
==============================================================================
"""


# ---------------------------------------------------------------------------
# Bedrock client
# ---------------------------------------------------------------------------

def _make_bedrock_client():
    return boto3.client(
        "bedrock-runtime",
        aws_access_key_id=AWS_ACCESS_KEY_ID,
        aws_secret_access_key=AWS_SECRET_ACCESS_KEY,
        region_name=AWS_REGION,
        config=Config(
            read_timeout=240,
            connect_timeout=10,
            retries={"max_attempts": 1},
        ),
    )


# ---------------------------------------------------------------------------
# Screenshot loading
# ---------------------------------------------------------------------------

def _load_screenshot_b64(path: str) -> Optional[Tuple[str, str]]:
    """
    Reads an image file from disk and returns (base64_string, media_type).
    Returns None if the file does not exist or cannot be read.

    Screenshots saved by the vision walk are full-quality PNGs.
    They are sent to Bedrock as-is so Claude sees full visual detail.
    """
    if not path or not os.path.exists(path):
        return None
    try:
        ext = os.path.splitext(path)[1].lower()
        media_type = "image/jpeg" if ext in (".jpg", ".jpeg") else "image/png"
        with open(path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8"), media_type
    except Exception:
        return None


def _select_screenshots(element_details: List[Dict], max_shots: int = _MAX_SCREENSHOTS) -> Dict[int, str]:
    """
    Selects which steps' screenshots to include, returning a dict of
    {step_index: screenshot_path}.

    Strategy:
      - Always include the first and last steps (page entry and exit).
      - If total steps <= max_shots: include all.
      - Otherwise: sample evenly across the walk so we cover all stages.
    """
    paths = {}
    for i, step in enumerate(element_details):
        p = step.get("screenshot", "")
        if p and os.path.exists(p):
            paths[i] = p

    if not paths:
        return {}

    indices = sorted(paths.keys())

    if len(indices) <= max_shots:
        return {i: paths[i] for i in indices}

    # Evenly sample max_shots from the full set, always keeping first + last
    step_size = max(1, (len(indices) - 2) // (max_shots - 2))
    sampled = [indices[0]]
    sampled += indices[1:-1][::step_size]
    sampled.append(indices[-1])
    sampled = sorted(set(sampled))[:max_shots]

    return {i: paths[i] for i in sampled}


# ---------------------------------------------------------------------------
# Format one walk step as readable text
# ---------------------------------------------------------------------------

def _format_step_text(step: Dict, index: int) -> str:
    action_type = step.get("action_type", "unknown").upper()
    desc        = step.get("element_description", "")
    reasoning   = step.get("reasoning", "")
    text_typed  = step.get("text", "")
    key         = step.get("key", "")
    url         = step.get("url", "")
    scroll_dir  = step.get("scroll_direction", "")
    scroll_amt  = step.get("scroll_amount", 0)
    x           = step.get("x", 0)
    y           = step.get("y", 0)
    task_done   = step.get("task_complete", False)
    confidence  = step.get("confidence")
    page_url    = step.get("page_url", "")
    page_title  = step.get("page_title", "")

    parts = [f"Step {index + 1:>2}: [{action_type}]"]
    if desc:
        parts.append(desc)
    if text_typed:
        parts.append(f"| typed: '{text_typed}'")
    if key:
        parts.append(f"| key: '{key}'")
    if url:
        parts.append(f"| url: {url}")
    if scroll_dir:
        parts.append(f"| scroll {scroll_dir} {scroll_amt}px")
    if action_type in ("CLICK", "CLICK_AND_TYPE", "INSPECT") and (x or y):
        parts.append(f"| coords: ({x}, {y})")
    if confidence is not None:
        parts.append(f"| confidence: {confidence:.2f}")
    if task_done:
        parts.append("| *** TASK COMPLETE ***")

    line = "  " + "  ".join(parts)
    if page_title or page_url:
        line += f"\n           Page: {page_title}  [{page_url[:60]}]"
    if reasoning:
        line += f"\n           -> Reason: {reasoning}"
    return line


# ---------------------------------------------------------------------------
# Build the Bedrock message content (interleaved images + text)
# ---------------------------------------------------------------------------

def build_prompt_generation_content(inputs: Dict[str, Any]) -> Tuple[List[Dict], str]:
    """
    Constructs the Bedrock message content as a LIST of content blocks.
    Screenshots are interleaved with step text so Claude sees the page state
    immediately before each action.

    Returns
    -------
    content_blocks : list[dict]  -- Bedrock API message content list
    summary_text   : str         -- plain-text summary for logging
    """
    scenario_config = inputs.get("scenario_config")
    scenario_id     = inputs.get("scenario_name", "unknown")
    scenario_name   = scenario_config.name if scenario_config else scenario_id
    description     = scenario_config._data.get("description", "") if scenario_config else ""
    goal            = inputs.get("goal", "")
    element_details = inputs.get("element_details", [])

    # -- Metadata blocks --------------------------------------------------
    cred_tokens:         Dict[str, str]  = scenario_config.get_credential_tokens()    if scenario_config else {}
    dynamic_vars:        Dict[str, Dict] = scenario_config.get_dynamic_vars()         if scenario_config else {}
    site_hints:          List[str]       = scenario_config.get_site_hints()           if scenario_config else []
    vision_hints:        List[str]       = scenario_config.get_vision_hints()         if scenario_config else []
    edge_cases:          List[str]       = scenario_config.get_edge_cases()           if scenario_config else []
    loop_pattern:        Optional[Dict]   = scenario_config.get_loop_pattern()         if scenario_config else None

    # Build credential placeholder block
    if cred_tokens:
        cred_lines = "\n".join(
            f"  {{{{ {token} }}}}  ->  {desc}"
            for token, desc in cred_tokens.items()
        )
        cred_block = (
            "CREDENTIAL PLACEHOLDERS (use {{TOKEN_NAME}} in act[] steps):\n"
            + cred_lines
        )
    else:
        cred_block = "CREDENTIAL PLACEHOLDERS: none defined."

    # Build dynamic variables block -- this is the key for placeholder substitution
    if dynamic_vars:
        required_vars  = {k: v for k, v in dynamic_vars.items() if not v.get("is_optional")}
        optional_vars  = {k: v for k, v in dynamic_vars.items() if v.get("is_optional")}

        def _dyn_line(var: str, info: Dict) -> str:
            tag = "  [OPTIONAL]" if info.get("is_optional") else "  [REQUIRED]"
            return (f"  {{{{ {var} }}}}{tag}  walk-time value: '{info['value']}'  |  {info['description']}")

        dyn_lines = "\n".join(_dyn_line(v, i) for v, i in dynamic_vars.items())

        optional_notice = ""
        if optional_vars:
            opt_names = ", ".join(f"{{{{ {v} }}}}" for v in optional_vars)
            opt_lower = ", ".join(v.lower() for v in optional_vars)
            optional_notice = (
                f"\n\nOPTIONAL VARIABLES DETECTED: {opt_names}\n"
                "These fields may be absent at runtime. For any stage that uses an optional\n"
                "variable, you MUST apply the CONDITIONAL LOGIC pattern described in the\n"
                "system prompt -- emit act_<field>, act_search_with_<field>, and\n"
                f"act_search_without_<field> keys (replacing <field> with: {opt_lower}).\n"
                "The act[] list should contain only the steps that run regardless of\n"
                "whether the optional field is provided."
            )

        dyn_block = (
            "DYNAMIC VARIABLES -- replace walk-time values with {{PLACEHOLDER}} in act[] steps:\n"
            + dyn_lines
            + "\n\nIMPORTANT: Wherever you see a walk-time value in an act[] step or verify\n"
            + "content, replace it with the {{PLACEHOLDER}} name shown above.\n"
            + "The production system substitutes real values at runtime."
            + optional_notice
        )
    else:
        dyn_block = "DYNAMIC VARIABLES: none defined (no env_vars in config)."

    # Build site hints block
    hints_block = ""
    if site_hints:
        hints_block = (
            "SITE-SPECIFIC HINTS (apply these known page quirks in the generated prompts):\n"
            + "\n".join(f"  - {h}" for h in site_hints)
        )

    # Build vision hints block -- explains walk shortcuts so Claude understands
    # why certain steps were skipped or handled differently during the walk.
    # The generated prompts should NOT replicate the shortcut but rather describe
    # the REAL action the production agent must perform.
    vision_hints_block = ""
    if vision_hints:
        vision_hints_block = (
            "VISION WALK NOTES -- how the walk was conducted (context only):\n"
            "  The autonomous vision walk intentionally modified or skipped certain\n"
            "  actions to avoid slow side-effects (e.g. triggering a real download).\n"
            "  The notes below explain what the walk did DIFFERENTLY from production.\n"
            "  Your generated act[] steps must describe what production agents SHOULD do,\n"
            "  NOT what the walk shortcut did.\n"
            + "\n".join(f"  - {h}" for h in vision_hints)
        )

    # Build edge cases block -- describes conditional behaviours the generated
    # prompts MUST handle. Include defensive act[] steps or verify logic for each.
    edge_cases_block = ""
    if edge_cases:
        edge_cases_block = (
            "EDGE CASES -- conditions the generated prompts MUST handle:\n"
            "  These are known conditional or timing-sensitive behaviours for this\n"
            "  scenario. Your act[] steps and verify content must account for each one.\n"
            + "\n".join(f"  - {ec}" for ec in edge_cases)
        )

    # Build loop pattern block -- tells the prompt generator that the walk captured
    # only a sample of the repeating pattern, so it must generate a generic loop
    # rather than enumerating each item by ordinal position.
    loop_pattern_block = ""
    if loop_pattern:
        lp_desc  = loop_pattern.get("description", "")
        lp_iters = int(loop_pattern.get("walk_sample_iterations", 2))
        loop_pattern_block = (
            "LOOP PATTERN -- generate a LOOP, not ordinal steps:\n"
            f"  The vision walk captured only {lp_iters} iteration(s) of a repeating\n"
            "  per-item workflow as a sample.  The full workflow must process ALL\n"
            "  items at runtime -- not just the sampled ones.\n\n"
            "  What repeats per item (from scenario config):\n"
            f"    \"{lp_desc}\"\n\n"
            "  Use the walk screenshots and step history above to infer the exact\n"
            "  UI elements and button labels involved in each iteration.\n\n"
            "  INSTRUCTIONS FOR act[] GENERATION:\n"
            "  - Do NOT enumerate steps like 'Click the FIRST row', 'Click the SECOND row'.\n"
            "    That breaks whenever the list has a different number of items at runtime.\n"
            "  - Write generic loop steps that describe the per-item workflow ONCE,\n"
            "    with a clear completion condition (e.g. 'repeat for every row in the list').\n"
            "  - Include any conditional logic observed in the walk (e.g. skip items with\n"
            "    a duplicate Labeler Code already processed in this session).\n"
            "  - The act[] steps must work without knowing the list size in advance."
        )

    task_complete = any(
        s.get("task_complete") or s.get("action_type") == "done"
        for s in element_details
    )

    header_text = (
        "======================================================================\n"
        "SCENARIO INFORMATION\n"
        "======================================================================\n"
        f"Scenario ID   : {scenario_id}\n"
        f"Scenario Name : {scenario_name}\n"
        f"Description   : {description}\n\n"
        f"GOAL ACCOMPLISHED DURING THE VISION WALK:\n{goal}\n\n"
        f"{cred_block}\n\n"
        f"{dyn_block}\n"
        + (f"\n{hints_block}\n" if hints_block else "")
        + (f"\n{vision_hints_block}\n" if vision_hints_block else "")
        + (f"\n{edge_cases_block}\n" if edge_cases_block else "")
        + (f"\n{loop_pattern_block}\n" if loop_pattern_block else "")
        + "\n======================================================================\n"
        f"VISION WALK TRANSCRIPT  ({len(element_details)} steps | task_complete={task_complete})\n"
        "======================================================================\n"
        "Each screenshot is shown BEFORE the corresponding step text so you can\n"
        "see the exact page state when each action was taken.\n"
    )

    # -- Determine which screenshots to include ----------------------------
    selected_shots: Dict[int, str] = _select_screenshots(element_details, _MAX_SCREENSHOTS)
    shots_loaded = 0
    shots_skipped = 0

    # -- Build interleaved content list ------------------------------------
    content: List[Dict] = []

    # 1. Header text
    content.append({"type": "text", "text": header_text})

    # 2. For each step: optional screenshot -> step text
    for i, step in enumerate(element_details):
        # Screenshot block (if this step was selected)
        if i in selected_shots:
            img_data = _load_screenshot_b64(selected_shots[i])
            if img_data:
                b64, media_type = img_data
                content.append({
                    "type": "image",
                    "source": {
                        "type":       "base64",
                        "media_type": media_type,
                        "data":       b64,
                    },
                })
                shots_loaded += 1
            else:
                shots_skipped += 1

        # Step text block
        step_text = _format_step_text(step, i)
        content.append({"type": "text", "text": step_text})

    # 3. Task instructions
    task_text = (
        "\n======================================================================\n"
        "YOUR TASK\n"
        "======================================================================\n"
        "Using the vision walk transcript and screenshots above:\n\n"
        "1. Identify which workflow stages are present:\n"
        "   login / navigate / sort / filter / download / expect_download\n\n"
        "2. Group the walk steps into those stages.\n\n"
        "3. For each stage write:\n"
        "   - system_prompt -- agent role + website name + closing sentence\n"
        "   - act[]         -- specific, atomic, production-ready instructions\n"
        "                     (use {{PLACEHOLDER}} for all dynamic values)\n"
        "   - verify        -- a meaningful verification check (Shape A or B);\n"
        "                     NEVER leave as {} for login, navigate, filter, or download\n"
        "   - retry_count   -- quoted integer based on stage complexity\n"
        "   - reset_prompt  -- concrete recovery instruction for this stage\n\n"
        "Output ONLY the raw JSON object. Start with { and end with }.\n"
        "No markdown fences, no prose, no explanation outside the JSON."
    )
    content.append({"type": "text", "text": task_text})

    summary = (
        f"  Screenshots: {shots_loaded} included, {shots_skipped} failed to load, "
        f"{len(element_details) - len(selected_shots)} not selected (capped at {_MAX_SCREENSHOTS})"
    )
    return content, summary


# ---------------------------------------------------------------------------
# Strip markdown fences
# ---------------------------------------------------------------------------

def _strip_fences(text: str) -> str:
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fence:
        return fence.group(1).strip()
    if text.startswith("{"):
        return text
    brace = re.search(r"\{.*\}", text, re.DOTALL)
    if brace:
        return brace.group(0).strip()
    return text


# ---------------------------------------------------------------------------
# Core: call Bedrock and return the stages JSON
# ---------------------------------------------------------------------------

def generate_scenario_prompts(inputs: Dict[str, Any], max_retries: int = 3) -> Dict[str, Any]:
    """
    Calls Bedrock (Claude) to generate structured production prompts from
    the vision walk data and screenshots.

    Parameters
    ----------
    inputs      : Dict returned by load_scenario(). Must contain at minimum
                  'element_details', 'goal', and 'scenario_config'.
    max_retries : Number of Bedrock call attempts before raising.

    Returns
    -------
    dict : {"stages": {"login": {...}, "navigate": {...}, ...}}
    """
    client = _make_bedrock_client()

    print("  [prompt-gen] Building Bedrock message (interleaving screenshots + walk text) ...")
    content_blocks, screenshot_summary = build_prompt_generation_content(inputs)
    print(f"  [prompt-gen] {screenshot_summary}")
    print(f"  [prompt-gen] Total content blocks: {len(content_blocks)}")

    body = {
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens":        8192,
        "system":            _SYSTEM_PROMPT,
        "messages": [
            {"role": "user", "content": content_blocks}
        ],
    }

    last_exc = None
    for attempt in range(1, max_retries + 1):
        if attempt > 1:
            wait_s = 2 ** attempt
            print(f"  [prompt-gen] Retry {attempt}/{max_retries} in {wait_s}s ...")
            time.sleep(wait_s)

        raw_bytes = b""
        try:
            response = client.invoke_model(
                modelId=MODEL_ID,
                contentType="application/json",
                accept="application/json",
                body=json.dumps(body),
            )
            raw_bytes = response["body"].read()
            if not raw_bytes:
                raise RuntimeError("Bedrock returned an empty response body (silent throttle).")

            raw  = json.loads(raw_bytes)
            text = raw["content"][0]["text"].strip()
            text = _strip_fences(text)

            result = json.loads(text)

            # Normalise: wrap bare stage dict if the model omitted the "stages" key
            if "stages" not in result:
                result = {"stages": result}

            stages = result.get("stages", {})
            print(f"  [prompt-gen] Generated {len(stages)} stage(s): {', '.join(stages.keys())}")
            return result

        except Exception as exc:
            last_exc = exc
            preview  = raw_bytes[:400].decode("utf-8", errors="replace") if raw_bytes else "<empty>"
            print(f"  [prompt-gen] Attempt {attempt} failed: {type(exc).__name__}: {exc}")
            print(f"  [prompt-gen]   Raw preview: {preview}")
            if attempt == max_retries:
                raise RuntimeError(
                    f"[prompt-gen] All {max_retries} retries failed. Last error: {exc}"
                ) from exc

    raise RuntimeError(f"[prompt-gen] Unexpected exit. Last error: {last_exc}")


# ---------------------------------------------------------------------------
# Save generated prompts to a local JSON file
# ---------------------------------------------------------------------------

def save_prompts_to_file(
    scenario_id:  str,
    scenario_name: str,
    description:  str,
    version:      str,
    prompts_data: Dict[str, Any],
    output_dir:   str = "prompts",
    site_hints:   Optional[List[str]] = None,
    vision_hints: Optional[List[str]] = None,
    edge_cases:   Optional[List[str]] = None,
) -> str:
    """
    Saves the complete prompts payload to  prompts/<scenario_id>.json.
    Returns the absolute path to the written file.

    The saved JSON includes scenario metadata (site_hints, vision_hints,
    edge_cases) alongside the generated stages so downstream consumers
    have full context about how and why the prompts were written.
    """
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"{scenario_id}_prompt.json")

    payload = {
        "scenario_id":   scenario_id,
        "scenario_name": scenario_name,
        "description":   description,
        "version":       version,
        "generated_at":  datetime.now(timezone.utc).isoformat(),
        # -- Scenario configuration context ----------------------------
        # site_hints   : quirks sent to both the vision walk AND the script generator.
        # vision_hints : walk-time shortcuts (explain why certain steps differ from production).
        # edge_cases   : conditional behaviours the generated prompts must handle.
        "site_hints":         site_hints   or [],
        "vision_hints":       vision_hints or [],
        "edge_cases":         edge_cases   or [],
        # -- Generated stage prompts -----------------------------------
        "stages": prompts_data.get("stages", prompts_data),
    }

    # Custom prompts (check_no_results, edit_search_*, logout, etc.) are
    # flattened directly into the top-level payload -- no wrapper key.
    # Claude may place them inside "auxiliary_prompts" or directly at the
    # top level of its JSON response; handle both.
    extra = prompts_data.get("auxiliary_prompts") or {}
    payload.update({k: v for k, v in extra.items() if v})

    # Also promote any top-level custom keys Claude emitted directly
    # (e.g. "logout", "check_no_results") that are not reserved keys.
    _reserved = {"stages", "auxiliary_prompts"}
    for key, val in prompts_data.items():
        if key not in _reserved and key not in payload and val:
            payload[key] = val

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    return os.path.abspath(output_path)


# ---------------------------------------------------------------------------
# Full orchestration: generate -> save file -> push to DB
# ---------------------------------------------------------------------------

def run_prompt_generation(inputs: Dict[str, Any]) -> str:
    """
    Full pipeline:
      A. Call Bedrock (with screenshots + walk text) to generate stage prompts.
      B. Save to  prompts/<scenario_id>.json.
      C. Upsert to  documentai.scenario_prompts  (Postgres).

    Parameters
    ----------
    inputs : dict returned by load_scenario()

    Returns
    -------
    str : Absolute path to the saved JSON file.
    """
    scenario_config = inputs.get("scenario_config")
    scenario_id     = inputs.get("scenario_name", "unknown")
    scenario_name   = scenario_config.name if scenario_config else scenario_id
    description     = scenario_config._data.get("description", "") if scenario_config else ""
    version         = scenario_config._data.get("version", "1.0") if scenario_config else "1.0"

    site_hints   = scenario_config.get_site_hints()   if scenario_config else []
    vision_hints = scenario_config.get_vision_hints() if scenario_config else []
    edge_cases   = scenario_config.get_edge_cases()   if scenario_config else []

    # -- A: Generate via Bedrock (vision walk + screenshots) --------------
    print("  [prompt-gen] Calling Bedrock to analyse vision walk + screenshots ...")
    prompts_data = generate_scenario_prompts(inputs)

    # -- B: Save local JSON ------------------------------------------------
    file_path = save_prompts_to_file(
        scenario_id=scenario_id,
        scenario_name=scenario_name,
        description=description,
        version=version,
        prompts_data=prompts_data,
        site_hints=site_hints,
        vision_hints=vision_hints,
        edge_cases=edge_cases,
    )
    print(f"  [prompt-gen] Saved -> {file_path}")

    # -- C: Upsert to Postgres ---------------------------------------------
    try:
        from utils.db_utils import save_scenario_prompts  # noqa: PLC0415
        row_id = save_scenario_prompts(
            scenario_id=scenario_id,
            scenario_name=scenario_name,
            description=description,
            version=version,
            prompts=prompts_data,
        )
        print(f"  [prompt-gen] Upserted to DB -> documentai.scenario_prompts  row id={row_id}")
    except Exception as db_exc:
        print(
            f"  [prompt-gen] WARNING: DB upsert failed "
            f"(local JSON is still saved): {db_exc}"
        )

    return file_path
