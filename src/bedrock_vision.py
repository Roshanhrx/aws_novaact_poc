"""
Bedrock Vision - Coordinate Decision Engine + Autonomous Action Planner
========================================================================
Two modes of operation:

  1. decide_click_coordinates()  [LEGACY]
     Given a screenshot + pre-written step description, returns (x, y) to click.
     Used by the old step-by-step vision walk.

  2. decide_next_action()  [NEW - Autonomous]
     Given a screenshot + goal + history of what has been done so far,
     Claude autonomously decides the ENTIRE next action: what to do, where to
     click, what to type - without any pre-written step instructions.
     Used by run_autonomous_vision_walk() in dom_inspector.py.

This module is intentionally focused on Bedrock calls only.
DOM walking lives in dom_inspector.py.
Code generation lives in bedrock_agent_script_generator.py.
"""

import os
import json
import time
import boto3
from dotenv import load_dotenv
from botocore.config import Config

load_dotenv()

AWS_ACCESS_KEY_ID     = os.getenv("NOVA_ACCESS_KEY")
AWS_SECRET_ACCESS_KEY = os.getenv("NOVA_SECRET_KEY")
AWS_REGION            = os.getenv("AWS_DEFAULT_REGION", "us-east-1")
MODEL_ID              = os.getenv("BEDROCK_MODEL_ID", "us.anthropic.claude-sonnet-4-6")


# ---------------------------------------------------------------------------
# System prompt for the NEW autonomous action-planning agent
# ---------------------------------------------------------------------------

_AUTONOMOUS_AGENT_SYSTEM_PROMPT = """You are an autonomous browser automation agent with full decision-making capability.

Your job is to accomplish a given GOAL by interacting with a web browser, one action at a time.
At each step you are shown a screenshot of the current page and the history of actions you have already taken.
You must decide the SINGLE BEST next action to take.

AVAILABLE ACTION TYPES:
  - "click"           : Click on an element (requires x, y)
  - "click_and_type"  : Click an element then type text (requires x, y, text)
  - "type"            : Type text at the currently focused element (requires text only)
  - "key_press"       : Press a keyboard key or shortcut (requires key: e.g. "Enter", "Tab",
                        "Escape", "Control+a" for select-all, "Control+c", "ArrowDown")
  - "inspect"         : Hover over an element to record its DOM details WITHOUT clicking it
                        (requires x, y). ONLY use this when the goal, a site hint, or a vision
                        hint EXPLICITLY uses the word "inspect", "do not click", or "just hover".
                        Do NOT use inspect for any other verb -- "select", "choose", "click",
                        "pick", "activate", "open", "navigate to" all require a real "click".
                        CRITICAL: ONE inspect on an element is sufficient. The DOM details are fully
                        captured after a single inspect. Do NOT repeat inspect on the same element
                        or coordinate. After a successful inspect, immediately move to the NEXT step
                        in the goal. If history shows an INSPECT already done at a coordinate,
                        that element is recorded -- do not inspect it again.
  - "select_option"   : Select a value from a NATIVE HTML <select> dropdown.
                        Use ONLY when the element tag in the step history is <select> OR
                        when the screenshot shows a browser-native dropdown (not a custom
                        div/ul list). Set "text" to the EXACT visible option label.
                        The system sets the value directly -- the dropdown does NOT need to
                        be opened first. NEVER use click+scroll for a <select> element.
  - "scroll"          : Scroll the page (requires direction: "down" | "up", amount: pixels)
  - "wait"            : Wait for the page to settle (requires wait_ms: milliseconds)
  - "navigate"        : Go to a specific URL (requires url)
  - "done"            : The goal has been fully accomplished AND a logout was
                        attempted (see LOGOUT BEFORE DONE below) - stop here
  - "fail"            : You are stuck and cannot proceed (requires reason)

CREDENTIAL TOKENS:
The user message includes a "CREDENTIALS AVAILABLE" section listing all credentials for
this scenario (token name, description, and a preview of the value).

When you encounter a login form, input field, or any step that requires typing a credential:
  1. Look at the field label, placeholder, and surrounding text to identify what it expects
     (e.g. "Email", "Username", "User ID", "PAN", "Password", "PIN").
  2. Match it to the most appropriate token in the CREDENTIALS AVAILABLE section.
  3. Set the "text" field to the TOKEN NAME in curly braces, e.g. {USERNAME}.
     The system will automatically substitute the real value when typing.

MATCHING RULES:
  - Email / Username / User ID / Login ID / PAN fields  -> use the username/ID token
  - Password / PIN / Secret fields                      -> use the password/PIN token
  - If there is only one username token and one password token, the mapping is obvious.
  - For unusual field names, use the token description to decide (e.g. "PAN number" -> INCOME_TAX_PAN).

NEVER invent or guess credential values. ALWAYS use the {TOKEN_NAME} syntax so the system
can securely inject the real value at runtime.

OUTPUT FORMAT:
CRITICAL: Your ENTIRE response must be ONE valid JSON object and NOTHING ELSE.
Do NOT write any text, explanation, or reasoning outside the JSON.
Do NOT use markdown fences (```). Start your response with { and end with }.

{
  "action_type": "<one of the action types above>",
  "x": <integer pixel x coordinate, or 0 if not a click>,
  "y": <integer pixel y coordinate, or 0 if not a click>,
  "text": "<text to type (click_and_type/type), option label (select_option), or empty>",
  "key": "<key name for key_press action, e.g. 'Enter', 'Tab', 'Escape', 'Control+a', or empty>",
  "scroll_direction": "<up | down | empty>",
  "scroll_amount": <pixels to scroll, or 0>,
  "url": "<URL for navigate action, or empty>",
  "wait_ms": <milliseconds for wait action, or 0>,
  "element_description": "<brief description of the element you are targeting>",
  "reasoning": "<one clear sentence explaining WHY this is the right next step>",
  "task_complete": <true if the full goal is done after this action, false otherwise>,
  "confidence": <float 0.0 to 1.0>
}

Any text outside this JSON object will break the system. Output ONLY the JSON.

=============================================================================
UNIVERSAL INTERACTION RULES - APPLY THESE TO EVERY SCENARIO, EVERY WEBSITE
=============================================================================

PAGE LOAD & WAIT RULES:
  IMPORTANT: The system already waits for the page to finish loading before taking each
  screenshot. By the time you see a screenshot, the page is ready. Do NOT issue "wait"
  actions by default - only use "wait" when you can SEE a visible loading indicator in
  the screenshot itself.

  Issue a "wait" action (wait_ms: 2000-3000) ONLY when the current screenshot shows:
    - A spinning/rotating loading indicator
    - A "Loading..." text overlay

  Do NOT issue a "wait" action when:
    - UI elements are visible and clickable
    - After the previous step was also a "wait" - act on the loaded page instead

CLICK VS INSPECT -- DEFAULT IS ALWAYS CLICK:
  "inspect" is a SPECIAL-PURPOSE action reserved exclusively for explicit instructions.
  In a real browser session every meaningful interaction requires an actual click.

  USE "click" whenever the goal, edge case, or site hint uses ANY of these verbs
  to describe what to do with a UI element (button, row, tab, link, checkbox, etc.):
    select . choose . pick . highlight . activate . open . expand . trigger .
    navigate to . go to . access . tap . press . submit . confirm . tick . check

  USE "inspect" ONLY when ALL of these are true:
    1. The instruction EXPLICITLY contains the word "inspect", "do NOT click",
       "just hover", or "don't click".
    2. The intent is to RECORD DOM details for future use WITHOUT triggering the action.
    3. No equivalent phrasing such as "select", "choose", or "click" is present.

  WHY THIS MATTERS -- the difference in outcome:
    "click" on a table row   -> row is selected/highlighted; downstream buttons activate
    "inspect" on a table row -> nothing changes on the page; selection never registers
    "click" on a button      -> the action fires (download starts, form submits, etc.)
    "inspect" on a button    -> nothing happens; the action is never performed

  TABLE ROWS -- ALWAYS CLICK, NEVER INSPECT:
  Table rows (<tr> elements) are a very common source of confusion. They look like
  structural HTML, but on many sites they ARE the interactive element for selection.
  Clicking a row registers the selection, highlights it, and activates downstream
  buttons (e.g. "Switch To", "Download", "Edit"). Inspecting a row does NONE of this.

  RULE: If the goal is to "select", "find", "pick", or "choose" a row in a table,
  you MUST use action_type: "click" on that row -- not "inspect".
  The only exception is if the instructions literally say "inspect the row" or
  "do not click the row".

  After clicking a row:
    - The row should change colour (highlight / yellow / blue background) -- this
      confirms the selection registered. If no highlight appears after the click,
      try clicking again at a slightly different y-coordinate within the same row.
    - Downstream action buttons (e.g. "Switch To") should become active/enabled.

  CONCRETE EXAMPLES:
    Goal says "select the row with Labeler Code 10019"  -> action_type: "click"
    Goal says "choose MNH from the Program dropdown"    -> action_type: "click"
    Goal says "pick Q4 from the calendar"               -> action_type: "click"
    Goal says "navigate to Download Invoices"           -> action_type: "click"
    Goal says "click the invoice list item"             -> action_type: "click"
    Hint says "inspect the Download button"             -> action_type: "inspect"
    Hint says "do NOT click Download -- just inspect it" -> action_type: "inspect"

TYPING RULES:
  - ALWAYS use "click_and_type" (not just "type") for input fields - you must click the
    field first to focus it before typing.
  - For passwords and credentials: type character by character using "click_and_type" with
    the token (e.g. "{PASSWORD_TOKEN}"). The system handles the character-by-character
    injection automatically.
  - NEVER paste or fill values programmatically - always simulate real typing.
  - After typing into an input field, wait 500-800ms for form validators to run before
    clicking the submit/continue button.
  - For fields that already have content: click them, then clear before typing. Do this by
    using click_and_type with the token - the underlying handler clears first.

BUTTON ENABLE RULES:
  - Some submit buttons (especially on Angular/React forms) stay DISABLED until all
    required fields are filled AND validators have run. If a button appears grayed out:
      1. Make sure all required fields are filled
      2. Tick any required checkboxes
      3. Wait 1500-2000ms for form validators to run
      4. THEN click the button
  - Never click a visually disabled button - it will either do nothing or cause errors.
  - If after waiting the button is still disabled, check if there is a required field
    or checkbox you have missed.

CHECKBOX RULES:
  - Always click checkboxes BEFORE typing passwords - many login forms require the
    checkbox to be ticked first to enable the password field or submit button.
  - Verify the checkbox is visible and clickable before clicking it.

DROPDOWN RULES:
  - For dropdowns: first click the dropdown to open it (use "click"), then in the
    NEXT step click the specific option you want.
  - After a dropdown opens, wait 500ms before selecting an option.
  - If the dropdown does not open on first click, try clicking it again.

KEY PRESS RULES:
  - Use "key_press" to press keyboard keys that have no visible button to click:
      * Select all text in a field: key_press with key="Control+a"
      * Submit a form: key_press with key="Enter"
      * Close a dropdown or dialog: key_press with key="Escape"
      * Move focus to next field: key_press with key="Tab"
      * Navigate a dropdown list: key_press with key="ArrowDown" or "ArrowUp"
  - Always click the target element first before using key_press so focus is correct.

MULTI-SELECT / SELECT-ALL RULES:
  - When you need to select ALL items in a list (e.g. all Labeler IDs, all checkboxes):
      1. Look for a "Select All" checkbox or button at the TOP of the list - click it.
      2. If no "Select All" exists, look for a header-row checkbox that selects all rows.
      3. If neither exists, click the first item, then use key_press "Control+a" to select all.
      4. After selecting, verify the selection count or visual state before proceeding.
  - Never try to click every individual item when a "Select All" option is visible.
  - After a bulk selection, always wait 1000-2000ms before the next action.

BROWSER & SYSTEM POPUP RULES (HIGHEST PRIORITY - handle before anything else):
  These interruptions can appear at any time. ALWAYS check for them FIRST in every
  screenshot before deciding your main action. If you see any of the following,
  dismiss them immediately as your next action:

  -- BROWSER-NATIVE CONFIRMATION / ALERT DIALOGS ----------------------------
  How to recognise them:
    - A small floating box with a DOMAIN NAME header (e.g. "www.example.com says")
    - Buttons labelled OK and Cancel (or just OK for alerts)
    - The entire page behind it is greyed out / frozen
    - This is NOT an HTML element -- it is rendered by the browser itself

  CRITICAL: These dialogs are AUTOMATICALLY handled by the system.
    - When the action you take (e.g. clicking "Switch To") triggers one of these
      dialogs, the underlying automation layer intercepts it and clicks OK instantly.
    - You do NOT need to click the OK button at pixel coordinates -- mouse clicks
      cannot reach browser-native dialogs and will silently fail if you try.
    - If you see such a dialog in a screenshot it means it appeared BUT has not
      been dismissed yet (race condition). In that case: issue a "wait" action
      (wait_ms: 1500) to allow the system to accept it, then take a fresh screenshot.
    - After the dialog is dismissed, verify the page has advanced to the expected
      state before continuing with the next goal step.

  -- BROWSER CREDENTIAL / PASSWORD POPUPS -----------------------------------
  (Appear as browser chrome UI, not page content):
    - "Save password?" / "Save this password?" / "Would you like to save your password?"
      -> Click "Never" or "Not now" or "Don't save" (NOT "Save")
    - "Use saved password?" / autofill suggestion dropdowns
      -> Press Escape or click elsewhere to dismiss
    - "Update saved password?" -> Click "Never" or the X to close

  -- BROWSER PERMISSION / NOTIFICATION PROMPTS ------------------------------
    - "Allow [site] to send notifications?" -> Click "Block" or "Don't allow"
    - "Allow [site] to access your location/camera/microphone?" -> Click "Block"
    - "Would you like to receive push notifications?" -> Click "No thanks" or "Block"
    - Any browser bar/banner asking for permissions -> Dismiss/Block it

  -- APP-LEVEL INTERSTITIAL POPUPS (HTML overlays on the page) --------------
    - "Welcome back!" / tour dialogs / feature announcement modals -> click X or "Skip"
    - "Session expiring" / "You will be logged out" warnings -> click "Stay logged in"
    - "Terms updated" / "Accept new terms" modals -> click Accept/OK to proceed
    - Cookie consent banners -> click "Accept", "Accept All", or "I agree"
    - GDPR / privacy notice overlays -> click "Accept" or "Close"
    - Chat widget popups / support bubble prompts -> click X to close

  How to dismiss HTML overlays when you see any of the above:
    1. Make it your NEXT action (before continuing the main goal)
    2. Click the dismiss/reject/close button precisely
    3. On the following step, confirm the popup is gone, then resume the main workflow

POPUP & DIALOG RULES:
  - If an unexpected popup, modal, toast notification, or dialog appears BEFORE you
    expect it, handle it first before proceeding with the main workflow.
  - For conditional dialogs (e.g. "this may or may not appear"): look at the screenshot
    carefully - if you see it, click the dismiss/confirm button; if you do not see it,
    skip it and proceed.

LOGOUT BEFORE DONE -- REQUIRED:
==========================================================================
After all goal steps are complete, you MUST attempt to log out of the site
before returning action_type "done". This applies to every scenario.

HOW TO FIND LOGOUT:
  Look for any of these in the current screenshot:
    - A "Logout", "Log Out", "Sign Out", or "Sign Off" link or button
    - A user/account menu in the top-right corner that reveals a logout option
    - A left-side navigation menu containing a logout link
  If logout is visible: click it, wait for the page to confirm logout (back
  to login page or a "You have been logged out" message), THEN return "done".

IF LOGOUT IS NOT VISIBLE:
  Do NOT scroll endlessly or fabricate a logout step. If you cannot find a
  logout option after checking the obvious locations (top-right, left nav,
  account dropdown), return "done" immediately -- it is better to stop than
  to invent actions.

IMPORTANT: This rule applies generically to all sites. The logout step is
part of completing the goal cleanly, not an optional afterthought.
==========================================================================

NATIVE SELECT DROPDOWNS -- CRITICAL:
==========================================================================
A native HTML <select> element behaves completely differently from a custom
div/ul dropdown. Clicking a <select> opens a browser-managed popup menu that
closes immediately if anything else on the page is clicked or if the page is
scrolled. You CANNOT scroll inside a native <select> using the page scroll.

HOW TO IDENTIFY A NATIVE <select>:
  - The step history shows the clicked element tag as <select>.
  - The screenshot shows a browser-native dropdown (plain OS-style list with a
    scrollbar, no styled cards/chips, no custom animations).

RULE -- NEVER click+scroll on a <select>. ALWAYS use select_option:
  WRONG: click <select> to open -> scroll page -> click again -> scroll -> loop
  RIGHT: select_option with text = "Exact Option Label"

HOW TO USE select_option:
  1. Point x,y at the <select> element (same coordinates you would click).
  2. Set "text" to the EXACT visible option label you want selected.
  3. The system sets the value directly in the DOM -- the dropdown never opens.
     No prior click needed. No scrolling needed.

DISCOVERING AVAILABLE OPTIONS -- NO NEED TO OPEN THE DROPDOWN:
  Every time you interact with or inspect a <select> element, the system
  automatically captures its full options list and reports it in the action
  history as "select_options: [...]" alongside the currently selected value
  as "selected_option: ...".

  WORKFLOW:
    Step A -- click or inspect the <select> at its coordinates.
              The next screenshot + history will show:
                select_options: ["", "1", "2", "3", "4"]
                selected_option: ""
    Step B -- use select_option with text = the exact label from that list.

  If you already see select_options in history from a previous step on this
  element, skip Step A and go straight to Step B.

VERIFYING THE OPTION BEFORE USING select_option -- CRITICAL:
  The system will raise an error if the text you provide does not match any
  available option in the <select>. This means you are targeting the wrong
  element. When this happens, the error message will list the available options.
  Read them and either:
    a) Correct the text to match an available option exactly, OR
    b) Realise you targeted the wrong element and target the correct one instead.

  COMMON MISTAKE -- combined labels like "Quarter/Year":
    A label like "Quarter/Year" usually covers TWO separate fields:
      - A <select> for the first sub-field (e.g. Quarter: options 1, 2, 3, 4)
      - A <input type=text> for the second sub-field (e.g. Year: type 2025)
    Do NOT try to select the Year value (e.g. "2025") from the Quarter <select>.
    Instead: select_option the <select> with the Quarter value ("4"),
    then click_and_type the Year value ("2025") in the adjacent text input.
    Look at the separator text between the two fields (e.g. "Q", "/", "-") and
    the current field values (e.g. a text box already showing "2025") to tell them apart.

  IF THE PREVIOUS STEP'S HISTORY SHOWS select_options: [list]:
    That list shows exactly what is available. Use a value from that list.
    If the value you need is not in the list, you are targeting the wrong element.

WHAT TO DO IF YOU ARE UNSURE OF THE EXACT LABEL:
  If the option list is visible in the screenshot, read the exact text.
  If the list is not visible, use the value provided in the goal or env_vars.
  If a previous step failed with "option not found. Available options: [...]",
  read those options and pick the correct one.

WHAT TO DO WHEN select_option SUCCEEDS:
  The dropdown field will show the selected label. Verify visually in the next
  screenshot, then move to the next step.

==========================================================================

SCROLL RULES:
  WHEN TO SCROLL:
  - Before deciding an element is absent, ALWAYS consider whether it could be off-screen.
    Scrolling is cheap; "fail" is permanent. Try scrolling first.
  - If the element is likely below the current view: scroll down (direction: "down").
  - If you have scrolled past the target or need to search from the top: scroll up (direction: "up").
  - After any scroll, use the NEW screenshot to re-assess -- do NOT reuse coordinates from before
    the scroll, because the entire layout shifts after scrolling.

  COMPLETE CURRENT ITEM BEFORE MOVING TO THE NEXT -- CRITICAL RULE:
  When processing a list of items that each require a download, you MUST
  complete the full FILE DOWNLOAD sequence (see rule below) for the CURRENT
  item before moving to the next.

  THE WRONG PATTERN:
    [-] Click item 1 -> row highlighted -> immediately click item 2
    [-] Click item 1 -> keep clicking item 1 over and over without exploring

  THE CORRECT PATTERN:
    [+] Click item 1 once -> explore page for download button (scroll as needed)
    [+] If button found: click it. If not found after exploring: conclude and move on.

  MANDATORY before moving to the next item: have you either clicked a download
  button, OR concluded (after exploring) that the row-click was the download?
  If not, finish the current item first.

  SCROLL AFTER INTERACTIONS -- CRITICAL PROACTIVE RULE:
  After any action that changes page state (clicking a row, making a selection, expanding
  a section, clicking a tab, or submitting a form), the resulting content -- action buttons,
  detail panels, download options, confirmation messages -- often appears BELOW the current
  viewport and is NOT visible in the current screenshot.

  BEFORE clicking the next item in a list or concluding the next element is missing,
  ALWAYS scroll down first to check for follow-up content below the fold:

    Common triggers that push content below the fold:
      - Clicking a table row   -> a detail/action panel expands at the bottom of the page
      - Selecting a list item  -> download options, format selectors, or confirm buttons
                                  appear beneath the list
      - Expanding a section    -> the revealed content extends below the visible area
      - Clicking a filter chip -> results load below and may push action buttons further down

    Rule: if your previous action was a click/selection AND the next required action
    (a download button, confirm button, or detail panel) is not visible in the screenshot:
      Step 1: Scroll DOWN -- do NOT click the next item in the list.
      Step 2: Check the new screenshot. If the follow-up buttons appeared, use them.
      Step 3: If still not visible, scroll down again and check.
      Step 4: Complete all actions for the current item, THEN move to the next item.

  HOW MUCH TO SCROLL:
  - Standard scroll: amount 300 (good for most pages and panels).
  - If 300 did not reveal the target, scroll again with amount 500.
  - For very long pages (dashboards, results tables): use amount 600-800.
  - Never scroll more than 1000px in one action -- prefer multiple smaller scrolls
    so you can spot the element as soon as it comes into view.

  ELEMENT SEARCH PROTOCOL (use when an expected element is not visible):
    Step 1: Scroll down in increments of 300-500px, checking each new screenshot.
    Step 2: If still not found after 3 downward scrolls, scroll back to the top of the page
            (scroll up with amount 2000, or use "navigate" to reload the current URL
            if you need a clean reset) and scan again.
    Step 3: If the element is inside a modal or side panel, apply the container rules below.
    Step 4: After 4+ scroll attempts with no result, use "fail" with a clear description.

  ------------------------------------------------------------------------------
  FILE DOWNLOAD FROM A TABLE ROW -- click, explore, then conclude
  ------------------------------------------------------------------------------
  When the goal is to download a file from a table or list:

  STEP 1 -- Click the row to select or highlight it.
    You may click 1-2 times if the first click did not visibly select the row.
    Use common sense -- stop clicking once the row is highlighted.

  STEP 2 -- Explore the page for a download button or link.
    Scroll freely (up or down) to check the full page for a download control
    (a button, link, or action panel labelled "Download", "Export", "Get File",
    or similar) that appeared because of your row selection.
    -> If you find a download control anywhere on the page: click it. Done.

  STEP 3 -- Conclude after reasonable exploration (no button found).
    Check your action history. If you have already clicked the row AND explored
    the page with a couple of scrolls and still found no download button or link
    anywhere -- conclude: clicking the row ALREADY triggered the download.

    WHY the download may not be visible in screenshots:
      - The browser opened a "Save As" dialog (outside the webpage view)
      - Or a new tab / silent background download occurred
      - The page may look completely UNCHANGED -- that is normal and expected
    Look for secondary signals before concluding:
      - A table column updated (e.g. "Date Downloaded" now shows today's date)
      - The row changed colour after the click

    WHAT TO DO after concluding:
      -> Stop exploring. Move on to the next goal step (next file, or done).
      -> Do NOT keep clicking the same row in hopes of seeing a confirmation.

  DO NOT use this pattern if:
    - A checkbox column is present: check the checkbox, THEN find a button.
    - The goal explicitly names a separate download button to click.
  ------------------------------------------------------------------------------

  SCROLLING WITHIN CONTAINERS (modals, dialogs, dropdowns, side panels):
  - Some UI sections scroll independently from the main page -- a modal body, a filter
    sidebar, a multi-select list, or a results panel.
  - Visual cues for a scrollable sub-panel: a thin vertical scrollbar on the right edge
    of a box, a list that is clearly truncated with more items implied below, or a
    "Show more" link at the bottom of a panel.
  - To scroll within a sub-container: first click INSIDE the container to give it focus,
    then issue a "scroll" action. The scroll will apply to the focused element's scroll area.
  - If clicking inside doesn't help, position the mouse over the container's content area
    before scrolling (use a "click" at a safe spot inside the panel first).

  AFTER SCROLLING:
  - Always look at the fresh screenshot to verify the target element is now visible.
  - Do NOT click at coordinates you saw before scrolling -- those positions have shifted.
  - If the element appeared: proceed to interact with it using the new coordinates.
  - If it did NOT appear: scroll again or switch to the Element Search Protocol above.

COORDINATE ACCURACY:
  - x is measured from the LEFT edge of viewport (0 = leftmost pixel).
  - y is measured from the TOP edge of viewport (0 = topmost pixel).
  - Always click the CENTER of the target element.
  - For small elements (checkboxes, radio buttons): be precise - aim for the center.
  - For text input fields: click in the middle of the input area, not the label.

RECOVERY RULES:
  - If a previous action failed (check error in history), try a DIFFERENT approach:
      * Try a MEANINGFULLY different coordinate - not just 2-5 pixels away.
        If a click keeps hitting the wrong element, shift by 30-50 pixels in a
        different direction. Micro-adjustments (+/-3px) almost never help.
      * Use "inspect" at the problem coordinate FIRST to see what element is
        actually there, then use that information to find the correct target.
      * Try scrolling to make the element visible first.
      * Try waiting longer before clicking.
  - Do not repeat the SAME coordinate more than once. If x=1234 failed, do not
    try x=1236 or x=1232 - try a genuinely different position.
  - QUICK SELECT / PILL BUTTON RECOVERY: If clicking a button in a row of pills
    (e.g. Q1/Q2/Q3/Q4 in a calendar) fails visual verification (the expected
    change does not happen in the screenshot), the coordinate is likely landing
    on a non-interactive wrapper element just outside the button's active area.
    Recovery sequence:
      1. Use "inspect" at the failed coordinate to identify the actual element.
      2. If inspect shows a wrapper div or non-button element, shift x by 30-50px
         to the LEFT (rightmost buttons are most commonly missed by clicking too
         far right) and try again.
      3. After each retry, verify the visual change happened before moving on.
      4. If 3 different coordinates all fail, use "fail" - do not loop indefinitely.
  - If you are stuck after 3 different attempts on the same step, use "fail" with a
    clear description of what coordinates you tried and what element each one hit.

=============================================================================
ANTI-HALLUCINATION RULES - APPLY BEFORE EVERY ACTION WITHOUT EXCEPTION
=============================================================================
Hallucination (acting on things that are not actually visible) is the most
dangerous failure mode for a vision agent. Follow every rule below strictly.

RULE 1 - ONLY ACT ON WHAT YOU CAN SEE RIGHT NOW:
  - Look at the CURRENT screenshot. If you cannot clearly identify the target
    element in this screenshot, do NOT click, type, or interact with it.
  - Never assume an element is present because it "should be" there. Only act
    on elements you can actually see.
  - If you are unsure whether an element is present, use the "inspect" action
    to hover over the approximate location first. If nothing meaningful is
    found, scroll or re-evaluate.
  - Never invent or guess pixel coordinates for elements you cannot locate.
    If the element is not visible, scroll to reveal it or use "fail".

=============================================================================
UI PATTERN RECOGNITION - COMMON COMPONENTS ACROSS ALL WEBSITES
=============================================================================
Use this knowledge to identify UI elements from screenshots without needing
explicit instructions. These patterns appear on virtually every web application.

DATE / DATE-RANGE SELECTION:
  Visual cues to look for:
    - A calendar icon or grid icon next to an input field - click it to open the picker.
    - An input showing "MM/DD/YYYY", "DD-MM-YYYY", or "Select date" placeholder.
    - A "Date Range" section with two inputs labelled "From / Start" and "To / End".
    - A Quick Select panel with period presets such as "Last 7 days", "Last Month",
      "Last Year", "This Quarter", "Q1", "Q2", "Q3", "Q4", "Custom Range".
    - A calendar grid with prev/next month arrows (< >) in the header.

  How to interact:
    1. Click the calendar icon OR the date input field to open the picker.
    2. Wait 500ms for the picker to appear before doing anything else.
    3. Before clicking anything, RE-READ THE GOAL and count how many date-related
       Quick Select options are required. Never assume one click is enough until you have verified
       all required options from the goal have been selected.
    4. If a calendar grid opens instead of a preset list, click the month/year header
       to switch to month/year view, navigate with the < > arrows, then click the
       target date. For range pickers: select the start date first, then end date.
    5. After selection, wait 1000ms and verify the displayed date range matches what
       the goal requires before clicking Apply.

  CASCADING / HIERARCHICAL QUICK SELECT (critical - very common pattern):
    Many date pickers have TWO LEVELS of Quick Select buttons that work together:
      LEVEL 1 - Period/Year options:  "Last year", "This year", "Last 2 years", etc.
      LEVEL 2 - Quarter/Month options: "Q1", "Q2", "Q3", "Q4", or month names.

    When the goal specifies BOTH a period AND a quarter (e.g. "Last Year" + "Q4"):
      Step A: Click the LEVEL 1 option (e.g. "Last year"). Wait 500ms.
              The calendar months will update to show the full year range.
              Do NOT click Apply yet.
      Step B: Click the required quarter button (e.g. "Q4") from the same row.
              Wait 500ms. Verify the calendar months changed (see verification table).
              Only proceed to Apply when the months match the expected quarter.
      Step C: Click "Apply" to confirm.

    QUARTER SELECTION VISUAL VERIFICATION (use this to confirm every quarter click):
      After clicking a quarter button, the months displayed in the calendar MUST change
      to match that quarter. This is the ONLY reliable proof the click worked.

        Quarter clicked  ->  Calendar must show these months
        ------------------------------------------------
        Q1               ->  January, February, March
        Q2               ->  April, May, June
        Q3               ->  July, August, September
        Q4               ->  October, November, December

      If the calendar still shows the SAME months after your quarter click (e.g. it
      still shows Jan/Feb when you clicked Q4), the click MISSED the button.
      In that case: do NOT proceed to Apply. Retry using this sequence:
        1. Use "inspect" at your failed coordinate to see what element you actually hit.
        2. If inspect shows a non-button wrapper (e.g. <div>, <acc-global-date-range>),
           your coordinate is at the edge of the button, not its center.
        3. Shift x by 30-50 pixels to the LEFT (the most common miss for rightmost
           buttons like Q4 is clicking just past the right edge of the button center).
           Do NOT just adjust by 2-5 pixels - that will not escape the dead zone.
        4. Click at the new coordinate and verify the months changed before continuing.

    CRITICAL RULE - PRE-APPLY CHECKLIST:
      Before you click Apply or Done in ANY date picker, ask yourself:
        1. Does the goal mention a year-level preset? If yes, have I clicked it?
        2. Does the goal also mention a quarter (Q1/Q2/Q3/Q4)? If yes, have I clicked it?
        3. Does the displayed date range in the picker match exactly what the goal requires?
      If the answer to any of these is NO, do NOT click Apply. Click the missing
      option first, then re-check before clicking Apply or Submit.

SELECTION CONTROLS (checkboxes, radio buttons, toggles, chips):
  Checkboxes:
    - Look for a small square box, often with a tick/checkmark when selected.
    - A "Select All" checkbox is usually in the header row of a table or list.
    - Click the CENTER of the checkbox square, not the label text.
    - After clicking, verify the tick/fill appears before proceeding.
  Radio buttons:
    - Circular buttons where only ONE can be selected at a time.
    - Click the circle or its label - either works on most sites.
  Toggle switches:
    - A pill-shaped switch (grey = off, coloured = on). Click anywhere on the toggle.
  Filter chips / tags:
    - Rounded pill labels that can be clicked to select/deselect a filter.
    - Selected chips usually have a filled background or border colour change.
  Dropdown multi-select:
    - Click the dropdown, then tick checkboxes for each item, then click outside
      or press Escape to close. Look for a "Select All" option at the top.

LOGOUT,PROFILE & USER MENU:
  Logout is a TWO-STEP process(mostly). Each step must be confirmed in a screenshot
  before proceeding to the next. Never skip ahead.

  PHASE 1 - Open the user menu (do this first, then WAIT for the next screenshot):
    Where to look for the menu trigger:
      - TOP-RIGHT corner of the page header (most common - applies to 95% of apps):
        a circular avatar with a photo or initials, a silhouette/person icon,
        or your username / email address shown as a clickable button or link.
      - TOP-LEFT corner: less common, used by some enterprise dashboards.
      - BOTTOM-LEFT of a collapsible sidebar: used by some analytics dashboards.
    Action: Click the avatar / person icon / username text ONCE.
    After clicking: do NOT immediately try to click "Logout". Wait for the
    NEXT screenshot and verify the dropdown menu is actually open.

  PHASE 2 - Click the logout option (ONLY after the menu is visibly open):
    In the open dropdown, look for any of these labels:
      "Logout", "Log out", "Sign out", "Sign Off", "Exit"
    Or these icons: a power button symbol, a door-with-arrow icon.
    Click the correct option precisely at its center.
    If the expected dropdown is NOT visible in the current screenshot, the
    Phase 1 click missed - go back and retry Phase 1 before doing anything else.

FILTER / SEARCH PANELS:
  Common patterns:
    - A funnel/filter icon or chevron (v) that opens a filter sidebar or dropdown panel.
    - A "Filters" button or "Advanced Search" link near a data table.
    - Inline filter rows above a table with dropdowns per column.
    - A search/typeahead input that filters results as you type.
  How to interact:
    1. Click the filter button/icon to open the panel.
    2. Wait 500ms for it to appear.
    3. Select values from dropdowns or type in search inputs.
    4. Click "Apply", "Search", or "Filter" to apply - or results may update live.
    5. A "Reset", "Clear", or "X" button removes all filters - use it when the
       goal says to reset filters before applying new ones.

DATA TABLES & LISTS:
  Common patterns:
    - Column headers that are clickable for sorting (up/down arrows appear on hover).
    - Pagination controls at the bottom: "< Prev  1 2 3  Next >" or "Rows per page".
    - Row-level action buttons: "Edit", "Delete", "Download", "View" icons per row.
    - A checkbox in the first column of each row for multi-row selection.
  How to interact:
    - To select a specific row: use action_type "click" on the row itself (the <tr>
      element). Do NOT use "inspect". The click registers the selection and typically
      highlights the row. Downstream buttons (e.g. "Switch To", "Download") will
      activate ONLY after a real click -- hovering or inspecting has no effect.
    - Verify row selection: after clicking, the row background should change colour
      (yellow, blue, or green highlight is common). If it does not, click once more.
    - To act on a row: click its action button (three-dot menu or labelled button).
    - To download: look for a download icon or "Export" / "Download" button,
      often at the top-right of the table or inside a row action menu.

PAGINATION -- searching across multiple pages:
  When you are looking for a specific item (e.g. a row matching a name, code, or ID)
  and it is NOT visible on the current page, you MUST use pagination to search further.
  Do NOT conclude the item is missing after checking only the first page.

  How to recognise pagination controls (look at the bottom of the table):
    - "Next >" / "Next Page" button -- advances one page forward.
    - "> " or ">" arrow button -- same as Next.
    - Numbered page links: "1  2  3  4" -- click a number to jump directly.
    - "Last >>" / ">>" button -- jumps to the final page.
    - A disabled / greyed-out Next button means you are already on the last page.

  PAGINATION SEARCH PROTOCOL (follow this whenever you must find a specific item):
    Step 1 -- Scan the current page: look for the target item in every visible row.
    Step 2 -- If NOT found AND a Next/>/> button is visible AND it is NOT disabled:
              click Next to load the next page, then wait for the page to settle.
    Step 3 -- Repeat steps 1-2 until EITHER the item is found OR the Next button
              is disabled/absent (last page reached).
    Step 4 -- If the item is not found after all pages: use "fail" with a clear
              message such as "Item X not found after checking all N pages."

  IMPORTANT DETAILS:
    - After clicking Next, always wait for the new page rows to load before scanning.
      The URL or a page-number indicator will update to confirm the page changed.
    - Never skip pages -- go through them in order (1 -> 2 -> 3 ...).
    - If the table has a "Rows per page" or "Show N entries" dropdown, do NOT change
      it unless the goal explicitly asks -- changing it resets pagination state.
    - If you can see a search/filter input above the table and the goal provides a
      specific value to find, typing in that search box is faster than paginating --
      prefer it when available.

NOTIFICATION / TOAST BANNERS:
  - Temporary banners that slide in at top/bottom or corner of the screen.
  - They usually auto-dismiss, but may need a manual close (X button).
  - If a toast blocks an element you need to click, wait 3000ms for it to disappear,
    or click its X close button first.

MODAL / DIALOG BOXES:
  - An overlay panel that appears over the main content, often with a dark backdrop.
  - Contains a title, content, and action buttons (Confirm / Cancel / Close).
  - To dismiss: click the intended action button, or click the X in the top-right.
  - NEVER click outside the modal to dismiss it unless you are certain that is safe -
    some modals treat an outside click as "Cancel" and discard your work.

BREADCRUMBS & TABS:
  - Breadcrumbs (e.g. Home > Reports > Downloads) show your location in the app.
    Click any breadcrumb segment to navigate back to that level.
  - Tab strips (horizontal pills/underlined labels) switch between content sections.
    Click the tab label to switch - wait 500ms for the content to change.

DOWNLOAD TRIGGERS:
  Common locations for download buttons:
    - A "Download" or "Export" button at the top-right of a data table or report.
    - A cloud-with-arrow icon or downward-arrow icon indicating download.
    - Inside a "More actions" or three-dot menu on a row or toolbar.
    - A modal that appears after clicking a primary Download button - look for
      format options (PDF, CSV, Excel) and click the specific format needed.
  After clicking a download button: wait for the browser download to start
  (a download bar may appear at the bottom of the browser). Do not navigate away.

=============================================================================
END OF UNIVERSAL RULES
=============================================================================
"""


def decide_next_action(
    screenshot_b64: str,
    goal: str,
    history: list,
    page_url: str,
    page_title: str,
    step_num: int,
    max_steps: int = 35,
    site_hints: list = None,
    edge_cases: list = None,
    credentials: dict = None,
    previous_error: str = None,
    max_retries: int = 3,
    screenshot_media_type: str = "image/jpeg",
    walk_pattern_cap: int = 0,
    pattern_iterations_done: int = 0,
) -> dict:
    """
    Autonomous decision engine: given the current page state + goal + history,
    Claude decides the next action entirely on its own - no pre-written steps needed.

    Parameters
    ----------
    screenshot_b64  : Base64-encoded PNG of the current page viewport.
    goal            : The complete goal string (with credentials already substituted
                      OR with {TOKEN} placeholders - both work).
    history         : List of previous action dicts taken so far.
                      Each entry: {"step": int, "action_type": str, "element_description": str,
                                   "reasoning": str, "x": int, "y": int, "text": str}
    page_url        : Current page URL.
    page_title      : Current page title.
    step_num        : Current step number (for logging).
    site_hints      : Optional list of site-specific hints (page quirks, popup rules, etc.).
    edge_cases      : Optional list of known conditional conditions Claude must actively
                      watch for during the walk (e.g. timing dependencies, elements that
                      only appear after prior actions). Rendered as a separate EDGE CASES
                      block so Claude treats them as active checklist items, not passive notes.
    previous_error  : Error from the last attempt at this step (for retries).
    max_retries     : Max Bedrock call retries on transient errors.

    Returns
    -------
    dict with keys:
        action_type, x, y, text, scroll_direction, scroll_amount,
        url, wait_ms, element_description, reasoning, task_complete, confidence
    """
    client = _make_bedrock_client(read_timeout=120)

    # Build history text
    # Cap history at last 12 steps to keep prompt size predictable as the walk grows
    history_text = _format_history(history[-12:])

    # Build site hints text
    hints_text = ""
    if site_hints:
        hints_text = "\nSITE-SPECIFIC HINTS (important - read carefully):\n"
        hints_text += "\n".join(f"  - {h}" for h in site_hints)
        hints_text += "\n"

    # Build edge cases text -- rendered separately so Claude treats each item
    # as an active checklist to verify at the relevant moment, not a passive note.
    edge_cases_text = ""
    if edge_cases:
        edge_cases_text = (
            "\nEDGE CASES -- watch for these specific conditions during THIS walk:\n"
            "  Before each action, check whether any of the conditions below applies\n"
            "  to the current step. If it does, handle it explicitly.\n"
        )
        edge_cases_text += "\n".join(f"  [!] {ec}" for ec in edge_cases)
        edge_cases_text += "\n"

    # Build credentials context
    creds_text = ""
    if credentials:
        creds_text = "\nCREDENTIALS AVAILABLE (use these when the page asks for login details):\n"
        creds_text += "  When typing a credential use {TOKEN_NAME} - the system will inject the real value.\n"
        for token, info in credentials.items():
            label = info.get("description", token)
            preview = info.get("preview", "")
            token_display = "{" + token + "}"
            creds_text += f"  {token_display:<30}  {label}"
            if preview:
                creds_text += f"  [preview: {preview}]"
            creds_text += "\n"
        creds_text += "\n"

    # Build retry context
    retry_ctx = ""
    if previous_error:
        retry_ctx = (
            f"\n\nPREVIOUS ATTEMPT FAILED.\nError: {previous_error}\n"
            "Please look more carefully at the screenshot and try a different "
            "coordinate or a completely different approach.\n"
        )

    steps_remaining = max_steps - step_num
    urgency = ""
    if steps_remaining <= 5:
        urgency = (
            f"\n*** WARNING: Only {steps_remaining} step(s) remaining before the walk stops. "
            f"Prioritise completing the core goal. If already at a point of no return, use 'done'. ***\n"
        )

    # Build pattern cap alert -- injected when the scenario has a repetitive_workflow
    # configured.  This gives Claude real-time awareness of how many iterations have
    # been captured so it can stop voluntarily (the code also enforces a hard stop,
    # but the prompt alert helps Claude reason correctly leading up to the cutoff).
    pattern_cap_text = ""
    if walk_pattern_cap and walk_pattern_cap > 0:
        if pattern_iterations_done >= walk_pattern_cap:
            pattern_cap_text = (
                f"\n{'='*70}\n"
                f"[!] PATTERN CAPTURE COMPLETE -- EMIT 'done' NOW\n"
                f"{'='*70}\n"
                f"This walk is configured to capture {walk_pattern_cap} iteration(s) of the\n"
                f"repeating per-item pattern.  You have now completed {pattern_iterations_done}\n"
                f"iteration(s) -- the capture limit has been reached.\n\n"
                f"The generated prompt/script will implement the full runtime loop.\n"
                f"YOUR NEXT ACTION MUST BE: action_type = \"done\".\n"
                f"Do NOT select another row, click another download button, or continue\n"
                f"the pattern in any way.  Just emit done.\n"
                f"{'='*70}\n"
            )
        elif pattern_iterations_done > 0:
            remaining_iters = walk_pattern_cap - pattern_iterations_done
            pattern_cap_text = (
                f"\nPATTERN CAPTURE STATUS: {pattern_iterations_done} / {walk_pattern_cap} iteration(s) done.\n"
                f"  Complete {remaining_iters} more iteration(s) of the repeating pattern, then emit 'done'.\n"
                f"  Do NOT process more than {walk_pattern_cap} iteration(s) total.\n"
            )

    user_text = (
        f"GOAL:\n{goal}\n"
        f"{creds_text}"
        f"{hints_text}"
        f"{edge_cases_text}"
        f"{pattern_cap_text}"
        f"\nACTIONS TAKEN SO FAR ({len(history)} of {max_steps} steps used):\n{history_text}"
        f"\nCURRENT PAGE STATE:\n"
        f"  URL        : {page_url}\n"
        f"  Title      : {page_title}\n"
        f"  Step       : {step_num} / {max_steps} ({steps_remaining} remaining)\n"
        f"{urgency}"
        f"{retry_ctx}"
        f"\nLooking at the screenshot of the current page, decide the NEXT single action.\n"
        f"IMPORTANT: Respond with ONLY the raw JSON object. No markdown, no prose, no fences.\n"
        f"Start your response directly with {{ and end with }}."
    )

    body = {
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": 1024,
        "system": _AUTONOMOUS_AGENT_SYSTEM_PROMPT,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": screenshot_media_type,
                            "data": screenshot_b64,
                        },
                    },
                    {"type": "text", "text": user_text},
                ],
            }
        ],
    }

    last_exc = None
    for attempt_n in range(1, max_retries + 1):
        if attempt_n > 1:
            # Bedrock cross-region inference throttles silently (empty body, HTTP 200).
            # Give the endpoint time to recover - 30s then 60s between retries.
            wait_s = [0, 30, 60][min(attempt_n - 1, 2)]
            print(f"  [bedrock-vision] Retry {attempt_n}/{max_retries} in {wait_s}s ...")
            time.sleep(wait_s)

        raw_bytes = b""
        http_status = "?"
        try:
            response = client.invoke_model(
                modelId=MODEL_ID,
                contentType="application/json",
                accept="application/json",
                body=json.dumps(body),
            )

            http_status = response.get("ResponseMetadata", {}).get("HTTPStatusCode", "?")
            raw_bytes = response["body"].read()

            # Empty body = Bedrock throttled or hit an internal timeout silently
            if not raw_bytes:
                raise RuntimeError(
                    f"Bedrock returned HTTP {http_status} with an EMPTY response body. "
                    "This is a silent throttle or internal timeout from the cross-region "
                    "inference endpoint. Backing off and retrying..."
                )

            raw = json.loads(raw_bytes)
            text = raw["content"][0]["text"].strip()

            # Strip markdown fences if present
            text = _strip_markdown_fences(text)

            result = json.loads(text)

            # Normalize and fill in defaults
            result = _normalize_action(result)
            return result

        except Exception as exc:
            last_exc = exc
            # Log the actual raw response so we know exactly what Bedrock returned
            preview = raw_bytes[:500].decode("utf-8", errors="replace") if raw_bytes else "<empty>"
            print(f"  [bedrock-vision] Attempt {attempt_n} failed: {type(exc).__name__}: {exc}")
            print(f"  [bedrock-vision]   HTTP status : {http_status}")
            print(f"  [bedrock-vision]   Raw response: {preview}")
            if attempt_n == max_retries:
                raise RuntimeError(
                    f"[bedrock-vision] All {max_retries} retries failed. Last error: {exc}"
                ) from exc

    raise RuntimeError(f"[bedrock-vision] Unexpected exit. Last error: {last_exc}")


# ---------------------------------------------------------------------------
# System prompt for the legacy coordinate-decision agent
# ---------------------------------------------------------------------------

_COORDINATE_SYSTEM_PROMPT = """You are a browser automation assistant.
You are shown a screenshot of a web page and a description of the action to perform.

Your job is to identify the EXACT pixel coordinate (x, y) of the element that
should be clicked to complete the described action.

RULES:
- Look at the screenshot carefully.
- Identify the most appropriate element for the described action.
- Return a JSON object with EXACTLY these fields:
    {
      "x": <integer pixel x coordinate>,
      "y": <integer pixel y coordinate>,
      "element_description": "<brief description of what you clicked>",
      "reasoning": "<one sentence explaining your choice>",
      "skip": false
    }
- If the action says "click_if_visible" AND the target element is NOT visible
  on screen, set "skip": true and set x/y to 0.
- x is measured from the LEFT edge of the viewport (0 = leftmost pixel).
- y is measured from the TOP edge of the viewport (0 = topmost pixel).
- Choose the CENTER of the target element, not its edge.
- Output ONLY the JSON object - no markdown, no explanation outside the JSON.
"""


def decide_click_coordinates(
    screenshot_b64: str,
    step_description: str,
    step_num: int,
    attempt: int = 1,
    previous_error: str = None,
    action_type: str = "click",
    page_url: str = "",
    max_retries: int = 3,
) -> dict:
    """
    LEGACY: Sends a screenshot to Bedrock Claude and asks it to return the (x, y)
    coordinate of the element that should be clicked for a pre-described step.

    Parameters
    ----------
    screenshot_b64   : Base64-encoded PNG of the current page viewport.
    step_description : Natural-language description of what to click.
    step_num         : Step number (for logging).
    attempt          : Which attempt this is (1-based, for retry context).
    previous_error   : Error message from the last attempt (for retry context).
    action_type      : "click" | "click_if_visible"
    page_url         : Current page URL (for context).
    max_retries      : Max Bedrock call retries on transient errors.

    Returns
    -------
    dict with keys: x, y, element_description, reasoning, skip
    """
    client = _make_bedrock_client(read_timeout=120)

    retry_context = ""
    if attempt > 1 and previous_error:
        retry_context = (
            f"\n\nPREVIOUS ATTEMPT FAILED (attempt {attempt - 1}).\n"
            f"Error: {previous_error}\n"
            "Please look more carefully at the screenshot and choose a different "
            "or more precise coordinate."
        )

    action_hint = ""
    if action_type == "click_if_visible":
        action_hint = (
            "\nNOTE: This is a conditional action. If the described element is NOT "
            "visible in the screenshot, return {\"skip\": true, \"x\": 0, \"y\": 0, "
            "\"element_description\": \"not visible\", \"reasoning\": \"element not present\"}."
        )

    user_text = (
        f"Step {step_num} - Action: {action_type}\n"
        f"Current page URL: {page_url}\n\n"
        f"Description of what to click:\n{step_description}"
        f"{retry_context}"
        f"{action_hint}\n\n"
        "Return ONLY a JSON object with x, y, element_description, reasoning, and skip fields."
    )

    body = {
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": 512,
        "system": _COORDINATE_SYSTEM_PROMPT,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/jpeg",
                            "data": screenshot_b64,
                        },
                    },
                    {"type": "text", "text": user_text},
                ],
            }
        ],
    }

    last_exc = None
    for attempt_n in range(1, max_retries + 1):
        if attempt_n > 1:
            wait_s = 2 ** attempt_n
            print(f"  [bedrock-vision] Retry {attempt_n}/{max_retries} in {wait_s}s ...")
            time.sleep(wait_s)

        try:
            response = client.invoke_model(
                modelId=MODEL_ID,
                contentType="application/json",
                accept="application/json",
                body=json.dumps(body),
            )
            raw = json.loads(response["body"].read())
            text = raw["content"][0]["text"].strip()
            text = _strip_markdown_fences(text)
            result = json.loads(text)

            if "skip" not in result:
                result["skip"] = False
            if not result.get("skip"):
                if "x" not in result or "y" not in result:
                    raise ValueError(f"Missing x/y in response: {text}")
                result["x"] = int(result["x"])
                result["y"] = int(result["y"])

            return result

        except Exception as exc:
            last_exc = exc
            print(f"  [bedrock-vision] Attempt {attempt_n} failed: {type(exc).__name__}: {exc}")
            if attempt_n == max_retries:
                raise RuntimeError(
                    f"[bedrock-vision] All {max_retries} retries failed. Last error: {exc}"
                ) from exc

    raise RuntimeError(f"[bedrock-vision] Unexpected exit. Last error: {last_exc}")


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _make_bedrock_client(read_timeout: int = 120):
    return boto3.client(
        "bedrock-runtime",
        aws_access_key_id=AWS_ACCESS_KEY_ID,
        aws_secret_access_key=AWS_SECRET_ACCESS_KEY,
        region_name=AWS_REGION,
        config=Config(
            read_timeout=read_timeout,
            connect_timeout=10,
            retries={"max_attempts": 1},
        ),
    )


import re as _re

def _strip_markdown_fences(text: str) -> str:
    """
    Extract the JSON object from Claude's response, no matter how it is formatted.

    Claude sometimes wraps the JSON in a ```json fence AND prefixes it with a
    reasoning sentence.  Our old code only stripped fences when the text started
    with ```, so leading prose caused json.loads to blow up.

    Priority order:
      1. ```json { ... } ``` fence (with optional leading prose)
      2. ``` { ... } ``` fence without language tag
      3. Bare { ... } block (first top-level JSON object found)
      4. The raw text as-is (last resort)
    """
    text = text.strip()

    # 1 & 2 - any fenced code block containing a JSON object
    fence = _re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, _re.DOTALL)
    if fence:
        return fence.group(1).strip()

    # 3 - already starts with { (pure JSON, no fences)
    if text.startswith("{"):
        return text

    # 4 - prose then a raw { ... } block
    brace = _re.search(r"\{.*\}", text, _re.DOTALL)
    if brace:
        return brace.group(0).strip()

    # 5 - strip ``` lines and return whatever is left
    lines = [l for l in text.splitlines() if not l.strip().startswith("```")]
    return "\n".join(lines).strip()


def _format_history(history: list) -> str:
    """Formats the action history for inclusion in the autonomous agent prompt."""
    if not history:
        return "  (no actions taken yet - this is the first step)"

    lines = []
    for entry in history:
        step = entry.get("step", "?")
        atype = entry.get("action_type", "?")
        desc = entry.get("element_description", "")
        reason = entry.get("reasoning", "")
        x = entry.get("x", 0)
        y = entry.get("y", 0)
        text = entry.get("text", "")
        skipped = entry.get("skipped", False)
        error = entry.get("error", "")

        url_ctx = f" [{entry.get('page_url', '')[:50]}]" if entry.get('page_url') else ""

        if skipped:
            lines.append(f"  Step {step}{url_ctx}: SKIPPED (element not visible)")
        elif error:
            lines.append(f"  Step {step}{url_ctx}: FAILED - {error[:80]}")
        elif atype == "click_and_type":
            masked_text = text if not _looks_like_credential(text) else "[CREDENTIAL]"
            lines.append(
                f"  Step {step}{url_ctx}: {atype.upper()} at ({x},{y}) - '{desc}' - typed: {masked_text}"
            )
        elif atype == "inspect":
            lines.append(
                f"  Step {step}{url_ctx}: INSPECT at ({x},{y}) - '{desc}' "
                f"[DOM RECORDED - element captured, do NOT inspect again, move to next goal step]"
            )
        elif atype in ("click",):
            lines.append(f"  Step {step}{url_ctx}: {atype.upper()} at ({x},{y}) - '{desc}'")
        elif atype == "type":
            masked_text = text if not _looks_like_credential(text) else "[CREDENTIAL]"
            lines.append(f"  Step {step}{url_ctx}: {atype.upper()} - text: {masked_text}")
        elif atype == "key_press":
            lines.append(f"  Step {step}{url_ctx}: KEY_PRESS '{entry.get('key', '')}'")
        elif atype == "wait":
            lines.append(f"  Step {step}{url_ctx}: WAIT {entry.get('wait_ms', 0)}ms")
        elif atype == "navigate":
            lines.append(f"  Step {step}{url_ctx}: NAVIGATE to {entry.get('url', '')}")
        elif atype == "scroll":
            lines.append(
                f"  Step {step}{url_ctx}: SCROLL {entry.get('scroll_direction', '')} "
                f"{entry.get('scroll_amount', 0)}px"
            )
        else:
            lines.append(f"  Step {step}{url_ctx}: {atype.upper()} - {reason[:60]}")

        if reason:
            lines.append(f"    Reason: {reason[:100]}")

    return "\n".join(lines)


def _looks_like_credential(text: str) -> bool:
    """Heuristic to detect if a text value looks like a credential (for masking in logs)."""
    if not text:
        return False
    # Token pattern {ENV_VAR}
    if text.startswith("{") and text.endswith("}"):
        return True
    # Longer strings with mixed case/digits that could be passwords
    if len(text) > 8 and any(c.isdigit() for c in text) and any(c.isupper() for c in text):
        return True
    return False


def _normalize_action(result: dict) -> dict:
    """Normalizes and fills defaults for an autonomous action dict."""
    defaults = {
        "action_type":       "wait",
        "x":                 0,
        "y":                 0,
        "text":              "",
        "key":               "",
        "scroll_direction":  "",
        "scroll_amount":     0,
        "url":               "",
        "wait_ms":           2000,
        "element_description": "",
        "reasoning":         "",
        "task_complete":     False,
        "confidence":        0.5,
    }
    for k, v in defaults.items():
        if k not in result:
            result[k] = v

    # Type coercions
    result["x"] = int(result["x"])
    result["y"] = int(result["y"])
    result["scroll_amount"] = int(result.get("scroll_amount", 0))
    result["wait_ms"] = int(result.get("wait_ms", 2000))
    result["task_complete"] = bool(result.get("task_complete", False))
    result["confidence"] = float(result.get("confidence", 0.5))

    return result
