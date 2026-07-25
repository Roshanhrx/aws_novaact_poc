# Vision-Driven Browser Agent Generator

**Automatically discover, record, and generate browser automation for complex enterprise portals — using Claude vision on Amazon Bedrock and NovaAct.**

This project is a proof-of-concept for **autonomous agent generation**: instead of hand-writing brittle selectors for every portal screen, the pipeline opens a real browser, lets Claude decide each next action from screenshots, captures DOM context at every step, and produces either:

- **Production-ready Python automation scripts** (NovaAct or Playwright), or
- **Structured multi-stage agent prompts** stored as JSON and optionally persisted to PostgreSQL

It is designed for **high-friction web workflows** — government rebate portals, manufacturer invoice systems, and other authenticated enterprise sites where UI layouts change often and traditional script authoring is slow and fragile.

---

## Why this project exists

Enterprise automation teams often face the same problem:

| Challenge | How this project helps |
|-----------|------------------------|
| Portals use dynamic UIs, custom widgets, and frequent layout changes | Vision-based navigation avoids hard-coded selectors during discovery |
| Each new workflow requires days of manual scripting | JSON scenario configs + one CLI command accelerate onboarding |
| MFA and credential handling differ per site | Token-based credential injection from `.env`, with optional MFA API integration |
| Agents need both runnable code and reusable prompts | Dual output modes: `--prompts` for production agent stores, default mode for scripts |
| Maintaining Playwright vs NovaAct implementations in parallel | Same scenario definition supports both frameworks |

**Business value:** faster time-to-automation, lower maintenance when portals change, and a repeatable pattern for scaling browser agents across many vertical-specific workflows (pharma rebates, state health programs, tax portals, and more).

---

## How it works

```mermaid
flowchart LR
    A[JSON Scenario Config] --> B[Vision Walk]
    B --> C[NovaAct Browser]
    C --> D[Screenshot]
    D --> E[Claude on Bedrock]
    E --> F[Click / Type Action]
    F --> G[DOM Element Capture]
    G --> B
    G --> H{Output Mode}
    H -->|default| I[Generated Python Script]
    H -->|--prompts| J[Prompt JSON + Postgres]
```

### Pipeline stages

1. **Configure** — Define the workflow goal, credentials, hints, and parameters in `configs/<scenario>.json`.
2. **Walk** — NovaAct opens the target portal. At each step, a screenshot is sent to Claude, which returns the next action (click coordinates, typing, done, etc.).
3. **Capture** — The framework records DOM metadata (selectors, attributes, bounding boxes) at each interaction point.
4. **Generate** — Claude synthesizes either a full automation script or structured stage prompts from the walk data.

Credentials never appear in source code. Scenario configs reference `{TOKEN}` placeholders that resolve from environment variables at runtime.

---

## Supported scenarios

| Scenario | Portal | Workflow |
|----------|--------|----------|
| `quantuvis` | Quantuvis | Login, filter by program/date, download rebate package |
| `wisconsin` | WI ForwardHealth | Login, switch manufacturer, download invoices |
| `conduent_nd` | ND RebateWeb | Login with MFA, search and download invoices |
| `ct_dssmap` | CT DSSMAP | Login, trade file download for drug rebate transfers |
| `ais_download` | Income Tax e-Filing | Login, navigate AIS, download PDF |

Each scenario is a self-contained JSON file under `configs/`. Add a new portal by copying `configs/TEMPLATE.json`.

---

## Tech stack

- **Python 3** — orchestration and CLI
- **[NovaAct](https://docs.novaact.com)** — browser automation with natural-language `act()` commands
- **[Amazon Bedrock](https://aws.amazon.com/bedrock/)** — Claude Sonnet 4.6 for vision reasoning and code generation
- **[Playwright](https://playwright.dev/python/)** — optional explicit browser command output
- **PostgreSQL** — optional persistence for generated agent prompts (`--prompts` mode)
- **JSON + `.env`** — declarative scenario configuration and secret management

---

## Quick start

### 1. Clone and install

```powershell
git clone <your-repo-url>
cd aws_novaact_poc

python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
playwright install
```

### 2. Configure environment

```powershell
copy .env.example .env
# Edit .env with your AWS, NovaAct, and portal credentials
```

**Minimum required variables for script generation:**

- `NOVA_ACT_API_KEY`
- `NOVA_ACCESS_KEY`, `NOVA_SECRET_KEY`, `AWS_DEFAULT_REGION`, `BEDROCK_MODEL_ID`
- Scenario-specific credentials (e.g. `QUANTUVIS_USERNAME`, `QUANTUVIS_PASSWORD`)

**Additional variables for `--prompts` mode:**

- `AGENTICSPIKES_POSTGRES_DB_*` (all five Postgres settings)

**Additional variables for MFA scenarios (`conduent_nd`):**

- `MFA_API_URL`

> **Security:** `.env` is gitignored. Never commit real credentials. Use `.env.example` as the only template in the repository.

### 3. Run

```powershell
# List available scenarios
python generate.py --list

# Generate a NovaAct automation script (default)
python generate.py quantuvis

# Generate with Playwright-style output
python generate.py quantuvis --playwright

# Skip the live browser walk (reuse prior walk data)
python generate.py quantuvis --no-walk

# Generate structured prompts + upsert to Postgres
python generate.py quantuvis --prompts

# Test database connectivity
python utils/db_utils.py
```

---

## Project structure

```
aws_novaact_poc/
├── generate.py                 # Main CLI entry point
├── requirements.txt
├── .env.example                # Credential template (safe to commit)
│
├── configs/                    # Scenario definitions (JSON)
│   ├── TEMPLATE.json
│   ├── quantuvis.json
│   ├── wisconsin.json
│   ├── conduent_nd.json
│   ├── ct_dssmap.json
│   └── ais_download.json
│
├── src/
│   ├── agent_inputs_base.py    # ScenarioConfig loader
│   ├── dom_inspector.py        # Autonomous vision walk engine
│   ├── bedrock_vision.py       # Screenshot → action via Bedrock
│   ├── bedrock_agent_script_generator.py
│   └── prompt_generator.py     # Prompt JSON + DB upsert
│
├── utils/
│   ├── scenario_loader.py      # Scenario registry
│   ├── db_utils.py             # Postgres persistence
│   └── mfa_utils.py            # MFA code fetch/delete
│
├── prompts/                    # Example generated prompt JSON
├── generated_scripts/          # Output: generated Python scripts
└── screenshots/                # Output: vision walk screenshots (gitignored)
```

---

## Adding a new scenario

1. Copy the template:
   ```powershell
   copy configs\TEMPLATE.json configs\my_portal.json
   ```
2. Edit the JSON — set `goal_template`, `credential_tokens`, `env_vars`, and hints.
3. Register in `utils/scenario_loader.py`:
   ```python
   "my_portal": "configs/my_portal.json",
   ```
4. Add credentials to `.env` (and document them in `.env.example`).
5. Run:
   ```powershell
   python generate.py my_portal
   ```

### Scenario config highlights

- **`goal_template`** — Natural-language workflow with `{TOKEN}` placeholders for credentials and parameters.
- **`credential_tokens`** — Maps token names to descriptions; values come from `.env`.
- **`site_hints`** — Portal quirks sent to both the walk and script generator.
- **`vision_hints`** — Walk-only shortcuts (not passed to final script generation).
- **`script_notes`** — Post-walk instructions for the code generator (e.g. "must upload to S3").
- **`mfa`** — Optional MFA block for portals requiring one-time codes via an external API.

---

## Output modes

### Script generation (default)

Produces a runnable Python file under `generated_scripts/` using either:

- **NovaAct `act()`** — natural language commands, more resilient to UI changes
- **Playwright locators** — explicit selectors, easier to debug

```powershell
python generate.py wisconsin              # NovaAct (default)
python generate.py wisconsin --playwright # Playwright
```

### Prompt generation (`--prompts`)

Produces structured JSON under `prompts/` with per-stage `system_prompt` and `user_prompt` fields, then upserts to `documentai.scenario_prompts` in Postgres. This mode is suited for feeding production agent runtimes without shipping generated Python files.

```powershell
python generate.py conduent_nd --prompts
```

---

## Architecture decisions

### Vision-first discovery

Traditional RPA breaks when CSS classes or DOM structure change. This pipeline uses Claude to interpret the **visual state** of each page, then records stable element metadata after each interaction. The final generator combines visual walk data with scenario hints to produce maintainable automation.

### JSON-driven scenarios

Scenarios are data, not code. Non-engineers can review workflow goals, and new portals can be onboarded without touching Python modules — only a JSON file, one registry line, and `.env` entries.

### Credential isolation

All secrets live in `.env`. Scenario JSON and generated prompt files use placeholder tokens (`{{ QUANTUVIS_PASSWORD }}`, `{MFA_CODE}`) — never literal passwords. Database and MFA endpoints are also loaded from environment variables with no hardcoded fallbacks.

---

## Framework comparison

| | NovaAct (default) | Playwright |
|---|-------------------|------------|
| **Style** | Natural language `nova.act(...)` | Explicit `page.locator(...)` |
| **Resilience** | Higher — adapts to minor UI changes | Lower — tied to captured selectors |
| **Debuggability** | Abstracted | Easier to step through |
| **Best for** | Dynamic enterprise portals | Stable, well-known page structures |

---

## Security

- **Never commit `.env`** — it is listed in `.gitignore`.
- Use **IAM roles** instead of long-lived AWS access keys in production deployments.
- **Review generated scripts** before running them against production systems.
- Rotate any credentials that were ever stored in source code or shared branches.
- The MFA integration clears codes after use to prevent reuse across sessions.

---

## Troubleshooting

| Issue | Fix |
|-------|-----|
| `Unknown scenario` | Run `python generate.py --list` and check `utils/scenario_loader.py` |
| `Missing required environment variable` | Copy `.env.example` → `.env` and fill in values |
| Vision walk fails immediately | Verify AWS credentials, Bedrock model access, and `NOVA_ACT_API_KEY` |
| MFA timeout | Set `MFA_API_URL` in `.env` and confirm the MFA service is reachable |
| DB connection fails | Required only for `--prompts`; check all `AGENTICSPIKES_POSTGRES_DB_*` vars |
| Generated script errors | Re-run the walk, try the other framework, or add `site_hints` to the JSON config |

---

## Dependencies

See `requirements.txt`. Core packages:

- `nova-act`, `playwright`, `playwright-stealth`
- `boto3`, `python-dotenv`, `requests`
- `psycopg2-binary` (Postgres, `--prompts` mode only)

---

## License

MIT License — see [LICENSE](LICENSE) if included, or add your preferred license before publishing.

---

## Author note

This repository demonstrates **applied AI for enterprise browser automation**: combining multimodal LLMs, real browser sessions, and structured configuration to reduce the cost and fragility of portal automation at scale. It reflects hands-on work across pharma rebate, state health, and government portal workflows.

**Last updated:** July 2026
