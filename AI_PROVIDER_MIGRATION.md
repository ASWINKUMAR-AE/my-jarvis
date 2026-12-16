# JARVIS Windows — AI Provider Migration & User Manual

**Branch:** `feature/custom-ai-providers`  
**Default / Primary AI Provider:** `vireonix_ai` (`https://vireonix.ai/v1`, model `auto`)  
**Failover Chain:** `vireonix_ai` -> `ovh_qwen` -> `kilo_ai`  

---

## 1. Executive Summary

This migration updates JARVIS's language-model inference layer to route compatible text, reasoning, structured JSON, streaming, and native tool-calling workloads through three OpenAI-compatible providers—with **Vireonix AI** (`auto`) configured as the **primary default provider**—while preserving the entire existing JARVIS application architecture:

- **Preserved unchanged:** Wake-word detection (`openWakeWord`), Groq Whisper speech-to-text, TTS (`piper`, `edge-tts`, `elevenlabs`, `chirp`, `pyttsx3`), Gemini Live bidirectional voice mode, Windows UI Automation, mouse/keyboard control, Chrome extension & Playwright browser autopilot, task router (`task_router.py`), agent coordinator (`agents.py`), tool schemas (`live_tools.py`), system prompts, persistent memory & playbooks, WhatsApp channel, WebSocket/Tailscale phone remote control, approval/consent gates, emergency stop, and React/Tauri HUD design.
- **ChatGPT Browser (User-Mediated Option):** `chatgpt_browser:web` opens Chrome at `https://chatgpt.com` after user permission and uses JARVIS's existing clarification prompt so the user submits/completes any sign-in or human verification in Chrome and supplies the response—never bypassing auth, CAPTCHA, or anti-bot gates, and never intercepting direct PC/browser commands.

---

## 2. Original vs. Updated AI Architecture

### Original Architecture
```text
Wake Word / Text / WhatsApp / Phone
    -> Groq Whisper STT (voice input)
    -> llm/groq_bridge.py (DEFAULT_MODEL = "gemini-3.5-flash")
        -> Vertex AI / Gemini API -> Groq (gpt-oss-120b/20b) -> Other keyed APIs / Ollama
    -> Existing Agent / Autopilot / Tools / Actions / TTS
```

### Updated Architecture
```text
Wake Word / Text / WhatsApp / Phone
    -> Groq Whisper STT (unchanged, requires GROQ_API_KEY for voice input)
    -> llm/groq_bridge.py + llm/openai_compat.py (DEFAULT_MODEL = "auto", ai_provider = "auto")
        -> [1] Vireonix AI   (vireonix_ai:auto)          [Primary Default]
        -> [2] OVH Qwen AI   (ovh_qwen:Qwen3.8-27B)      [Secondary Fallback]
        -> [3] Kilo AI       (kilo_ai:kilo-auto/free)    [Tertiary Fallback]
        -> Recoverable quota/availability error if all three fail
    -> Existing Agent / Autopilot / Tools / Actions / TTS (unchanged)
```

### Preserved Specialized Services
- **Speech-to-Text (`transcription/whisper_transcriber.py`):** Still uses Groq Whisper (`whisper-large-v3-turbo`) via `GROQ_API_KEY`.
- **Gemini Live (`llm/live_audio.py`), Image Generation (`gemini_generate_image`), & Google Search Grounding (`web_answer`):** Retained intact for setups with Gemini/Vertex or Tavily credentials; never replaced with text-only chat APIs.
- **Vision (`vision_query`):** Never routes images to text-only providers (`vireonix_ai`, `ovh_qwen`, `kilo_ai`). Screen/camera image analysis continues to require a vision-capable route (Gemini or Groq Vision), with local EasyOCR fallback for Camera OCR.

---

## 3. Provider Capability Matrix (Live-Verified)

Live capability probes were executed from this Windows environment against all three endpoints:

| Capability | Vireonix AI (`auto`) | OVH Qwen (`Qwen3.8-27B`) | Kilo AI (`kilo-auto/free`) |
|---|---|---|---|
| **Base URL** | `https://vireonix.ai/v1` | `https://oai.endpoints.kepler.ai.cloud.ovh.net/v1` | `https://ai-gateway.kilo.ai/api/v1` |
| **1. Basic text completion** | Verified (HTTP 200, ~2.2s) | Verified (HTTP 200, ~2.1s) | Unverified / Timeout (15s ReadTimeout on probe) |
| **2. System instruction adherence** | Verified (HTTP 200; note: strict prompt-safety filter may return 403 on adversarial prompts) | Rate-limited during burst (HTTP 429) | Timeout (15s) |
| **3. Multi-turn conversation** | Verified (HTTP 200, ~1.2s) | Rate-limited during burst (HTTP 429) | Timeout (15s) |
| **4. Native function calling** | Verified (HTTP 200, `tool_calls`) | Rate-limited during burst (HTTP 429) | Timeout (15s) |
| **5. Multiple parallel tool calls** | Verified (HTTP 200, 2 parallel calls) | Rate-limited during burst (HTTP 429) | Timeout (15s) |
| **6. Structured JSON output** | Verified (HTTP 200, `response_format`) | Rate-limited during burst (HTTP 429) | Timeout (15s) |
| **7. Streaming SSE responses** | Verified (HTTP 200, text + streaming `tool_calls` + initial `vireonix` metadata event) | Rate-limited during burst (HTTP 429) | Stalled stream (HTTP 200, 0 chunks) |
| **8. Image input / Vision** | **Unsupported** (HTTP 400: image uploads disabled) | Unverified (HTTP 429; treated as text-only) | **Unsupported** (HTTP 404: no image endpoints) |
| **9. Tool-result continuation** | Verified (HTTP 200, `role: "tool"`) | Rate-limited during burst (HTTP 429) | Timeout (15s) |
| **10. Error handling / Bad model** | Routes unknown model ids to `auto` | HTTP 404 `model_not_found` | HTTP 401 `PAID_MODEL_AUTH_REQUIRED` |

**Capability enforcement in code (`llm/openai_compat.py`):**
- All three custom providers advertise `tools: True`, `streaming: True`, `vision: False`.
- `vision_query()` skips text-only routes so images are never sent to unsupported endpoints.
- `quick_completion()` automatically strips `image_url` blocks via `strip_images()` when driving DOM/UIA autopilot in text mode.

---

## 4. Model Routing & Configuration

Configuration lives in `%APPDATA%\Jarvis\config.json` (and is initialized from `DEFAULT_CONFIG` in `jarvis-studio-backend/llm/groq_bridge.py`):

```json
{
  "model": "auto",
  "ai_provider": "auto",
  "provider_priority": [
    "vireonix_ai",
    "ovh_qwen",
    "kilo_ai"
  ],
  "providers": {
    "vireonix_ai": {
      "enabled": true,
      "base_url": "https://vireonix.ai/v1",
      "model": "auto"
    },
    "ovh_qwen": {
      "enabled": true,
      "base_url": "https://oai.endpoints.kepler.ai.cloud.ovh.net/v1",
      "model": "Qwen3.8-27B"
    },
    "kilo_ai": {
      "enabled": true,
      "base_url": "https://ai-gateway.kilo.ai/api/v1",
      "model": "kilo-auto/free"
    }
  }
}
```

### Routing Behavior
- **Auto mode (`"ai_provider": "auto"`, `"model": "auto"`):** Always starts with `vireonix_ai:auto`, failing over to `ovh_qwen:Qwen3.8-27B`, then `kilo_ai:kilo-auto/free` on HTTP 429/5xx, transport errors, timeouts, invalid JSON, or empty completions.
- **Manual selection:** Set `"ai_provider"` to `"vireonix_ai"`, `"ovh_qwen"`, or `"kilo_ai"`, or pick the specific provider in **Settings -> Intelligence -> Chat model** (`Auto`, `Vireonix AI (auto)`, `OVH Qwen (Qwen3.8-27B)`, `Kilo AI (kilo-auto/free)`).
- **Resilience & Safety:**
  - Split timeouts: `connect=5.0s`, `read=30.0s`, `pool=5.0s`, `total=60.0s`.
  - Bounded exponential backoff & `Retry-After` respect (`openai_compat.post_with_retries`, plus `quota.py` cooldown tracking).
  - `asyncio.CancelledError` propagates immediately without retry or failover.
  - Tool calls are accumulated and executed only after a stream completes cleanly; failover never duplicates already-executed desktop, browser, or file actions.
  - Provider health is tracked in `sysInfo.provider_health`.

---

## 5. Exact List of Modified & Added Files

| File | Change Type | Purpose |
|---|---|---|
| `jarvis-studio-backend/llm/chatgpt_browser.py` | **Added** | User-mediated ChatGPT Browser provider (`chatgpt_browser:web`) for compatible conversational turns via Chrome (`https://chatgpt.com`), without bypassing auth/CAPTCHA or redirecting direct commands. |
| `jarvis-studio-backend/llm/openai_compat.py` | **Added** | Shared OpenAI-compatible provider registry (`CUSTOM_PROVIDERS`), request builder, response normalizer, retry/backoff helper, SSE chunk parser, and health tracking. |
| `jarvis-studio-backend/llm/groq_bridge.py` | **Modified** | Integrated custom providers into `DEFAULT_CONFIG`, `resolve_model`, `_model_ladder`, `_openai_request`, `_complete`, `_stream_route`, `get_autopilot_model`, `_greeting_model`, `summarize_error`, `has_llm_credentials`, and `get_sysinfo`. Set `vireonix_ai` as primary default. |
| `jarvis-studio-backend/llm/model_discovery.py` | **Modified** | Added `Custom AI Providers` group (`vireonix_ai:auto`, `ovh_qwen:Qwen3.8-27B`, `kilo_ai:kilo-auto/free`) and capability flags to discovery and `cached()`. |
| `jarvis-studio-backend/llm/model_catalog.py` | **Modified** | Added prefix normalization for `vireonix_ai`, `ovh_qwen`, `kilo_ai` and catalog entries for `auto` and `kilo-auto`. |
| `jarvis-studio-backend/app_secrets.py` | **Modified** | Added optional secret keys `vireonix_ai_api_key`, `ovh_qwen_api_key`, and `kilo_ai_api_key` (with env-var overrides `VIREONIX_API_KEY`, `OVH_QWEN_API_KEY`, `KILO_AI_API_KEY`). |
| `jarvis-studio-backend/main.py` | **Modified** | Wired `ai_provider`, `provider_priority`, `providers`, optional custom keys in `handle_set_config`, ChatGPT Browser mediator, and keyless Windows Speech fallback in `wake_word_loop`. |
| `jarvis-studio-backend/transcription/windows_speech.py` | **Added** | Windows built-in `System.Speech.Recognition` fallback (`DictationGrammar` + USB-mic adaptive floor) used in `wake_word_loop` when no `GROQ_API_KEY` is configured. |
| `jarvis-studio-backend/test_windows_speech_fallback.py` | **Added** | Unit tests for keyless Windows Speech fallback and USB mic noise-floor calibration. |
| `jarvis-studio-gui/src/components/Settings.jsx` | **Modified** | Updated `FALLBACK_GROUPS` (`Auto`, `Vireonix AI`, `OVH Qwen`, `Kilo AI`) and added optional API key cards in `LLM_PROVIDERS`. |
| `jarvis-studio-gui/src/components/Onboarding.jsx` | **Modified** | Allowed completing onboarding with `sysInfo.has_custom_providers` (selecting storage folder without requiring Groq/Gemini keys). |
| `jarvis-studio-backend/test_custom_providers.py` | **Added** | 18 mocked integration tests covering all 3 providers, ChatGPT Browser mediation, priority failover, 429/500/503, `Retry-After`/backoff, invalid JSON, empty replies, streaming + tool calls, cancellation, vision gating, and config persistence. |
| `Start-JARVIS.bat` | **Added** | One-click Windows launcher: bootstraps `.venv`/`node_modules` if missing, runs `start.py` when Rust/Tauri is available, and falls back to full Backend + Web HUD mode (`http://localhost:1420`) with synchronized WS token when Rust/Cargo is absent. |
| `AI_PROVIDER_MIGRATION.md` | **Added** | This migration report and user manual. |

---

## 6. User Manual — Installation, Startup & PowerShell Usage

### Prerequisites
- Windows 10 / 11
- Python 3.11+ (verified on Python 3.12.14 in `.venv`)
- Node.js 20+ (verified on Node v24.12.0 / npm 11.6.2)
- Rust toolchain (only if building Tauri desktop binaries)

### Installation (PowerShell)
```powershell
cd F:\jarvis-windows

# 1. Backend virtual environment
cd jarvis-studio-backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
playwright install chromium
cd ..

# 2. Frontend dependencies
cd jarvis-studio-gui
npm install
cd ..
```

### One-Click Launch (Recommended)
Double-click **`Start-JARVIS.bat`** in `F:\jarvis-windows\` (or run `.\Start-JARVIS.bat` in PowerShell):
- Automatically detects `jarvis-studio-backend\.venv` and `jarvis-studio-gui\node_modules` (bootstrapping them if absent).
- Uses `start.py` (native Tauri desktop window) when Rust/`cargo` or a current `jarvis-studio-gui.exe` is present.
- When Rust/`cargo` is not installed, launches the full JARVIS backend (`ws://127.0.0.1:8765`) + Vite Web HUD (`http://localhost:1420`) with a shared per-session WebSocket token and opens the HUD in your browser automatically.
- Optional flags: `Start-JARVIS.bat --browser` (force Web HUD mode), `Start-JARVIS.bat --no-open` (do not auto-open browser tab).

### Startup Commands (PowerShell)
```powershell
# One-click launcher
.\Start-JARVIS.bat

# Launch full desktop app (backend + Tauri HUD, requires Rust/Cargo)
python start.py

# Development mode with Vite/Tauri hot reload
python start.py --dev

# Backend-only text mode (no microphone required)
python jarvis-studio-backend\main.py --text
```

### Verifying Vireonix AI Directly in PowerShell
```powershell
(Invoke-RestMethod "https://vireonix.ai/v1/chat/completions" `
  -Method POST `
  -ContentType "application/json" `
  -Body '{"model":"auto","messages":[{"role":"user","content":"Reply with OK"}]}').choices[0].message.content
```

### Selecting or Changing AI Providers in the UI
1. Open **Settings** (`Ctrl+,`) -> **Intelligence** -> **Chat model**.
2. Choose **Auto — Vireonix AI -> OVH Qwen -> Kilo AI** (default) or pick a specific provider (`Vireonix AI (auto)`, `OVH Qwen (Qwen3.8-27B)`, `Kilo AI (kilo-auto/free)`).
3. Optional: If an endpoint later requires an API key, open **Settings -> API Keys** and paste it into **Vireonix AI**, **OVH Qwen AI**, or **Kilo AI** (stored locally in `%APPDATA%\Jarvis\secrets.json`).

### Required Credentials for Optional Voice / Vision / Search Services
| Feature | Credential Required | Notes |
|---|---|---|
| Chat, Reasoning, Tool Calling, DOM/UIA Autopilot | **None required** (Vireonix AI / OVH Qwen / Kilo AI) | Optional API keys supported if needed |
| Voice Input (Speech-to-Text) | Optional `GROQ_API_KEY` | Uses Groq Whisper when `GROQ_API_KEY` is set; automatically falls back to built-in Windows Speech Recognition on wake-word / HUD mic turns when no Groq key is present (WhatsApp voice notes still require `GROQ_API_KEY`). |
| Gemini Live Full-Duplex Voice | `GEMINI_API_KEY` or Vertex ADC (`gcloud auth application-default login`) | Text-only endpoints cannot replace bidirectional audio |
| Screen / Camera Cloud Vision (`see_screen`, Vision OCR) | `GEMINI_API_KEY` / Vertex ADC or `GROQ_API_KEY` | Camera OCR falls back to local `easyocr` if installed |
| Grounded Web Search (`web_search`) | `GEMINI_API_KEY` / Vertex ADC or `TAVILY_API_KEY` | Browser autopilot works without this |

---

## 7. Automated & Live Verification Results

### Automated Tests (Run After Final Code Edits)
- **Backend (`jarvis-studio-backend`):**
  - Command: `.\.venv\Scripts\python.exe -m unittest discover -s . -p "test_*.py" -t .`
  - Result: **741 tests ran — OK (skipped=1)** (723 baseline tests + 18 tests in `test_custom_providers.py`).
- **Frontend (`jarvis-studio-gui`):**
  - `npm test`: **19 test files, 150 tests passed**
  - `npm run lint`: **Passed** (0 errors; existing repo warnings unchanged)
  - `npm run build`: **Succeeded** (Vite production bundle built cleanly)
- **Live Bridge Smoke Test (Isolated temp `JARVIS_CONFIG_DIR`):**
  - `groq_bridge.initialize()` -> `DEFAULT_MODEL: auto`, `RESOLVED: vireonix_ai:auto`, `LADDER: ['vireonix_ai:auto', 'ovh_qwen:Qwen3.8-27B', 'kilo_ai:kilo-auto/free']`, `AUTOPILOT: vireonix_ai:auto (vision=False)`.
  - `send_prompt("Reply with exactly: VIREONIX_BRIDGE_OK")` -> `'VIREONIX_BRIDGE_OK'` in 3.0s.
  - `stream_prompt("Open notepad", tool_sink=sink)` -> native tool call `[{'id': '...', 'name': 'open_application', 'args': {'name': 'notepad'}}]`.

- **One-Click Launcher (`Start-JARVIS.bat --no-open`) Live Probe:**
  - Verified launching `main.py` (`ws://0.0.0.0:8765`, model `auto`, priority `vireonix_ai -> ovh_qwen -> kilo_ai`) alongside Vite HUD (`http://localhost:1420/`, HTTP `200`), followed by clean shutdown closing both ports (`PORTS_CLOSED_AFTER_KILL=True`).

### Known Limitations & Unverified Items
- **Windows Live GUI Automation E2E:** Interactive desktop/browser tests (opening Chrome, Notepad, Calculator, VS Code via live Tauri HUD + voice wake word) were **not executed live** in this headless session and remain unverified interactively.
- **Vision on Custom Endpoints:** Vireonix AI and Kilo AI explicitly reject image inputs; OVH Qwen was rate-limited (HTTP 429) on anonymous requests. Vision remains routed exclusively to vision-capable models.
- **OVH Qwen & Kilo AI Reliability Without Keys:** Anonymous OVH Qwen enforces strict rate limits (HTTP 429 under burst), and anonymous Kilo AI (`kilo-auto/free`) timed out at 15s during probing; keeping **Vireonix AI** as primary default ensures reliable responses with automatic fallback if Vireonix is ever unavailable.

---

## 8. Rollback Instructions

To revert the AI provider migration cleanly while preserving your personal data in `%APPDATA%\Jarvis`:

```powershell
cd F:\jarvis-windows

# Option A: Switch back to the original main branch
git switch main

# Option B: Discard uncommitted changes on the feature branch
git checkout -- .
```

If `%APPDATA%\Jarvis\config.json` saved `"model": "auto"` or `"ai_provider"`, you can reset it to legacy behavior by setting `"model": "gemini-3.5-flash"` (or selecting your legacy model in **Settings -> Intelligence**).
