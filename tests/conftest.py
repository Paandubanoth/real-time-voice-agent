"""Test setup: never call paid APIs or write to the real benchmark log from tests.

Real environment variables take precedence over .env, so blanking them here
disables the Gemini key for the whole test run. Tests that need a model
install a fake one on app.state.
"""

import os
import tempfile

os.environ["GEMINI_API_KEY"] = ""
os.environ["GOOGLE_API_KEY"] = ""
os.environ["ANTHROPIC_API_KEY"] = ""
os.environ["VLM_PROVIDER"] = "none"
os.environ["TURN_LOG"] = os.path.join(tempfile.mkdtemp(prefix="turns-"), "turns.jsonl")
