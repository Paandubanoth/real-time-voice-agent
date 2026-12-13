# How to Run

The app runs on your own computer. A small Python server starts in a terminal, and the app opens in Chrome.

---

## 1. What you need

* **Python 3.11 or newer**: https://www.python.org/downloads/
  (Windows: tick **"Add Python to PATH"** while installing.)
* **Google Chrome**
* **A Gemini API key** (free): https://aistudio.google.com, then "Get API key"
* A webcam and a microphone. **Headphones are recommended.**

Check your Python version in a terminal:

```
python --version        (Windows)
python3 --version       (macOS / Linux)
```

---

## 2. Get the code

```
git clone https://github.com/Paandubanoth/real-time-voice-agent.git
cd real-time-voice-agent
```

Or on GitHub click **Code → Download ZIP**, unzip it, and open a terminal inside the folder.

---

## 3. Add your Gemini key

Copy the settings template:

```
copy .env.example .env      (Windows)
cp .env.example .env        (macOS / Linux)
```

Open `.env` in any text editor, paste your key after `GEMINI_API_KEY=`, and save:

```
GEMINI_API_KEY=your-key-here
```

Do not change anything else. Never share your `.env` file; it contains your key.

---

## 4. Start the app

| Your computer | Command | Shortcut |
|---|---|---|
| Windows | `python run.py` | double-click `start.bat` |
| macOS | `python3 run.py` | `./start.command` |
| Linux | `python3 run.py` | `./start.command` |

**The first start takes 5 to 15 minutes.** It installs the Python libraries and downloads the speech models
(about 800 MB). This happens only once.

After that, the app starts in a few seconds and Chrome opens `http://127.0.0.1:8000` by itself.

---

## 5. Use it

1. Press **Start** and allow the camera and microphone.
2. Hold an object in front of the camera and ask a question out loud, for example
   *"What am I holding?"*
3. The answer appears in the chat and is spoken aloud.
4. Ask a follow-up, for example *"What is its purpose?"*
5. To interrupt the assistant, just start talking while it speaks, for example
   *"Stop. Give me only the short answer."*
6. Press **Stop** when you are done.

The right-hand panel shows what the camera sees and the timing numbers.

---

## 6. Stop the app

Close the browser tab. The server stops by itself after about 5 seconds.
You can also press **Ctrl + C** in the terminal.

---

## 7. If something goes wrong

| Problem | What to do |
|---|---|
| `python` or `python3` is not found | Install Python. On Windows, reinstall it with "Add Python to PATH" ticked, or try `py run.py` |
| macOS: "Operation not permitted" | Run the command from the VS Code terminal instead of the Terminal app |
| The camera or microphone does not start | Click the camera icon in Chrome's address bar and choose Allow. Close Zoom/Teams if they are using the camera |
| No answers, or "answers need a Gemini key" | Check that your key is in `.env`, then restart the app |
| "Gemini rate limit reached" | The free Gemini key allows only a limited number of requests. Wait a minute and ask again |
| The assistant stops talking by itself | It is hearing its own voice from the speakers. Use headphones |
| The page looks old after an update | Reload the page once (Cmd + R or Ctrl + R) |
| The first start seems stuck | It is downloading the speech models. Wait, then open `http://127.0.0.1:8000` |

---

## 8. Tests and measurements (optional)

Use `.venv/bin/python` on macOS/Linux, or `.venv\Scripts\python` on Windows.

| What | Command |
|---|---|
| Run all automatic tests (58 tests, about 40 s, no API calls) | `.venv/bin/python -m pytest -q` |
| Camera filter benchmark | `.venv/bin/python tools/vision_benchmark.py` |
| Answer speed benchmark (app must be running) | `.venv/bin/python tools/turn_benchmark.py` |
| Interruption benchmark (app must be running) | `.venv/bin/python tools/bargein_benchmark.py` |

The two benchmarks that need the app running use your Gemini key (about 50 requests each).
