# How to Run the Real-Time Voice Agent

This guide is for **anyone** who wants to run the app on their own laptop: Windows, macOS or Linux.
You don't need to know Python. Just follow the steps for your system.

> **How it runs:** the app runs **on your own laptop**. A small Python server starts in a terminal, and the app
> opens in your browser at `http://127.0.0.1:8000`. Nothing runs on the developer's computer.
> Your chats are saved only in **your** browser, and AI requests use **your own** API key.

---

## What you need (one time)

| What | Where to get it | Notes |
|---|---|---|
| **Python 3.11 or newer** | https://www.python.org/downloads/ | **Windows:** tick **"Add Python to PATH"** in the installer |
| **Google Chrome** | https://www.google.com/chrome/ | Other browsers may work, but Chrome is tested |
| **Git** (optional) | https://git-scm.com/downloads | Not needed if you download the ZIP |
| **Gemini API key** (optional) | https://aistudio.google.com → "Get API key" | Free. Without a key, everything works except the AI scene descriptions |
| Webcam + microphone | – | The browser asks for permission when you press **Start** |

To check your Python version, open a terminal and type:

| System | Command | Should print |
|---|---|---|
| Windows | `python --version` | `Python 3.11.x` or higher |
| macOS / Linux | `python3 --version` | `Python 3.11.x` or higher |

---

## Step 1: Get the code

**Option A, with Git:**

```
git clone https://github.com/Paandubanoth/real-time-voice-agent.git
cd real-time-voice-agent
```

**Option B, without Git:** open the GitHub page → green **Code** button → **Download ZIP** → unzip it →
open a terminal **inside** the unzipped folder.

How to open a terminal inside a folder:

| System | How |
|---|---|
| Windows | Open the folder in File Explorer → click the address bar → type `cmd` → Enter |
| macOS | Open the folder in VS Code → Terminal → New Terminal (recommended, see the macOS note below) |
| Linux | Right-click inside the folder → "Open in Terminal" |

---

## Step 2: Add your API key (optional, for AI descriptions)

1. Make a copy of the file `.env.example` and name the copy **`.env`** (exactly that, starting with a dot).

   | System | Command |
   |---|---|
   | Windows | `copy .env.example .env` |
   | macOS / Linux | `cp .env.example .env` |

2. Open `.env` in any text editor and paste your key after `GEMINI_API_KEY=`:

   ```
   GEMINI_API_KEY=paste-your-key-here
   ```

   Everything else in the file already has good default values. You don't need to change anything else.

3. Save the file.

> Your key stays in `.env` on your laptop. It is never sent to the browser, and `.gitignore` keeps it out of Git.
> **Never share your `.env` file** and never zip and send the folder with `.env` inside.

---

## Step 3: Start the app

This is **one command** on every system:

| System | Command | Or the shortcut |
|---|---|---|
| **Windows** | `python run.py` | Double-click **`start.bat`** |
| **macOS** | `python3 run.py` | `./start.command` |
| **Linux** | `python3 run.py` | `./start.command` |

### What happens the first time (about 3–5 minutes, once)

```
Python 3.11+ found
   ↓
creates a private environment in the folder .venv
   ↓
installs the libraries from requirements.txt   (FastAPI, OpenCV, ONNX Runtime, Gemini SDK …)
   ↓
downloads the speech-detection model (Silero VAD, 2 MB) into models/
   ↓
starts the server  →  opens Chrome at http://127.0.0.1:8000
```

### Every time after that (a few seconds)

```
python run.py  →  server starts  →  Chrome opens a fresh new chat
```

You'll see this in the terminal:

```
The server will stop automatically when you close the browser tab.
...
  ➜  App running at http://127.0.0.1:8000
```

---

## Step 4: Use it

1. Chrome opens the Voice Agent page.
2. Press the **Start** button at the bottom.
3. Chrome asks **"Allow camera and microphone?"** → click **Allow**.
4. Talk. A voice bubble appears each time you finish a sentence.
5. Show objects to the camera. The right panel shows **"What the assistant sees"** (needs the API key).
6. Press **Stop** to turn off the camera and mic.

The left sidebar keeps your chat history (in your browser only). **New chat** starts a fresh one.

## Step 5: Stop it

* **Just close the browser tab.** The server stops by itself about 5 seconds later.
* Or press **Ctrl + C** in the terminal.

---

## Extra options

| What | Windows | macOS / Linux |
|---|---|---|
| Keep the server running after closing the tab | `python run.py --keep-alive` | `python3 run.py --keep-alive` |
| Start without opening a browser | `python run.py --no-browser` | `python3 run.py --no-browser` |
| Run the automated tests | `.venv\Scripts\python -m pytest -q` | `.venv/bin/python -m pytest -q` |
| Run the vision benchmark | `.venv\Scripts\python tools\vision_benchmark.py` | `.venv/bin/python tools/vision_benchmark.py` |

---

## Problems and fixes

| Problem | Fix |
|---|---|
| `python` / `python3` is "not recognized" or "not found" | Install Python from python.org. On **Windows**, re-run the installer and tick **"Add Python to PATH"**. On Windows you can also try `py run.py` |
| "Python 3.11+ is needed" | Your Python is too old. Install a newer one from python.org |
| **macOS:** "Operation not permitted" / "Cannot read the project files" | macOS blocks Terminal from the Documents folder. Run the command from the **VS Code terminal**, or allow it: System Settings → Privacy & Security → Files and Folders → Terminal → Documents Folder |
| `./start.command: Permission denied` (macOS/Linux) | Run `chmod +x start.command` once, or just use `python3 run.py` |
| Camera/mic don't start | Click the camera icon in Chrome's address bar → Allow. Close other apps that use the camera (Zoom, Teams…) |
| "address already in use" | The app is already running in another terminal. Close it, or run `python run.py` again (it reuses the running one) |
| No AI descriptions; the panel says "Vision model not configured" | Add your key to `.env` (Step 2) and restart |
| "Installing dependencies failed" | Check your internet connection and run the command again. It continues where it stopped |

---

## What each user gets

```
  User A's laptop                       User B's laptop
 ┌─────────────────────────┐          ┌─────────────────────────┐
 │ terminal: python run.py │          │ terminal: python run.py │
 │ server (own copy)       │          │ server (own copy)       │
 │ Chrome → 127.0.0.1:8000 │          │ Chrome → 127.0.0.1:8000 │
 │ own .env → own API key  │          │ own .env → own API key  │
 │ own chat history        │          │ own chat history        │
 └─────────────────────────┘          └─────────────────────────┘
        nothing is shared between users
```
