# FabStack

**Design semiconductor and microfabrication process flows, and see the 2D cross-section after every step.**

![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue)
![Platform: macOS and Windows](https://img.shields.io/badge/Platform-macOS%20%7C%20Windows-lightgrey)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)

![FabStack showing a gold and chromium lift-off on a glass wafer](docs/images/fabstack-main-window.png)

FabStack is a free, open-source desktop app for cleanroom users, students and
researchers. Build a process step by step, or describe it in plain English and
let the assistant prepare the steps. It keeps every dimension exact in
micrometers, and scales the drawing so that nanometer films stay visible on a
wafer that is hundreds of micrometers thick.

## What you can do

- **Simulate the common steps:** deposit, spin coat, bond, lithography, etch
  (anisotropic and isotropic), strip, lift-off, bake and flip.
- **Go back and forth:** step through the process history, with undo and redo.
- **Work on several processes** in tabs, with autosave and `.fab` files.
- **Export** images, complete process flows and Word documents.
- **Describe a process in words** with Fabrix, the built-in assistant.

## Quick start

You need [Python 3.10 or newer](https://www.python.org/downloads/). Download
FabStack with **Code → Download ZIP**, or clone it:

```bash
git clone https://github.com/antoniomaisto224/FabStack.git
cd FabStack
```

**macOS**

```bash
bash install_mac.sh
bash run_mac.sh
```

**Windows (PowerShell)**

```powershell
powershell -ExecutionPolicy Bypass -File install_windows.ps1
powershell -ExecutionPolicy Bypass -File run_windows.ps1
```

For a manual setup or help with problems, see the
[installation guide](INSTALLATION_GUIDE.md).

## Fabrix, the process assistant

![Fabrix turning a written request into a process plan](docs/images/fabrix-assistant.png)

Press the **Ai** button and describe the process in order. For example:

> On a 525 µm glass wafer, spin 2 µm SU-8 and open a central window of 0.4.
> Etch 300 nm of the glass, deposit 15 nm chrome and fill the rest of the
> etched depth with gold. Then lift off.

Fabrix prepares the steps, does the unit conversions, and asks when something
is missing or doesn't match your request. Nothing changes until you press
**Apply plan**. Always read the plan first, because the assistant can make
mistakes.

### Add the AI model (optional)

Fabrix works without any download, using simple built-in rules. For freer
language, add a local AI model. It runs entirely on your computer, so your
processes are not sent anywhere.

1. **Download the model** (3.9 GB):
   **[Mistral-7B-Instruct-v0.3-IQ4_XS.gguf](https://huggingface.co/bartowski/Mistral-7B-Instruct-v0.3-GGUF/resolve/main/Mistral-7B-Instruct-v0.3-IQ4_XS.gguf)**
   from [bartowski on Hugging Face](https://huggingface.co/bartowski/Mistral-7B-Instruct-v0.3-GGUF).
2. **Move the file into the FabStack folder**, next to `app.py`. Keep its name.
3. **Install the AI runtime** from the FabStack folder:

   macOS:

   ```bash
   ./venv/bin/python -m pip install "llama-cpp-python>=0.3,<0.4"
   ```

   Windows:

   ```powershell
   .\venv\Scripts\python -m pip install "llama-cpp-python>=0.3,<0.4"
   ```

   This may compile the runtime, which needs a C++ compiler: run
   `xcode-select --install` on macOS, or install the Visual Studio Build Tools
   on Windows.
4. **Restart FabStack** and open Fabrix. Wait for "Loading AI model…" to change
   to "Ready".

On an Apple M4 with 16 GB of memory, loading takes about 30 seconds and most
plans take 5 to 35 seconds.

## Good to know

- FabStack draws the geometry of a process. It doesn't model chemistry, etch
  rates or process yield, and it doesn't replace cleanroom or safety advice.
- Your materials and presets are stored outside the project folder:
  - macOS: `~/Library/Application Support/FabStack`
  - Windows: `%APPDATA%\FabStack`
  - Linux: `${XDG_DATA_HOME:-~/.local/share}/FabStack`

  Set `FABSTACK_DATA_DIR` to use another location.

## Contributing

Found a bug, or missing a process step?
[Open an issue](https://github.com/antoniomaisto224/FabStack/issues). If the
problem is with Fabrix, include your request and the plan it gave.

<details>
<summary><b>For developers: code structure, tests and release builds</b></summary>

### Code structure

The code lives in the `fabstack` package:

| Folder | Contents |
| --- | --- |
| `domain/` | Physical geometry and where each material came from |
| `operations/` | The process steps |
| `rendering/` | Display scaling and drawing |
| `presentation/` | Qt windows and dialogs |
| `assistant/` | Built-in planner and local AI model |
| `materials/` | Chemistry labels and the material library |
| `persistence/` | Loading and saving `.fab` files |

The small modules in the main folder keep older imports working. New code
should import from `fabstack.*`. See the
[architecture guide](docs/ARCHITECTURE.md) for details.

### Tests

```bash
QT_QPA_PLATFORM=offscreen ./venv/bin/python -m unittest discover -s tests -t .
QT_QPA_PLATFORM=offscreen ./venv/bin/python dimension_preservation_validation.py
QT_QPA_PLATFORM=offscreen ./venv/bin/python llm_planner_stress_test.py --mock-qwen --ui-validate
```

With the model installed, every plan comes from the model.
`FABSTACK_BUILTIN_PLANNER=1` uses the built-in planner together with the model.

### Release builds

- **macOS:** `./build_mac_app.sh` creates `dist/FabStack.app` and
  `dist/FabStack.dmg`. Public distribution also needs Apple Developer ID
  signing and notarization.
- **Windows:** `powershell -ExecutionPolicy Bypass -File build_windows.ps1`
  creates `dist/FabStack/` and, with
  [Inno Setup](https://jrsoftware.org/isdl.php) installed,
  `dist/FabStack-Setup.exe`. This must run on Windows.

The AI model isn't bundled. Set `FABSTACK_BUNDLE_MODEL=1` to include it.

</details>

## License

FabStack is released under the [MIT License](LICENSE). The AI model is a
separate download with its own license; see its Hugging Face page.
