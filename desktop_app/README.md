# Pick and Pour desktop app

The Windows app measures liquid level entirely on the laptop. It captures the camera or recording locally and runs the trained TransLab and U-Net models in a background inference worker. The executable includes both model files and needs no downloads during use.

## Measure a pour

1. Open **Pick-and-Pour-Offline.exe**. Choose your camera by name, or open a recording.
2. Show the empty receiving glass and click **Start**. Wait for the glass outline before pouring. The first start loads the models from disk.
3. Use **Reset glass** after moving or replacing the glass. To switch cameras, click **Stop** and choose another camera.

The live preview continues during inference. The analyzed panel holds the most recent analyzed frame until the next result arrives. If a fill reading is more than a second old, its card shows **Last reading** and the age of the frame. The session card reports preview FPS, analyzed FPS, valid updates per second, and capture-to-display latency. Analyzed FPS includes frames that produced no fill reading and uses the same rolling five-second window as preview FPS. Enable **Diagnostic masks** before starting to display the model masks. Update rate depends on the hardware and footage.

Under **Local inference**, leave **Auto** selected or choose a detected GPU or your CPU before clicking **Start**. On Windows, Auto tries NVIDIA GPUs first, then other GPUs by dedicated video memory, and uses the CPU if acceleration is unavailable. GPU inference requires a DirectML-compatible adapter and driver. A manual GPU choice shows an error if the GPU cannot run the models. The card shows the active device during each session. Click **Stop** to change devices.

## Prepare the models for a new build

From this directory on a development machine with the previously trained checkpoints and PyTorch environment, run:

```sh
python prepare_runtime.py
python -m pip install 'onnx>=1.17,<2' onnxruntime==1.24.4
python export_offline_models.py
```

`prepare_runtime.py` stages the training checkpoints from the parent checkout by default. Pass `--source /path/to/model-checkout` to use another checkout. The export writes the two ONNX graphs and normalization settings into `liquid_level/_offline_models/` and copies the reference images if available. The training and export dependencies are needed on the build machine.

## Build the Windows executable

Copy the app folder containing the exported models to a Windows x64 build machine. Run these commands with Windows x64 Python 3.13 from the app folder.

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-windows-build.txt
.venv\Scripts\python.exe -m PyInstaller --onefile --windowed --noupx --name Pick-and-Pour-Offline --icon "liquid_level/assets/pick-and-pour.ico" --collect-binaries cv2 --collect-binaries onnxruntime --add-data "liquid_level/assets:liquid_level/assets" --add-data "liquid_level/_offline_models:liquid_level/_offline_models" windows_launcher.py
```

The executable appears in `dist/`.

## Verify and replay

The offline self-check writes a JSON file from the packaged model runtime and reference footage. The expected result is **43.6% fill**, with **174 px** of water and **399 px** of glass.

```powershell
Start-Process -Wait -FilePath ".\dist\Pick-and-Pour-Offline.exe" -ArgumentList "--verify-offline","offline-reference.json"
Get-Content .\offline-reference.json
```

With the Python dependencies in `requirements-client.txt` installed, run `python -m liquid_level.desktop` to start the same app from source, or `python -m liquid_level.replay /path/to/recording.mp4` for a headless measurement benchmark. The replay command accepts a video file or a directory of numbered `rgb_*.jpg` frames.
