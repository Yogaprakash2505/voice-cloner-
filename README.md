# Voice Cloner

Train an AI voice on your own recordings, then turn any English script into speech that sounds like you.
Everything runs on your own computer. Your recordings are never uploaded.

## What you need

- Windows or Linux, with Python 3.10, 3.11 or 3.12. Tested on Windows 11 with Python 3.12
- On Windows, a short folder path such as `C:\voice-cloner`: PyTorch cannot load from very long paths
- About 12 GB of free disk space
- To train: an NVIDIA graphics card with 8 GB of memory. Training used about 6.5 GB on an RTX 5050 laptop
- Without an NVIDIA card you can still use instant cloning, slowly

The commands below are for Windows. On Linux, use `python3 install.py`, and `./voice.sh` instead of `.\voice`.

## 1. Install

```powershell
py -3.12 install.py
```

This downloads several gigabytes, once. Then check that everything is ready:

```powershell
.\voice doctor
```

## The easy way: use the web page

```powershell
.\voice ui
```

This opens `http://localhost:8765`, where you can record, make speech and train. The page runs only on your
computer. **Is it working?** at the top shows whether the model, graphics card and recordings are ready.
The steps below do the same things by typing commands.

## 2. Record your voice

```powershell
.\voice record my-voice
```

The tool shows a sentence, you read it aloud, and it checks the sound quality. There are 60 sentences.
You can quit and continue later. To use your own sentences, edit `prompts/english.txt`.

**Already have recordings?** Import them instead. Any common audio or video format works:

```powershell
py -3.12 install.py --with-import
```

```powershell
.\voice import my-voice "C:\path\to\recording.m4a"
```

The words are written down automatically in `voices/my-voice/metadata.jsonl`.
Correct any mistakes there before training.

## 3. Try the instant clone

This works after a single recording, before any training:

```powershell
.\voice say my-voice --text "Hello, this is my cloned voice."
```

The result is saved in the `output` folder.

## 4. Train

You need at least 20 clips. All 60 will give a better result.

```powershell
.\voice train my-voice
```

On an RTX 5050 laptop each step takes about 2 seconds, so 60 clips (150 steps) take about 5 minutes.
Keep a laptop plugged in with its lid open. If training is interrupted, run the same command again and it continues from the last saved step.

## 5. Turn a script into speech

```powershell
.\voice say my-voice --file script.txt
```

The trained voice is used automatically. Add `--untrained` to compare it with the instant clone.

## If it does not sound right

| Problem | Try |
|---|---|
| Does not sound enough like you | Record all 60 sentences, then `train my-voice --steps 600` |
| Words are skipped or slurred | Too much training: use an earlier step, e.g. `say my-voice --checkpoint 100 ...` |
| Noise or echo | Record again in a quieter room; the voice copies the room too |
| One sentence came out badly | Run it again, or set `--seed 1`, `--seed 2` and so on |

The step numbers available to `--checkpoint` are the `step_...` folders in `voices/my-voice/lora`.

## Privacy and responsible use

- `voices/` and `output/` are ignored by Git, so your voice is not published with the code.
  Anyone who has your trained voice files can speak as you, so do not share them.
- Only clone your own voice, or one whose speaker has clearly agreed.
- Tell your audience when a voice is AI-generated if the platform's rules ask for it.

## Tests

These need only Python and NumPy, not the voice model:

```powershell
py -3.12 -m unittest discover tests
```

## Credits

Speech and training use [VoxCPM 1.5](https://github.com/OpenBMB/VoxCPM) by OpenBMB (Apache-2.0),
which `install.py` downloads. Its model card advises careful testing before commercial use.
The code in this repository is under the MIT License.
