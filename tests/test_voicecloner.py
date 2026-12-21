import builtins
import http.client
import json
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from voicecloner import audio, record, server, speak, train
from voicecloner.dataset import Voice
from voicecloner.paths import UserError
from voicecloner.text import split_text

R = audio.RATE


def tone(seconds, level=0.4):
    return (level * np.sin(2 * np.pi * 220 * np.arange(int(seconds * R)) / R)).astype(np.float32)


def quiet(seconds):
    return np.random.default_rng(0).normal(0, 0.0003, int(seconds * R)).astype(np.float32)


def take(seconds=5):
    return np.concatenate([quiet(1), tone(seconds), quiet(1)])


class TempVoice(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.voice = Voice("me", tmp.name)


class TextTests(unittest.TestCase):
    def test_no_words_lost_and_limit_kept(self):
        text = ("One sentence here. " * 40) + "\n\n" + ("word, " * 200) + "\n\n" + "x" * 700
        pieces = split_text(text)
        self.assertTrue(all(0 < len(p) <= 280 for p in pieces))
        self.assertEqual("".join("".join(pieces).split()), "".join(text.split()))

    def test_empty(self):
        self.assertEqual(split_text(" \n\n "), [])


class AudioTests(unittest.TestCase):
    def test_good_take_passes(self):
        self.assertEqual(audio.problems(take()), [])

    def test_bad_takes_are_explained(self):
        self.assertIn("almost no speech", audio.problems(quiet(5))[0])
        self.assertIn("distorted", " ".join(audio.problems(np.clip(take() * 5, -1, 1))))
        self.assertIn("too quiet", " ".join(audio.problems(take() * 0.01)))
        noisy = take() + np.random.default_rng(1).normal(0, 0.1, len(take()))
        self.assertIn("noise", " ".join(audio.problems(noisy)))

    def test_trim_keeps_speech(self):
        self.assertAlmostEqual(len(audio.trim(take(5))) / R, 5.3, delta=0.1)

    def test_split_on_silence(self):
        long = np.concatenate([p for _ in range(10) for p in (tone(4), quiet(0.6))])
        clips = audio.split_on_silence(long)
        self.assertEqual(len(clips), 4)  # 3 phrases fit in 15 s: 3+3+3+1
        self.assertTrue(all(3 <= len(c) / R <= 15.5 for c in clips))

    def test_wav_round_trip(self):
        with tempfile.TemporaryDirectory() as d:
            audio.write_wav(Path(d) / "a.wav", tone(1))
            back, rate = audio.read_wav(Path(d) / "a.wav")
        self.assertEqual(rate, R)
        np.testing.assert_allclose(back, tone(1), atol=1e-3)


class DatasetTests(TempVoice):
    def test_bad_names_rejected(self):
        for name in ("../x", "a b", ""):
            with self.assertRaises(UserError):
                Voice(name)

    def test_manifest_needs_enough_clips_then_uses_absolute_paths(self):
        self.voice.add(take(2), "one")
        with self.assertRaisesRegex(UserError, "at least 20"):
            self.voice.write_manifest()
        for i in range(19):
            self.voice.add(take(2), f"clip {i} \u00e9")
        path, rows = self.voice.write_manifest()
        lines = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(lines), 20)
        self.assertTrue(all(Path(x["audio"]).is_absolute() and Path(x["audio"]).exists() for x in lines))

    def test_reference_prefers_ten_seconds(self):
        for s in (2, 9, 20):
            self.voice.add(take(s), str(s))
        self.assertEqual(self.voice.reference()["text"], "9")

    def test_damaged_metadata_names_the_line(self):
        self.voice.add(take(2), "ok")
        with self.voice.metadata.open("a") as f:
            f.write("{broken\n")
        with self.assertRaisesRegex(UserError, "Line 2"):
            self.voice.entries()

    def test_consent_required_once(self):
        with self.assertRaises(UserError):
            self.voice.confirm_consent(lambda _: "no")
        self.voice.confirm_consent(lambda _: "yes")
        self.voice.confirm_consent(lambda _: self.fail("asked twice"))


class RecordTests(TempVoice):
    def test_retry_redo_and_resume(self):
        prompts = record.load_prompts()
        takes = iter([quiet(3), take(4), take(4)])  # rejected, redone, kept
        answers = iter(["yes", "", "", "r", "", "", "q"])
        with mock.patch.object(record, "capture", lambda: next(takes)), \
                mock.patch.object(builtins, "input", lambda *_: next(answers)), \
                mock.patch.object(builtins, "print"):
            record.record(self.voice)
        self.assertEqual([e["text"] for e in self.voice.entries()], [prompts[0]])
        shown = []
        with mock.patch.object(builtins, "input", lambda *_: "q"), \
                mock.patch.object(builtins, "print", lambda *a: shown.append(" ".join(map(str, a)))):
            record.record(self.voice)
        self.assertTrue(any(s.startswith("[2/") for s in shown))

    def test_prompts_are_unique(self):
        prompts = record.load_prompts()
        self.assertEqual(len(prompts), 60)
        self.assertEqual(len(set(prompts)), 60)


class SpeakTests(TempVoice):
    def test_joins_pieces_with_reference_voice(self):
        self.voice.add(take(5), "my words")
        calls = []

        def generate(**kw):
            calls.append(kw)
            return tone(1)

        model = types.SimpleNamespace(generate=generate, tts_model=types.SimpleNamespace(sample_rate=R))
        out = self.voice.dir / "out.wav"
        with mock.patch.object(builtins, "print"):
            seconds = speak.speak(self.voice, "First.\n\nSecond.", out, model=model)
        self.assertAlmostEqual(seconds, 2.3, places=2)
        self.assertEqual([c["text"] for c in calls], ["First.", "Second."])
        self.assertEqual(calls[0]["prompt_text"], "my words")
        self.assertTrue(out.exists())


class ServerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        patch = mock.patch.object(server, "Voice", lambda name: Voice(name, root))
        patch.start()
        self.addCleanup(patch.stop)
        self.http = server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        threading.Thread(target=self.http.serve_forever, daemon=True).start()
        self.addCleanup(self.http.server_close)
        self.addCleanup(self.http.shutdown)

    def call(self, path, body=None, headers=None):
        c = http.client.HTTPConnection("127.0.0.1", self.http.server_port, timeout=10)
        self.addCleanup(c.close)
        c.request("GET" if body is None else "POST", path, body,
                  headers if headers is not None else {"X-Voice": "1"})
        r = c.getresponse()
        data = r.read()
        return r.status, json.loads(data) if "json" in r.headers["Content-Type"] else data

    def test_record_replace_and_reject(self):
        good, bad = take(3).astype("<f4").tobytes(), quiet(3).astype("<f4").tobytes()
        self.assertEqual(self.call("/api/clip?voice=me&n=0&save=1", good)[0], 400)  # no consent yet
        self.call("/api/consent?voice=me", b"")
        self.assertEqual(self.call("/api/clip?voice=me&n=0", good), (200, {"problems": []}))
        self.assertEqual(self.call("/api/state?voice=me")[1]["clips"], 0)  # only checked, not saved
        self.assertTrue(self.call("/api/clip?voice=me&n=0&save=1", bad)[1]["problems"])
        for _ in range(2):
            self.call("/api/clip?voice=me&n=0&save=1", good)
        state = self.call("/api/state?voice=me")[1]
        self.assertEqual((state["clips"], state["prompts"][0]["done"]), (1, True))

    def test_other_websites_and_paths_refused(self):
        self.assertEqual(self.call("/api/consent?voice=me", b"", {})[0], 403)
        self.assertEqual(self.call("/", headers={"Host": "evil.example"})[0], 403)
        self.assertEqual(self.call("/api/audio?file=../README.md")[0], 404)
        self.assertEqual(self.call("/api/state?voice=../x")[0], 400)
        self.assertIn(b"Voice Cloner", self.call("/")[1])


class TrainTests(TempVoice):
    def test_steps_and_config(self):
        self.assertEqual([train.default_steps(n) for n in (20, 60, 9999)], [100, 150, 1000])
        cfg = train.build_config(self.voice, "m.jsonl", 150)
        self.assertEqual(json.loads(json.dumps(cfg)), cfg)
        self.assertNotRegex(json.dumps(cfg), r"\de-\d")  # YAML would read 1e-05 as text

    def test_checkpoints(self):
        self.assertIsNone(self.voice.checkpoint())
        with self.assertRaisesRegex(UserError, "No checkpoint for step 5"):
            self.voice.checkpoint(5)
        folder = self.voice.lora / "step_0000075"
        folder.mkdir(parents=True)
        (folder / "lora_weights.safetensors").touch()
        self.assertEqual(self.voice.checkpoint(75), folder)


if __name__ == "__main__":
    unittest.main()
