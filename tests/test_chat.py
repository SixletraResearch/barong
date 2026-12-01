"""TUI obrolan Barong (`barong.chat`): daftar model, perintah, dan alur headless lewat Textual Pilot."""

import asyncio
import json

import pytest

from barong.chat.engine import EXPORTS, Engine, GenConfig, list_models


def _needs(*names):
    missing = [n for n in names if not (EXPORTS / n / "model.safetensors").exists()]
    if missing:
        pytest.skip(f"export belum ada: {missing}")


def test_list_models_params_match_training_meta():
    _needs("barong-uji-50m-final")
    ms = {m.name: m for m in list_models()}
    m = ms["barong-uji-50m-final"]
    run = json.loads((EXPORTS.parent / "runs" / m.run / "meta.json").read_text())
    assert m.params == run["params"] and m.kind == "dasar" and m.ctl
    assert list_models()[0].locked  # model terkunci di atas


def test_transliteration_modes_need_no_model():
    e = Engine("cpu")
    assert e.check("aksara") == "" and "Belum ada model" in e.check("ban2id")
    aks = e.respond("aksara", "titiang lunga ka peken.", GenConfig())
    assert aks and all(0x1B00 <= ord(c) <= 0x1B7F for c in aks.replace(" ", "")) and "᭟" not in aks[:-1]
    assert e.respond("latin", "ᬧᭂᬓᭂᬦ᭄", GenConfig()) == "peken"


def test_tui_commands_dialog_and_markup_safety():
    from barong.chat.tui import BarongChat, Bubble, PickScreen

    async def run():
        app = BarongChat(device="cpu", model=None)  # tanpa memuat model
        async with app.run_test(size=(120, 36)) as pilot:

            async def say(t):
                app.query_one("#prompt").value = t
                await pilot.press("enter")
                await pilot.pause()
                await app.workers.wait_for_complete()
                await pilot.pause()

            await say("/models")
            assert isinstance(app.screen, PickScreen)
            await pilot.press("escape")
            assert not isinstance(app.screen, PickScreen) and app.engine.model is None
            await say("/suhu 0.5")
            await say("/maks 9999")
            await say("/skrip aksara")
            await say("/skrip klingon")
            assert (app.cfg.temperature, app.cfg.max_new_tokens, app.cfg.script) == (0.5, 1024, "aksara")
            await say("/mode aksara")
            await say("[bold]titiang[/bold]")  # kurung siku tidak boleh dibaca sebagai markup
            bubbles = list(app.query(Bubble))
            assert bubbles[-2]._body == "[bold]titiang[/bold]" and bubbles[-1]._body
            await say("/perintah-aneh")
            assert "tidak dikenal" in list(app.query(Bubble))[-1]._body

    asyncio.run(run())


def test_tui_loads_model_from_dialog_and_translates():
    _needs("barong-uji-50m-p4a-s2")
    from barong.chat.tui import BarongChat, Bubble

    async def run():
        app = BarongChat(device="cpu", model=None)
        async with app.run_test(size=(120, 36)) as pilot:
            app.query_one("#prompt").value = "/models"
            await pilot.press("enter")
            await pilot.pause()
            await pilot.press("enter")  # baris pertama = model tahap 2 terkunci
            await pilot.pause()
            await app.workers.wait_for_complete()
            assert app.engine.info.name == "barong-uji-50m-p4a-s2" and app.mode == "ban2id"
            app.query_one("#prompt").value = "Tiang lunga ka peken."
            await pilot.press("enter")
            await pilot.pause()
            await app.workers.wait_for_complete()
            await pilot.pause()
            out = list(app.query(Bubble))[-1]
            assert out._who == "Barong · ban2id" and "pasar" in out._body.lower()

    asyncio.run(run())


def test_resolve_device_aliases_and_errors(monkeypatch):
    import torch

    from barong.chat.engine import resolve_device

    assert resolve_device("cpu").type == "cpu"
    assert resolve_device("CPU ").type == "cpu"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resolve_device("auto").type == "cpu"
    for bad in ("gpu", "cuda", "gpu:0"):
        with pytest.raises(ValueError, match="CUDA tidak tersedia"):
            resolve_device(bad)
    with pytest.raises(ValueError, match="tidak dikenal"):
        resolve_device("tpu-ku")
    with pytest.raises(ValueError, match="tidak didukung"):
        resolve_device("meta")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    assert resolve_device("gpu") == torch.device("cuda")
    assert resolve_device("gpu:0") == torch.device("cuda:0")
    assert resolve_device("auto").type == "cuda"
    with pytest.raises(ValueError, match="GPU 1 tidak ada"):
        resolve_device("cuda:1")
