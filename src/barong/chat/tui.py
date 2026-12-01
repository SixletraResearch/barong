"""TUI obrolan Barong (Textual).

    .venv/bin/python -m barong.chat                      # model tahap 2 terkunci, mode ban2id
    .venv/bin/python -m barong.chat --model barong-uji-50m-final --device cpu   # atau --device gpu

Ketik teks lalu Enter. Perintah: /models (pilih model; ukuran 25M/50M/100M, dasar atau tahap 2), /mode, /suhu, /topp,
/maks, /rep, /skrip, /constraint, /seed, /info, /bersihkan, /bantuan, /keluar. Esc menghentikan generasi.
"""

from __future__ import annotations

import time
from dataclasses import replace

from rich.text import Text
from textual import work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.suggester import SuggestFromList
from textual.widgets import Footer, Header, Input, Label, OptionList, Static
from textual.widgets.option_list import Option

from barong.chat.engine import MODES, NEEDS, SCRIPTS, Engine, GenConfig, ModelInfo, list_models, resolve_device

COMMANDS = [
    "/models",
    "/mode",
    "/suhu",
    "/topp",
    "/maks",
    "/rep",
    "/skrip",
    "/constraint",
    "/seed",
    "/info",
    "/bersihkan",
    "/bantuan",
    "/keluar",
]
ALIASES = {"/model": "/models", "/temp": "/suhu", "/max": "/maks", "/clear": "/bersihkan", "/help": "/bantuan"}
ALIASES |= {"/quit": "/keluar", "/exit": "/keluar", "/script": "/skrip"}
HELP = """Perintah:
  /models [nama|nomor]      pilih model (jumlah parameter, dasar/tahap 2)
  /mode [lanjut|ban2id|id2ban|aksara|latin]
  /suhu 0.8   /topp 0.9   /rep 1.15   /maks 128      parameter generasi (mode lanjut)
  /skrip latin|aksara|id    token kontrol untuk mode lanjut
  /constraint on|off        constrained decoding aksara
  /seed 0|acak   /info   /bersihkan   /keluar
Esc menghentikan generasi. Barong belum model chat: tiap giliran berdiri sendiri."""


class Bubble(Static):
    """Satu pesan di log. Teks dirakit sebagai rich.Text supaya [kurung] dari pengguna tidak dibaca sebagai markup."""

    def __init__(self, who: str, who_style: str, body: str = "", kind: str = "barong") -> None:
        super().__init__(classes=f"msg {kind}")
        self._who, self._who_style, self._body, self._meta = who, who_style, body, ""

    def on_mount(self) -> None:
        self._render_text()

    def set_body(self, body: str, meta: str = "") -> None:
        self._body, self._meta = body, meta
        self._render_text()

    def _render_text(self) -> None:
        t = Text()
        t.append(f"{self._who}  ", style=self._who_style)
        t.append(self._body)
        if self._meta:
            t.append(f"   {self._meta}", style="dim")
        self.update(t)


class PickScreen(ModalScreen):
    """Dialog pilihan (dipakai /models dan /mode). Enter memilih, Esc batal."""

    BINDINGS = [Binding("escape", "dismiss_none", "Batal")]  # noqa: RUF012 — konvensi Textual

    def __init__(self, title: str, options: list[tuple[str, Text]], current: str | None) -> None:
        super().__init__()
        self._title, self._options, self._current = title, options, current

    def compose(self) -> ComposeResult:
        with Vertical(id="dialog"):
            yield Label(self._title, id="dialog-title")
            yield OptionList(*[Option(text, id=key) for key, text in self._options], id="pick")
            yield Label("↑/↓ pilih · Enter muat · Esc batal", id="dialog-help")

    def on_mount(self) -> None:
        ol = self.query_one(OptionList)
        keys = [k for k, _ in self._options]
        ol.highlighted = keys.index(self._current) if self._current in keys else 0
        ol.focus()

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        self.dismiss(event.option.id)

    def action_dismiss_none(self) -> None:
        self.dismiss(None)


class BarongChat(App):
    TITLE = "Barong"
    CSS = """
    #status { height: 1; padding: 0 1; background: $boost; color: $text-muted; }
    #log { height: 1fr; padding: 0 1; }
    .msg { margin: 0 0 1 0; }
    .sistem { color: $text-muted; }
    #prompt { margin: 0 1; }
    PickScreen { align: center middle; }
    #dialog { width: 100; max-width: 100%; height: auto; max-height: 85%; border: thick $primary;
              background: $surface; padding: 1 2; }
    #dialog-title { text-style: bold; margin-bottom: 1; }
    #dialog-help { color: $text-muted; margin-top: 1; }
    #pick { height: auto; max-height: 20; }
    """
    BINDINGS = [Binding("escape", "cancel", "Hentikan"), Binding("ctrl+l", "clear", "Bersihkan")]  # noqa: RUF012 — konvensi Textual

    def __init__(self, device: str = "auto", model: str | None = "", mode: str | None = None) -> None:
        super().__init__()
        self.engine = Engine(device)
        self.models = list_models()
        self.cfg = GenConfig()
        self.mode = mode
        self.busy = False
        self._start_model = model

    def compose(self) -> ComposeResult:
        yield Header()
        yield Static(id="status")
        yield VerticalScroll(id="log")
        yield Input(
            placeholder="Ketik teks lalu Enter · /models untuk memilih model · /bantuan",
            id="prompt",
            suggester=SuggestFromList(COMMANDS, case_sensitive=False),
        )
        yield Footer()

    def on_mount(self) -> None:
        self.system(
            "Selamat datang di Barong, model bahasa Bali uji coba. Barong belum model chat: pilih mode sesuai tugas "
            "(lanjutkan teks, terjemah, transliterasi).\n" + HELP
        )
        start = None
        if self._start_model is not None:  # None = jangan muat (uji); "" = model tahap 2 terkunci
            start = next((m for m in self.models if m.name == self._start_model), None) or next(
                (m for m in self.models if m.locked), self.models[0] if self.models else None
            )
        if start:
            self.load_model(start)
        self.refresh_status()
        self.query_one("#prompt", Input).focus()

    # ---------- tampilan ----------
    def system(self, text: str) -> Bubble:
        return self._add(Bubble("•", "bold magenta", text, kind="sistem"))

    def _add(self, b: Bubble) -> Bubble:
        log = self.query_one("#log", VerticalScroll)
        log.mount(b)
        log.scroll_end(animate=False)
        return b

    def refresh_status(self) -> None:
        m = self.engine.info
        model = f"{m.name} ({m.params_label}, {m.kind})" if m else "belum ada model"
        c = self.cfg
        gen = (
            f"suhu {c.temperature} · top-p {c.top_p} · rep {c.repetition_penalty} · maks {c.max_new_tokens}"
            f" · skrip <{c.script}>"
            if self.mode == "lanjut"
            else "greedy"
            if self.mode in NEEDS
            else "aturan"
        )
        self.query_one("#status", Static).update(
            Text(f"{model} · mode {self.mode or '-'} · {gen} · {self.engine.device.type}")
        )
        self.sub_title = m.name if m else ""

    # ---------- model ----------
    @work(thread=True, exclusive=True, group="load")
    def load_model(self, info: ModelInfo) -> None:
        self.call_from_thread(self._set_busy, True)
        bubble = self.call_from_thread(self.system, f"Memuat {info.name} ({info.params_label})…")
        t0 = time.time()
        try:
            self.engine.load(info)
        except Exception as e:  # noqa: BLE001 — tampilkan ke pengguna, jangan matikan TUI
            self.call_from_thread(bubble.set_body, f"Gagal memuat {info.name}: {e}")
        else:
            if self.mode is None or (self.mode in NEEDS and NEEDS[self.mode] != info.kind):
                self.mode = "ban2id" if info.kind == "tahap 2" else "lanjut"
            msg = f"Model {info.name} siap: {info.params_label} parameter, {info.kind}. Mode: {self.mode} ({MODES[self.mode]})."
            if info.kind == "dasar" and not info.ctl:
                msg += " Model ini dilatih tanpa token kontrol, jadi /skrip tidak berpengaruh."
            self.call_from_thread(bubble.set_body, msg, f"{time.time() - t0:.1f} dtk")
        finally:
            self.call_from_thread(self._set_busy, False)
            self.call_from_thread(self.refresh_status)

    def show_models(self) -> None:
        cur = self.engine.info.name if self.engine.info else None
        opts = []
        for i, m in enumerate(self.models, 1):
            t = Text("● " if m.name == cur else "  ", style="bold green")
            t.append(f"{i:>2}. {m.name:<24}", style="bold" if m.locked else "")
            t.append(f"{m.params_label:>7}  ", style="cyan")
            t.append(f"{m.kind:<8} ", style="green" if m.kind == "tahap 2" else "yellow")
            t.append(f"{m.size_mb:>4.0f} MB  ", style="dim")
            t.append(m.note, style="dim")
            opts.append((m.name, t))
        title = (
            f"Pilih model Barong ({len(self.models)} di exports/; ● = termuat; perangkat {self.engine.device.type})"
        )
        self.push_screen(PickScreen(title, opts, cur), self._picked_model)

    def _picked_model(self, name: str | None) -> None:
        if name and (m := next((x for x in self.models if x.name == name), None)):
            if self.engine.info and self.engine.info.name == name:
                self.system(f"{name} sudah termuat.")
            else:
                self.load_model(m)
        self.query_one("#prompt", Input).focus()

    def show_modes(self) -> None:
        opts = [(k, Text.assemble((f"{k:<8}", "bold"), "  ", v)) for k, v in MODES.items()]
        self.push_screen(PickScreen("Pilih mode", opts, self.mode), self._picked_mode)

    def _picked_mode(self, mode: str | None) -> None:
        if mode:
            self.set_mode(mode)
        self.query_one("#prompt", Input).focus()

    def set_mode(self, mode: str) -> None:
        if mode not in MODES:
            self.system(f"Mode tidak dikenal: {mode}. Pilihan: {', '.join(MODES)}")
            return
        self.mode = mode
        warn = self.engine.check(mode)
        self.system(f"Mode: {mode} ({MODES[mode]})." + (f" Perhatian: {warn}" if warn else ""))
        self.refresh_status()

    # ---------- input ----------
    def on_input_submitted(self, event: Input.Submitted) -> None:
        text = event.value.strip()
        event.input.value = ""
        if not text:
            return
        if text.startswith("/"):
            self.command(text)
            return
        if self.busy:
            self.system("Masih bekerja. Tunggu, atau tekan Esc untuk menghentikan.")
            return
        if warn := self.engine.check(self.mode or ""):
            self.system(warn)
            return
        self._add(Bubble("Anda", "bold cyan", text, kind="user"))
        bubble = self._add(Bubble(f"Barong · {self.mode}", "bold green", "…"))
        self.generate(self.mode, text, replace(self.cfg), bubble)

    @work(thread=True, exclusive=True, group="gen")
    def generate(self, mode: str, text: str, cfg: GenConfig, bubble: Bubble) -> None:
        self.call_from_thread(self._set_busy, True)
        t0 = time.time()

        def stream(t: str) -> None:
            self.call_from_thread(self._update_bubble, bubble, t, "")

        try:
            out = self.engine.respond(mode, text, cfg, stream)
            meta = f"{time.time() - t0:.1f} dtk" + (" · dihentikan" if self.engine._stop.is_set() else "")
            self.call_from_thread(self._update_bubble, bubble, out.strip() or "(keluaran kosong)", meta)
        except Exception as e:  # noqa: BLE001
            self.call_from_thread(self._update_bubble, bubble, f"Galat: {e}", "")
        finally:
            self.call_from_thread(self._set_busy, False)

    def _update_bubble(self, bubble: Bubble, body: str, meta: str) -> None:
        bubble.set_body(body, meta)
        self.query_one("#log", VerticalScroll).scroll_end(animate=False)

    def _set_busy(self, busy: bool) -> None:
        self.busy = busy
        self.query_one("#prompt", Input).placeholder = (
            "Sedang bekerja… Esc untuk menghentikan"
            if busy
            else "Ketik teks lalu Enter · /models untuk memilih model · /bantuan"
        )

    def command(self, line: str) -> None:
        cmd, _, arg = line.partition(" ")
        cmd, arg = ALIASES.get(cmd.lower(), cmd.lower()), arg.strip()
        c = self.cfg
        try:
            if cmd == "/models":
                if not arg:
                    self.show_models()
                    return
                pick = self.models[int(arg) - 1] if arg.isdigit() else next(m for m in self.models if m.name == arg)
                self._picked_model(pick.name)
            elif cmd == "/mode":
                self.show_modes() if not arg else self.set_mode(arg)
            elif cmd == "/suhu":
                c.temperature = max(0.0, float(arg))
                self.system(f"Suhu {c.temperature}" + (" (greedy)" if c.temperature == 0 else ""))
            elif cmd == "/topp":
                c.top_p = min(1.0, max(0.05, float(arg)))
                self.system(f"Top-p {c.top_p}")
            elif cmd == "/rep":
                c.repetition_penalty = max(1.0, float(arg))
                self.system(f"Penalti pengulangan {c.repetition_penalty}")
            elif cmd == "/maks":
                c.max_new_tokens = max(1, min(1024, int(arg)))
                self.system(f"Maksimum {c.max_new_tokens} token baru")
            elif cmd == "/skrip":
                if arg.strip("<>") not in SCRIPTS:
                    raise ValueError(f"pilihan: {', '.join(SCRIPTS)}")
                c.script = arg.strip("<>")
                self.system(f"Token kontrol <{c.script}> untuk mode lanjut")
            elif cmd == "/constraint":
                c.constrain = arg.lower() in ("on", "ya", "1", "true")
                self.system(f"Constrained decoding aksara {'aktif' if c.constrain else 'mati'}")
            elif cmd == "/seed":
                c.seed = None if arg in ("", "acak", "none") else int(arg)
                self.system(f"Seed {c.seed if c.seed is not None else 'acak'}")
            elif cmd == "/info":
                m = self.engine.info
                self.system(
                    (f"Model {m.name} · {m.params:,} parameter · {m.kind} · run {m.run} · {m.note}\n" if m else "")
                    + f"Mode {self.mode} · {c} · perangkat {self.engine.device}"
                )
            elif cmd == "/bersihkan":
                self.action_clear()
            elif cmd == "/bantuan":
                self.system(HELP)
            elif cmd == "/keluar":
                self.exit()
            else:
                self.system(f"Perintah tidak dikenal: {cmd}. Ketik /bantuan.")
        except (ValueError, IndexError, StopIteration) as e:
            self.system(f"Argumen tidak valid untuk {cmd}: {e or arg}")
        self.refresh_status()

    def action_cancel(self) -> None:
        if self.busy:
            self.engine.cancel()

    def action_clear(self) -> None:
        self.query_one("#log", VerticalScroll).remove_children()


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="", help="nama folder di exports/ (bawaan: model tahap 2 terkunci)")
    ap.add_argument("--mode", choices=list(MODES), default=None)
    ap.add_argument("--device", default="auto", help="auto, cpu, cuda, atau gpu (alias cuda); bisa :N")
    a = ap.parse_args()
    try:
        resolve_device(a.device)
    except ValueError as e:
        ap.error(f"--device: {e}")
    BarongChat(device=a.device, model=a.model, mode=a.mode).run()


if __name__ == "__main__":
    main()
