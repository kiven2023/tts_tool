# 文件最顶部：必须先设置环境变量，解决Coqui无限询问协议
import os
os.environ["COQUI_TOS_AGREED"] = "1"
os.environ["TTS_HOME"] = os.path.expanduser("~/.cache/TTS")
if not os.environ.get("HF_ENDPOINT"):
    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import tkinter as tk
from tkinter import ttk, scrolledtext, filedialog, messagebox
import threading
import asyncio
import tempfile
import sys
import ctypes
import json
import wave
import time
import shutil
from pathlib import Path
from datetime import datetime

# ── TTS engines ──────────────────────────────────────────────────────────────
import edge_tts
import pyttsx3

# ── Voice cloning: Coqui TTS ────────────────────────────────────────────────
try:
    from TTS.api import TTS as CoquiTTS
    COQUI_AVAILABLE = True
except ImportError:
    COQUI_AVAILABLE = False

# ── Recording: pyaudio ──────────────────────────────────────────────────────
try:
    import pyaudio
    PYAUDIO_AVAILABLE = True
except ImportError:
    PYAUDIO_AVAILABLE = False


# ── Constants ────────────────────────────────────────────────────────────────
APP_DIR = Path(__file__).parent
VOICE_PROFILES_DIR = APP_DIR / "voice_profiles"
VOICE_PROFILES_DIR.mkdir(exist_ok=True)
SAMPLE_RATE = 22050
CHANNELS = 1
CHUNK = 1024
RECORD_FORMAT = pyaudio.paInt16 if PYAUDIO_AVAILABLE else None


# ── Audio playback via winmm ────────────────────────────────────────────────
def _mci(cmd: str):
    ctypes.windll.winmm.mciSendStringW(cmd, None, 0, 0)


def play_wav(path: str):
    abs_path = str(Path(path).resolve())
    try:
        _mci(f'open "{abs_path}" type waveaudio alias playback')
        _mci("play playback wait")
        _mci("close playback")
    except Exception:
        _mci("close playback")


def play_mp3(path: str):
    abs_path = str(Path(path).resolve())
    try:
        _mci(f'open "{abs_path}" type mpegvideo alias mp3play')
        _mci("play mp3play wait")
        _mci("close mp3play")
    except Exception:
        _mci("close mp3play")


def stop_all_playback():
    _mci("close playback")
    _mci("close mp3play")


# ── Voice Recorder ──────────────────────────────────────────────────────────
class VoiceRecorder:
    def __init__(self):
        self._recording = False
        self._frames: list[bytes] = []
        self._pa: pyaudio.PyAudio | None = None
        self._stream = None

    def start_recording(self):
        if not PYAUDIO_AVAILABLE:
            raise RuntimeError("pyaudio 未安装，请运行: pip install pyaudio")
        self._recording = True
        self._frames = []
        self._pa = pyaudio.PyAudio()
        self._stream = self._pa.open(
            format=RECORD_FORMAT,
            channels=CHANNELS,
            rate=SAMPLE_RATE,
            input=True,
            frames_per_buffer=CHUNK,
        )
        # 修复：增加sleep降低CPU占用，防止线程抢占IO锁导致程序崩溃
        while self._recording:
            try:
                data = self._stream.read(CHUNK, exception_on_overflow=False)
                self._frames.append(data)
            except OSError:
                break
            time.sleep(0.001)

    def stop_recording(self) -> str | None:
        self._recording = False
        if self._stream is None:
            return None
        self._stream.stop_stream()
        self._stream.close()
        self._pa.terminate()

        if not self._frames:
            return None

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        sample_path = str(VOICE_PROFILES_DIR / f"sample_{timestamp}.wav")

        wf = wave.open(sample_path, "wb")
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(self._pa.get_sample_size(RECORD_FORMAT))
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(b"".join(self._frames))
        wf.close()

        return sample_path

    @property
    def is_recording(self):
        return self._recording


# ── Voice Cloner (Coqui TTS) ────────────────────────────────────────────────
class VoiceCloner:
    def __init__(self):
        self._model = None
        self._model_loaded = False
        self._loading = False
        self._load_error = None

    def load_model(self, status_callback=None):
        if not COQUI_AVAILABLE:
            raise RuntimeError(
                "Coqui TTS 未安装，请运行:\n"
                "  pip install TTS\n"
                "（需要 Python 3.8-3.11，建议使用 conda 环境）"
            )
        if self._model_loaded:
            return
        if self._loading:
            if status_callback:
                status_callback("模型正在加载中，请稍候…")
            while self._loading:
                time.sleep(0.5)
            if self._load_error:
                raise self._load_error
            return
        self._loading = True
        self._load_error = None
        if status_callback:
            status_callback("正在加载语音克隆模型（首次加载需下载约 1GB）…")
        try:
            self._model = CoquiTTS("tts_models/multilingual/multi-dataset/xtts_v2")
            self._model_loaded = True
            if status_callback:
                status_callback("语音克隆模型加载完成！")
        except ImportError as e:
            # 捕获transformers版本冲突报错
            err_text = str(e)
            if "isin_mps_friendly" in err_text:
                err_msg = "依赖版本冲突：transformers版本过高！\n请修改库文件 autoregressive.py 增加兼容代码"
                if status_callback:
                    status_callback(err_msg)
                raise RuntimeError(err_msg) from e
        except Exception as e:
            self._load_error = e
            err_text = str(e)
            if "huggingface" in err_text.lower() or "connecttimeout" in err_text.lower() or "max retries" in err_text.lower():
                err_msg = (
                    "无法连接 HuggingFace 下载模型，请尝试以下方法：\n\n"
                    "1. 检查网络连接，确保能访问 huggingface.co\n"
                    "2. 设置代理：set HTTPS_PROXY=http://127.0.0.1:端口\n"
                    "3. 使用镜像：已自动配置 hf-mirror.com，如仍失败请手动设置：\n"
                    "   set HF_ENDPOINT=https://hf-mirror.com\n"
                    "4. 手动下载模型到 ~/.cache/TTS/ 目录\n\n"
                    f"原始错误: {err_text}"
                )
                if status_callback:
                    status_callback("模型加载失败: 网络连接超时")
                raise RuntimeError(err_msg) from e
            if status_callback:
                status_callback(f"模型加载失败: {e}")
            raise
        finally:
            self._loading = False

    def clone_speak(self, text: str, speaker_wav, output_path: str,
                    language: str = "en", status_callback=None):
        if not self._model_loaded:
            self.load_model(status_callback)
        if status_callback:
            status_callback("正在用你的声音合成语音…")
        # 修复：统一传入单个音频文件，规避多列表参数兼容bug
        if isinstance(speaker_wav, list):
            speaker_wav = speaker_wav[0]
        self._model.tts_to_file(
            text=text,
            speaker_wav=speaker_wav,
            language=language,
            file_path=output_path,
        )

    @property
    def is_loaded(self):
        return self._model_loaded

    @property
    def is_loading(self):
        return self._loading


# ── Main application ──────────────────────────────────────────────────────────
EDGE_VOICES = [
    ("en-GB-RyanNeural", "Ryan (Male)"),
    ("en-GB-ThomasNeural", "Thomas (Male)"),
    ("en-GB-SoniaNeural", "Sonia (Female)"),
    ("en-GB-LibbyNeural", "Libby (Female)"),
    ("en-GB-MaisieNeural", "Maisie (Female)"),
]

SAMPLE_SENTENCES = [
    "Hello, my name is and I am recording my voice for the voice cloning system.",
    "The quick brown fox jumps over the lazy dog near the river Thames in London.",
    "I enjoy reading books, drinking tea, and walking through the British countryside.",
    "Today is a wonderful day to learn about machine learning and artificial intelligence.",
    "Please speak clearly and naturally so the system can capture your unique voice.",
]


class BritishTTSApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("British English TTS - 英式英语语音合成（含语音克隆）")
        self.root.geometry("780x680")
        self.root.minsize(600, 500)

        self._speaking = False
        self._stop_flag = False
        self._offline_engine: pyttsx3.Engine | None = None
        self._offline_voices: list[tuple[str, str]] = []

        self._recorder = VoiceRecorder()
        self._cloner = VoiceCloner()
        self._sample_files: list[str] = []
        self._recording_thread: threading.Thread | None = None

        self._build_ui()
        self._detect_offline_voices()
        self._scan_existing_samples()
        self._preload_model()

    # ── UI builder ────────────────────────────────────────────────────────
    def _build_ui(self):
        notebook = ttk.Notebook(self.root)
        notebook.pack(fill=tk.BOTH, expand=True, padx=6, pady=(6, 0))

        tab_tts = ttk.Frame(notebook)
        tab_clone = ttk.Frame(notebook)
        notebook.add(tab_tts, text="  TTS 语音合成  ")
        notebook.add(tab_clone, text="  语音克隆 (Voice Clone)  ")

        self._build_tts_tab(tab_tts)
        self._build_clone_tab(tab_clone)

        self.status_var = tk.StringVar(value="Ready · British English")
        status_bar = ttk.Label(
            self.root, textvariable=self.status_var,
            relief=tk.SUNKEN, anchor=tk.W, padding=(8, 3),
        )
        status_bar.pack(fill=tk.X, side=tk.BOTTOM)

    def _build_tts_tab(self, parent):
        ctrl = ttk.LabelFrame(parent, text="Settings", padding=10)
        ctrl.pack(fill=tk.X, padx=10, pady=(10, 0))

        row0 = ttk.Frame(ctrl)
        row0.pack(fill=tk.X, pady=(0, 6))

        ttk.Label(row0, text="Voice:").pack(side=tk.LEFT)
        self.voice_var = tk.StringVar()
        self.voice_menu = ttk.Combobox(
            row0, textvariable=self.voice_var, state="readonly", width=28,
        )
        self.voice_menu.pack(side=tk.LEFT, padx=(4, 18))

        ttk.Label(row0, text="Mode:").pack(side=tk.LEFT)
        self.mode_var = tk.StringVar(value="Online (Neural)")
        self.mode_menu = ttk.Combobox(
            row0, textvariable=self.mode_var,
            values=["Online (Neural)", "Offline (SAPI5)"],
            state="readonly", width=16,
        )
        self.mode_menu.pack(side=tk.LEFT, padx=(4, 0))
        self.mode_menu.bind("<<ComboboxSelected>>", self._on_mode_change)

        row1 = ttk.Frame(ctrl)
        row1.pack(fill=tk.X)

        ttk.Label(row1, text="Speed:").pack(side=tk.LEFT)
        self.speed_var = tk.IntVar(value=0)
        ttk.Scale(
            row1, from_=-10, to=10, variable=self.speed_var,
            orient=tk.HORIZONTAL, length=200,
        ).pack(side=tk.LEFT, padx=(4, 6))
        self.speed_label = ttk.Label(row1, text="0", width=3)
        self.speed_label.pack(side=tk.LEFT)
        self.speed_var.trace_add(
            "write", lambda *a: self.speed_label.config(text=str(self.speed_var.get()))
        )

        text_frame = ttk.LabelFrame(parent, text="Enter text to speak", padding=6)
        text_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=(6, 0))

        self.text_area = scrolledtext.ScrolledText(
            text_frame, wrap=tk.WORD, font=("Segoe UI", 11), height=10,
        )
        self.text_area.pack(fill=tk.BOTH, expand=True)
        self.text_area.insert(
            tk.END,
            "Hello, and welcome to the British English text to speech tool. "
            "Type your text here and press speak.",
        )
        self.text_area.focus_set()

        btn_frame = ttk.Frame(parent, padding=(10, 6))
        btn_frame.pack(fill=tk.X)

        self.speak_btn = ttk.Button(btn_frame, text="▶ Speak", command=self._speak_thread)
        self.speak_btn.pack(side=tk.LEFT, padx=(0, 4))

        self.stop_btn = ttk.Button(btn_frame, text="■ Stop", command=self._stop, state="disabled")
        self.stop_btn.pack(side=tk.LEFT, padx=(0, 12))

        self.save_btn = ttk.Button(btn_frame, text="⎙ Save to file…", command=self._save_dialog)
        self.save_btn.pack(side=tk.LEFT)

        self._populate_online_voices()

    def _build_clone_tab(self, parent):
        # ── Step 1: Record samples ─────────────────────────────────────
        step1 = ttk.LabelFrame(parent, text="Step 1: 录制你的声音样本（至少录制 3 段）", padding=10)
        step1.pack(fill=tk.X, padx=10, pady=(10, 4))

        hint = ttk.Label(
            step1,
            text="请朗读以下句子，每句录制一次。尽量在安静环境中，用自然语速朗读。",
            wraplength=700,
        )
        hint.pack(anchor=tk.W, pady=(0, 6))

        sent_frame = ttk.Frame(step1)
        sent_frame.pack(fill=tk.X, pady=(0, 6))

        ttk.Label(sent_frame, text="朗读句子:").pack(side=tk.LEFT)
        self.sample_sentence_var = tk.StringVar()
        self.sample_sentence_menu = ttk.Combobox(
            sent_frame, textvariable=self.sample_sentence_var,
            values=SAMPLE_SENTENCES, state="readonly", width=80,
        )
        self.sample_sentence_menu.pack(side=tk.LEFT, padx=(4, 0))
        self.sample_sentence_var.set(SAMPLE_SENTENCES[0])

        rec_btn_frame = ttk.Frame(step1)
        rec_btn_frame.pack(fill=tk.X, pady=(0, 4))

        self.rec_btn = ttk.Button(rec_btn_frame, text="⏺ 开始录音", command=self._toggle_recording)
        self.rec_btn.pack(side=tk.LEFT, padx=(0, 8))

        self.rec_status_var = tk.StringVar(value="未录音")
        ttk.Label(rec_btn_frame, textvariable=self.rec_status_var, foreground="gray").pack(side=tk.LEFT)

        self.import_btn = ttk.Button(rec_btn_frame, text="📁 导入音频文件…", command=self._import_sample)
        self.import_btn.pack(side=tk.RIGHT)

        # Sample list
        sample_list_frame = ttk.Frame(step1)
        sample_list_frame.pack(fill=tk.X)

        ttk.Label(sample_list_frame, text="已录样本:").pack(anchor=tk.W)
        self.sample_listbox = tk.Listbox(sample_list_frame, height=4, font=("Segoe UI", 9))
        self.sample_listbox.pack(fill=tk.X, pady=(2, 4))

        sample_action_frame = ttk.Frame(step1)
        sample_action_frame.pack(fill=tk.X)

        ttk.Button(sample_action_frame, text="▶ 试听选中", command=self._preview_sample).pack(side=tk.LEFT, padx=(0, 4))
        ttk.Button(sample_action_frame, text="🗑 删除选中", command=self._delete_sample).pack(side=tk.LEFT)

        self.sample_count_var = tk.StringVar(value="样本数: 0")
        ttk.Label(sample_action_frame, textvariable=self.sample_count_var).pack(side=tk.RIGHT)

        # ── Step 2: Clone & Speak ──────────────────────────────────────
        step2 = ttk.LabelFrame(parent, text="Step 2: 用你的声音合成语音", padding=10)
        step2.pack(fill=tk.BOTH, expand=True, padx=10, pady=(4, 4))

        clone_text_frame = ttk.Frame(step2)
        clone_text_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 6))

        ttk.Label(clone_text_frame, text="输入要合成的文本:").pack(anchor=tk.W)
        self.clone_text = scrolledtext.ScrolledText(
            clone_text_frame, wrap=tk.WORD, font=("Segoe UI", 11), height=5,
        )
        self.clone_text.pack(fill=tk.BOTH, expand=True, pady=(2, 0))
        self.clone_text.insert(
            tk.END,
            "This is a demonstration of voice cloning technology. "
            "The machine learns from my voice samples and can now speak any text in my voice.",
        )

        lang_frame = ttk.Frame(step2)
        lang_frame.pack(fill=tk.X, pady=(0, 6))

        ttk.Label(lang_frame, text="语言:").pack(side=tk.LEFT)
        self.clone_lang_var = tk.StringVar(value="en")
        ttk.Combobox(
            lang_frame, textvariable=self.clone_lang_var,
            values=["en", "zh-cn", "fr", "de", "es", "ja", "ko"],
            state="readonly", width=8,
        ).pack(side=tk.LEFT, padx=(4, 18))

        clone_btn_frame = ttk.Frame(step2)
        clone_btn_frame.pack(fill=tk.X)

        self.clone_speak_btn = ttk.Button(
            clone_btn_frame, text="🎤 用我的声音朗读", command=self._clone_speak_thread,
        )
        self.clone_speak_btn.pack(side=tk.LEFT, padx=(0, 4))

        self.clone_stop_btn = ttk.Button(
            clone_btn_frame, text="■ 停止", command=self._stop, state="disabled",
        )
        self.clone_stop_btn.pack(side=tk.LEFT, padx=(0, 12))

        self.clone_save_btn = ttk.Button(
            clone_btn_frame, text="⎙ 保存克隆语音…", command=self._clone_save_dialog,
        )
        self.clone_save_btn.pack(side=tk.LEFT)

        # ── Dependency status ──────────────────────────────────────────
        dep_frame = ttk.LabelFrame(parent, text="依赖状态", padding=6)
        dep_frame.pack(fill=tk.X, padx=10, pady=(4, 6))

        deps = []
        deps.append(("Coqui TTS", COQUI_AVAILABLE, "pip install TTS"))
        deps.append(("PyAudio", PYAUDIO_AVAILABLE, "pip install pyaudio"))

        for name, available, install_cmd in deps:
            row = ttk.Frame(dep_frame)
            row.pack(fill=tk.X, pady=1)
            status_text = "✅ 已安装" if available else f"❌ 未安装 ({install_cmd})"
            color = "green" if available else "red"
            ttk.Label(row, text=f"{name}: ", font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT)
            ttk.Label(row, text=status_text, foreground=color, font=("Segoe UI", 9)).pack(side=tk.LEFT)

    # ── Voice helpers ─────────────────────────────────────────────────────
    def _preload_model(self):
        if not COQUI_AVAILABLE or self._cloner.is_loaded or self._cloner.is_loading:
            return
        def _do_preload():
            try:
                self._cloner.load_model(status_callback=lambda msg: self._set_status(msg))
            except Exception as e:
                err_msg = f"模型预加载失败: {e}"
                self._set_status(err_msg)
                self.root.after(0, lambda: messagebox.showerror("模型加载错误", err_msg))
        threading.Thread(target=_do_preload, daemon=True).start()

    def _populate_online_voices(self):
        self._voice_display_map = {display: vid for vid, display in EDGE_VOICES}
        self.voice_menu.config(values=list(self._voice_display_map.keys()))
        self.voice_var.set(EDGE_VOICES[0][1])

    def _detect_offline_voices(self):
        self._offline_voices = []
        try:
            engine = self._get_offline_engine()
            for v in engine.getProperty("voices"):
                name = v.name
                if "en-GB" in str(v.id).upper() or "great britain" in name.lower():
                    self._offline_voices.append((v.id, f"{name} ★"))
                else:
                    self._offline_voices.append((v.id, name))
        except Exception:
            pass

    def _get_offline_engine(self) -> pyttsx3.Engine:
        if self._offline_engine is None:
            self._offline_engine = pyttsx3.init()
        return self._offline_engine

    def _get_selected_voice(self) -> str:
        display = self.voice_var.get()
        if self.mode_var.get() == "Offline (SAPI5)":
            for vid, name in self._offline_voices:
                if name == display:
                    return vid
            return display
        return self._voice_display_map.get(display, display)

    # ── Sample management ─────────────────────────────────────────────────
    def _scan_existing_samples(self):
        self._sample_files = []
        for f in sorted(VOICE_PROFILES_DIR.glob("sample_*.wav")):
            self._sample_files.append(str(f))
        self._refresh_sample_list()

    def _refresh_sample_list(self):
        self.sample_listbox.delete(0, tk.END)
        for path in self._sample_files:
            name = Path(path).name
            self.sample_listbox.insert(tk.END, name)
        self.sample_count_var.set(f"样本数: {len(self._sample_files)}")

    def _import_sample(self):
        paths = filedialog.askopenfilenames(
            title="选择音频样本文件",
            filetypes=[("WAV Audio", "*.wav"), ("MP3 Audio", "*.mp3"), ("All Files", "*.*")],
        )
        if not paths:
            return
        for p in paths:
            dest = str(VOICE_PROFILES_DIR / f"imported_{Path(p).name}")
            shutil.copy2(p, dest)
            self._sample_files.append(dest)
        self._refresh_sample_list()
        self._set_status(f"已导入 {len(paths)} 个样本")

    def _preview_sample(self):
        sel = self.sample_listbox.curselection()
        if not sel:
            messagebox.showinfo("提示", "请先选择一个样本")
            return
        path = self._sample_files[sel[0]]
        self._set_status(f"试听: {Path(path).name}")
        threading.Thread(target=lambda: play_wav(path), daemon=True).start()

    def _delete_sample(self):
        sel = self.sample_listbox.curselection()
        if not sel:
            return
        idx = sel[0]
        path = self._sample_files.pop(idx)
        try:
            os.unlink(path)
        except Exception:
            pass
        self._refresh_sample_list()

    # ── Recording ─────────────────────────────────────────────────────────
    def _toggle_recording(self):
        if self._recorder.is_recording:
            self._stop_recording()
        else:
            self._start_recording()

    def _start_recording(self):
        if not PYAUDIO_AVAILABLE:
            messagebox.showerror(
                "缺少依赖",
                "录音功能需要 PyAudio，请运行:\npip install pyaudio",
            )
            return
        self._recording_thread = threading.Thread(target=self._do_record, daemon=True)
        self._recording_thread.start()

    def _do_record(self):
        # 所有UI操作统一after，线程安全
        self.root.after(0, lambda: self.rec_btn.config(text="⏹ 停止录音"))
        self.root.after(0, lambda: self.rec_status_var.set("🔴 录音中…"))
        self.root.after(0, lambda: self._set_status("录音中，请朗读选中的句子…"))
        self._recorder.start_recording()

    def _stop_recording(self):
        path = self._recorder.stop_recording()
        self.rec_btn.config(text="⏺ 开始录音")
        if path and os.path.exists(path):
            self._sample_files.append(path)
            self._refresh_sample_list()
            self.rec_status_var.set(f"已保存: {Path(path).name}")
            self._set_status(f"样本已保存 ({len(self._sample_files)} 个)")
        else:
            self.rec_status_var.set("录音失败")
            self._set_status("录音失败")

    # ── Event handlers ────────────────────────────────────────────────────
    def _on_mode_change(self, *_):
        if self.mode_var.get() == "Offline (SAPI5)":
            names = [name for _, name in self._offline_voices] if self._offline_voices else ["(no voices)"]
            self.voice_menu.config(values=names)
            self.voice_var.set(names[0] if names else "(no voices)")
        else:
            self._populate_online_voices()

    def _stop(self):
        self._stop_flag = True
        self._speaking = False
        stop_all_playback()
        if self._recorder.is_recording:
            self._stop_recording()
        self._set_ui_idle()
        self._set_status("Stopped")

    # ── Speak (original TTS) ──────────────────────────────────────────────
    def _speak_thread(self):
        t = threading.Thread(target=self._speak, daemon=True)
        t.start()

    def _speak(self):
        text = self.text_area.get("1.0", tk.END).strip()
        if not text or self._speaking:
            return

        self._speaking = True
        self._stop_flag = False
        self._set_ui_busy()
        self._set_status("Speaking…")

        try:
            if self.mode_var.get() == "Offline (SAPI5)":
                self._speak_offline(text)
            else:
                self._speak_online(text)
        except Exception as e:
            self._set_status(f"Error: {e}")
            self._speaking = False
            self._set_ui_idle()

    def _speak_online(self, text: str):
        voice = self._get_selected_voice()
        rate = self.speed_var.get()
        rate_str = f"{rate * 5:+d}%"

        try:
            comm = edge_tts.Communicate(text, voice=voice, rate=rate_str)
            tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
            asyncio.run(comm.save(tmp))

            if self._stop_flag:
                try:
                    os.unlink(tmp)
                except Exception:
                    return

            self._set_status("Playing audio…")
            play_wav(tmp)
            try:
                os.unlink(tmp)
            except Exception:
                pass

            if not self._stop_flag:
                self._set_status("Done")
        except Exception as e:
            self._set_status(f"Online failed, trying offline… ({e})")
            try:
                self._speak_offline(text)
                return
            except Exception as e2:
                self._set_status(f"Also offline failed: {e2}")

        self._speaking = False
        self._set_ui_idle()

    def _speak_offline(self, text: str):
        engine = self._get_offline_engine()
        voice_id = self._get_selected_voice()
        try:
            engine.setProperty("voice", voice_id)
        except Exception:
            pass
        rate_val = 200 + self.speed_var.get() * 8
        engine.setProperty("rate", rate_val)

        self._engine_running = True
        engine.connect("finished-utterance", self._on_offline_done)
        engine.say(text)
        engine.startLoop(False)

        # 修复：增加sleep降低CPU占用，防止卡死退出
        while self._engine_running and not self._stop_flag:
            engine.iterate()
            time.sleep(0.01)

        if self._stop_flag:
            engine.endLoop()
            self._speaking = False
            self._set_ui_idle()

    def _on_offline_done(self, *_):
        self._engine_running = False
        self._speaking = False
        self.root.after(0, self._set_ui_idle)
        self.root.after(0, lambda: self._set_status("Done"))

    # ── Voice Clone Speak ─────────────────────────────────────────────────
    def _clone_speak_thread(self):
        t = threading.Thread(target=self._clone_speak, daemon=True)
        t.start()

    def _clone_speak(self):
        text = self.clone_text.get("1.0", tk.END).strip()
        if not text:
            self.root.after(0, lambda: messagebox.showinfo("提示", "请输入要合成的文本"))
            return
        if not self._sample_files:
            self.root.after(0, lambda: messagebox.showinfo("提示", "请先录制至少一段声音样本"))
            return

        # 新增：语言匹配校验，防止英文文本选中文生成空白音频（听不到声音核心原因）
        lang = self.clone_lang_var.get()
        text_is_english = all(c.isascii() or c.isspace() or c in ",.?!'" for c in text)
        if text_is_english and lang != "en":
            self.root.after(0, lambda: messagebox.showwarning("语言不匹配", "当前文本为英文，请将语言切换为en，否则无法生成有效语音"))
            return

        self._speaking = True
        self._stop_flag = False
        self._set_ui_busy()
        self._set_status("正在准备语音克隆…")

        try:
            speaker_wav = self._sample_files
            tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name

            self._cloner.clone_speak(
                text=text,
                speaker_wav=speaker_wav,
                output_path=tmp,
                language=self.clone_lang_var.get(),
                status_callback=lambda msg: self._set_status(msg),
            )

            if self._stop_flag:
                try:
                    os.unlink(tmp)
                except Exception:
                    pass
                return

            self._set_status("正在播放克隆语音…")
            play_wav(tmp)
            try:
                os.unlink(tmp)
            except Exception:
                pass

            if not self._stop_flag:
                self._set_status("克隆语音播放完成")

        except Exception as e:
            err_msg = str(e)
            self._set_status(f"语音克隆失败: {err_msg}")
            self.root.after(0, lambda msg=err_msg: messagebox.showerror("语音克隆错误", msg))

        self._speaking = False
        self._set_ui_idle()

    # ── Save to file ──────────────────────────────────────────────────────
    def _save_dialog(self):
        text = self.text_area.get("1.0", tk.END).strip()
        if not text:
            self._set_status("No text to save")
            return

        path = filedialog.asksaveasfilename(
            title="Save audio as",
            defaultextension=".mp3",
            filetypes=[("MP3 Audio", "*.mp3"), ("WAV Audio", "*.wav")],
        )
        if not path:
            return

        t = threading.Thread(target=self._save_audio, args=(text, path), daemon=True)
        t.start()

    def _save_audio(self, text: str, path: str):
        self._set_status(f"Saving to {Path(path).name}…")
        try:
            if self.mode_var.get() == "Offline (SAPI5)":
                self._save_offline(text, path)
            else:
                self._save_online(text, path)
            self._set_status(f"Saved to {Path(path).name}")
        except Exception as e:
            self._set_status(f"Save failed: {e}")

    def _save_online(self, text: str, path: str):
        voice = self._get_selected_voice()
        rate = self.speed_var.get()
        rate_str = f"{rate * 5:+d}%"

        async def _run():
            await edge_tts.Communicate(text, voice=voice, rate=rate_str).save(path)

        asyncio.run(_run())

    def _save_offline(self, text: str, path: str):
        engine = self._get_offline_engine()
        try:
            engine.setProperty("voice", self._get_selected_voice())
        except Exception:
            pass
        engine.setProperty("rate", 200 + self.speed_var.get() * 8)
        engine.save_to_file(text, path)
        engine.runAndWait()

    # ── Clone Save ────────────────────────────────────────────────────────
    def _clone_save_dialog(self):
        text = self.clone_text.get("1.0", tk.END).strip()
        if not text:
            self._set_status("No text to save")
            return
        if not self._sample_files:
            self.root.after(0, lambda: messagebox.showinfo("提示", "请先录制声音样本"))
            return

        path = filedialog.asksaveasfilename(
            title="保存克隆语音",
            defaultextension=".wav",
            filetypes=[("WAV Audio", "*.wav")],
        )
        if not path:
            return

        t = threading.Thread(target=self._clone_save, args=(text, path), daemon=True)
        t.start()

    def _clone_save(self, text: str, path: str):
        self._set_status(f"正在生成克隆语音…")
        try:
            speaker_wav = self._sample_files
            self._cloner.clone_speak(
                text=text,
                speaker_wav=speaker_wav,
                output_path=path,
                language=self.clone_lang_var.get(),
                status_callback=lambda msg: self._set_status(msg),
            )
            self._set_status(f"已保存到 {Path(path).name}")
        except Exception as e:
            err_msg = str(e)
            self._set_status(f"保存失败: {err_msg}")
            self.root.after(0, lambda msg=err_msg: messagebox.showerror("保存错误", msg))

    # ── UI state helpers ──────────────────────────────────────────────────
    def _set_ui_busy(self):
        self.speak_btn.config(state="disabled")
        self.save_btn.config(state="disabled")
        self.stop_btn.config(state="normal")
        self.clone_speak_btn.config(state="disabled")
        self.clone_save_btn.config(state="disabled")
        self.clone_stop_btn.config(state="normal")
        self.rec_btn.config(state="disabled")

    def _set_ui_idle(self):
        self.speak_btn.config(state="normal")
        self.save_btn.config(state="normal")
        self.stop_btn.config(state="disabled")
        self.clone_speak_btn.config(state="normal")
        self.clone_save_btn.config(state="normal")
        self.clone_stop_btn.config(state="disabled")
        self.rec_btn.config(state="normal")

    def _set_status(self, msg: str):
        self.root.after(0, lambda: self.status_var.set(f"{msg} · British English"))

    def destroy(self):
        self._stop_flag = True
        self._recorder._recording = False
        stop_all_playback()
        if self._offline_engine:
            try:
                self._offline_engine.stop()
            except Exception:
                pass
        # 等待录音线程安全退出
        if self._recording_thread and self._recording_thread.is_alive():
            self._recording_thread.join(timeout=1)


# ── Entry point ─────────────────────────────────────────────────────────────
def main():
    root = tk.Tk()
    app = BritishTTSApp(root)
    root.protocol("WM_DELETE_WINDOW", lambda: (app.destroy(), root.destroy()))
    root.mainloop()


if __name__ == "__main__":
    main()