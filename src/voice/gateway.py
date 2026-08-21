"""
语音网关 gateway.py —— 语音层接入 nanobot（方案 B：复用现有 WebSocket channel）。

数据流（Fun-ASR-Nano + VoxCPM2 流式）：
    耳麦麦克风 ──持续采集──> DynamicStreamingVAD（fsmn-vad 流式 + 动态静音阈值）
      │  offset（确认一句话结束，动态阈值：短句等更长静音不切碎）
      ▼
    按时间戳从音频缓冲截取该段 → Fun-ASR-Nano（常驻 GPU，整段识别）→ 文本
      ▼
    确定目标会话（自动跟随 /api/sessions 或 --chat-id 固定）
      ▼
    attach + WebSocket 发 message（webui=true）→ nanobot
      ▲
    收 delta 流 → StreamingTextSegmenter 按句切分 → tts_queue（边想边播）
      ▼
    TTS worker：VoxCPM2 generate_streaming → 逐 chunk 流式播放（StreamingPlayer）
      │  播放中 fsmn-vad 持续监听，用户开口 → interrupt_event.set()（打断）
      ▼
    停播放 + 停 TTS 流 + 停 delta 收集 → listen

模型常驻：fsmn-vad(CPU) + Fun-ASR-Nano(GPU) + VoxCPM2(GPU) 启动各加载一次。

用法（在 voiceEnv 下，cd 到 src/voice）：
    python gateway.py                      # 自动跟随 WebUI 最近活动会话
    python gateway.py --chat-id voice      # 固定进 voice 会话
    python gateway.py --device cuda        # 推理设备，默认 cuda
    python gateway.py --reference-wav speaker.wav   # VoxCPM2 音色克隆（可选）
    python gateway.py --voice-design  “xxx” # VoxCPM2音色定制

依赖：funasr>=1.4、modelscope、torch(CUDA)、sounddevice、soundfile、websockets、numpy、
      transformers、einops、inflect、wetext、librosa、safetensors。
注意：VoxCPM 的 torch.compile 有 CUDA graph TLS 单线程限制，TTS 统一走单线程 executor。
"""

import argparse
import asyncio
import json
import os
import re
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import urlopen

import numpy as np

# 项目根（src/voice -> src -> 项目根）
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

# VoxCPM 源码路径（当前复用参考项目精简版；后续 vendor 进本项目后改这里）
VOXCPM_SRC = (
    Path(__file__).resolve().parents[3]
    / "reference" / "Whispera" / "voxcpm-tts-streaming-module" / "src"
)

# 音频参数
SAMPLE_RATE = 16000
BLOCK_SAMPLES = 3200  # 200ms / 块
BLOCK_MS = BLOCK_SAMPLES / SAMPLE_RATE * 1000.0

DEFAULT_WS_URL = "ws://127.0.0.1:8765/"
DEFAULT_ASR_MODEL = "FunAudioLLM/Fun-ASR-Nano-2512"
DEFAULT_TTS_MODEL = str(Path.home() / "hubAgent" / "models" / "VoxCPM2")

# 热词文件（每行一个领域词，用于提升 ASR 对专业术语的识别率）
HOTWORDS_FILE = str(Path(__file__).resolve().parent / "hotwords.txt")

# API token 刷新阈值（秒），小于 token TTL（默认 300s）留安全余量
_TOKEN_REFRESH_S = 240.0


def _next_stream_item(stream):
    """从生成器取下一项；耗尽返回 (True, None)。"""
    try:
        return False, next(stream)
    except StopIteration:
        return True, None


def _close_generator(stream):
    """在调用线程关闭生成器，触发其 finally 清理（避免跨线程 close 段错误）。"""
    close = getattr(stream, "close", None)
    if callable(close):
        close()


def _load_hotwords(path: str) -> list[str]:
    """从热词文件读取领域词（每行一个，忽略空行与 # 注释）；文件不存在返回空列表。"""
    p = Path(path)
    if not p.exists():
        return []
    words: list[str] = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            words.append(line)
    return words


def _default_output_device():
    """自动选择播放输出设备，让播放跟随系统默认（像其他媒体播放器）。

    优先级：
      1) PulseAudio/PipeWire 默认输出（最贴合系统默认 sink）；
      2) 名字含 "usb" 的输出设备（外接 USB 音响/耳机；PortAudio 只有 ALSA 时兜底）；
      3) None（回退 PortAudio 默认设备）。
    """
    try:
        import sounddevice as sd

        # 1) PulseAudio 默认输出
        for ha in sd.query_hostapis():
            if "pulse" in str(ha.get("name", "")).lower():
                dev = int(ha.get("default_output_device", -1))
                if dev >= 0:
                    return dev

        # 2) 名字含 usb 的输出设备
        for i, dev in enumerate(sd.query_devices()):
            if dev.get("max_output_channels", 0) > 0 and "usb" in str(dev.get("name", "")).lower():
                return i
    except Exception:
        pass
    return None


def _clean_markdown(text: str) -> str:
    """清理 Agent 回复里的 Markdown 符号，避免被 TTS 逐字读出来。

    处理：标题 #、无序列表 -/*、有序列表 1.、加粗 **、斜体 *、行内代码 `、
    角标 °→度、多余空白。负数（-104.09）和小数（1.19）不受影响。
    """
    if not text:
        return text
    # 行首标题 #（# / ## / ### ...）
    text = re.sub(r"(?m)^#{1,6}\s*", "", text)
    # 行首无序列表：- 或 * 后跟空白（负数 -104 后跟数字，不匹配）
    text = re.sub(r"(?m)^\s*[-*]\s+", "", text)
    # 行首有序列表：数字 + . + 空白（小数 1.19 后跟数字，不匹配）
    text = re.sub(r"(?m)^\s*\d+\.\s+", "", text)
    # 加粗 **xxx**
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
    # 斜体 *xxx*（在加粗处理完后剩余的单个 *）
    text = re.sub(r"(?<!\*)\*([^*\n]+)\*(?!\*)", r"\1", text)
    # 行内代码 `xxx`
    text = re.sub(r"`([^`\n]+)`", r"\1", text)
    # 角标 ° → 度
    text = text.replace("°", "度")
    # 折叠多余空白/换行
    text = re.sub(r"\s+", " ", text).strip()
    return text


class StreamingTextSegmenter:
    """LLM 增量文本按句切分（搬自 Whispera，纯逻辑零依赖）。

    只在句末标点切分，保证一句韵律连续；160 字硬上限兜底防不吐音。
    `.` 特殊处理：前一个字符是数字则视为小数点（如 1.19°），不切，避免角度/坐标被切断。
    """

    def __init__(self, hard_limit: int = 160):
        self.hard_limit = hard_limit
        self.buffer = ""
        self.sentence_punct = set("!?。！？")  # 不含 `.`，`.` 单独处理

    def feed(self, text_delta: str) -> list[str]:
        chunks: list[str] = []
        if not text_delta:
            return chunks
        for char in text_delta:
            self.buffer += char
            if char == ".":
                # `.` 前是数字则是小数点（如 1.19），不切；否则按句号切
                prev = self.buffer[-2] if len(self.buffer) >= 2 else ""
                if prev.isdigit():
                    continue
                chunk = self._flush()
                if chunk:
                    chunks.append(chunk)
            elif char in self.sentence_punct:
                chunk = self._flush()
                if chunk:
                    chunks.append(chunk)
            elif len(self.buffer.strip()) >= self.hard_limit:
                chunk = self._flush_word_safe()
                if chunk:
                    chunks.append(chunk)
        return chunks

    def flush(self) -> str:
        return self._flush()

    def reset(self) -> None:
        self.buffer = ""

    def _flush(self) -> str:
        value = self.buffer.strip()
        self.buffer = ""
        return value

    def _flush_word_safe(self) -> str:
        stripped = self.buffer.strip()
        cut = stripped.rfind(" ")
        if cut <= 0:
            self.buffer = ""
            return stripped
        head = stripped[:cut].strip()
        self.buffer = stripped[cut + 1:]
        return head


# fsmn-vad 静音切分阈值（ms）。DynamicStreamingVAD 默认的「动态阈值」会随说话
# 时长越久把静音阈值压得越短（长句快切分），导致长句被切成片段送 Agent。
# 这里改成【固定阈值，不分长短句】：连续静音满 3s 才判定说完，保证一句话完整。
# 想更保守/更快可调这个值（越大越不易切碎，但说完后等识别的时间也越长）。
VAD_END_SILENCE_MS = 3000
SILENCE_SCHEDULE = [(float('inf'), VAD_END_SILENCE_MS)]


class VADEngine:
    """fsmn-vad 流式端点检测（基于 FunASR DynamicStreamingVAD）。

    feed() 返回新确认的语音段 [[start_ms, end_ms], ...]，时间戳相对 reset 起点。
    """

    def __init__(self, device: str = "cpu"):
        from funasr import AutoModel
        from funasr.models.fsmn_vad_streaming.dynamic_vad import DynamicStreamingVAD

        self._model = AutoModel(
            model="fsmn-vad", device=device, disable_update=True, disable_pbar=True
        )
        self._vad = DynamicStreamingVAD(self._model, silence_schedule=SILENCE_SCHEDULE)

    def feed(self, chunk_float32: np.ndarray) -> list[list[int]]:
        """喂入一段 float32（16k）音频，返回新确认的语音段。"""
        import torch

        t = torch.from_numpy(np.ascontiguousarray(chunk_float32, dtype=np.float32))
        return self._vad.feed(t)

    @property
    def is_speaking(self) -> bool:
        return self._vad.is_speaking

    def reset(self) -> None:
        self._vad.reset()


class ASREngine:
    """Fun-ASR-Nano 常驻封装（LLM-ASR，整段识别，切句交给外层 VAD）。"""

    def __init__(self, model: str = DEFAULT_ASR_MODEL, device: str = "cuda",
                 hotwords: list[str] | None = None):
        from funasr import AutoModel

        kwargs = dict(model=model, device=device, disable_update=True, disable_pbar=True)
        # 本地目录无需 hub；模型 id 时走 ModelScope
        if not os.path.isdir(model):
            kwargs["hub"] = "ms"
        self._model = AutoModel(**kwargs)
        self.hotwords = list(hotwords) if hotwords else None

    def transcribe(self, audio: np.ndarray) -> str:
        """识别一段 int16 音频，返回规整文本（Fun-ASR-Nano 自带标点）。"""
        import soundfile as sf

        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        tmp.close()
        try:
            sf.write(tmp.name, audio, SAMPLE_RATE)
            gen_kwargs = dict(input=tmp.name, cache={}, batch_size=1, language="中文", itn=True)
            if self.hotwords:
                gen_kwargs["hotwords"] = self.hotwords
            res = self._model.generate(**gen_kwargs)
            return (res[0]["text"] if res else "").strip()
        finally:
            os.unlink(tmp.name)


class TTSEngine:
    """VoxCPM2 常驻封装（流式合成，48kHz，逐 chunk 产出 float32）。"""

    def __init__(self, model_path: str = DEFAULT_TTS_MODEL, voxcpm_src: str | None = None,
                 optimize: bool = False, device: str | None = None):
        self._ensure_voxcpm_importable(voxcpm_src)
        from voxcpm import VoxCPM

        self._model = VoxCPM(
            voxcpm_model_path=model_path,
            enable_denoiser=False,
            optimize=optimize,
            device=device,
        )
        self.sample_rate = int(self._model.tts_model.sample_rate)

    def generate_streaming(self, text: str, reference_wav: str | None = None,
                           seed: int | None = None, cfg: float | None = None,
                           normalize: bool = False):
        """逐 chunk 产出 float32 一维 numpy 音频。"""
        kwargs = {}
        if reference_wav:
            kwargs["reference_wav_path"] = reference_wav
        if seed is not None:
            kwargs["seed"] = int(seed)
        if cfg is not None:
            kwargs["cfg_value"] = float(cfg)
        if normalize:
            kwargs["normalize"] = True
        for chunk in self._model.generate_streaming(text=text, **kwargs):
            yield np.asarray(chunk, dtype=np.float32).reshape(-1)

    @staticmethod
    def _ensure_voxcpm_importable(voxcpm_src: str | None) -> None:
        try:
            import voxcpm  # noqa: F401
            return
        except ImportError:
            pass
        src = Path(voxcpm_src or str(VOXCPM_SRC))
        if not (src / "voxcpm").exists():
            raise RuntimeError(
                f"未找到 voxcpm 源码：{src}。请用 --voxcpm-src 指定路径或 vendor 到本项目。"
            )
        sys.path.insert(0, str(src))


class StreamingPlayer:
    """sounddevice 流式播放 + 可打断（替代整段 sd.play）。"""

    def __init__(self, sample_rate: int, device=None):
        import sounddevice as sd

        if device is None:
            device = _default_output_device()
        self._stream = sd.OutputStream(
            samplerate=sample_rate, channels=1, dtype="float32", device=device
        )
        self._stream.start()

    def write(self, chunk: np.ndarray) -> None:
        self._stream.write(np.ascontiguousarray(chunk, dtype=np.float32))

    def stop(self) -> None:
        try:
            self._stream.stop()
            self._stream.close()
        except Exception:
            pass


class VoiceGateway:
    def __init__(self, ws_url: str, chat_id: str | None = None,
                 asr_model: str = DEFAULT_ASR_MODEL, tts_model: str = DEFAULT_TTS_MODEL,
                 voxcpm_src: str | None = None, device: str = "cuda",
                 reference_wav: str | None = None, optimize: bool = False,
                 seed: int | None = None, voice_design: str | None = None,
                 cfg: float | None = None, normalize: bool = True,
                 hotwords: list[str] | None = None, playback_device=None):
        self.ws_url = ws_url
        self.fixed_chat_id = chat_id
        self.asr_model = asr_model
        self.tts_model_path = tts_model
        self.voxcpm_src = voxcpm_src
        self.device = device
        self.reference_wav = reference_wav
        self.optimize = optimize
        self.seed = seed
        self.voice_design = voice_design
        self.cfg = cfg
        self.normalize = normalize
        self.hotwords = hotwords
        self.playback_device = playback_device

        # 会话路由：--chat-id 指定则固定；否则自动跟随 WebUI 最近活动会话
        self.active_chat_id: str | None = None
        self.default_chat_id: str | None = None

        self.api_token: str | None = None
        self.api_token_issued_at = 0.0

        self.vad: VADEngine | None = None
        self.asr: ASREngine | None = None
        self.tts: TTSEngine | None = None

        self.audio_q: asyncio.Queue[np.ndarray] = asyncio.Queue()
        self.stream = None

        # 音频缓冲 + 时间戳对齐（VAD 返回 [start_ms, end_ms] → 截取采样区间）
        self.vad_buffer: list[np.ndarray] = []
        self.buffer_offset_ms = 0.0

        # 状态机：listen -> waiting_reply -> speaking -> listen
        self.state = "listen"
        self.segmenter = StreamingTextSegmenter()
        self.tts_queue: asyncio.Queue[str | None] = asyncio.Queue()
        self.interrupt_event = asyncio.Event()
        # torch.compile CUDA graph TLS：TTS 推理固定单线程
        self.tts_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tts")
        self.tts_task: asyncio.Task | None = None
        self._loop: asyncio.AbstractEventLoop | None = None

    def load_models(self) -> None:
        print("加载 fsmn-vad ...")
        self.vad = VADEngine("cpu")  # 轻量，跑 CPU
        print("加载 Fun-ASR-Nano ...")
        self.asr = ASREngine(self.asr_model, self.device, self.hotwords)
        print("加载 VoxCPM2 ...")
        self.tts = TTSEngine(
            self.tts_model_path,
            voxcpm_src=self.voxcpm_src,
            optimize=self.optimize,
            device=None if self.device == "cpu" else self.device,
        )
        print("模型加载完成，开始监听 ...")

    # -- nanobot HTTP 查询（拿目标会话） ------------------------------------

    def _http_base(self) -> str:
        parts = urlsplit(self.ws_url)
        host = parts.hostname or "127.0.0.1"
        port = parts.port or 8765
        return f"http://{host}:{port}"

    def _get_api_token(self) -> str:
        now = time.time()
        if self.api_token and now - self.api_token_issued_at < _TOKEN_REFRESH_S:
            return self.api_token
        url = self._http_base() + "/webui/bootstrap"
        with urlopen(url, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        self.api_token = data["token"]
        self.api_token_issued_at = now
        return self.api_token

    def _get_active_chat_id(self) -> str | None:
        """返回 WebUI 最近活动会话的 chat_id；失败或为空返回 None。"""
        token = self._get_api_token()
        url = self._http_base() + "/api/sessions?token=" + token
        with urlopen(url, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        sessions = data.get("sessions", [])
        if not sessions:
            return None
        key = sessions[0].get("key", "")
        if isinstance(key, str) and key.startswith("websocket:"):
            return key.split(":", 1)[1]
        return None

    # -- 音频采集 ----------------------------------------------------------

    def _start_audio(self, loop: asyncio.AbstractEventLoop) -> None:
        import sounddevice as sd

        def callback(indata, frames, time_info, status):
            if status:
                print("音频状态:", status, file=sys.stderr)
            loop.call_soon_threadsafe(self.audio_q.put_nowait, indata[:, 0].copy())

        self.stream = sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="int16",
            blocksize=BLOCK_SAMPLES,
            callback=callback,
        )
        self.stream.start()

    def _stop_audio(self) -> None:
        if self.stream is not None:
            try:
                self.stream.stop()
                self.stream.close()
            except Exception:
                pass
            self.stream = None

    # -- 音频缓冲截取 -------------------------------------------------------

    def _extract_segment(self, start_ms: float, end_ms: float) -> np.ndarray | None:
        """按时间戳从缓冲截取语音段，并裁剪缓冲到 end_ms 之后。"""
        sr = SAMPLE_RATE
        rel_start = int(round((start_ms - self.buffer_offset_ms) / 1000.0 * sr))
        rel_end = int(round((end_ms - self.buffer_offset_ms) / 1000.0 * sr))

        full = np.concatenate(self.vad_buffer) if self.vad_buffer else np.zeros(0, dtype=np.int16)
        rel_start = max(0, rel_start)
        rel_end = min(len(full), rel_end)

        # 丢弃 rel_end 之前的采样，保持时间戳对齐
        self._trim_buffer(rel_end)
        self.buffer_offset_ms += rel_end / sr * 1000.0

        if rel_start >= rel_end:
            return None
        return full[rel_start:rel_end].copy()

    def _trim_buffer(self, keep_from: int) -> None:
        remaining = keep_from
        while remaining > 0 and self.vad_buffer:
            first = self.vad_buffer[0]
            if len(first) <= remaining:
                remaining -= len(first)
                self.vad_buffer.pop(0)
            else:
                self.vad_buffer[0] = first[remaining:]
                remaining = 0

    def _drain_tts_queue(self) -> None:
        while not self.tts_queue.empty():
            try:
                self.tts_queue.get_nowait()
                self.tts_queue.task_done()
            except asyncio.QueueEmpty:
                break

    # -- WebSocket 接收 -----------------------------------------------------

    async def _recv_loop(self, ws) -> None:
        async for raw in ws:
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                continue
            # 只处理当前目标会话的回复，忽略连接默认会话等其它会话
            cid = msg.get("chat_id")
            if self.active_chat_id is not None and cid and cid != self.active_chat_id:
                continue

            ev = msg.get("event")
            if ev in ("delta", "stream_end"):
                t = msg.get("text")
                if isinstance(t, str):
                    for chunk in self.segmenter.feed(t):
                        self.tts_queue.put_nowait(chunk)
            elif ev == "message":
                t = msg.get("text")
                if isinstance(t, str) and t:
                    for chunk in self.segmenter.feed(t):
                        self.tts_queue.put_nowait(chunk)
            elif ev == "turn_end":
                final = self.segmenter.flush()
                if final:
                    self.tts_queue.put_nowait(final)
                self.tts_queue.put_nowait(None)  # 结束哨兵

    # -- TTS worker（边想边播 + 流式播放） ----------------------------------

    async def _tts_worker(self) -> None:
        while True:
            text = await self.tts_queue.get()
            try:
                if text is None:
                    self.state = "listen"
                    return
                if self.interrupt_event.is_set():
                    return
                await self._speak_streaming(text)
            finally:
                self.tts_queue.task_done()
            if self.interrupt_event.is_set():
                return

    async def _speak_streaming(self, text: str) -> None:
        self.state = "speaking"
        print("回复:", text)
        loop = self._loop or asyncio.get_running_loop()
        speak_text = _clean_markdown(text)
        speak_text = f"({self.voice_design}){speak_text}" if self.voice_design else speak_text
        gen = self.tts.generate_streaming(speak_text, self.reference_wav, self.seed, self.cfg, self.normalize)
        player = StreamingPlayer(self.tts.sample_rate, self.playback_device)
        try:
            while not self.interrupt_event.is_set():
                done, chunk = await loop.run_in_executor(
                    self.tts_executor, _next_stream_item, gen
                )
                if done:
                    break
                try:
                    await asyncio.to_thread(player.write, chunk)
                except Exception:
                    break
        finally:
            # 在同一个单线程 executor 里关闭生成器（触发 CUDA 清理），
            # 避免取消协程时跨线程 GC close 导致段错误。
            try:
                await loop.run_in_executor(self.tts_executor, _close_generator, gen)
            except Exception:
                pass
            player.stop()
            if self.state == "speaking":
                self.state = "waiting_reply"

    # -- 音频块状态机（VAD 驱动） ------------------------------------------

    async def _handle_block(self, block: np.ndarray, ws) -> None:
        chunk_float = block.astype(np.float32) / 32768.0

        # 喂 VAD（阻塞推理，放线程），返回新确认的语音段
        segments = await asyncio.to_thread(self.vad.feed, chunk_float)
        self.vad_buffer.append(block)

        # 打断：等待回复 / 播报中，用户开口 → 置 interrupt_event。
        # 只置位 + 唤醒 worker，不 cancel 任务、不直接 stop 播放器：
        # 让 _speak_streaming 在下一个 chunk 边界自然退出，避免跨线程
        # 关闭 CUDA/PortAudio 导致段错误。
        if self.state in ("waiting_reply", "speaking"):
            if self.vad.is_speaking:
                self.interrupt_event.set()
                self._drain_tts_queue()
                self.tts_queue.put_nowait(None)  # 唤醒可能阻塞在 get() 的 worker
                self.state = "listen"
                print("（被打断）")
            # 仍裁剪缓冲，保持时间戳对齐（丢弃打断瞬间累积的残段）
            for seg in segments:
                self._extract_segment(seg[0], seg[1])
            return

        # 处理确认的段：只在 listen 态识别；其它态只裁剪缓冲
        for seg in segments:
            audio = self._extract_segment(seg[0], seg[1])
            if audio is not None and self.state == "listen":
                await self._process_utterance(audio, ws)

    async def _process_utterance(self, audio: np.ndarray, ws) -> None:
        self.state = "waiting_reply"
        self.interrupt_event.clear()
        self.segmenter.reset()
        self._drain_tts_queue()

        text = (await asyncio.to_thread(self.asr.transcribe, audio)).strip()
        if not text:
            self.state = "listen"
            return

        # 确定目标会话：固定 > 自动跟随 > 默认回退
        cid = self.fixed_chat_id
        if not cid:
            try:
                cid = await asyncio.to_thread(self._get_active_chat_id)
            except Exception as e:
                print("获取活跃会话失败:", e)
        if not cid:
            cid = self.default_chat_id

        if cid != self.active_chat_id:
            await ws.send(json.dumps({"type": "attach", "chat_id": cid}, ensure_ascii=False))
            self.active_chat_id = cid

        print("识别:", text, "→ 会话:", cid)
        await ws.send(
            json.dumps(
                {
                    "type": "message",
                    "chat_id": cid,
                    "content": text,
                    "webui": True,
                },
                ensure_ascii=False,
            )
        )

        self.tts_task = asyncio.create_task(self._tts_worker())

    # -- 主循环 -------------------------------------------------------------

    async def run(self) -> None:
        try:
            from websockets.asyncio.client import connect as ws_connect
        except ImportError:
            from websockets import connect as ws_connect  # type: ignore

        self._loop = asyncio.get_running_loop()
        async with ws_connect(self.ws_url) as ws:
            ready = json.loads(await ws.recv())
            self.default_chat_id = ready.get("chat_id")
            print("已连接 nanobot，默认会话 chat_id =", self.default_chat_id)

            recv_task = asyncio.create_task(self._recv_loop(ws))
            self._start_audio(self._loop)
            try:
                while True:
                    block = await self.audio_q.get()
                    await self._handle_block(block, ws)
            finally:
                self._stop_audio()
                recv_task.cancel()
                # 优雅停机：置 interrupt + 唤醒 worker，等它自然退出再关 executor，
                # 避免直接 cancel 协程时跨线程关闭 CUDA/PortAudio 段错误。
                self.interrupt_event.set()
                if self.tts_task is not None and not self.tts_task.done():
                    self.tts_queue.put_nowait(None)
                    try:
                        await asyncio.wait_for(self.tts_task, timeout=3.0)
                    except Exception:
                        self.tts_task.cancel()
                self.tts_executor.shutdown(wait=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="语音网关：语音 -> nanobot Agent -> 语音")
    parser.add_argument("--ws-url", default=DEFAULT_WS_URL, help="nanobot websocket 地址")
    parser.add_argument("--chat-id", default=None, help="固定目标会话 chat_id；缺省自动跟随 WebUI 最近活动会话")
    parser.add_argument("--device", default="cuda", help="ASR/TTS 推理设备 cuda/cpu，默认 cuda")
    parser.add_argument("--asr-model", default=DEFAULT_ASR_MODEL, help="Fun-ASR-Nano 模型 id 或本地目录")
    parser.add_argument("--hotwords", default=None, help="ASR 热词，逗号分隔；缺省读 src/voice/hotwords.txt，传空串禁用")
    parser.add_argument("--tts-model", default=DEFAULT_TTS_MODEL, help="VoxCPM2 本地模型目录")
    parser.add_argument("--voxcpm-src", default=str(VOXCPM_SRC), help="voxcpm 源码目录")
    parser.add_argument("--reference-wav", default=None, help="参考音频路径（VoxCPM2 音色克隆，稳定音色最推荐）")
    parser.add_argument("--voice-design", default=None, help="声音设定指令，如「年轻女性，温柔甜美」，无参考音频时指定音色")
    parser.add_argument("--seed", type=int, default=None, help="VoxCPM2 随机种子；缺省随机（音色自然但不固定），给非负整数则固定")
    parser.add_argument("--cfg", type=float, default=None, help="VoxCPM2 引导强度，默认 2.0；有电音/发嗡可降到 1.5~1.6")
    parser.add_argument("--no-normalize", action="store_true", help="关闭文本规范化（数字/日期/小数点等可能被逐字读）")
    parser.add_argument("--optimize", action="store_true", help="VoxCPM 开启 torch.compile（单线程 executor 已处理）")
    parser.add_argument("--output-device", default=None, help="播放输出设备：索引或名称（如 3 或 'USB Audio'）；缺省自动跟随 PulseAudio 默认输出")
    args = parser.parse_args()

    if args.hotwords is not None:
        hotwords = [w.strip() for w in args.hotwords.split(",") if w.strip()]
    else:
        hotwords = _load_hotwords(HOTWORDS_FILE)

    playback_device = args.output_device
    if playback_device is not None and playback_device.isdigit():
        playback_device = int(playback_device)

    gateway = VoiceGateway(
        args.ws_url,
        chat_id=args.chat_id,
        asr_model=args.asr_model,
        tts_model=args.tts_model,
        voxcpm_src=args.voxcpm_src,
        device=args.device,
        reference_wav=args.reference_wav,
        optimize=args.optimize,
        seed=None if args.seed is not None and args.seed < 0 else args.seed,
        voice_design=args.voice_design,
        cfg=args.cfg,
        normalize=not args.no_normalize,
        hotwords=hotwords,
        playback_device=playback_device,
    )
    gateway.load_models()
    try:
        asyncio.run(gateway.run())
    except KeyboardInterrupt:
        print("\n已退出")


if __name__ == "__main__":
    main()
