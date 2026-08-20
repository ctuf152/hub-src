"""
语音网关 gateway.py —— 语音层接入 nanobot（方案 B：复用现有 WebSocket channel）。

数据流（阶段 1：模型常驻 + 接入系统，fsmn-vad 流式端点检测）：
    耳麦麦克风 ──持续采集──> DynamicStreamingVAD（fsmn-vad 流式 + 动态静音阈值）
      │  offset（确认一句话结束，动态阈值：短句等更长静音不切碎）
      ▼
    按时间戳从音频缓冲截取该段 → SenseVoice-Small（常驻，整段识别）→ 文本 + emotion
      ▼
    确定目标会话（自动跟随 /api/sessions 或 --chat-id 固定）
      ▼
    attach + WebSocket 发 message（webui=true）→ nanobot
      ▲
    收 delta / message / turn_end → 累积回复文字
      ▼
    回复文字 → CosyVoice-300M-SFT（常驻）→ 整段播报（播报中 VAD 持续监听，可打断）

模型常驻：fsmn-vad + SenseVoice + CosyVoice 在进程启动时各加载一次。

用法（在 voiceEnv 下，cd 到 src\\voice）：
    python gateway.py                    # 自动跟随 WebUI 最近活动会话
    python gateway.py --chat-id voice    # 固定进 voice 会话
    python gateway.py --spk "中文男"

依赖：funasr、modelscope、CosyVoice 仓库、sounddevice、soundfile、websockets、numpy。
"""

import argparse
import asyncio
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import urlopen

import numpy as np

# 项目根目录（src/voice -> src -> 项目根）
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
COSYVOICE_DIR = PROJECT_ROOT / "CosyVoice"

# 音频参数
SAMPLE_RATE = 16000
BLOCK_SAMPLES = 3200  # 200ms / 块
BLOCK_MS = BLOCK_SAMPLES / SAMPLE_RATE * 1000.0

DEFAULT_WS_URL = "ws://127.0.0.1:8765/"
DEFAULT_SPK = "中文女"

# API token 刷新阈值（秒），小于 token TTL（默认 300s）留安全余量
_TOKEN_REFRESH_S = 240.0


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
        self._vad = DynamicStreamingVAD(self._model)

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
    """SenseVoice-Small 常驻封装（整段识别，切句交给外层 VAD）。"""

    def __init__(self, device: str = "cpu"):
        from funasr import AutoModel
        from funasr.utils.postprocess_utils import rich_transcription_postprocess

        self._post = rich_transcription_postprocess
        self._model = AutoModel(model="iic/SenseVoiceSmall", device=device, disable_pbar=True)

    def transcribe(self, audio: np.ndarray) -> str:
        """识别一段 int16 音频，返回去噪后的文本（含情感/事件标注）。"""
        import soundfile as sf

        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        tmp.close()
        try:
            sf.write(tmp.name, audio, SAMPLE_RATE)
            res = self._model.generate(
                input=tmp.name, language="auto", use_itn=True, batch_size_s=60
            )
            text = res[0]["text"] if res else ""
            return self._post(text)
        finally:
            os.unlink(tmp.name)


class TTSEngine:
    """CosyVoice-300M-SFT 常驻封装（预置音色，无需克隆音频）。"""

    def __init__(self, spk: str = DEFAULT_SPK):
        sys.path.insert(0, str(COSYVOICE_DIR))
        sys.path.insert(0, str(COSYVOICE_DIR / "third_party" / "Matcha-TTS"))

        from cosyvoice.cli.cosyvoice import AutoModel

        self._model = AutoModel(model_dir="iic/CosyVoice-300M-SFT")
        self.spk = spk
        self.sample_rate = self._model.sample_rate

    def synthesize(self, text: str) -> np.ndarray | None:
        """合成整段语音（拼接 CosyVoice 的多段输出），返回 float32 一维 numpy 音频。"""
        parts: list[np.ndarray] = []
        for j in self._model.inference_sft(text, self.spk, stream=False):
            speech = j["tts_speech"]
            audio = speech.squeeze().numpy() if hasattr(speech, "numpy") else np.asarray(speech).squeeze()
            parts.append(audio.astype(np.float32))
        if not parts:
            return None
        gap = np.zeros(int(self.sample_rate * 0.2), dtype=np.float32)  # 段间 200ms 停顿
        merged = [parts[0]]
        for p in parts[1:]:
            merged.append(gap)
            merged.append(p)
        return np.concatenate(merged)


class VoiceGateway:
    def __init__(self, ws_url: str, spk: str, chat_id: str | None = None):
        self.ws_url = ws_url
        self.spk = spk

        # 会话路由：--chat-id 指定则固定；否则自动跟随 WebUI 最近活动会话
        self.fixed_chat_id = chat_id
        self.active_chat_id: str | None = None  # 当前真正在对话的目标会话
        self.default_chat_id: str | None = None  # ready 返回的连接默认会话（回退用）

        self.api_token: str | None = None
        self.api_token_issued_at = 0.0

        self.vad: VADEngine | None = None
        self.asr: ASREngine | None = None
        self.tts: TTSEngine | None = None

        self.audio_q: asyncio.Queue[np.ndarray] = asyncio.Queue()
        self.stream = None

        # 音频缓冲 + 时间戳对齐（VAD 返回 [start_ms, end_ms] → 截取采样区间）
        self.vad_buffer: list[np.ndarray] = []  # int16 块累积
        self.buffer_offset_ms = 0.0  # vad_buffer[0] 对应的绝对时间戳（相对 VAD reset）

        # 状态机：listen -> waiting_reply -> speaking -> listen
        self.state = "listen"
        self.reply_parts: list[str] = []

    def load_models(self, device: str = "cpu") -> None:
        print("加载 fsmn-vad ...")
        self.vad = VADEngine(device)
        print("加载 SenseVoice-Small ...")
        self.asr = ASREngine(device)
        print("加载 CosyVoice-300M-SFT ...")
        self.tts = TTSEngine(self.spk)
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

    # -- 播放 / 打断 --------------------------------------------------------

    def _stop_tts(self) -> None:
        import sounddevice as sd

        try:
            sd.stop()
        except Exception:
            pass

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
                    self.reply_parts.append(t)
            elif ev == "message":
                t = msg.get("text")
                if isinstance(t, str) and t and not self.reply_parts:
                    self.reply_parts.append(t)
            elif ev == "turn_end":
                text = "".join(self.reply_parts).strip()
                self.reply_parts = []
                if text:
                    asyncio.create_task(self._speak(text))
                else:
                    self.state = "listen"

    # -- TTS 播报（可被打断） ----------------------------------------------

    async def _speak(self, text: str) -> None:
        import sounddevice as sd

        self.state = "speaking"
        print("回复:", text)
        audio = await asyncio.to_thread(self.tts.synthesize, text)
        if self.state != "speaking" or audio is None:
            return
        sd.play(audio, self.tts.sample_rate)
        while self.state == "speaking":
            await asyncio.sleep(0.1)
            try:
                if sd.get_stream() is None:
                    break
            except Exception:
                break
        if self.state == "speaking":
            self.state = "listen"

    # -- 音频块状态机（VAD 驱动） ------------------------------------------

    async def _handle_block(self, block: np.ndarray, ws) -> None:
        chunk_float = block.astype(np.float32) / 32768.0

        # 喂 VAD（阻塞推理，放线程），返回新确认的语音段
        segments = await asyncio.to_thread(self.vad.feed, chunk_float)
        self.vad_buffer.append(block)

        # speaking 态：检测到用户开口 → 打断
        if self.state == "speaking":
            if self.vad.is_speaking:
                self._stop_tts()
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

    # -- 主循环 -------------------------------------------------------------

    async def run(self) -> None:
        try:
            from websockets.asyncio.client import connect as ws_connect
        except ImportError:
            from websockets import connect as ws_connect  # type: ignore

        loop = asyncio.get_running_loop()
        async with ws_connect(self.ws_url) as ws:
            ready = json.loads(await ws.recv())
            self.default_chat_id = ready.get("chat_id")
            print("已连接 nanobot，默认会话 chat_id =", self.default_chat_id)

            recv_task = asyncio.create_task(self._recv_loop(ws))
            self._start_audio(loop)
            try:
                while True:
                    block = await self.audio_q.get()
                    await self._handle_block(block, ws)
            finally:
                self._stop_audio()
                recv_task.cancel()


def main() -> None:
    parser = argparse.ArgumentParser(description="语音网关：语音 -> nanobot Agent -> 语音")
    parser.add_argument("--ws-url", default=DEFAULT_WS_URL, help="nanobot websocket 地址")
    parser.add_argument("--spk", default=DEFAULT_SPK, help="TTS 发音人，默认「中文女」")
    parser.add_argument("--device", default="cpu", help="VAD/ASR 推理设备 cpu/cuda，默认 cpu")
    parser.add_argument("--chat-id", default=None, help="固定目标会话 chat_id；缺省自动跟随 WebUI 最近活动会话")
    args = parser.parse_args()

    gateway = VoiceGateway(args.ws_url, args.spk, chat_id=args.chat_id)
    gateway.load_models(device=args.device)
    try:
        asyncio.run(gateway.run())
    except KeyboardInterrupt:
        print("\n已退出")


if __name__ == "__main__":
    main()
