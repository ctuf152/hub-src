"""
SenseVoice-Small 语音识别验证脚本（初步验证：语音 → 文字 + 情感 + 事件）。

用途：验证本地离线 ASR 在本机跑通「耳麦音频 → 识别文字」。

用法（在 voiceEnv 下）：
    python voice_asr.py                      # 麦克风录音 6 秒后识别
    python voice_asr.py --seconds 10         # 录音 10 秒
    python voice_asr.py --wav test.wav       # 直接识别音频文件（无需麦克风库）

依赖：funasr、modelscope；麦克风模式额外需要 sounddevice、soundfile。
"""

import argparse
import tempfile
from pathlib import Path


def record(seconds: int, sample_rate: int = 16000) -> str:
    """麦克风录音，返回临时 wav 文件路径。"""
    try:
        import sounddevice as sd
        import soundfile as sf
    except ImportError:
        raise SystemExit(
            "缺少 sounddevice/soundfile，请先安装：pip install sounddevice soundfile"
        )

    print(f"开始录音 {seconds} 秒，请对麦克风说话...")
    audio = sd.rec(int(seconds * sample_rate), samplerate=sample_rate, channels=1, dtype="int16")
    sd.wait()

    tmp = Path(tempfile.gettempdir()) / "voice_asr_tmp.wav"
    sf.write(str(tmp), audio.squeeze(), sample_rate)
    return str(tmp)


def main():
    parser = argparse.ArgumentParser(description="SenseVoice-Small 语音识别验证")
    parser.add_argument("--wav", default=None, help="音频文件路径；缺省则用麦克风录音")
    parser.add_argument("--seconds", type=int, default=6, help="麦克风录音时长（秒），默认 6")
    parser.add_argument("--device", default="cpu", help="推理设备 cpu/cuda，默认 cpu")
    args = parser.parse_args()

    from funasr import AutoModel
    from funasr.utils.postprocess_utils import rich_transcription_postprocess

    print("加载 SenseVoice-Small（含 fsmn-vad）...")
    model = AutoModel(model="iic/SenseVoiceSmall", vad_model="fsmn-vad", device=args.device)

    audio_input = args.wav or record(args.seconds)
    print(f"识别输入: {audio_input}")

    res = model.generate(input=audio_input, language="auto", use_itn=True, batch_size_s=60)

    print("\n=== 识别结果 ===")
    print(rich_transcription_postprocess(res[0]["text"]))


if __name__ == "__main__":
    main()
