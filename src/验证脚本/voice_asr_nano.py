"""
Fun-ASR-Nano-2512 语音识别验证脚本（替换 SenseVoice-Small）。

用途：验证本地 GPU 跑通「音频 → 识别文字」。
Fun-ASR-Nano 是 LLM-ASR（Qwen 架构，约 8 亿参数），支持中文/英文/日文及中文方言/口音，
整段识别，输出已带标点的规整文本（无需 rich_transcription_postprocess）。

用法（在 voiceEnv 下）：
    python voice_asr_nano.py                          # 麦克风录音 6 秒后识别
    python voice_asr_nano.py --wav test.wav           # 识别音频文件
    python voice_asr_nano.py --model /path/to/Fun-ASR-Nano-2512  # 本地模型目录
    python voice_asr_nano.py --device cpu              # CPU 推理（慢）

依赖：funasr>=1.4（已内置 Fun-ASR-Nano）、modelscope、CUDA torch；麦克风模式额外需要 sounddevice、soundfile。
注意：funasr 1.4 已内置 Fun-ASR-Nano，无需 trust_remote_code / remote_code。
"""

import argparse
import os
import tempfile
from pathlib import Path

DEFAULT_MODEL = "FunAudioLLM/Fun-ASR-Nano-2512"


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

    tmp = Path(tempfile.gettempdir()) / "voice_asr_nano_tmp.wav"
    sf.write(str(tmp), audio.squeeze(), sample_rate)
    return str(tmp)


def build_model(args):
    """构造 Fun-ASR-Nano 的 AutoModel（funasr>=1.4 已内置该模型，无需 remote_code）。"""
    from funasr import AutoModel

    kwargs = dict(
        model=args.model,
        device=args.device,
        disable_update=True,
    )
    # 本地目录无需 hub；模型 id 时指定下载源
    if not os.path.isdir(args.model):
        kwargs["hub"] = args.hub
    return AutoModel(**kwargs)


def main():
    parser = argparse.ArgumentParser(description="Fun-ASR-Nano-2512 语音识别验证")
    parser.add_argument("--wav", default=None, help="音频文件路径；缺省则用麦克风录音")
    parser.add_argument("--seconds", type=int, default=6, help="麦克风录音时长（秒），默认 6")
    parser.add_argument("--device", default="cuda:0", help="推理设备 cuda:0/cpu，默认 cuda:0")
    parser.add_argument("--model", default=DEFAULT_MODEL,
                        help="模型 id 或本地目录，默认 FunAudioLLM/Fun-ASR-Nano-2512")
    parser.add_argument("--hub", default="ms", choices=["ms", "hf"],
                        help="模型下载源（仅模型 id 时生效），默认 ms(ModelScope)")
    parser.add_argument("--language", default="中文", help="识别语言：中文/英文/日文，默认中文")
    args = parser.parse_args()

    model = build_model(args)
    print(f"加载 Fun-ASR-Nano（device={args.device}）...")

    audio_input = args.wav or record(args.seconds)
    print(f"识别输入: {audio_input}")

    res = model.generate(input=audio_input, cache={}, batch_size=1,
                         language=args.language, itn=True)

    print("\n=== 识别结果 ===")
    print(res[0]["text"] if res else "(空)")


if __name__ == "__main__":
    main()
