"""
VoxCPM2 流式 TTS 验证脚本（替换 CosyVoice-300M-SFT）。

用途：验证本地 GPU 跑通「文字 → 流式合成语音」。
VoxCPM2 是 2B 无分词器扩散自回归 TTS，输出 48kHz，支持 30 语言 + 中文方言，
以及自然语言音色设计 / 可控克隆 / 极致克隆。

用法（在 voiceEnv 下）：
    python voice_tts_voxcpm.py                         # 默认文本，流式合成并播放
    python voice_tts_voxcpm.py --text "拿起杯子"         # 指定文本
    python voice_tts_voxcpm.py --out out.wav --no-play  # 保存不播放
    python voice_tts_voxcpm.py --no-stream              # 非流式（整段）合成
    python voice_tts_voxcpm.py --reference-wav speaker.wav  # 音色克隆

依赖：torch(CUDA)、torchaudio、transformers、einops、inflect、wetext、librosa、soundfile、safetensors。
VoxCPM 源码：默认复用参考项目（后续 vendor 进本项目后改 VOXCPM_SRC），可用 --voxcpm-src 覆盖。
注意：torch.compile 有 CUDA graph TLS 单线程限制；首次验证建议不加 --optimize。
"""

import argparse
import sys
from pathlib import Path

# VoxCPM 源码路径（当前复用参考项目精简版；后续 vendor 进本项目后改这里）
VOXCPM_SRC = (
    Path(__file__).resolve().parents[3]
    / "reference" / "Whispera" / "voxcpm-tts-streaming-module" / "src"
)
DEFAULT_MODEL = str(Path.home() / "hubAgent" / "models" / "VoxCPM2")


def ensure_voxcpm_importable(voxcpm_src: str) -> None:
    """确保 voxcpm 可导入：优先已安装的包，否则回退到指定源码目录。"""
    try:
        import voxcpm  # noqa: F401
        return
    except ImportError:
        pass
    src = Path(voxcpm_src)
    if not (src / "voxcpm").exists():
        raise SystemExit(
            f"未找到 voxcpm 源码：{src}\n"
            "请用 --voxcpm-src 指定路径，或先 vendor 参考项目的 voxcpm 模块，或 pip install voxcpm"
        )
    sys.path.insert(0, str(src))


def main():
    parser = argparse.ArgumentParser(description="VoxCPM2 流式 TTS 验证")
    parser.add_argument("--text", default="你好，我是机械臂语音助手，流式语音合成验证通过。",
                        help="要合成的文字")
    parser.add_argument("--model", default=DEFAULT_MODEL,
                        help=f"VoxCPM2 本地模型目录，默认 {DEFAULT_MODEL}")
    parser.add_argument("--voxcpm-src", default=str(VOXCPM_SRC),
                        help="voxcpm 源码目录（覆盖默认参考项目路径）")
    parser.add_argument("--device", default=None, help="推理设备 cuda:0/cpu，默认自动")
    parser.add_argument("--reference-wav", default=None,
                        help="参考音频路径（VoxCPM2 音色克隆，可选）")
    parser.add_argument("--out", default="voxcpm_output.wav",
                        help="输出 wav 路径，默认 voxcpm_output.wav")
    parser.add_argument("--no-play", action="store_true", help="只保存不播放")
    parser.add_argument("--no-stream", action="store_true", help="非流式（整段）合成，默认流式")
    parser.add_argument("--optimize", action="store_true",
                        help="开启 torch.compile 加速（首次验证建议先不开）")
    args = parser.parse_args()

    ensure_voxcpm_importable(args.voxcpm_src)

    import numpy as np
    import soundfile as sf
    from voxcpm import VoxCPM

    print(f"加载 VoxCPM2（optimize={args.optimize}, device={args.device or 'auto'}）...")
    model = VoxCPM(
        voxcpm_model_path=args.model,
        enable_denoiser=False,
        optimize=args.optimize,
        device=args.device,
    )
    sample_rate = int(model.tts_model.sample_rate)
    print(f"输出采样率: {sample_rate} Hz")

    gen_kwargs = {}
    if args.reference_wav:
        gen_kwargs["reference_wav_path"] = args.reference_wav

    if args.no_stream:
        wav = model.generate(text=args.text, **gen_kwargs)
        wav = np.asarray(wav, dtype=np.float32)
        print(f"非流式合成完成，共 {wav.shape[0]} 采样点")
    else:
        chunks = []
        for chunk in model.generate_streaming(text=args.text, **gen_kwargs):
            chunks.append(np.asarray(chunk, dtype=np.float32))
        wav = np.concatenate(chunks)
        print(f"流式合成完成，共 {len(chunks)} 个 chunk / {wav.shape[0]} 采样点")

    sf.write(args.out, wav, sample_rate)
    print(f"已保存: {args.out}")

    if not args.no_play:
        try:
            import sounddevice as sd

            sd.play(wav, sample_rate)
            sd.wait()
        except ImportError:
            print("未安装 sounddevice，跳过播放；可手动打开上面的 wav 听效果。")


if __name__ == "__main__":
    main()
