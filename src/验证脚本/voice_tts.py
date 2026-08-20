"""
CosyVoice 语音合成验证脚本（初步验证：文字 → 语音）。

用途：验证本地离线 TTS 在本机跑通「文字 → 合成语音」。

用法（在 voiceEnv 下）：
    python voice_tts.py                              # 默认文本 + 发音人「中文女」
    python voice_tts.py --text "拿起杯子"             # 指定文本
    python voice_tts.py --list-spks                  # 列出可用发音人
    python voice_tts.py --spk "中文男"                # 指定发音人
    python voice_tts.py --out result.wav --no-play    # 保存 wav，不播放

模型：iic/CosyVoice-300M-SFT（预置音色，无需克隆音频）。
依赖：CosyVoice 仓库及 requirements；播放额外需要 sounddevice。
"""

import argparse
import sys
from pathlib import Path

# CosyVoice 仓库根目录（项目根 / CosyVoice）
COSYVOICE_DIR = Path(__file__).resolve().parent.parent.parent / "CosyVoice"


def main():
    parser = argparse.ArgumentParser(description="CosyVoice 语音合成验证")
    parser.add_argument("--text", default="你好，我是机械臂语音助手，语音合成验证通过。", help="要合成的文字")
    parser.add_argument("--spk", default="中文女", help="发音人，默认中文女")
    parser.add_argument("--list-spks", action="store_true", help="列出可用发音人后退出")
    parser.add_argument("--out", default=None, help="输出 wav 路径，默认 tts_output.wav")
    parser.add_argument("--no-play", action="store_true", help="只保存不播放")
    args = parser.parse_args()

    sys.path.insert(0, str(COSYVOICE_DIR))
    sys.path.insert(0, str(COSYVOICE_DIR / "third_party" / "Matcha-TTS"))

    from cosyvoice.cli.cosyvoice import AutoModel
    import torchaudio

    print("加载 CosyVoice-300M-SFT ...")
    cosyvoice = AutoModel(model_dir="iic/CosyVoice-300M-SFT")

    spks = cosyvoice.list_available_spks()
    if args.list_spks:
        print("可用发音人:", spks)
        return

    if args.spk not in spks:
        raise SystemExit(f"发音人 '{args.spk}' 不存在，可用: {spks}")

    out = args.out or "tts_output.wav"
    for i, j in enumerate(cosyvoice.inference_sft(args.text, args.spk, stream=False)):
        torchaudio.save(out, j["tts_speech"], cosyvoice.sample_rate)
        print(f"已合成保存: {out}")
        break  # 短句只取第一段

    if not args.no_play:
        try:
            import sounddevice as sd

            wav, sr = torchaudio.load(out)
            sd.play(wav.squeeze().numpy(), sr)
            sd.wait()
        except ImportError:
            print("未安装 sounddevice，跳过播放；可手动打开上面的 wav 听效果。")


if __name__ == "__main__":
    main()
