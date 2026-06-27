#!/usr/bin/env python3
"""
VoxNovel — AIGC-based Multi-Character Audiobook Voice Synthesis System.

Uses DeepSeek-V4-Flash for text analysis (character identification, emotion detection)
and Qwen3-TTS for multi-voice speech synthesis with emotional inflection.

python 3.10+ is required.

Usage:
    python main.py -i script.txt                    # Process a text file
    python main.py -i script.txt -o output.wav      # Specify output path
    python main.py -i script.txt --backend mock     # Use mock TTS for testing
    python main.py -i script.txt --save-meta        # Save metadata JSON
    python main.py --demo                            # Run with built-in demo
"""

import argparse
import os
import sys

from voxnovel.config import AppConfig
from voxnovel.pipeline import VoxNovelPipeline

DEMO_TEXT = """夕阳西下，小镇笼罩在一片金色的光芒中。

张三兴奋地跑过来，大声喊道："李四！你快来看，我找到了什么！"

李四缓缓转过身，他脸上的表情充满了悲伤。他低声说："又有什么用呢？一切都太迟了。"

张三不解地皱眉，声音里带着困惑："你在说什么啊？这可是我们找了整整三年的东西！"

李四猛地站起来，眼眶通红，愤怒地吼道："三年！这三年里发生了多少事你知道吗？！王五走了，他再也看不到了！"

张三愣住了。片刻后，他轻声说："对不起……我不知道……"

远处传来老村长的声音，他平静地说："孩子们，过去的就让它过去吧。珍惜当下才是最重要的。"

夕阳终于沉入地平线，星星开始在天空中闪烁。"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="VoxNovel — AIGC Multi-Character Audiobook Synthesis",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --demo                          Run built-in demo
  python main.py -i novel_chapter1.txt           Process a text file
  python main.py -i script.txt -o chapter1.wav   Custom output path
  python main.py -i script.txt --backend mock    Test with mock TTS engine
  python main.py -i script.txt --save-meta       Save metadata alongside audio
  python main.py -i script.txt --char 张三:elder_male --char 李四:young_female
        """,
    )

    parser.add_argument("-i", "--input", help="Input text file path")
    parser.add_argument("-o", "--output", help="Output audio file path (.wav)")
    parser.add_argument("--demo", action="store_true", help="Run with built-in demo text")
    parser.add_argument("--backend", choices=["local", "dashscope", "mock"],
                        default="local", help="TTS backend (default: local)")
    parser.add_argument("--save-meta", action="store_true", help="Save metadata JSON alongside audio")
    parser.add_argument("--output-dir", default="./output", help="Output directory (default: ./output)")
    parser.add_argument("--char", dest="char_mappings", action="append", metavar="CHAR:PROFILE",
                        help="Assign voice profile to character (repeatable)")
    parser.add_argument("--list-voices", action="store_true", help="List available voice profiles and exit")
    parser.add_argument("--list-emotions", action="store_true", help="List available emotions and exit")
    parser.add_argument("--model-path", help="Path to local Qwen3-TTS model directory")
    parser.add_argument("--hf-mirror", help="HuggingFace mirror endpoint (e.g. https://hf-mirror.com)")
    parser.add_argument("--debug", action="store_true", help="Print debug information")

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    config = AppConfig()

    if args.output_dir:
        config.output_dir = args.output_dir
        config.temp_dir = os.path.join(args.output_dir, ".temp")

    config.qwen_tts.backend = args.backend

    # Apply HF mirror / local model path
    if args.hf_mirror:
        os.environ["HF_ENDPOINT"] = args.hf_mirror
        print(f"Using HF mirror: {args.hf_mirror}")
    if args.model_path:
        config.qwen_tts.local_model_path = args.model_path

    # Info listings
    if args.list_voices:
        print("Available voice profiles:")
        for vp in config.voice_profiles:
            print(f"  {vp.name:20s} | {vp.speaker_id} | {vp.description}")
        return

    if args.list_emotions:
        print("Available emotions:")
        for ep in config.emotion_params:
            print(f"  {ep.emotion:12s} pitch={ep.pitch_shift:+.2f} speed={ep.speed_shift:+.2f} "
                  f"volume={ep.volume_shift:+d}dB  prefix='{ep.prompt_modifier}'")
        return

    # Initialize pipeline
    pipeline = VoxNovelPipeline(config)

    # Apply character voice mappings
    if args.char_mappings:
        for mapping in args.char_mappings:
            char, profile = mapping.split(":", 1)
            pipeline.voice_manager.assign_character(char.strip(), profile.strip())

    # Determine input text
    if args.demo:
        text = DEMO_TEXT
        backend_label = {"local": "Local Qwen3-TTS", "dashscope": "DashScope API", "mock": "Mock Engine"}
        print("=" * 60)
        print(f"  VoxNovel — Demo Mode ({backend_label.get(args.backend, args.backend)})")
        print("=" * 60)
        print()
        print(text)
        print()
    elif args.input:
        with open(args.input, "r", encoding="utf-8") as f:
            text = f.read()
        print(f"Loaded input: {args.input} ({len(text)} chars)")
    else:
        parser.print_help()
        print("\nError: Please provide -i/--input or use --demo")
        sys.exit(1)

    # Run pipeline
    print(f"\n[1/3] Analyzing text with {config.deepseek.model}...")
    if args.backend == "mock" and not args.demo:
        print("  (Using mock TTS — set DEEPSEEK_API_KEY for real analysis)")

    result = pipeline.run(text, output_path=args.output)

    # Report
    print(f"[2/3] Voice synthesis complete — {len(result.segments)} segments")
    failed = sum(1 for s in result.segments if not s.success)
    if failed:
        print(f"  Warning: {failed} segment(s) failed")
    if args.debug:
        for s in result.segments:
            status = "OK" if s.success else f"ERR: {s.error}"
            print(f"  [{s.segment.segment_index:03d}] {s.segment.character:8s} "
                  f"| {s.segment.emotion:10s} | {s.voice.voice_profile.name:15s} "
                  f"| {s.duration_ms:6.0f}ms | {status}")

    print(f"[3/3] Audiobook saved: {result.output_path}")
    print(f"      Duration: {result.total_duration_ms / 1000:.1f}s")
    print(f"      Characters: {', '.join(result.metadata['characters'])}")

    if args.save_meta:
        pipeline.save_metadata(result)
        meta_path = result.output_path.replace(".wav", ".json")
        print(f"      Metadata: {meta_path}")


if __name__ == "__main__":
    main()
