import json
import logging
import re
from dataclasses import dataclass, field
from typing import Optional

from openai import OpenAI

from .config import AppConfig, DeepSeekConfig

logger = logging.getLogger(__name__)


@dataclass
class DialogueSegment:
    """A single unit of speech or narration."""
    segment_type: str          # "dialogue" or "narration"
    character: str             # Character name, or "旁白" for narration
    text: str                  # The text to speak
    emotion: str = "neutral"   # neutral/happy/sad/angry/fearful/surprised/calm
    subtext: str = ""          # Emotional subtext / performance direction
    scene_id: int = 0
    segment_index: int = 0


@dataclass
class AnalyzedScript:
    """Parsed script ready for TTS synthesis."""
    title: str = ""
    author: str = ""
    characters: list[str] = field(default_factory=list)
    segments: list[DialogueSegment] = field(default_factory=list)
    raw_json: dict = field(default_factory=dict)


SYSTEM_PROMPT = """你是一个专业的剧本分析AI。你的任务是将输入的文本分析为结构化的剧本格式，用于多角色有声书配音。

## 分析规则
1. **角色识别**：识别文中所有说话的角色名称，以及旁白叙述部分。
2. **情感标注**：为每段对话或旁白标注情感，从以下选择最匹配的：
   - neutral（中性/陈述）
   - happy（喜悦/开心）
   - sad（悲伤/低落）
   - angry（愤怒/激烈）
   - fearful（恐惧/害怕）
   - surprised（惊讶）
   - calm（平静/淡然）
3. **文本分段**：按叙述流自然分段，保持原文顺序。
4. **语气提示**：为每段提供简短的表演指导（subtext），帮助配音演员把握语气。

## 输出格式（严格JSON）
{
  "title": "作品标题（若能识别）",
  "characters": ["角色1", "角色2", ...],
  "segments": [
    {
      "type": "dialogue",
      "character": "角色名",
      "text": "对话内容（纯文本，不含引号和角色名前缀）",
      "emotion": "happy",
      "subtext": "笑着说出，语气轻快"
    },
    {
      "type": "narration",
      "character": "旁白",
      "text": "叙述内容",
      "emotion": "neutral",
      "subtext": "平稳叙述"
    }
  ]
}

## 重要规则
- 对话文本去除引号和"某某说"的前缀，只保留纯粹的对话内容
- 如果原文是"张三说：'你好啊'"，输出 text 为 "你好啊"，character 为 "张三"
- 旁白保持原文叙述，character 填 "旁白"
- 确保JSON格式有效，不要添加注释或额外说明
- 对话和非对话的内容都需要保留，并按原文顺序排列"""


# ─── Emotion keywords for rule-based fallback ───

EMOTION_KEYWORDS = {
    "happy":    ["兴奋", "高兴", "开心", "喜悦", "笑", "欢呼", "雀跃", "欣喜", "愉快", "欢快", "笑道", "笑着说"],
    "sad":      ["悲伤", "难过", "伤心", "哭泣", "流泪", "叹气", "叹", "低落", "忧郁", "哀愁", "哽咽", "眼泪", "低声", "轻声", "叹道", "叹了口气"],
    "angry":    ["愤怒", "生气", "怒", "吼", "咆哮", "恼火", "愤", "斥责", "暴怒", "吼道", "怒道", "喊道", "大声"],
    "fearful":  ["恐惧", "害怕", "颤抖", "惊恐", "惊慌", "畏惧", "胆怯", "毛骨悚然"],
    "surprised": ["惊讶", "吃惊", "愕然", "震惊", "诧异", "愣", "不解"],
    "calm":     ["平静", "淡然", "镇定", "从容", "平和", "冷静", "缓缓", "静静", "淡淡", "平静地说"],
}


class RuleBasedAnalyzer:
    """
    Rule-based fallback analyzer for when the DeepSeek API is unavailable.

    Matches Chinese colon-quote dialogue patterns (：\"...\") directly,
    then heuristically identifies speakers and emotions from context.
    """

    # Match ： or : followed by any quoted text (Chinese or English quotes)
    QUOTE_MARKER = re.compile(
        r'(?:[：:])\s*'
        r'([""“”‘’「」])'
        r'(?P<dialogue>.+?)'
        r'\1'
    )

    # Non-name CJK words to filter out
    STOP_WORDS = {
        "什么", "怎么", "为什么", "可以", "没有", "知道", "不是",
        "已经", "还是", "只是", "现在", "然后", "但是", "因为",
        "所以", "如果", "虽然", "而且", "不过", "这个", "那个",
        "我们", "他们", "你们", "自己", "这里", "那里", "哪里",
        "一切", "多少", "忽然", "突然", "终于", "已经", "曾经",
        "远处", "夕阳", "星星", "天空", "小镇", "一片", "金色",
        "片刻", "当下", "珍惜", "地平", "光芒", "下沉", "闪烁",
        "兴奋", "悲伤", "愤怒", "困惑", "过去", "重要", "地平线",
        "片刻后", "越来越", "为什么", "看不见", "听不到",
        "愤怒地", "兴奋地", "悲伤地", "平静地", "淡淡地",
        "不解地", "困惑地", "生气地", "高兴地",
        "低声", "轻声", "大声", "冷声", "淡声", "柔声",
        "脸上", "表情", "声音", "语气", "目光", "眼神",
        "立刻", "忽然", "突然", "终于", "渐渐", "慢慢",
        "猛地", "缓缓", "慢慢", "轻轻", "重重",
        "一片", "传来", "远处", "整个", "所有", "各种",
        "什么", "怎么", "如何", "为何", "哪里", "那边",
        "光芒", "笼罩", "地平", "闪烁", "下沉", "起来",
        "过来", "过去", "下来", "上去", "起来", "回来",
        "他们", "我们", "你们", "她们", "它们",
        "天地", "金色", "银色", "灿烂", "黑暗", "光明",
        "上的", "站起", "起来", "过来", "过去", "回来",
        "片刻", "片刻后", "越来越",
    }

    def analyze(self, text: str) -> AnalyzedScript:
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        segments: list[DialogueSegment] = []
        characters: set[str] = set()

        parts = self._split_by_speech(text)

        scene_id = 0
        for part in parts:
            if part["type"] == "narration":
                sub_parts = self._split_narration(part["text"])
                for sp in sub_parts:
                    emotion = self._detect_emotion(sp, "")
                    segments.append(DialogueSegment(
                        segment_type="narration", character="旁白",
                        text=sp, emotion=emotion,
                        subtext=self._emotion_subtext(emotion),
                        scene_id=scene_id,
                    ))
            else:
                char = part["character"]
                dialogue = part["dialogue"]
                context = part.get("context", "")

                if char != "旁白" and char not in characters:
                    characters.add(char)

                emotion = self._detect_emotion(dialogue, context)

                segments.append(DialogueSegment(
                    segment_type="dialogue", character=char,
                    text=dialogue, emotion=emotion,
                    subtext=self._emotion_subtext(emotion),
                    scene_id=scene_id,
                ))

            part_text = part.get("text", part.get("dialogue", ""))
            if part_text.count("\n") >= 2:
                scene_id += 1

        for i, seg in enumerate(segments):
            seg.segment_index = i

        return AnalyzedScript(
            title="",
            characters=sorted(characters),
            segments=segments,
        )

    def _split_by_speech(self, text: str) -> list[dict]:
        """Split text into narration and dialogue at colon-quote boundaries."""
        results: list[dict] = []
        pos = 0
        prev_speaker = "旁白"

        for match in self.QUOTE_MARKER.finditer(text):
            start, end = match.start(), match.end()

            if start > pos:
                narration = text[pos:start].strip()
                if narration:
                    results.append({"type": "narration", "text": narration})

            before = text[:start + 1]
            character = self._find_speaker(before, prev_speaker)

            dialogue_text = match.group("dialogue").strip()
            context = text[max(0, start - 40):start]

            results.append({
                "type": "dialogue",
                "character": character,
                "dialogue": dialogue_text,
                "context": context,
            })

            prev_speaker = character
            pos = end

        if pos < len(text):
            remaining = text[pos:].strip()
            if remaining:
                results.append({"type": "narration", "text": remaining})

        return results

    # Characters that indicate a speech verb, not a name
    SPEECH_SUFFIX = set("说道问答喊叫讲曰诉")

    def _find_speaker(self, before_text: str, prev_speaker: str) -> str:
        """
        Find speaker from pre-colon text.

        Scans only the last sentence (after the last 。！？) for names.
        Pronoun (他/她) → uses previous speaker.
        """
        before_colon = before_text.rstrip("：:")
        if not before_colon:
            return prev_speaker or "角色"

        # Only examine the last sentence/clause (after last 。！？\n)
        last_sent = re.split(r'[。！？\n]', before_colon)[-1]
        if not last_sent.strip():
            last_sent = before_colon[-30:]

        # Pronoun check: if 他/她 appears in the last sentence, use prev speaker
        if re.search(r'[他她]', last_sent):
            return prev_speaker or "角色"

        # Find speech verb and scan for name
        verb_chars = "说道喊叫问答讲曰诉"
        verb_pos = max((last_sent.rfind(c) for c in verb_chars), default=-1)

        if verb_pos >= 0:
            name = self._scan_name_leftmost(last_sent, verb_pos)
            if name:
                return name

        # If no verb in last sentence, search the broader window
        search_text = before_colon[-40:] if len(before_colon) > 40 else before_colon
        if re.search(r'[他她]', search_text[-5:]):
            return prev_speaker or "角色"

        return prev_speaker or "角色"

    def _scan_name_leftmost(self, text: str, end_pos: int) -> str | None:
        """
        Find the leftmost valid 2-char name that appears to be the subject
        of the speech verb. Uses the heuristic: NAME + (description) + SPEECH_VERB.

        Looks for: 2-char CJK name followed within 15 chars by a speech verb,
        preferring names closest to the start of the text.
        """
        candidates = []
        for i in range(1, min(end_pos + 1, len(text))):
            bigram = text[i-1:i+1]
            if (re.match(r'^[一-鿿]{2}$', bigram)
                    and bigram not in self.STOP_WORDS
                    and bigram[-1] not in self.SPEECH_SUFFIX):
                blocked = False
                if i >= 2 and text[i-2:i+1] in self.STOP_WORDS:
                    blocked = True
                if i < len(text) - 1 and text[i-1:i+2] in self.STOP_WORDS:
                    blocked = True
                if blocked:
                    continue
                # Check if a speech verb appears within 20 chars after this name
                after = text[i+1:i+21]
                if re.search(r'[说道喊叫问答讲曰]', after):
                    # Prefer names closer to the start (earlier in the sentence)
                    candidates.append((i, bigram))

        if candidates:
            # Return the leftmost candidate (smallest i)
            candidates.sort(key=lambda x: x[0])
            return candidates[0][1]
        return None

    def _detect_emotion(self, dialogue: str, context: str = "") -> str:
        """Detect dominant emotion from keyword matching in context + dialogue."""
        combo = (context or "") + " " + (dialogue or "")

        scores: dict[str, int] = {}
        for emotion, keywords in EMOTION_KEYWORDS.items():
            score = 0
            for kw in keywords:
                score += combo.count(kw)
            if score > 0:
                scores[emotion] = score

        if not scores:
            # Secondary heuristic based on punctuation
            if "！" in dialogue:
                return "angry"
            if "？" in dialogue:
                return "surprised"
            if "……" in dialogue or "…" in dialogue:
                return "sad"
            return "neutral"

        return max(scores, key=scores.get)

    def _emotion_subtext(self, emotion: str) -> str:
        subtexts = {
            "neutral": "平稳叙述",
            "happy": "语气轻快，面带笑意",
            "sad": "声音低沉，情绪低落",
            "angry": "声音提高，情绪激烈",
            "fearful": "声音颤抖，充满恐惧",
            "surprised": "语调上扬，表示惊讶",
            "calm": "语气平缓，从容不迫",
        }
        return subtexts.get(emotion, "")

    def _split_narration(self, text: str) -> list[str]:
        """Split narration text into speakable segments."""
        parts = re.split(r'(?<=[。！？…])', text)
        result = []
        for p in parts:
            p = p.strip()
            if p:
                result.append(p)
        return result if result else [text]


class TextAnalyzer:
    """
    Analyze script text using DeepSeek model.
    Falls back to rule-based parsing when API is unavailable.
    """

    def __init__(self, config: Optional[DeepSeekConfig] = None):
        self.config = config or AppConfig().deepseek
        self._api_available = bool(self.config.api_key)
        self._client = None
        if self._api_available:
            self._client = OpenAI(
                api_key=self.config.api_key,
                base_url=self.config.base_url,
            )
        self._fallback = RuleBasedAnalyzer()

    def analyze(self, text: str) -> AnalyzedScript:
        """Analyze raw text. Uses API if available, else rule-based fallback."""
        if self._api_available:
            try:
                return self._analyze_with_api(text)
            except Exception as e:
                logger.warning(f"DeepSeek API error (%s), falling back to rule-based parser", e)

        return self._fallback.analyze(text)

    def _analyze_with_api(self, text: str) -> AnalyzedScript:
        response = self._client.chat.completions.create(
            model=self.config.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"请分析以下文本：\n\n{text}"},
            ],
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
            response_format={"type": "json_object"},
        )

        raw = response.choices[0].message.content
        data = self._parse_json(raw)

        segments = []
        for i, seg in enumerate(data.get("segments", [])):
            segments.append(DialogueSegment(
                segment_type=seg.get("type", "narration"),
                character=seg.get("character", "旁白"),
                text=seg.get("text", ""),
                emotion=seg.get("emotion", "neutral"),
                subtext=seg.get("subtext", ""),
                scene_id=seg.get("scene_id", 0),
                segment_index=i,
            ))

        return AnalyzedScript(
            title=data.get("title", ""),
            author=data.get("author", ""),
            characters=data.get("characters", []),
            segments=segments,
            raw_json=data,
        )

    def _parse_json(self, raw: str) -> dict:
        if not raw:
            return {}

        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            pass

        match = re.search(r'```(?:json)?\s*\n?(.*?)\n?```', raw, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(1))
            except json.JSONDecodeError:
                pass

        match = re.search(r'\{.*\}', raw, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                pass

        raise ValueError(f"Failed to parse model output as JSON:\n{raw[:500]}")
