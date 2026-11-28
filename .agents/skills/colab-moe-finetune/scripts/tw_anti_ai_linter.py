#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
台灣正統用語 & 去 AI 化口吻守門員 (TW Glossary & Anti-AI-Slop Linter)
支援：
1. 自動將大陸軟工/商務詞彙替換為台灣正統用語
2. 偵測並剔除典型 AI 罐頭說教句型 (AI Slop)
3. 驗證 PipBot [FLEX_CARD] JSON 格式合法性與按鈕字數限制
4. 驗證 7-Phase Ponytail 極簡輸出規範
"""

import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple, Any

_PARENT = Path(__file__).resolve().parent.parent
CONFIG_PATH = (
    _PARENT / "config" / "tw_anti_ai_rules.json"
    if (_PARENT / "config" / "tw_anti_ai_rules.json").exists()
    else _PARENT / "references" / "tw_anti_ai_rules.json"
)


class TwAntiAiLinter:
    def __init__(self, config_path: Path = CONFIG_PATH):
        with open(config_path, "r", encoding="utf-8") as f:
            self.config = json.load(f)
        self.replacements: Dict[str, str] = self.config.get("term_replacements", {})
        self.forbidden_patterns: List[str] = self.config.get("ai_slop_forbidden_patterns", [])

    def normalize_tw_terms(self, text: str) -> Tuple[str, List[str]]:
        """將文本中的非台灣用語自動替換為台灣正統詞彙，並回傳替換紀錄"""
        applied = []
        # 依詞彙長度由長到短排序，避免子字串優先誤替換
        for src, dst in sorted(self.replacements.items(), key=lambda x: len(x[0]), reverse=True):
            if src != dst and src in text:
                text = text.replace(src, dst)
                applied.append(f"{src} -> {dst}")
        return text, applied

    def strip_ai_slop(self, text: str) -> Tuple[str, List[str]]:
        """偵測並移除開頭與結尾常見的 AI 罐頭廢話"""
        removed = []
        cleaned = text.strip()

        # 先移除整句開頭或結尾的罐頭客套句（含標點符號）
        opener_regexes = [
            r"^(?:當然可以|沒問題|好的)[！!，,。\.\s]*",
            r"^(?:這是一個(?:非常)?(?:好|棒|有趣|重要)的問題|感謝您的提問)[！!，,。\.\s]*",
            r"^(?:親愛的(?:用戶|顧客|貴賓|朋友)?您好|您好[！!，,]\s*(?:很高興為您服務|感謝您的聯繫))[！!，,。\.\s]*",
            r"^(?:我非常理解您的心情與感受|非常理解您的感受)[！!，,。\.\s]*",
            r"^[^。\n]{0,12}[，,]?\s*您好[！!，,\s]*",
        ]
        closer_regexes = [
            r"[。\.\s]*(?:總而言之|總結來說|綜上所述)[，,：:\s]*希望(?:這|以上資訊|這些建議)?對您有所?幫助[！!。\.\s]*$",
            r"[。\.\s]*希望(?:這|以上資訊|這些建議)?對您有所?幫助[！!。\.\s]*$",
            r"[。\.\s]*如果您有任何(?:其他)?問題[，,、\s]*(?:請|歡迎)?隨時(?:告訴我|提出|詢問)[！!。\.\s]*$",
            r"[，,。\.\s]*我(?:會)?很樂意(?:為您|給您)[^。\n]*[！!。\.\s]*$",
        ]
        for rx in opener_regexes + closer_regexes:
            new_cleaned = re.sub(rx, "", cleaned, flags=re.MULTILINE)
            if new_cleaned != cleaned:
                removed.append(f"regex:{rx[:28]}...")
                cleaned = new_cleaned.strip()

        for pat in self.forbidden_patterns:
            if pat in cleaned:
                removed.append(pat)
                cleaned = cleaned.replace(pat, "")

        # 清理句首與句尾殘留的孤立標點與多餘客套表情
        cleaned = re.sub(r"[😊✨🙏🎉👍]+", "", cleaned)
        cleaned = re.sub(r"^[，、。！？\.\!\s]+", "", cleaned)
        cleaned = re.sub(r"(?:[。！\!]\s*){2,}$", "。", cleaned)
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
        return cleaned, removed

    def has_markdown_bold_outside_code(self, text: str) -> bool:
        """檢查非程式碼區塊外是否誤用 ** 加粗（遵守 Telegram 【 】 排版規範）"""
        stripped = re.sub(r"```[\s\S]*?```", "", text)
        stripped = re.sub(r"`[^`]+`", "", stripped)
        return bool(re.search(r"\*\*[^*\n]+\*\*", stripped))

    def validate_flex_card(self, text: str) -> Tuple[bool, str]:
        """驗證 PipBot [FLEX_CARD]...[/FLEX_CARD] 結構與按鈕約束"""
        if "[FLEX_CARD]" not in text:
            return True, "No FLEX_CARD present"

        match = re.search(r"\[FLEX_CARD\]\s*(\{[\s\S]*?\})\s*\[/FLEX_CARD\]", text)
        if not match:
            return False, "Missing closing [/FLEX_CARD] or invalid block structure"

        json_str = match.group(1)
        try:
            card = json.loads(json_str)
        except json.JSONDecodeError as e:
            return False, f"Invalid JSON inside [FLEX_CARD]: {e}"

        template = card.get("template")
        if template not in ("guide", "detail", "carousel", "alert", "contact"):
            return False, f"Unsupported FLEX_CARD template: {template}"

        buttons = card.get("buttons", [])
        if not isinstance(buttons, list) or not (1 <= len(buttons) <= 4):
            return False, f"FLEX_CARD buttons count should be 1~4, got {len(buttons)}"

        for btn in buttons:
            label = btn.get("label", "")
            # 扣除 Emoji 後檢查字數或總長度
            if len(label) > 15 or len(label) < 2:
                return False, f"Button label length out of range (2~15 chars): '{label}'"
            if not btn.get("text"):
                return False, f"Button missing 'text' payload: '{label}'"

        # 檢查上方導言長度（避免上方純文字又把圖卡內容重複抄一遍）
        intro_text = text[:match.start()].strip()
        if len(intro_text) > 160:
            return False, f"Intro text before [FLEX_CARD] is too verbose ({len(intro_text)} chars > 160)"

        return True, "Valid FLEX_CARD"

    def clean_and_validate_sample(self, sample: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """清洗並驗證單筆 ChatML / ShareGPT / PipBot SFT 訓練樣本"""
        report = {"tw_fixes": [], "slop_removed": [], "flex_valid": True, "flex_msg": "OK"}

        if "messages" in sample:
            for msg in sample["messages"]:
                if msg.get("role") in ("assistant", "user", "system") and isinstance(msg.get("content"), str):
                    content, fixes = self.normalize_tw_terms(msg["content"])
                    report["tw_fixes"].extend(fixes)
                    if msg["role"] == "assistant":
                        content, slops = self.strip_ai_slop(content)
                        report["slop_removed"].extend(slops)
                        valid, flex_msg = self.validate_flex_card(content)
                        if not valid:
                            report["flex_valid"] = False
                            report["flex_msg"] = flex_msg
                    msg["content"] = content

        # 支援 ORPO / DPO 偏好對齊格式 (chosen / rejected)
        for field in ("chosen", "output", "chosen_response"):
            if field in sample and isinstance(sample[field], str):
                content, fixes = self.normalize_tw_terms(sample[field])
                content, slops = self.strip_ai_slop(content)
                sample[field] = content
                report["tw_fixes"].extend(fixes)
                report["slop_removed"].extend(slops)

        return sample, report


def lint_jsonl_file(input_path: Path, output_path: Path) -> None:
    linter = TwAntiAiLinter()
    total, fixed_count, invalid_flex = 0, 0, 0
    cleaned_rows = []

    with open(input_path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            total += 1
            sample = json.loads(line)
            cleaned, report = linter.clean_and_validate_sample(sample)
            if report["tw_fixes"] or report["slop_removed"]:
                fixed_count += 1
            if not report["flex_valid"]:
                invalid_flex += 1
                print(f"[WARN] Line {line_no} FLEX_CARD validation failed: {report['flex_msg']}")
                continue
            cleaned_rows.append(cleaned)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for row in cleaned_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(
        f"[TW-AntiAI-Linter] Processed {total} samples -> Saved {len(cleaned_rows)} valid samples "
        f"(Auto-fixed terminology/tone in {fixed_count} samples, dropped {invalid_flex} invalid FLEX cards)."
    )


if __name__ == "__main__":
    if len(sys.argv) >= 3:
        lint_jsonl_file(Path(sys.argv[1]), Path(sys.argv[2]))
    else:
        linter = TwAntiAiLinter()
        demo = "當然可以！這是一個非常好的問題。在 Laravel 中，我们可以通过數組和異步回調來優化緩存。希望這對您有幫助！"
        c1, fixes = linter.normalize_tw_terms(demo)
        c2, slops = linter.strip_ai_slop(c1)
        print("Original :", demo)
        print("Cleaned  :", c2)
        print("TW Fixes :", fixes)
        print("Slop Del :", slops)
