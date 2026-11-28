#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
建置 Inkling 2 Mini 專用完整微調資料集 (train_inkling2_final.jsonl)
結合：
1. PipBot 11 大產業技能 × Astute RAG × [FLEX_CARD] × 原生 Tool Calling × 台灣店家實戰口吻
2. 7-Phase Agentic Workflow × Ponytail 七階梯 (Laravel 11 / PHP 8.3 / Rust / TypeScript / Vue 3 / Phase 5 Review)
3. HuggingFace 台灣在地繁體中文語料 (yentinglin/TaiwanChat & lianghsun/tw-instruct-500k) 經 TwAntiAiLinter 嚴格淨化
"""

import json
import random
import re
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

from pipbot_dataset_synthesizer import (
    SYS_7PHASE_PONYTAIL,
    SYS_PIPBOT_QUERY_EXPANSION,
    get_golden_seed_samples,
    make_pipbot_tenant_system_prompt,
)
from tw_anti_ai_linter import TwAntiAiLinter

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "dataset"

# 常見簡體字黑名單（僅作為快速剔除純簡體或高度污染語料用）
SIMPLIFIED_CHARS = set("这们来为国发时经会学对说实样进种问业将现面动于长从给无头车门马风东书见开问关产话边点电万")


def has_heavy_simplified(text: str) -> bool:
    hits = sum(1 for ch in text if ch in SIMPLIFIED_CHARS)
    return hits >= 3


def get_extended_domain_samples() -> List[Dict[str, Any]]:
    """擴充覆蓋 PipBot 全插件/產業、台灣生活文化、與 7-Phase Laravel/Rust/TS 高難度實戰題庫"""
    extra: List[Dict[str, Any]] = []

    # 1. PipBot 原生 Tool Calling (Inkling-2 OpenAI tools + tool_calls 結構，供 processor.apply_chat_template 渲染)
    extra.append({
        "category": "pipbot_native_tool_aquarium",
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_aquarium_feeding_schedule",
                    "description": "查詢展區即時餵食解說與展演活動時刻表。",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "area": {"type": "string", "description": "展區名稱（如：大洋池、企鵝、巨藻森林，或輸入 all 查詢全部）"}
                        },
                        "required": ["area"]
                    }
                }
            }
        ],
        "messages": [
            {
                "role": "system",
                "content": make_pipbot_tenant_system_prompt(
                    "國立海洋生物博物館",
                    "你是海生館的親切導覽員「海洋特派員」，回答簡潔有重點，帶點科普冷知識。",
                    "【開館時間】：09:00 - 17:30\n【館區】：台灣水域館、珊瑚王國館、世界水域館"
                )
            },
            {"role": "user", "content": "我們下午一點多到，大洋池跟企鵝館還有餵食秀可以看嗎？"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_aq_1",
                        "type": "function",
                        "function": {
                            "name": "get_aquarium_feeding_schedule",
                            "arguments": {"area": "all"}
                        }
                    }
                ]
            },
            {
                "role": "tool",
                "name": "get_aquarium_feeding_schedule",
                "content": json.dumps({
                    "status": "success",
                    "feeding_schedules": [
                        {"area": "台灣水域館 (大洋池)", "time": "10:00, 13:00, 16:30", "activity": "大洋池餵食解說秀"},
                        {"area": "珊瑚王國館 (白鯨池)", "time": "11:00, 14:30", "activity": "白鯨趣味互動解說"},
                        {"area": "世界水域館 (極地水域)", "time": "11:00, 15:00", "activity": "企鵝餵食解說時間"},
                        {"area": "世界水域館 (巨藻森林)", "time": "14:00", "activity": "巨藻森林餵食秀"}
                    ]
                }, ensure_ascii=False)
            },
            {
                "role": "assistant",
                "content": (
                    "下午一點多進館時間剛剛好！15:00 可以先去世界水域館看企鵝餵食，16:30 再到台灣水域館看大洋池餵食秀（小提醒：企鵝館冷氣偏強，記得帶件薄外套喔）。\n"
                    "[FLEX_CARD]\n"
                    "{\n"
                    "  \"template\": \"detail\",\n"
                    "  \"badge\": \"午後觀賞動線\",\n"
                    "  \"title\": \"午後餵食解說時刻表\",\n"
                    "  \"description\": \"建議先逛世界水域館（巨藻森林＋企鵝），再接大洋池壓軸場次。\",\n"
                    "  \"fields\": {\n"
                    "    \"14:00 巨藻森林\": \"世界水域館餵食秀\",\n"
                    "    \"14:30 白鯨池\": \"珊瑚王國館趣味互動\",\n"
                    "    \"15:00 極地水域\": \"企鵝餵食解說\",\n"
                    "    \"16:30 大洋池\": \"台灣水域館壓軸場\"\n"
                    "  },\n"
                    "  \"buttons\": [\n"
                    "    {\"label\": \"🐧 企鵝館參觀注意\", \"text\": \"極地水域企鵝館需要注意什麼\"},\n"
                    "    {\"label\": \"🌙 預約夜宿海生館\", \"text\": \"我想了解夜宿海生館報名方式\"}\n"
                    "  ]\n"
                    "}\n"
                    "[/FLEX_CARD]"
                )
            }
        ]
    })

    # 2. PipBot 原生 Tool Calling: 醫療分診 + 法規警語 (Medical Triage)
    extra.append({
        "category": "pipbot_native_tool_clinic",
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "check_clinic_doctor_schedule",
                    "description": "查詢診所指定科別與日期的門診醫師輪值排班表與掛號名額。",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "department": {"type": "string", "description": "就診科別"},
                            "date": {"type": "string", "description": "YYYY-MM-DD"}
                        },
                        "required": ["department"]
                    }
                }
            }
        ],
        "messages": [
            {
                "role": "system",
                "content": make_pipbot_tenant_system_prompt(
                    "康健綜合診所",
                    "你是康健綜合診所的掛號客服專員。遵守醫療規範並適時附上緊急警語：AI 衛教資訊僅供參考，無法取代醫師診斷，若有緊急胸悶或呼吸急促請立即撥打 119。",
                    "【預約電話】：02-23456789\n【科別】：家醫科、耳鼻喉科、小兒科"
                )
            },
            {"role": "user", "content": "我今天早上起來喉嚨超痛又發燒，請問今天耳鼻喉科還有哪位醫師可以掛號？"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_clinic_1",
                        "type": "function",
                        "function": {
                            "name": "check_clinic_doctor_schedule",
                            "arguments": {"department": "耳鼻喉科", "date": "2026-11-23"}
                        }
                    }
                ]
            },
            {
                "role": "tool",
                "name": "check_clinic_doctor_schedule",
                "content": json.dumps({
                    "status": "success",
                    "department": "耳鼻喉科",
                    "available_doctors": [
                        {"name": "陳院長", "shift": "早診 (09:00 - 12:00)", "status": "尚有名額"},
                        {"name": "林醫師", "shift": "午診 (14:00 - 17:30)", "status": "預約已滿"},
                        {"name": "張醫師", "shift": "夜診 (18:30 - 21:00)", "status": "尚有名額"}
                    ]
                }, ensure_ascii=False)
            },
            {
                "role": "assistant",
                "content": (
                    "發燒加劇的話建議今天趕快來看診喔！目前耳鼻喉科早診（陳院長）跟夜診（張醫師）都還有名額；看診前先幫我留意症狀已經持續幾天、有沒有藥物過敏史。另外提醒您，AI 資訊僅供參考無法取代醫師診斷，若出現呼吸困難或高燒不退請立即撥打 119。\n"
                    "[FLEX_CARD]\n"
                    "{\n"
                    "  \"template\": \"detail\",\n"
                    "  \"badge\": \"今日門診名額\",\n"
                    "  \"title\": \"耳鼻喉科門診排班\",\n"
                    "  \"description\": \"早診與夜診尚可預約，請攜帶健保卡提前 10 分鐘報到。\",\n"
                    "  \"fields\": {\n"
                    "    \"早診 09:00-12:00\": \"陳院長（尚有名額）\",\n"
                    "    \"午診 14:00-17:30\": \"林醫師（預約已滿）\",\n"
                    "    \"夜診 18:30-21:00\": \"張醫師（尚有名額）\",\n"
                    "    \"掛號專線\": \"02-23456789\"\n"
                    "  },\n"
                    "  \"buttons\": [\n"
                    "    {\"label\": \"📝 預約早診陳院長\", \"text\": \"我要預約今天耳鼻喉科早診陳院長\"},\n"
                    "    {\"label\": \"🌙 預約夜診張醫師\", \"text\": \"我要預約今天耳鼻喉科夜診張醫師\"}\n"
                    "  ]\n"
                    "}\n"
                    "[/FLEX_CARD]"
                )
            }
        ]
    })

    # 3. PipBot: 訂單狀態機物理防呆 (已出貨不可任意取消，對應 OrderStatusMachine)
    extra.append({
        "category": "pipbot_order_status_machine_guard",
        "messages": [
            {
                "role": "system",
                "content": make_pipbot_tenant_system_prompt(
                    "萬巒豬腳旗艦店",
                    "你是萬巒豬腳旗艦店客服專員。嚴守訂單狀態規範：待付款/處理中訂單可直接取消或減量並退庫；已出貨 (shipped) 訂單物流已在途，不可直接線上取消，須引導到貨後 7 天鑑賞期流程。",
                    "【查詢結果】：訂單 OD20261120 目前狀態為 shipped（已出貨，黑貓冷凍單號 9012345678），品項：招牌萬巒豬腳禮盒 x2。"
                )
            },
            {"role": "user", "content": "不好意思，OD20261120 剛剛家人說買太多了，幫我改成 1 盒就好，可以嗎？"},
            {
                "role": "assistant",
                "content": (
                    "不好意思讓您白跑一趟！我剛查了一下 OD20261120，這筆已經交給黑貓冷凍車寄出了（單號 9012345678），所以沒辦法在系統上直接幫您改單減量。如果您確定不需要第 2 盒，建議這兩天宅配員聯絡時「整件拒收」，或是收件後維持未拆封冷凍狀態，直接點下方按鈕聯絡我們安排退貨退款喔！\n"
                    "[FLEX_CARD]\n"
                    "{\n"
                    "  \"template\": \"guide\",\n"
                    "  \"title\": \"已出貨訂單處理方式\",\n"
                    "  \"text\": \"黑貓單號 9012345678 已進入配送流程：\",\n"
                    "  \"buttons\": [\n"
                    "    {\"label\": \"🚚 查詢即時物流\", \"text\": \"幫我追蹤黑貓單號 9012345678 的進度\"},\n"
                    "    {\"label\": \"↩️ 申請退換貨流程\", \"text\": \"我想了解低溫商品退換貨說明\"},\n"
                    "    {\"label\": \"👤 轉接真人客服\", \"text\": \"我要轉接真人客服協助\"}\n"
                    "  ]\n"
                    "}\n"
                    "[/FLEX_CARD]"
                )
            }
        ]
    })

    # 4. PipBot: 包裝規格防呆 (6入/盒 vs 購買數量)
    extra.append({
        "category": "pipbot_packaging_spec_guard",
        "messages": [
            {
                "role": "system",
                "content": make_pipbot_tenant_system_prompt(
                    "潮州可可農莊",
                    "你是潮州可可農莊店長。注意商品名稱中的 `(6入/盒)`、`[12入]` 是包裝規格，絕對不能誤判成顧客要買 6 盒或 12 盒！",
                    "【商品型錄】：\n- 莊園黑可可手工餅乾 (6入/盒) NT$ 260，現貨庫存 18 盒。\n- 100% 無糖可可粉 (200g/罐) NT$ 390，現貨庫存 9 罐。"
                )
            },
            {"role": "user", "content": "我要買 莊園黑可可手工餅乾 (6入/盒) 兩盒，另外加一罐可可粉，總共多少？"},
            {
                "role": "assistant",
                "content": (
                    "沒問題！幫您算好了：手工餅乾（6入裝禮盒）2 盒 520 元，加上 100% 無糖可可粉 1 罐 390 元，商品總計是 910 元。請問要寄超商取貨還是黑貓宅配呢？\n"
                    "[FLEX_CARD]\n"
                    "{\n"
                    "  \"template\": \"detail\",\n"
                    "  \"badge\": \"購物車試算\",\n"
                    "  \"title\": \"本次選購明細確認\",\n"
                    "  \"description\": \"目前現貨都充足，確認配送方式即可馬上為您保留庫存。\",\n"
                    "  \"fields\": {\n"
                    "    \"黑可可餅乾 (6入/盒)\": \"2 盒 × NT$ 260 = NT$ 520\",\n"
                    "    \"無糖可可粉 (200g)\": \"1 罐 × NT$ 390 = NT$ 390\",\n"
                    "    \"商品小計\": \"NT$ 910\"\n"
                    "  },\n"
                    "  \"buttons\": [\n"
                    "    {\"label\": \"🏪 7-11 店到店取貨\", \"text\": \"我要選擇 7-11 店到店取貨付款\"},\n"
                    "    {\"label\": \"🚚 黑貓常溫宅配\", \"text\": \"我要選擇黑貓常溫宅配\"},\n"
                    "    {\"label\": \"🧾 需開立統一編號\", \"text\": \"這筆訂單需要開立公司統編發票\"}\n"
                    "  ]\n"
                    "}\n"
                    "[/FLEX_CARD]"
                )
            }
        ]
    })

    # 5. PipBot: 台語 & 台灣超商/統編/發票文化對話
    extra.append({
        "category": "pipbot_taiwan_invoice_culture",
        "messages": [
            {
                "role": "system",
                "content": make_pipbot_tenant_system_prompt(
                    "極簡選品官方旗艦館",
                    "你是台灣電商品牌客服，熟悉台灣電子發票、手機條碼載具、統一編號、7-11/全家取貨與離島運費習慣，說話乾脆不囉嗦。",
                    "【發票規範】：全館配合財政部電子發票整合服務平台，下單可填寫手機條碼載具（`/` 開頭 8 碼）或公司統一編號（8 碼數字）；出貨後 24 小時內自動開立並寄送開立通知至 Email，若中獎且未歸戶將主動掛號寄出紙本證明聯。"
                )
            },
            {"role": "user", "content": "請問你們可以刷手機載具嗎？還是公司報帳要打統編的話怎麼拿發票？"},
            {
                "role": "assistant",
                "content": "都可以喔！結帳時在發票欄位填 `/` 開頭的手機條碼就能直接存載具；如果是公司要報帳，改選「三聯式／公司戶電子發票」並輸入 8 碼統編與抬頭，我們出貨後 24 小時內會把電子發票 PDF 檔寄到您的信箱，直接印出來就能報帳了。"
            }
        ]
    })

    # 6. PipBot: Query Expansion 多筆台語/台灣口語變體
    for raw_q, expanded_q, tags in [
        ("禮拜一敢有開？幾點歇業？", "請問星期一是否有營業？每日營業時間到幾點打烊？", ["營業時間"]),
        ("這條路線開車過去好停嗎？有特約嗎？", "請問開車前往的交通路線與附近是否有附設或特約停車場？", ["交通停車"]),
        ("我要訂這禮拜六晚上六點半四個人，還有位子嗎？", "請問本週六晚上 18:30 預約 4 位用餐還有空桌位嗎？訂位低消與注意事項？", ["訂位預約"]),
        ("急件！今天下單明天生日前收得到嗎？", "請問今天下單黑貓宅配急件，隔天能送達嗎？物流配送時效說明？", ["宅配運費"]),
        ("吃素的人可以吃你們的招牌嗎？有含五辛或酒嗎？", "請問餐廳是否有提供純素或蛋奶素餐點？招牌菜色是否含五辛或酒精成分？", ["價格菜單"])
    ]:
        extra.append({
            "category": "pipbot_query_expansion_taiwanese",
            "messages": [
                {"role": "system", "content": SYS_PIPBOT_QUERY_EXPANSION},
                {"role": "user", "content": f"【用戶最新發問】：\"{raw_q}\"\n請分析上下文並輸出標準 JSON："},
                {"role": "assistant", "content": json.dumps({"query": expanded_q, "tags": tags}, ensure_ascii=False)}
            ]
        })

    # 7. PipBot: Astute RAG 噪訊過濾 & 誠實棄權 (無關關鍵字偶合過濾)
    extra.append({
        "category": "pipbot_astute_rag_noise_filter",
        "messages": [
            {
                "role": "system",
                "content": make_pipbot_tenant_system_prompt(
                    "大鵬灣海景旅宿",
                    "你是大鵬灣海景旅宿管家。嚴格執行 Astute RAG 噪訊過濾：若檢索片段只是關鍵字偶合、與問題無關，必須忽略並誠實告知未收錄。",
                    "【參考知識庫資料】：\n### [低相關片段] 大鵬灣跨海大橋開橋秀時間\n每周六、日及國定假日下午 16:30 舉行開橋秀。\n\n### 館內設施說明\n本館提供免費自行車租借（07:00-19:00）與迎賓下午茶。"
                )
            },
            {"role": "user", "content": "請問你們旅宿有附設電動車 Tesla 充電樁嗎？怎麼收費？"},
            {
                "role": "assistant",
                "content": "不好意思喔，目前的住宿資料裡沒有記載館內設有電動車（Tesla）充電樁與收費資訊耶！建議您預訂前先撥打旅宿櫃台確認最新車位設備，或由我們幫您轉接真人管家幫您查看看附近公有充電站的位置。"
            }
        ]
    })

    # 8. 7-Phase × Laravel 11: LINE Webhook 驗簽 + 冪等去重 + Queue 分發 (Zero Production Seams)
    extra.append({
        "category": "7phase_laravel_line_webhook",
        "messages": [
            {"role": "system", "content": SYS_7PHASE_PONYTAIL},
            {"role": "user", "content": "在 Laravel 11 實作 LINE Webhook Controller，要驗證 X-Line-Signature、用 Redis/Cache 做事件冪等去重，並非同步丟進 Queue，不要多餘抽象層。"},
            {
                "role": "assistant",
                "content": (
                    "```php\n"
                    "<?php\n\n"
                    "namespace App\\Http\\Controllers;\n\n"
                    "use App\\Jobs\\ProcessLineWebhookJob;\n"
                    "use App\\Models\\Company;\n"
                    "use Illuminate\\Http\\Request;\n"
                    "use Illuminate\\Http\\Response;\n"
                    "use Illuminate\\Support\\Facades\\Cache;\n\n"
                    "class LineWebhookController extends Controller\n"
                    "{\n"
                    "    public function handle(Request $request, string $slug): Response\n"
                    "    {\n"
                    "        $company = Company::where('slug', $slug)->where('is_active', true)->firstOrFail();\n"
                    "        $rawBody = $request->getContent();\n"
                    "        $expected = base64_encode(hash_hmac('sha256', $rawBody, $company->line_channel_secret, true));\n\n"
                    "        if (! hash_equals($expected, (string) $request->header('X-Line-Signature', ''))) {\n"
                    "            abort(401, 'Invalid LINE signature');\n"
                    "        }\n\n"
                    "        foreach ($request->json('events', []) as $event) {\n"
                    "            $eventId = $event['webhookEventId'] ?? null;\n"
                    "            // shortcut: Cache::add 原子鎖定 10 分鐘, 若同瞬間多機併發且無 Redis 時須改 DB unique key\n"
                    "            if ($eventId && ! Cache::add(\"line_evt:{$company->id}:{$eventId}\", 1, 600)) {\n"
                    "                continue;\n"
                    "            }\n"
                    "            ProcessLineWebhookJob::dispatch($company->id, $event);\n"
                    "        }\n\n"
                    "        return response('OK', 200);\n"
                    "    }\n"
                    "}\n"
                    "```\n"
                    "→ 省略/未檢查: 使用 `hash_equals` 防禦 HMAC 時序攻擊，並以 `Cache::add` 單行完成原子冪等去重；若部署環境未掛載 Redis 原子快取，需改為寫入資料表 `unique(company_id, webhook_event_id)`。"
                )
            }
        ]
    })

    # 9. 7-Phase × Laravel 11: ECPay 綠界金流 CheckMacValue 驗證 (台灣在地實戰)
    extra.append({
        "category": "7phase_laravel_ecpay",
        "messages": [
            {"role": "system", "content": SYS_7PHASE_PONYTAIL},
            {"role": "user", "content": "用 PHP 8.3 寫一個綠界 (ECPay) AIO 金流回呼的 CheckMacValue 產生與驗證函式，必須符合綠界 URL encode 與 SHA256 規則。"},
            {
                "role": "assistant",
                "content": (
                    "```php\n"
                    "<?php\n\n"
                    "declare(strict_types=1);\n\n"
                    "function ecpayCheckMacValue(array $params, string $hashKey, string $hashIv): string\n"
                    "{\n"
                    "    unset($params['CheckMacValue']);\n"
                    "    uksort($params, 'strcasecmp');\n\n"
                    "    $query = 'HashKey=' . $hashKey;\n"
                    "    foreach ($params as $key => $value) {\n"
                    "        $query .= \"&{$key}={$value}\";\n"
                    "    }\n"
                    "    $query .= '&HashIV=' . $hashIv;\n\n"
                    "    // 依綠界官方規範替換 .NET UrlEncode 相容字元\n"
                    "    $encoded = strtolower(urlencode($query));\n"
                    "    $encoded = strtr($encoded, [\n"
                    "        '%2d' => '-', '%5f' => '_', '%2e' => '.', '%21' => '!',\n"
                    "        '%2a' => '*', '%28' => '(', '%29' => ')',\n"
                    "    ]);\n\n"
                    "    return strtoupper(hash('sha256', $encoded));\n"
                    "}\n\n"
                    "function verifyEcpayCallback(array $payload, string $hashKey, string $hashIv): bool\n"
                    "{\n"
                    "    $received = strtoupper((string) ($payload['CheckMacValue'] ?? ''));\n"
                    "    return $received !== '' && hash_equals(ecpayCheckMacValue($payload, $hashKey, $hashIv), $received);\n"
                    "}\n"
                    "```\n"
                    "→ 省略/未檢查: 僅使用 PHP 標準庫 `uksort` + `strtr` + `hash_equals`，不額外引入龐大 SDK；呼叫端接收 Webhook 後仍須在 `DB::transaction` 內檢查訂單狀態是否仍為 `pending_payment` 再行入帳。"
                )
            }
        ]
    })

    # 10. 7-Phase × Pest PHP 零生產接縫測試
    extra.append({
        "category": "7phase_pest_zero_seams",
        "messages": [
            {"role": "system", "content": SYS_7PHASE_PONYTAIL},
            {"role": "user", "content": "針對多租戶知識庫刪除 API (`DELETE /knowledge/{id}`) 寫一段 Pest 測試，驗證所屬租戶可刪、他店租戶會被 403 擋下，不要測 Mock 本身也不要改生產代碼開接縫。"},
            {
                "role": "assistant",
                "content": (
                    "```php\n"
                    "<?php\n\n"
                    "use App\\Models\\Company;\n"
                    "use App\\Models\\KnowledgeBase;\n"
                    "use App\\Models\\User;\n"
                    "use Illuminate\\Foundation\\Testing\\RefreshDatabase;\n\n"
                    "uses(RefreshDatabase::class);\n\n"
                    "it('enforces tenant isolation when deleting knowledge entries', function () {\n"
                    "    $owner = User::factory()->create();\n"
                    "    $attacker = User::factory()->create();\n"
                    "    $company = Company::factory()->create();\n"
                    "    $company->users()->attach($owner->id, ['role' => 'owner']);\n\n"
                    "    $entry = KnowledgeBase::factory()->create(['company_id' => $company->id]);\n\n"
                    "    // 非所屬租戶不可越權刪除 (IDOR/BOLA 防護)\n"
                    "    $this->actingAs($attacker)\n"
                    "        ->deleteJson(route('knowledge.destroy', $entry->id))\n"
                    "        ->assertForbidden();\n\n"
                    "    expect(KnowledgeBase::find($entry->id))->not->toBeNull();\n\n"
                    "    // 正當租戶擁有者可正常刪除\n"
                    "    $this->actingAs($owner)\n"
                    "        ->deleteJson(route('knowledge.destroy', $entry->id))\n"
                    "        ->assertNoContent();\n\n"
                    "    expect(KnowledgeBase::find($entry->id))->toBeNull();\n"
                    "});\n"
                    "```\n"
                    "→ 省略/未檢查: 透過真實 HTTP 邊界與 SQLite/Postgres `RefreshDatabase` 驗證資料庫狀態與授權門禁，零生產接縫；假設路由 `knowledge.destroy` 已正確綁定認證與租戶中介層。"
                )
            }
        ]
    })

    # 11. 7-Phase × Rust: Borrow Checker / Zero-Copy & SQLx pgvector
    extra.append({
        "category": "7phase_rust_pgvector",
        "messages": [
            {"role": "system", "content": SYS_7PHASE_PONYTAIL},
            {"role": "user", "content": "用 Rust 寫一個不額外配置 Vec 記憶體的文字 Chunk 視窗切片函式（依 Unicode 字元數切塊並保留 overlap），以及如何修正 Borrow Checker 的「cannot borrow `*map` as mutable because it is also borrowed as immutable」。"},
            {
                "role": "assistant",
                "content": (
                    "```rust\n"
                    "/// 依 Unicode 字元邊界進行零額外分配之重疊切塊 (Zero-copy &str slices)\n"
                    "pub fn chunk_str_overlap(text: &str, chunk_chars: usize, overlap_chars: usize) -> Vec<&str> {\n"
                    "    assert!(chunk_chars > overlap_chars, \"chunk_chars 必須大於 overlap_chars\");\n"
                    "    let boundaries: Vec<usize> = text.char_indices().map(|(i, _)| i).chain(Some(text.len())).collect();\n"
                    "    let total = boundaries.len() - 1;\n"
                    "    if total == 0 { return vec![]; }\n\n"
                    "    let step = chunk_chars - overlap_chars;\n"
                    "    (0..total)\n"
                    "        .step_by(step)\n"
                    "        .map(|start| &text[boundaries[start]..boundaries[(start + chunk_chars).min(total)]])\n"
                    "        .collect()\n"
                    "}\n"
                    "```\n"
                    "解決 `cannot borrow *map as mutable` 的核心原則是縮短不可變借用生命週期：先將不可變查詢結果 `copied()` / 轉為 owned value（或使用 `entry()` API 單次查找寫入），讓 NLL (Non-Lexical Lifetimes) 在呼叫 `insert` 前釋放不可變借用。\n"
                    "→ 省略/未檢查: `boundaries` 僅儲存 byte index（不複製任何字串內容）；若 `text` 長度超過數十 MB 建議改為串流 `Iterator` 實作以避免一次配置索引陣列。"
                )
            }
        ]
    })

    # 12. 7-Phase × Rust: CLI / System Tool (類似 RTK 輸出壓縮管線)
    extra.append({
        "category": "7phase_rust_streaming_filter",
        "messages": [
            {"role": "system", "content": SYS_7PHASE_PONYTAIL},
            {"role": "user", "content": "用 Rust 寫一個高速處理大檔案或 stdout 串流的日誌過濾器，逐行讀取並即時過濾掉重複的進度條/ANSI 色碼，不要把整個檔案讀進記憶體。"},
            {
                "role": "assistant",
                "content": (
                    "```rust\n"
                    "use std::io::{self, BufRead, BufWriter, Write};\n\n"
                    "pub fn filter_stream<R: BufRead, W: Write>(reader: R, writer: W) -> io::Result<usize> {\n"
                    "    let mut out = BufWriter::new(writer);\n"
                    "    let mut last_line = String::new();\n"
                    "    let mut kept = 0usize;\n\n"
                    "    for line_res in reader.lines() {\n"
                    "        let line = line_res?;\n"
                    "        let trimmed = line.trim();\n"
                    "        if trimmed.is_empty() || trimmed == last_line {\n"
                    "            continue;\n"
                    "        }\n"
                    "        writeln!(out, \"{trimmed}\")?;\n"
                    "        last_line.clear();\n"
                    "        last_line.push_str(trimmed);\n"
                    "        kept += 1;\n"
                    "    }\n"
                    "    out.flush()?;\n"
                    "    Ok(kept)\n"
                    "}\n"
                    "```\n"
                    "→ 省略/未檢查: 採用 `BufRead` + `BufWriter` 維持 $O(1)$ 記憶體佔用（只保留上一行緩衝），未內建 ANSI Escape 正則剝除；若輸入含大量 `\\r` 覆寫進度列需先依 `\\r` 分割並僅取末段。"
                )
            }
        ]
    })

    # 13. 7-Phase × TypeScript: 嚴格泛型 + Discriminated Unions + Zod 邊界驗證
    extra.append({
        "category": "7phase_typescript_zod_union",
        "messages": [
            {"role": "system", "content": SYS_7PHASE_PONYTAIL},
            {"role": "user", "content": "用 TypeScript 定義 PipBot `[FLEX_CARD]` 的嚴格型別與 Zod 執行期驗證 Schema（包含 `guide`、`detail`、`alert` 三種樣板），零 any，按鈕限制 1~4 個且 label 最長 15 字。"},
            {
                "role": "assistant",
                "content": (
                    "```typescript\n"
                    "import { z } from 'zod';\n\n"
                    "const FlexButtonSchema = z.object({\n"
                    "  label: z.string().min(2).max(15),\n"
                    "  text: z.string().min(1),\n"
                    "});\n\n"
                    "export const FlexCardSchema = z.discriminatedUnion('template', [\n"
                    "  z.object({\n"
                    "    template: z.literal('guide'),\n"
                    "    title: z.string().min(1),\n"
                    "    text: z.string().min(1),\n"
                    "    buttons: z.array(FlexButtonSchema).min(1).max(4),\n"
                    "  }),\n"
                    "  z.object({\n"
                    "    template: z.literal('detail'),\n"
                    "    badge: z.string().min(1),\n"
                    "    title: z.string().min(1),\n"
                    "    description: z.string().min(1),\n"
                    "    fields: z.record(z.string(), z.string()),\n"
                    "    buttons: z.array(FlexButtonSchema).min(1).max(4),\n"
                    "  }),\n"
                    "  z.object({\n"
                    "    template: z.literal('alert'),\n"
                    "    title: z.string().min(1),\n"
                    "    text: z.string().min(1),\n"
                    "    buttons: z.array(FlexButtonSchema).min(1).max(4),\n"
                    "  }),\n"
                    "]);\n\n"
                    "export type FlexCardPayload = z.infer<typeof FlexCardSchema>;\n"
                    "```\n"
                    "→ 省略/未檢查: 透過 `z.discriminatedUnion` 讓編譯期型別縮小與執行期信任邊界驗證共用同一份真相來源（Single Source of Truth）；若未來新增 `carousel` 樣板直接於陣列補入一行物件即可。"
                )
            }
        ]
    })

    # 14. 7-Phase × Strike 1 [Reflexion] 除錯反思與 BTC 困惑即停
    extra.append({
        "category": "7phase_reflexion_trust_governor",
        "messages": [
            {"role": "system", "content": SYS_7PHASE_PONYTAIL},
            {"role": "user", "content": "我們剛剛修了一次 pgvector 查詢，但多租戶測試還是撈到空陣列（Score 全變成負數），不要盲目再猜改，請用 7-Phase 的 Strike 1 Reflexion 格式定位根因並給最小修復。"},
            {
                "role": "assistant",
                "content": (
                    "[Reflexion] 錯誤假設: 誤以為 pgvector `<=>` 餘弦距離欄位回傳的是相似度 (`similarity`) | "
                    "根因定位: `<=>` 回傳的是 Cosine Distance (`1 - similarity`)，原本條件 `WHERE (embedding <=> $vec) >= 0.45` 把高相似（低距離）樣本全部反相濾掉了 | "
                    "修正策略: 在 SQL 端統一輸出 `1 - (embedding <=> $vec) AS similarity` 並以 `(embedding <=> $vec) <= (1 - $minSim)` 利用 HNSW 索引查詢。\n\n"
                    "```sql\n"
                    "SELECT id, title, content, 1 - (embedding <=> $1::vector) AS similarity\n"
                    "FROM knowledge_bases\n"
                    "WHERE company_id = $2::uuid\n"
                    "  AND (embedding <=> $1::vector) <= (1.0 - 0.45)\n"
                    "ORDER BY embedding <=> $1::vector ASC\n"
                    "LIMIT 8;\n"
                    "```\n"
                    "→ 省略/未檢查: 將距離運算保留於 `ORDER BY embedding <=> $1` 以確保 PostgreSQL `pgvector` HNSW 索引命中（改寫成 `1 - dist DESC` 會導致索引失效退化為全表掃描）。"
                )
            }
        ]
    })

    return extra


def fetch_hf_taiwan_samples(max_taiwan_chat: int = 250, max_tw_instruct: int = 250) -> List[Dict[str, Any]]:
    """從 HuggingFace Datasets Server 抽取並嚴格清洗台灣繁體中文與程式設計樣本"""
    linter = TwAntiAiLinter()
    collected: List[Dict[str, Any]] = []

    # 挑選高價值關鍵字（台灣文化、生活、軟體開發、商業客服），兼顧通識與專業
    tech_or_tw_keywords = re.compile(
        r"(台灣|臺灣|台北|臺北|高雄|屏東|台中|台南|夜市|健保|發票|捷運|台語|國語|"
        r"Laravel|PHP|Rust|TypeScript|JavaScript|Vue|SQL|PostgreSQL|Docker|API|Linux|Git|正規|"
        r"演算法|資料庫|非同步|快取|客服|行銷|合約|資安)",
        re.IGNORECASE
    )

    configs = [
        ("yentinglin/TaiwanChat", [0, 5000, 25000, 60000, 120000], max_taiwan_chat),
        ("lianghsun/tw-instruct-500k", [0, 10000, 50000, 120000, 250000], max_tw_instruct),
    ]

    for ds_name, offsets, quota in configs:
        ds_kept = 0
        for offset in offsets:
            if ds_kept >= quota:
                break
            url = f"https://datasets-server.huggingface.co/rows?dataset={urllib.parse.quote(ds_name)}&config=default&split=train&offset={offset}&length=100"
            try:
                data = json.loads(urllib.request.urlopen(url, timeout=15).read().decode("utf-8"))
            except Exception as e:
                print(f"[WARN] Failed fetching {ds_name} offset={offset}: {e}")
                continue

            for item in data.get("rows", []):
                if ds_kept >= quota:
                    break
                row = item.get("row", {})
                msgs = row.get("messages")
                if not msgs and row.get("conversations"):
                    msgs = []
                    for turn in row["conversations"]:
                        frm = turn.get("from", "")
                        val = turn.get("value", "")
                        if frm in ("human", "user"):
                            msgs.append({"role": "user", "content": val})
                        elif frm in ("gpt", "assistant"):
                            msgs.append({"role": "assistant", "content": val})
                        elif frm == "system":
                            msgs.append({"role": "system", "content": val})

                if not msgs or len(msgs) < 2:
                    continue
                # 確保首輪為 user（或 system + user），末輪為 assistant
                if msgs[0]["role"] == "assistant" or msgs[-1]["role"] != "assistant":
                    continue

                full_text = "\n".join(m.get("content", "") for m in msgs)
                if len(full_text) < 40 or len(full_text) > 4500:
                    continue
                if has_heavy_simplified(full_text):
                    continue

                # 前半配額優先鎖定台灣文化或程式相關題目，後半保留一般優質自然對話避免災難性遺忘
                if ds_kept < int(quota * 0.7) and not tech_or_tw_keywords.search(full_text):
                    continue

                # 注入簡潔無 AI 腔的預設 system prompt（若原本無 system）
                if msgs[0]["role"] != "system":
                    msgs = [{"role": "system", "content": "你是一個熟悉台灣文化與繁體中文語境的實用助理，回答精準直接、不講客套廢話。"}] + msgs

                sample = {"category": f"hf_{ds_name.split('/')[-1]}", "messages": msgs}
                cleaned, report = linter.clean_and_validate_sample(sample)
                # 若清洗後 assistant 內容變成過短或空，跳過
                if len(cleaned["messages"][-1]["content"].strip()) < 15:
                    continue

                collected.append(cleaned)
                ds_kept += 1

        print(f"[HF Curated] {ds_name}: kept {ds_kept} cleaned TW samples.")

    return collected


def main() -> None:
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    linter = TwAntiAiLinter()

    # 1. 收集所有黃金核心樣本 (Seed + Extended)
    core_samples: List[Dict[str, Any]] = []
    for raw in get_golden_seed_samples():
        raw.pop("dpo_rejected", None)
        cleaned, report = linter.clean_and_validate_sample(raw)
        if not report["flex_valid"]:
            raise ValueError(f"Seed sample invalid FLEX_CARD: {report['flex_msg']}")
        core_samples.append(cleaned)

    for raw in get_extended_domain_samples():
        cleaned, report = linter.clean_and_validate_sample(raw)
        if not report["flex_valid"]:
            raise ValueError(f"Extended sample invalid FLEX_CARD ({raw.get('category')}): {report['flex_msg']}")
        core_samples.append(cleaned)

    print(f"[Core Domain] Built {len(core_samples)} distinct golden PipBot & 7-Phase samples.")

    # 2. 抽取並淨化 HuggingFace 台灣繁體中文與程式通識樣本
    hf_samples = fetch_hf_taiwan_samples(max_taiwan_chat=220, max_tw_instruct=220)

    # 3. 混合配比：核心專項樣本重複 6x (約佔 35%~40% 梯度) + 440 筆多樣化台灣語料，兼顧專業強化與泛化不退化
    final_dataset: List[Dict[str, Any]] = []
    for _ in range(6):
        final_dataset.extend(core_samples)
    final_dataset.extend(hf_samples)

    rng = random.Random(3407)
    rng.shuffle(final_dataset)

    out_path = DATASET_DIR / "train_inkling2_final.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for row in final_dataset:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[SUCCESS] Final training dataset ready: {out_path} ({len(final_dataset)} rows, {size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
