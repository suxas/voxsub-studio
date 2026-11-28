from __future__ import annotations

import json
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable

from openai import OpenAI

from app.config.config_manager import AppConfig, DEFAULT_SYSTEM_PROMPT, parse_glossary
from app.core.subtitle_io import SubtitleItem, infer_sibling_srt_paths, save_orig_srt, save_zh_srt


ProgressCallback = Callable[[int, str], None]
ItemTranslatedCallback = Callable[[int, str], None]
BatchTranslatedCallback = Callable[[list[tuple[int, str]]], None]
LogCallback = Callable[[str], None]


class TranslationService:
    """
    Structured OpenAI-compatible batch translator with:
    - Strict timeline locking via JSON id-keyed mapping
    - Sliding-window preceding context injection
    - Pooled wave concurrency + instant-cancel exponential backoff retries
    - Automatic JSON-mode capability detection per run
    - Single-item fallback if a batch fails structural alignment
    """

    @staticmethod
    def build_client(config: AppConfig) -> OpenAI:
        base_url = config.api_base_url.strip().rstrip("/")
        if not base_url:
            raise ValueError("API Base URL 不能为空")
        api_key = config.api_key.strip() or "sk-local-ollama"
        return OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=float(max(10, int(config.timeout_seconds))),
        )

    @classmethod
    def test_connection(cls, config: AppConfig) -> tuple[bool, str]:
        if not config.model_name.strip():
            return False, "请先填写模型名称（Model Name）"
        try:
            client = cls.build_client(config)
            start = time.perf_counter()
            resp = client.chat.completions.create(
                model=config.model_name.strip(),
                messages=[
                    {"role": "system", "content": "Reply with OK only."},
                    {"role": "user", "content": "OK"},
                ],
                max_tokens=16,
                temperature=0,
            )
            elapsed = (time.perf_counter() - start) * 1000
            content = (resp.choices[0].message.content or "").strip() if resp.choices else ""
            return True, f"连接成功！模型响应: '{content or 'OK'}' (耗时 {elapsed:.0f} ms)"
        except Exception as exc:
            return False, f"连接失败: {exc}"

    @staticmethod
    def _extract_json_payload(raw_text: str) -> dict | list:
        text = raw_text.strip()
        if not text:
            raise ValueError("模型返回为空")

        fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, flags=re.IGNORECASE)
        if fence_match:
            text = fence_match.group(1).strip()

        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

        first_brace = text.find("{")
        first_bracket = text.find("[")
        candidates = [i for i in (first_brace, first_bracket) if i != -1]
        if not candidates:
            raise ValueError(f"无法在模型输出中找到 JSON: {text[:180]}")
        start = min(candidates)
        end = max(text.rfind("}"), text.rfind("]"))
        if end <= start:
            raise ValueError(f"JSON 结构不完整: {text[:180]}")
        return json.loads(text[start : end + 1])

    @classmethod
    def _parse_translation_map(cls, raw_text: str, expected_ids: list[int]) -> dict[int, str]:
        data = cls._extract_json_payload(raw_text)

        entries = None
        if isinstance(data, dict):
            if "translations" in data and isinstance(data["translations"], list):
                entries = data["translations"]
            else:
                direct_map: dict[int, str] = {}
                for k, v in data.items():
                    if str(k).isdigit() and isinstance(v, str):
                        direct_map[int(k)] = v.strip()
                if direct_map:
                    return cls._validate_exact_ids(direct_map, expected_ids)
        elif isinstance(data, list):
            entries = data

        if not isinstance(entries, list):
            raise ValueError("模型返回的 JSON 缺少 translations 列表")

        result: dict[int, str] = {}
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            eid = entry.get("id")
            text = entry.get("text")
            if text is None:
                text = entry.get("zh") or entry.get("translation")
            if eid is not None and text is not None:
                try:
                    result[int(eid)] = str(text).strip()
                except (TypeError, ValueError):
                    continue

        return cls._validate_exact_ids(result, expected_ids)

    @staticmethod
    def _validate_exact_ids(mapping: dict[int, str], expected_ids: list[int]) -> dict[int, str]:
        missing = [eid for eid in expected_ids if eid not in mapping]
        if missing:
            raise ValueError(f"模型遗漏了条目 id: {missing}")
        return {eid: mapping[eid] for eid in expected_ids}

    @staticmethod
    def _build_user_prompt(
        batch_items: list[SubtitleItem],
        context_items: list[SubtitleItem],
        glossary_pairs: list[tuple[str, str]],
    ) -> str:
        sections: list[str] = []
        if glossary_pairs:
            glossary_lines = [f"- {src} => {tgt}" for src, tgt in glossary_pairs]
            sections.append("【专有名词术语表（必须严格遵循）】\n" + "\n".join(glossary_lines))

        if context_items:
            ctx_lines = [
                f"[{c.index}] 原文: {c.orig_text} | 译文: {c.zh_text or '(未译)'}"
                for c in context_items
            ]
            sections.append(
                "【上文语境参考（无需重新翻译，仅用于保持人称与语气连贯）】\n" + "\n".join(ctx_lines)
            )

        payload = [{"id": it.index, "text": it.orig_text} for it in batch_items]
        sections.append(
            "【待翻译字幕（必须严格按 id 返回 100% 数量一致的 JSON）】\n"
            + json.dumps({"items": payload}, ensure_ascii=False, indent=2)
        )
        return "\n\n".join(sections)

    @classmethod
    def _call_with_retry(
        cls,
        client: OpenAI,
        config: AppConfig,
        system_prompt: str,
        user_prompt: str,
        expected_ids: list[int],
        cancel_event: threading.Event,
        log_cb: LogCallback,
        json_mode_flag: list[bool] | None = None,
    ) -> dict[int, str]:
        max_retries = max(0, int(config.max_retries))
        last_err: Exception | None = None
        use_json_mode = json_mode_flag if json_mode_flag is not None else [True]

        for attempt in range(max_retries + 1):
            if cancel_event.is_set():
                raise InterruptedError("翻译任务已取消")

            try:
                kwargs = {
                    "model": config.model_name.strip(),
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "temperature": float(config.temperature),
                }
                if use_json_mode[0]:
                    try:
                        resp = client.chat.completions.create(
                            **kwargs,
                            response_format={"type": "json_object"},
                        )
                    except Exception as inner_exc:
                        msg = str(inner_exc).lower()
                        if "response_format" in msg or "json_object" in msg or "400" in msg:
                            use_json_mode[0] = False
                            resp = client.chat.completions.create(**kwargs)
                        else:
                            raise
                else:
                    resp = client.chat.completions.create(**kwargs)

                content = (resp.choices[0].message.content or "") if resp.choices else ""
                return cls._parse_translation_map(content, expected_ids)

            except InterruptedError:
                raise
            except Exception as exc:
                last_err = exc
                if attempt < max_retries:
                    backoff = min(20.0, (2 ** attempt) * 1.2 + random.uniform(0.1, 0.7))
                    log_cb(
                        f"批次 {expected_ids[0]}~{expected_ids[-1]} 第 {attempt + 1} 次请求异常: {exc}；{backoff:.1f}s 后重试..."
                    )
                    if cancel_event.wait(timeout=backoff):
                        raise InterruptedError("翻译任务已取消")

        raise RuntimeError(f"批次 {expected_ids[0]}~{expected_ids[-1]} 翻译失败: {last_err}")

    @classmethod
    def _translate_single_fallback(
        cls,
        client: OpenAI,
        config: AppConfig,
        item: SubtitleItem,
        context_items: list[SubtitleItem],
        glossary_pairs: list[tuple[str, str]],
        cancel_event: threading.Event,
        log_cb: LogCallback,
        json_mode_flag: list[bool],
    ) -> str:
        user_prompt = cls._build_user_prompt([item], context_items, glossary_pairs)
        system_prompt = (config.system_prompt or DEFAULT_SYSTEM_PROMPT).strip()
        try:
            res = cls._call_with_retry(
                client=client,
                config=config,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                expected_ids=[item.index],
                cancel_event=cancel_event,
                log_cb=log_cb,
                json_mode_flag=json_mode_flag,
            )
            return res[item.index]
        except InterruptedError:
            raise
        except Exception:
            if cancel_event.is_set():
                raise InterruptedError("翻译任务已取消")
            resp = client.chat.completions.create(
                model=config.model_name.strip(),
                messages=[
                    {
                        "role": "system",
                        "content": "将用户提供的单条台词自然翻译为简体中文，只输出译文文本本身，不要任何解释。",
                    },
                    {"role": "user", "content": item.orig_text},
                ],
                temperature=float(config.temperature),
            )
            return (
                ((resp.choices[0].message.content or "") if resp.choices else "").strip()
                or item.orig_text
            )

    @classmethod
    def translate_items(
        cls,
        items: list[SubtitleItem],
        config: AppConfig,
        audio_or_srt_path: Path | None,
        cancel_event: threading.Event,
        progress_cb: ProgressCallback,
        item_cb: ItemTranslatedCallback | None = None,
        log_cb: LogCallback = lambda _: None,
        batch_cb: BatchTranslatedCallback | None = None,
        register_cancel_hook: Callable[[Callable[[], None]], None] | None = None,
    ) -> tuple[list[SubtitleItem], Path | None]:
        if not items:
            return items, None
        if not config.model_name.strip():
            raise ValueError("请先配置大模型名称（Model Name）")

        client = cls.build_client(config)
        if register_cancel_hook is not None:
            register_cancel_hook(client.close)
        system_prompt = (config.system_prompt or DEFAULT_SYSTEM_PROMPT).strip()
        glossary_pairs = parse_glossary(config.glossary or "")
        batch_size = max(1, int(config.batch_size))
        context_window = max(0, int(config.context_window))
        max_concurrency = max(1, min(8, int(config.max_concurrency)))
        json_mode_flag = [True]

        for i, it in enumerate(items, start=1):
            it.index = i

        batches: list[list[SubtitleItem]] = [
            items[i : i + batch_size] for i in range(0, len(items), batch_size)
        ]
        total = len(items)
        completed_count = 0
        count_lock = threading.Lock()

        log_cb(
            f"开始大模型汉化: 共 {total} 条字幕，分为 {len(batches)} 批 (每批 {batch_size} 条, 滑动窗口 {context_window} 条, 并发={max_concurrency})"
        )
        progress_cb(2, f"准备翻译 {total} 条字幕...")

        def process_batch(batch: list[SubtitleItem], prev_context: list[SubtitleItem]) -> None:
            nonlocal completed_count
            expected_ids = [it.index for it in batch]
            user_prompt = cls._build_user_prompt(batch, prev_context, glossary_pairs)
            try:
                mapping = cls._call_with_retry(
                    client=client,
                    config=config,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    expected_ids=expected_ids,
                    cancel_event=cancel_event,
                    log_cb=log_cb,
                    json_mode_flag=json_mode_flag,
                )
            except InterruptedError:
                raise
            except Exception as batch_err:
                if len(batch) > 1:
                    log_cb(
                        f"批次 {expected_ids[0]}~{expected_ids[-1]} 结构对齐异常 ({batch_err})，切换为逐条安全兜底模式..."
                    )
                    mapping = {}
                    rolling_ctx = list(prev_context)
                    for it in batch:
                        zh = cls._translate_single_fallback(
                            client=client,
                            config=config,
                            item=it,
                            context_items=rolling_ctx[-context_window:] if context_window > 0 else [],
                            glossary_pairs=glossary_pairs,
                            cancel_event=cancel_event,
                            log_cb=log_cb,
                            json_mode_flag=json_mode_flag,
                        )
                        mapping[it.index] = zh
                        it.zh_text = zh
                        rolling_ctx.append(it)
                else:
                    raise

            updates: list[tuple[int, str]] = []
            for it in batch:
                zh_val = mapping.get(it.index, "").strip() or it.orig_text
                it.zh_text = zh_val
                updates.append((it.index - 1, zh_val))

            if batch_cb is not None:
                batch_cb(updates)
            elif item_cb is not None:
                for row_idx, zh_val in updates:
                    item_cb(row_idx, zh_val)

            with count_lock:
                completed_count += len(batch)
                pct = min(99, max(5, int((completed_count / total) * 95) + 3))
                progress_cb(pct, f"已翻译 {completed_count}/{total} 条字幕...")

        if max_concurrency == 1:
            for b_idx, batch in enumerate(batches):
                if cancel_event.is_set():
                    raise InterruptedError("翻译任务已取消")
                start_global = b_idx * batch_size
                prev_ctx = (
                    items[max(0, start_global - context_window) : start_global]
                    if context_window > 0
                    else []
                )
                process_batch(batch, prev_ctx)
        else:
            with ThreadPoolExecutor(max_workers=max_concurrency) as pool:
                for wave_start in range(0, len(batches), max_concurrency):
                    if cancel_event.is_set():
                        raise InterruptedError("翻译任务已取消")
                    wave = batches[wave_start : wave_start + max_concurrency]
                    futures = []
                    for offset, batch in enumerate(wave):
                        b_idx = wave_start + offset
                        start_global = b_idx * batch_size
                        prev_ctx = (
                            items[max(0, start_global - context_window) : start_global]
                            if context_window > 0
                            else []
                        )
                        futures.append(pool.submit(process_batch, batch, prev_ctx))
                    for fut in as_completed(futures):
                        fut.result()

        if cancel_event.is_set():
            raise InterruptedError("翻译任务已取消")

        zh_path: Path | None = None
        if audio_or_srt_path is not None:
            orig_path, _ = infer_sibling_srt_paths(audio_or_srt_path)
            if not orig_path.exists():
                save_orig_srt(audio_or_srt_path, items)
            zh_path = save_zh_srt(audio_or_srt_path, items)
            log_cb(f"已保留汉化字幕文件: {zh_path}")

        progress_cb(100, f"大模型汉化完成，共翻译 {total} 条字幕")
        return items, zh_path
