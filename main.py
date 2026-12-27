import os
import time
import sys
import argparse
import re
import datetime
import random
import html
import json
import base64
from io import BytesIO
from dotenv import load_dotenv
from google import genai
from google.genai import types
try:
    from PIL import Image as PILImage
except ImportError:
    PILImage = None
try:
    from openai import OpenAI
except ImportError:
    OpenAI = None
from tenacity import retry, stop_after_attempt, wait_exponential, wait_fixed
from github_utils import fetch_prompt_from_github

# 실시간 로그 출력 및 Windows UTF-8 인코딩 설정
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)

_LOCAL_ENV = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
if os.path.isfile(_LOCAL_ENV):
    load_dotenv(dotenv_path=_LOCAL_ENV)

KST = datetime.timezone(datetime.timedelta(hours=9))

ALLOWED_ICONS = {
    "#icon-chip", "#icon-network", "#icon-deal", "#icon-security",
    "#icon-regulation", "#icon-packaging", "#icon-robot", "#icon-datacenter",
    "#icon-research", "#icon-media", "#icon-code"
}

# 사전 컴파일된 정규식 (반복 호출 최적화)
RE_ARTICLE_SPLIT = re.compile(r'(?:^|\n)(?=(?:#{2,3}\s+(?:\[?\d+\]?\.?|\d+\.)\s+|\[\d+\]\.\s+))')
RE_ARTICLE_HEADER = re.compile(r'^(?:#{2,3}\s+(?:\[?\d+\]?\.?\s*|\d+\.\s*)|\[\d+\]\.\s*)')
RE_PRIMARY_URL = re.compile(r'(?:\*\*Primary URL:?\*\*:?|Primary URL:)\s*(https?://[^\s\)]+)', re.IGNORECASE)
RE_EXEC_SUMMARY_ITEM = re.compile(r'^\d+\.\s+\*\*([^*]+)\*\*:\s*(.+)$', re.MULTILINE)
RE_ARCHIVE_FILENAME = re.compile(r'^\d{4}-\d{2}-\d{2}\.txt$')
RE_KOREAN_CHARS = re.compile(r'[가-힣]')
RE_VERDICT_TAG = re.compile(r'\[VERDICT:\s*(PASS|REFINE|REPLACE)\]', re.IGNORECASE)
RE_DROP_FALLBACK = re.compile(
    r'(?:항목|기사|슬롯)\s*\d*[^\n]{0,40}(?:전면\s*삭제|제외|대체\s*작성|교체)|'
    r'\|\s*\*\*불충족\*\*\s*\|\s*(?:일반\s*슬롯이므로\s*)?제외',
    re.IGNORECASE
)
RE_EDITORIAL_LEAK = re.compile(
    r'pending\s+(?:primary(?:-source)?\s+)?(?:verification|confirmation|check)|'
    r'(?:strict\s+)?24-hour\s+(?:cutoff|window\s+floor|eligibility)|'
    r'replace\s+the\s+(?:current\s+)?search\s+redirect|'
    r'before\s+(?:external\s+|final\s+)?(?:publication|distribution)|'
    r'corrected\s+from\s+[+-]?\d|'
    r'Editorial\s+Verification\s+Note|'
    r'await\s+final\s+primary\s+check',
    re.IGNORECASE
)


def now_kst():
    """항상 정확한 KST(UTC+9) 현재 시각을 반환합니다."""
    return datetime.datetime.now(KST)


def clean_old_caches(cache_dir="trial"):
    if not os.path.exists(cache_dir):
        return

    today_date = now_kst().date()

    for filename in os.listdir(cache_dir):
        if filename.endswith(".txt") or filename == "hw_visual.json":
            file_path = os.path.join(cache_dir, filename)
            try:
                mtime = os.path.getmtime(file_path)
                file_date = datetime.datetime.fromtimestamp(mtime, tz=KST).date()

                if file_date != today_date:
                    os.remove(file_path)
                    print(f"🧹 이전 날짜의 캐시 파일 자동 삭제 완료: {filename}")
            except Exception as e:
                print(f"⚠️ 캐시 파일 삭제 실패: {filename} ({e})")


def return_none_on_error(retry_state):
    print(f"\n❌ Action ultimately failed after {retry_state.attempt_number} attempts: {retry_state.outcome.exception()}")
    return None


def extract_archive_summary(content, file_date_str):
    summaries = []
    article_blocks = RE_ARTICLE_SPLIT.split(content)
    for block in article_blocks:
        lines = block.strip().split('\n')
        if not lines:
            continue
        first_line = lines[0].strip()
        if not RE_ARTICLE_HEADER.match(first_line):
            continue
        if "Executive Summary" in first_line:
            continue

        title = RE_ARTICLE_HEADER.sub('', first_line).strip()
        url_match = RE_PRIMARY_URL.search(block)
        url = url_match.group(1).strip() if url_match else ""

        if url:
            summaries.append(f"- [{file_date_str}] {title} (URL: {url})")
        else:
            summaries.append(f"- [{file_date_str}] {title}")

    if not summaries:
        exec_matches = RE_EXEC_SUMMARY_ITEM.findall(content)
        for topic, desc in exec_matches[:4]:
            short_desc = (desc[:120] + '...') if len(desc) > 120 else desc
            summaries.append(f"- [{file_date_str}] {topic}: {short_desc}")

    return summaries


def get_recent_archives(days=7):
    archive_lines = []
    archive_dir = "data"
    if not os.path.exists(archive_dir):
        return ""
    try:
        files = [f for f in os.listdir(archive_dir) if RE_ARCHIVE_FILENAME.match(f)]
        files.sort(reverse=True)
        today = now_kst().date()
        count = 0
        for filename in files:
            file_date_str = filename.replace(".txt", "")
            try:
                file_date = datetime.date.fromisoformat(file_date_str)
            except ValueError:
                continue
            if (today - file_date).days <= days:
                file_path = os.path.join(archive_dir, filename)
                if os.path.getsize(file_path) < 200:
                    continue
                with open(file_path, "r", encoding="utf-8") as f:
                    content = f.read()
                items = extract_archive_summary(content, file_date_str)
                if items:
                    archive_lines.extend(items)
                    count += 1
            if count >= days:
                break
        if archive_lines:
            index_text = "\n".join(archive_lines)
            return f"\n[INDEX OF TOPICS COVERED IN LAST {days} DAYS - DO NOT REPEAT UNLESS THERE IS NEW PROGRESS]\n{index_text}\n"
        return ""
    except Exception as e:
        print(f"Warning: Could not read archives: {e}")
        return ""


RE_META_SOURCE = re.compile(r'^(?:\*\*|)?Source(?:\*\*|)?:\s*\*?\*?(.+?)(?:\*\*|\s)*$', re.IGNORECASE | re.MULTILINE)
RE_META_EVENT_DATE = re.compile(r'^(?:\*\*|)?Event Date(?:\*\*|)?:\s*\*?\*?(\d{4}-\d{2}-\d{2})', re.IGNORECASE | re.MULTILINE)
RE_META_SLOT = re.compile(r'slot_category[^:\n]*:\s*[\*\`\[\s]*(1-5|6)', re.IGNORECASE)
RE_META_PARADIGM = re.compile(r'paradigm_shift_category[^:\n]*:\s*[\*\`\[\s]*([A-Za-z0-9\-/]+)', re.IGNORECASE)
RE_META_FOCUS = re.compile(r'software_or_hardware_focus[^:\n]*:\s*[\*\`\[\s]*(SW|HW|BOTH)', re.IGNORECASE)

HW_CUTAWAY_KEYWORDS = {
    "vpd": 4, "vertical power": 4, "bspdn": 3, "backside power": 3,
    "cowos": 2, "interposer": 2, "chiplet": 2, "hybrid bonding": 2,
    "3d": 1, "2.5d": 1, "hbm": 2, "rfpcb": 4, "slp": 3, "ai glasses": 3,
    "800v": 3, "800 v": 3, "800vdc": 4, "rack": 2, "liquid cooling": 2, "cold plate": 3,
    "fivr": 4, "hybrid": 3, "hybrid dc-dc": 4, "switched-capacitor": 4, "sc converter": 4,
    "ldo": 3, "smps": 3, "buck": 3, "tlvr": 4, "drmos": 3, "power stage": 3, "gate driver": 3,
    "gan": 2, "sic": 2,
    "ai accelerator": 2, "npu": 2, "tpu": 3, "ocs": 3, "emib": 2, "bga": 2, "via": 1,
    "serdes": 3, "retimer": 3, "redriver": 2, "pcie": 2, "cxl": 2,
    "equalizer": 2, "ctle": 3, "dfe": 3, "tia": 3,
    "pll": 3, "cdr": 3, "afe": 3, "adc": 3, "dac": 3,
    "cim": 3, "compute-in-memory": 3, "sram": 2,
    "psij": 3, "ssn": 3, "com": 2, "vna": 2, "tdr": 2,
    "co-design": 2, "sicap": 3,
    "substrate": 1, "glass core": 2, "cpo": 3, "co-packaged optics": 3,
    "packaging": 1, "pmic": 4, "dtc": 3, "pdn": 4, "vrm": 3, "pcb": 2,
}

HW_FOM_SPEC_PATTERNS = {
    "efficiency": re.compile(r'(?:efficiency|eff\.?)', re.IGNORECASE),
    "power_density": re.compile(r'(?:power\s*density|current\s*density|volumetric)', re.IGNORECASE),
    "voltage_conversion": re.compile(r'(?:voltage|conversion|input|output|rail)', re.IGNORECASE),
    "power_or_current": re.compile(r'(?:power|tdp|current|capacity|rating|watt)', re.IGNORECASE),
    "frequency": re.compile(r'(?:frequency|switching|f_sw|nyquist)', re.IGNORECASE),
    "bandwidth_or_rate": re.compile(r'(?:bandwidth|data\s*rate|lane|throughput|serdes|gt/s|tb/s|gb/s)', re.IGNORECASE),
    "form_factor_or_z": re.compile(r'(?:form\s*factor|package|footprint|z-height|dimension|layer)', re.IGNORECASE),
    "transient_or_pdn": re.compile(r'(?:droop|transient|impedance|pdn|settle|di/dt)', re.IGNORECASE),
    "process_node": re.compile(r'(?:process|node|nm|bcd|silicon|gan|sic)', re.IGNORECASE),
}


def parse_articles_metadata(report_text):
    """Parse structured metadata, URLs, and Technical Deep Dive specs from a 4-article markdown briefing."""
    articles = []
    if not report_text:
        return articles

    blocks = RE_ARTICLE_SPLIT.split(report_text)
    idx = 0
    for block in blocks:
        lines = block.strip().split('\n')
        if not lines:
            continue
        first_line = lines[0].strip()
        if not RE_ARTICLE_HEADER.match(first_line):
            continue
        if "Executive Summary" in first_line or "Summary & Forward-Looking" in first_line:
            continue

        idx += 1
        title = RE_ARTICLE_HEADER.sub('', first_line).strip()
        source_m = RE_META_SOURCE.search(block)
        date_m = RE_META_EVENT_DATE.search(block)
        url_m = RE_PRIMARY_URL.search(block)
        slot_m = RE_META_SLOT.search(block)
        paradigm_m = RE_META_PARADIGM.search(block)
        focus_m = RE_META_FOCUS.search(block)

        specs = {}
        deep_dive_m = re.search(
            r'(?:^|\n)(?:#{2,4}\s*\[?Technical Deep Dive\]?|\[Technical Deep Dive\])[^\n]*\n(.*?)(?=\n(?:#{2,4}\s*\[?(?:STRUCTURED DATA|CRITICAL VIEW|ITEM METADATA)|\[(?:STRUCTURED DATA|CRITICAL VIEW|ITEM METADATA)\])|$)',
            block,
            re.IGNORECASE | re.DOTALL,
        )
        if deep_dive_m:
            for raw_line in deep_dive_m.group(1).splitlines():
                line = raw_line.strip()
                if not (line.startswith('- ') or line.startswith('* ')):
                    continue
                item = line[2:].strip()
                if item.lower().startswith('source:'):
                    continue
                if ':' in item:
                    k, v = item.split(':', 1)
                    k_clean = re.sub(r'[*`]', '', k).strip()
                    v_clean = re.sub(r'\s+', ' ', v).strip()
                    if k_clean and v_clean and len(k_clean) <= 60:
                        specs[k_clean] = v_clean

        articles.append({
            "index": idx,
            "title": title,
            "source": source_m.group(1).strip() if source_m else "",
            "event_date": date_m.group(1).strip() if date_m else "",
            "primary_url": url_m.group(1).strip().rstrip('.,;') if url_m else "",
            "slot_category": slot_m.group(1).strip() if slot_m else "",
            "paradigm_shift_category": paradigm_m.group(1).strip() if paradigm_m else "",
            "software_or_hardware_focus": focus_m.group(1).upper() if focus_m else "",
            "specs": specs,
            "raw_block": block.strip(),
        })
    return articles


def _classify_fom_bucket(specs_dict):
    """Map raw Technical Deep Dive spec keys into standardized FoM buckets for cross-paper comparison."""
    foms = {}
    for key, val in specs_dict.items():
        for bucket, pat in HW_FOM_SPEC_PATTERNS.items():
            if pat.search(key):
                foms.setdefault(bucket, {})[key] = val
                break
    return foms


def build_hw_fom_index(data_dir="data", output_path="archive/hw_fom_index.json"):
    """Build a cumulative JSON index of HW/PMIC/Board specifications across all archived briefings."""
    entries = []
    seen = set()
    if os.path.exists(data_dir):
        files = sorted(
            [f for f in os.listdir(data_dir) if RE_ARCHIVE_FILENAME.match(f)],
            reverse=True,
        )
        for fname in files:
            fpath = os.path.join(data_dir, fname)
            if os.path.getsize(fpath) < 200:
                continue
            date_str = fname.replace(".txt", "")
            try:
                with open(fpath, "r", encoding="utf-8") as f:
                    content = f.read()
            except OSError:
                continue

            for art in parse_articles_metadata(content):
                is_hw = (
                    art["slot_category"] == "6"
                    or art["paradigm_shift_category"] in {"HW-Board-System", "HW-Circuit-Research"}
                    or art["software_or_hardware_focus"] == "HW"
                )
                if not is_hw:
                    continue
                dedup_key = (date_str, art["title"].lower())
                if dedup_key in seen:
                    continue
                seen.add(dedup_key)
                entries.append({
                    "briefing_date": date_str,
                    "event_date": art["event_date"] or date_str,
                    "title": art["title"],
                    "source": art["source"],
                    "primary_url": art["primary_url"],
                    "category": art["paradigm_shift_category"] or "HW",
                    "foms": _classify_fom_bucket(art["specs"]),
                    "raw_specs": art["specs"],
                })

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    payload = {
        "updated_at": now_kst().strftime("%Y-%m-%d %H:%M KST"),
        "count": len(entries),
        "entries": entries,
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return payload


def select_hw_visual_candidate(articles_meta):
    """Select the single best HW article for a Nano Banana 3D physical cutaway illustration."""
    best_art = None
    best_score = -1
    for art in articles_meta or []:
        is_hw = (
            art.get("slot_category") == "6"
            or art.get("paradigm_shift_category") in {"HW-Board-System", "HW-Circuit-Research"}
            or art.get("software_or_hardware_focus") == "HW"
        )
        if not is_hw:
            continue
        blob = (art.get("title", "") + "\n" + art.get("raw_block", "")[:1800]).lower()
        score = 3 if art.get("paradigm_shift_category") == "HW-Circuit-Research" else 1
        for kw, weight in HW_CUTAWAY_KEYWORDS.items():
            if kw in blob:
                score += weight
        if score > best_score:
            best_score = score
            best_art = art
    return best_art


def generate_hw_3d_illustration(
    g_client,
    g_api_key,
    g_model,
    candidate,
    today_str,
    images_dir="archive/images",
    cache_file="trial/hw_visual.json",
):
    """Generate 1 annotated 3D hardware cutaway diagram via Nano Banana 3 (with NB 2.1 fallback)."""
    if not candidate:
        return None

    if os.path.exists(cache_file):
        try:
            with open(cache_file, "r", encoding="utf-8") as f:
                cached = json.load(f)
            rel_path = cached.get("rel_path", "")
            if cached.get("date") == today_str and rel_path and os.path.exists(rel_path):
                print(f"✅ Hybrid HW 3D visual loaded from cache: {rel_path}")
                return cached
        except Exception:
            pass

    try:
        planner_prompt = (
            "Design an ANNOTATED 3D isometric engineering cutaway diagram prompt that maps key concepts and specs from the article directly onto the physical structure (so this diagram replaces redundant stack-up block diagrams and duplicated prose).\n"
            "Rules:\n"
            "1. Keep the 3D cutaway slightly compact in the center of a clean warm off-white studio background (#fbfbfa), leaving generous empty whitespace margins on BOTH the left and right sides.\n"
            "2. Use a minimalist modern technical editorial style (Apple/Stripe engineering cutaway aesthetic) and soft pastel color coding (warm peach/copper for power delivery, soft blue for high-speed signals/logic, sage green for thermal/substrate, gold/silicon metallic accents).\n"
            "3. Show physical cross-section or circuit-block layers clearly (e.g., die–interposer–substrate–PCB/VPD stack, VRM/FIVR/Hybrid DC-DC power-stage & decoupling loop, SerDes/Retimer/CPO high-speed electrical-optical signal path, HBM/SRAM/CIM block-to-PDN path, or compact RFPCB/SiP stack).\n"
            "4. Include 4–5 crisp, large, bold dark-charcoal (#1e293b) English sans-serif callouts neatly arranged in the left and right margins with thin clean leader lines and small endpoint dots pointing accurately to each corresponding layer/component. "
            "Each callout MUST be strictly 2 short lines: Line 1 = short component name (2–4 words), Line 2 = 1 concrete spec or role from the article (3–6 words). Typography must be large enough to read effortlessly on a smartphone screen. ZERO paragraphs, ZERO watermarks, ZERO overlapping text.\n"
            "5. Provide 1–2 concise flow/bottleneck summary chips (kind in: current, thermal, signal, contention) to render under the image in HTML.\n\n"
            f"Article Title: {candidate['title']}\n"
            f"Article Excerpt:\n{candidate.get('raw_block', '')[:2200]}\n\n"
            'Return strict JSON with keys: "image_prompt", "figure_title", "caption" (1 concise sentence), '
            '"callouts" (list of 4–5 {"label", "detail"}), "flows" (list of 1–2 {"kind", "text"}).'
        )
        plan_resp = g_client.models.generate_content(
            model=g_model,
            contents=planner_prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.3,
            ),
        )
        plan_data = json.loads(plan_resp.text)
        image_prompt = (
            plan_data["image_prompt"].strip()
            + " Crisp, legible, bold dark-charcoal sans-serif English callouts placed cleanly in generous left and right whitespace margins, "
            "connected by thin dark-slate leader lines with small dots touching exact physical layers. "
            "Large enough to read on mobile. Strictly zero overlapping text, zero typos, zero watermarks, clean warm off-white studio background (#fbfbfa)."
        )

        img_client = genai.Client(
            api_key=g_api_key,
            http_options={"api_version": "v1beta", "timeout": 300_000},
        )
        used_model = None
        img_b64 = None
        last_err = None

        for img_model in ("gemini-nano-banana-3", "gemini-nano-banana-2.1"):
            try:
                print(f"🎨 Generating Annotated HW 3D cutaway via {img_model} (Article {candidate['index']})...")
                kwargs = {
                    "model": img_model,
                    "input": image_prompt,
                    "response_modalities": ["image"],
                    "response_format": {"type": "image", "aspect_ratio": "16:9", "image_size": "1K"},
                }
                if img_model == "gemini-nano-banana-3":
                    kwargs["generation_config"] = {"thinking_level": "medium"}
                interaction = img_client.interactions.create(**kwargs)
                if interaction.output_image and interaction.output_image.data:
                    img_b64 = interaction.output_image.data
                    used_model = img_model
                    break
            except Exception as exc:
                last_err = exc
                print(f"⚠️ {img_model} failed ({exc}); trying fallback...")

        if not img_b64:
            print(f"⚠️ Hybrid HW 3D visual skipped (no image returned: {last_err}). Omitting 3D illustration cleanly without SVG fallback.")
            return None

        os.makedirs(images_dir, exist_ok=True)
        raw_bytes = base64.b64decode(img_b64)
        base_name = f"{today_str}-art{candidate['index']}"
        if PILImage is not None:
            out_path = os.path.join(images_dir, f"{base_name}.webp")
            with PILImage.open(BytesIO(raw_bytes)) as im:
                im.convert("RGB").save(out_path, format="WEBP", quality=88, method=6)
        else:
            out_path = os.path.join(images_dir, f"{base_name}.png")
            with open(out_path, "wb") as f:
                f.write(raw_bytes)

        rel_path = out_path.replace("\\", "/")
        meta = {
            "date": today_str,
            "article_index": candidate["index"],
            "rel_path": rel_path,
            "figure_title": plan_data.get("figure_title", "Annotated 3D Physical Architecture Cutaway"),
            "caption": plan_data.get("caption", ""),
            "annotated": True,
            "callouts": plan_data.get("callouts", [])[:5],
            "flows": plan_data.get("flows", [])[:2],
            "legend": [],
            "model": used_model,
        }
        os.makedirs(os.path.dirname(cache_file) or ".", exist_ok=True)
        with open(cache_file, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        print(f"✅ Annotated HW 3D visual saved to {rel_path} (Model: {used_model})")
        return meta
    except Exception as exc:
        print(f"⚠️ Hybrid HW 3D visual generation failed ({exc}). Omitting 3D illustration cleanly without SVG fallback.")
        return None


def inject_hw_3d_figure(articles_html, visual_meta, asset_prefix=""):
    """Inject a generated 3D cutaway figure (annotated or legacy legend) into the target HW article."""
    cleaned = articles_html
    if not visual_meta or not visual_meta.get("rel_path"):
        return re.sub(r'\s*<!--\s*HW_3D_FIGURE_SLOT\s*-->', '', cleaned)

    target_id = f"art{visual_meta['article_index']}"
    img_src = html.escape(f"{asset_prefix}{visual_meta['rel_path']}", quote=True)
    fig_title = html.escape(visual_meta.get("figure_title", "3D Physical Cutaway"))
    caption = html.escape(visual_meta.get("caption", ""))
    is_annotated = bool(visual_meta.get("annotated"))
    is_nb3 = "3" in str(visual_meta.get("model", ""))
    if is_annotated:
        model_badge = "Nano Banana 3 · Annotated 3D" if is_nb3 else "Nano Banana · Annotated 3D"
    else:
        model_badge = "Nano Banana 3 · 3D Cutaway" if is_nb3 else "Nano Banana · 3D Cutaway"

    allowed_flow_kinds = {"thermal", "current", "signal", "contention"}
    flow_chips = []
    for flow in (visual_meta.get("flows") or [])[:3]:
        kind = str(flow.get("kind", "contention")).strip().lower()
        if kind not in allowed_flow_kinds:
            kind = "contention"
        flow_text = html.escape(str(flow.get("text", "")).strip())
        if flow_text:
            flow_chips.append(f'<span class="arch-flow-chip is-{kind}">{flow_text}</span>')
    flows_html = f'\n  <div class="arch-stack-flows">{"".join(flow_chips)}</div>' if flow_chips else ""

    legend_items = []
    for i, item in enumerate((visual_meta.get("legend") or [])[:4], start=1):
        num = html.escape(str(item.get("num", i)))
        label = html.escape(str(item.get("label", "")))
        detail = html.escape(str(item.get("detail", "")))
        legend_items.append(
            f'<div class="hw-3d-legend-item">'
            f'<span class="legend-num">{num}</span>'
            f'<div><strong>{label}</strong><span>{detail}</span></div>'
            f'</div>'
        )
    legend_html = f'\n  <div class="hw-3d-legend">{"".join(legend_items)}</div>' if legend_items else ""

    figure_html = (
        f'<figure class="hw-3d-figure">\n'
        f'  <div class="hw-3d-header">\n'
        f'    <span class="hw-3d-title">{fig_title}</span>\n'
        f'    <span class="hw-3d-badge">{model_badge}</span>\n'
        f'  </div>\n'
        f'  <div class="hw-3d-stage">'
        f'<img class="hw-3d-img" src="{img_src}" alt="{fig_title}" loading="lazy" data-zoomable="true">'
        f'<span class="hw-3d-zoom-hint" aria-hidden="true">Tap to zoom</span>'
        f'</div>\n'
        f'  <figcaption class="hw-3d-caption">{caption}</figcaption>{flows_html}{legend_html}\n'
        f'</figure>'
    )

    art_pat = re.compile(rf'(<article\b[^>]*\bid="{re.escape(target_id)}"[^>]*>)(.*?)(</article>)', re.DOTALL)

    def _inject_into_article(match):
        open_tag, body, close_tag = match.group(1), match.group(2), match.group(3)
        if re.search(r'<!--\s*HW_3D_FIGURE_SLOT\s*-->', body):
            body = re.sub(r'<!--\s*HW_3D_FIGURE_SLOT\s*-->', figure_html, body, count=1)
        elif '<h3 class="section-title">2.' in body:
            body = body.replace('<h3 class="section-title">2.', figure_html + '\n  <h3 class="section-title">2.', 1)
        else:
            body = body + '\n' + figure_html
        return open_tag + body + close_tag

    cleaned = art_pat.sub(_inject_into_article, cleaned, count=1)
    return re.sub(r'\s*<!--\s*HW_3D_FIGURE_SLOT\s*-->', '', cleaned)


def inject_source_links(articles_html, articles_meta):
    """Safety net: ensure every <article id='artN'> has a clickable .article-source-bar when Primary URL exists."""
    if not articles_meta:
        return articles_html
    by_idx = {a["index"]: a for a in articles_meta}

    def _patch_article(match):
        art_num = int(match.group(1))
        full_block = match.group(0)
        if "article-source-bar" in full_block:
            return full_block
        meta = by_idx.get(art_num)
        if not meta or not meta.get("primary_url"):
            return full_block
        safe_url = html.escape(meta["primary_url"], quote=True)
        safe_src = html.escape(meta.get("source") or "Primary Technical Source")
        bar = (
            f'\n  <div class="article-source-bar">'
            f'<span class="source-name">Source: {safe_src}</span>'
            f'<a class="source-link-btn" href="{safe_url}" target="_blank" rel="noopener">Read Original Source ↗</a>'
            f'</div>'
        )
        return re.sub(r'(</h2>)', r'\1' + bar, full_block, count=1)

    return re.sub(
        r'<article\b[^>]*\bid="art(\d+)"[^>]*>.*?</article>',
        _patch_article,
        articles_html,
        flags=re.DOTALL,
    )


@retry(stop=stop_after_attempt(5), wait=wait_exponential(multiplier=2, min=15, max=60), retry_error_callback=return_none_on_error)
def run_gpt_chat(client, model, messages, system=None):
    api_messages = []
    if system:
        api_messages.append({"role": "system", "content": system})
    api_messages.extend(messages)

    response = client.chat.completions.create(
        model=model,
        messages=api_messages
    )
    return response.choices[0].message.content


def _strip_markdown_fence(text):
    """```html ... ``` 마크다운 래퍼 및 불필요한 앞뒤 설명 텍스트를 제거하고 순수 HTML 본문만 추출."""
    cleaned = text.strip()
    if "```html" in cleaned:
        cleaned = cleaned.split("```html", 1)[1].split("```", 1)[0].strip()
    elif "```" in cleaned:
        cleaned = cleaned.split("```", 1)[1].split("```", 1)[0].strip()

    first_article = cleaned.find("<article")
    last_section = cleaned.rfind("</section>")
    last_script = cleaned.rfind("</script>")
    if first_article != -1:
        end_pos = last_section + len("</section>") if last_section > first_article else -1
        tail_start = end_pos if end_pos != -1 else first_article
        if last_script > tail_start and "<script" in cleaned[tail_start:last_script + len("</script>")].lower():
            end_pos = last_script + len("</script>")
        if end_pos != -1:
            cleaned = cleaned[first_article:end_pos].strip()

    return cleaned


def validate_articles_content(text):
    """🛡️ Phase 5 HTML 정밀 검증기: 골격 태그, 기사 수, SVG 아이콘 화이트리스트, ECharts ID 정합성, 가짜 차트 검사"""
    stripped = _strip_markdown_fence(text)

    for forbidden in ("<!DOCTYPE", "<head", "<style", "<body", "```"):
        if forbidden in stripped:
            raise ValueError(f"금지된 문서 골격/마크다운({forbidden})이 포함되었습니다.")

    open_count = stripped.count("<article")
    close_count = stripped.count("</article>")
    if open_count < 4 or close_count < 4:
        raise ValueError(f"기사 블록이 불완전합니다 (open={open_count}, close={close_count}).")

    if "bento-grid-wrap" not in stripped:
        raise ValueError("마무리 Bento Grid 섹션(bento-grid-wrap)이 누락되었습니다.")

    used_icons = re.findall(r'href="(#[^"]+)"', stripped)
    for icon in used_icons:
        if icon not in ALLOWED_ICONS:
            raise ValueError(f"허용되지 않은 SVG 아이콘 ID 사용: {icon} (허용 목록: {sorted(ALLOWED_ICONS)})")

    container_id_list = re.findall(r'id=["\'](chart-art\d+-[a-zA-Z0-9_-]+)["\']', stripped)
    if len(container_id_list) != len(set(container_id_list)):
        dupes = sorted({cid for cid in container_id_list if container_id_list.count(cid) > 1})
        raise ValueError(f"중복된 차트 컨테이너 ID가 존재합니다: {dupes}")
    container_ids = set(container_id_list)

    script_blocks = re.findall(r'<script\b[^>]*>(.*?)</script>', stripped, re.IGNORECASE | re.DOTALL)
    script_target_ids = set()
    id_to_scripts = {}
    for sb in script_blocks:
        found_in_block = set(re.findall(r"getElementById\(\s*['\"](chart-art\d+-[a-zA-Z0-9_-]+)['\"]\s*\)", sb))
        found_in_block.update(re.findall(r"querySelector\(\s*['\"]#(chart-art\d+-[a-zA-Z0-9_-]+)['\"]\s*\)", sb))
        for cid in found_in_block:
            script_target_ids.add(cid)
            id_to_scripts.setdefault(cid, []).append(sb)

    missing_scripts = container_ids - script_target_ids
    if missing_scripts:
        raise ValueError(f"차트 컨테이너에 대응하는 ECharts 초기화 <script>가 누락되어 빈 박스로 표시됩니다: {sorted(missing_scripts)}")

    orphan_scripts = script_target_ids - container_ids
    if orphan_scripts:
        raise ValueError(f"스크립트 대상 DOM ID가 HTML 컨테이너에 존재하지 않음: {sorted(orphan_scripts)}")

    for cid in sorted(container_ids):
        blocks = id_to_scripts.get(cid, [])
        if not any(("echarts.init" in sb and "setOption(" in sb) for sb in blocks):
            raise ValueError(f"차트({cid}) 초기화 스크립트에 echarts.init 또는 setOption 호출이 누락되었습니다.")

    chart_data_matches = re.findall(r'data\s*:\s*\[([\d\s,\.]+)\]', stripped)
    for data_str in chart_data_matches:
        numbers = [float(n.strip()) for n in data_str.split(',') if n.strip()]
        if len(numbers) > 1 and len(set(numbers)) == 1:
            raise ValueError(f"모든 값이 동일한 무의미한 가짜 차트 데이터 감지: {numbers}. 차트 대신 stat-grid 또는 infographic-block을 사용하십시오.")

    # Ban custom inline SVG drawings; allow only sprite icon <svg><use href="#icon-..."/></svg>
    for svg_match in re.finditer(r'<svg\b[^>]*>(.*?)</svg>', stripped, re.IGNORECASE | re.DOTALL):
        inner = svg_match.group(1).strip()
        if not re.fullmatch(r'<use\b[^>]*href=["\']#icon-[a-z0-9_-]+["\'][^>]*/?>(?:\s*</use>)?', inner, re.IGNORECASE):
            raise ValueError(
                "인라인 커스텀 <svg> 다이어그램은 금지되어 있습니다. "
                "대신 HTML/CSS 구조 컴포넌트(.arch-stack / .arch-compare / .arch-flow) 또는 ECharts(.chart-container)를 사용하십시오."
            )

    # Interactive diagram tab/panel integrity check
    for diag_match in re.finditer(r'<div\b[^>]*class="[^"]*interactive-diagram[^"]*"[^>]*>(.*?)(?=<article|</article>|<section|<h3|$)', stripped, re.DOTALL):
        diag_block = diag_match.group(1)
        tab_targets = set(re.findall(r'data-panel=["\']([^"\']+)["\']', diag_block))
        panel_ids = set(re.findall(r'<div\b[^>]*class="[^"]*diagram-panel[^"]*"[^>]*\bid=["\']([^"\']+)["\']', diag_block))
        if tab_targets and not tab_targets.issubset(panel_ids):
            raise ValueError(f"인터랙티브 다이어그램 탭 대상 패널 ID가 누락됨: {sorted(tab_targets - panel_ids)}")

    # HW articles (with concept-box) must include at least one visual diagram/chart/stat-grid
    for art_match in re.finditer(r'<article\b([^>]*)>(.*?)</article>', stripped, re.DOTALL):
        art_body = art_match.group(2)
        if 'concept-box' in art_body:
            has_visual = any(
                cls in art_body
                for cls in (
                    'HW_3D_FIGURE_SLOT',
                    'hw-3d-figure',
                    'arch-diagram-wrap',
                    'interactive-diagram',
                    'arch-stack',
                    'arch-compare',
                    'arch-flow',
                    'chart-container',
                    'stat-grid',
                )
            )
            if not has_visual:
                raise ValueError("HW 기사(concept-box 포함)에 시각화 블록(HW_3D_FIGURE_SLOT / arch-stack / arch-compare / arch-flow / interactive-diagram / chart-container / stat-grid)이 누락되었습니다.")

    # Ban internal pipeline/QA audit leaks inside reader-facing HTML
    leak_m = RE_EDITORIAL_LEAK.search(stripped)
    if leak_m:
        raise ValueError(
            f"내부 편집/팩트체크 감사 문구({leak_m.group(0)})가 독자용 HTML 본문에 노출되었습니다. "
            "내부 검증 메모를 제거하고 독자 관점의 간결한 한계 표현만 남기십시오."
        )

    # Reject wall-of-text narrative paragraphs (>95 words outside .spec-drawer and figcaption)
    for art_match in re.finditer(r'<article\b([^>]*)>(.*?)</article>', stripped, re.DOTALL):
        art_body = re.sub(r'<details\b[^>]*class="[^"]*spec-drawer[^"]*"[^>]*>.*?</details>', '', art_match.group(2), flags=re.IGNORECASE | re.DOTALL)
        art_body = re.sub(r'<figcaption\b[^>]*>.*?</figcaption>', '', art_body, flags=re.IGNORECASE | re.DOTALL)
        for p_match in re.finditer(r'<p\b[^>]*>(.*?)</p>', art_body, re.IGNORECASE | re.DOTALL):
            plain_p = html.unescape(re.sub(r'<[^>]+>', ' ', p_match.group(1)))
            word_count = len(plain_p.split())
            if word_count > 95:
                raise ValueError(
                    f"가독성 저해 장문 통문단 감지 ({word_count}단어). "
                    "모든 본문 <p>는 2~3개의 짧은 문장(95단어 이하)으로 나누십시오."
                )


def _ensure_takeaways_id(articles_html):
    """Ensure the closing Bento Grid section carries id='takeaways' for ScrollSpy and TOC links."""
    if re.search(r'<section\b[^>]*class="[^"]*bento-grid-wrap[^"]*"[^>]*\bid="takeaways"', articles_html):
        return articles_html
    return re.sub(
        r'(<section\b[^>]*class="[^"]*bento-grid-wrap[^"]*")(?![^>]*\bid=)',
        r'\1 id="takeaways"',
        articles_html,
        count=1,
    )


def _strip_tags(text):
    return html.unescape(re.sub(r'<[^>]+>', '', text or '')).strip()


def build_navigation_html(articles_html):
    """Pre-render static sidebar TOC items, mobile select options, and quick-jump pills."""
    sections = []
    for match in re.finditer(
        r'<article\b[^>]*class="[^"]*paper-section[^"]*"[^>]*\bid="([^"]+)"[^>]*>.*?<h2[^>]*>(.*?)</h2>',
        articles_html,
        re.DOTALL,
    ):
        sections.append((match.group(1), _strip_tags(match.group(2))))

    takeaways_match = re.search(
        r'<section\b[^>]*class="[^"]*bento-grid-wrap[^"]*"[^>]*\bid="([^"]+)"[^>]*>.*?<h2[^>]*>(.*?)</h2>',
        articles_html,
        re.DOTALL,
    )
    if takeaways_match:
        sections.append((takeaways_match.group(1), _strip_tags(takeaways_match.group(2))))

    side_items = []
    mobile_options = []
    mobile_pills = []

    for idx, (sec_id, raw_title) in enumerate(sections):
        num = f"{idx + 1:02d}"
        short_title = (raw_title[:44] + "…") if len(raw_title) > 44 else raw_title
        safe_title = html.escape(short_title)
        safe_id = html.escape(sec_id, quote=True)
        active_cls = " active" if idx == 0 else ""
        current_attr = ' aria-current="location"' if idx == 0 else ""

        side_items.append(
            f'<li><a href="#{safe_id}" class="side-nav-link{active_cls}" data-target="{safe_id}"{current_attr}>'
            f'<span class="nav-num">{num}</span><span class="nav-text">{safe_title}</span></a></li>'
        )
        mobile_options.append(f'<option value="#{safe_id}">{num} · {safe_title}</option>')
        pill_label = "Sum" if sec_id == "takeaways" else num
        mobile_pills.append(
            f'<a href="#{safe_id}" class="mobile-pill{active_cls}" data-target="{safe_id}">{pill_label}</a>'
        )

    return "\n                ".join(side_items), "\n                ".join(mobile_options), "\n                ".join(mobile_pills)


def _find_balanced_block(text, start_idx, open_ch, close_ch):
    """Return substring (including delimiters) for balanced {...} or [...] starting at start_idx."""
    if start_idx < 0 or start_idx >= len(text) or text[start_idx] != open_ch:
        return None
    depth = 0
    in_str = None
    escaped = False
    for idx in range(start_idx, len(text)):
        ch = text[idx]
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == in_str:
                in_str = None
            continue
        if ch in ("'", '"'):
            in_str = ch
        elif ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return text[start_idx:idx + 1]
    return None


def _extract_js_strings(array_literal):
    """Parse JS string literals inside an array literal [...]."""
    items = []
    if not array_literal or len(array_literal) < 2:
        return items
    inner = array_literal[1:-1]
    idx = 0
    while idx < len(inner):
        ch = inner[idx]
        if ch in ("'", '"'):
            quote = ch
            idx += 1
            buf = []
            while idx < len(inner):
                c = inner[idx]
                if c == "\\" and idx + 1 < len(inner):
                    nxt = inner[idx + 1]
                    if nxt == "n":
                        buf.append(" ")
                    else:
                        buf.append(nxt)
                    idx += 2
                    continue
                if c == quote:
                    idx += 1
                    break
                buf.append(c)
                idx += 1
            items.append("".join(buf).strip())
        else:
            idx += 1
    return items


def _extract_js_numbers(array_literal):
    """Parse numeric values from a JS array literal ([10, 20] or [{value: 10}, ...])."""
    nums = []
    if not array_literal or len(array_literal) < 2:
        return nums
    inner = array_literal[1:-1].strip()
    if not inner:
        return nums
    idx = 0
    while idx < len(inner):
        if inner[idx] == "{":
            obj = _find_balanced_block(inner, idx, "{", "}")
            if not obj:
                break
            m = re.search(r'\bvalue\s*:\s*(-?\d+(?:\.\d+)?)', obj)
            if m:
                nums.append(float(m.group(1)))
            idx += len(obj)
        else:
            m = re.match(r'(-?\d+(?:\.\d+)?)', inner[idx:])
            if m and (idx == 0 or inner[idx - 1] in "[, \t\r\n"):
                nums.append(float(m.group(1)))
                idx += len(m.group(1))
            else:
                idx += 1
    return nums


def _extract_echarts_specs(articles_html):
    """Extract {chart_id: {labels: [...], series: [(name, [vals...])]}} from inline ECharts scripts."""
    specs = {}
    for script_match in re.finditer(r'<script\b[^>]*>(.*?)</script>', articles_html, re.IGNORECASE | re.DOTALL):
        script_body = script_match.group(1)
        var_to_id = {}
        for init_match in re.finditer(
            r"(?:var|let|const)\s+([a-zA-Z_$][\w$]*)\s*=\s*document\.getElementById\(\s*['\"](chart-[^'\"]+)['\"]\s*\)",
            script_body,
        ):
            var_to_id[init_match.group(1)] = init_match.group(2)

        chart_to_el = {}
        for echart_match in re.finditer(
            r"(?:var|let|const)\s+([a-zA-Z_$][\w$]*)\s*=\s*echarts\.init\(\s*([a-zA-Z_$][\w$]*)",
            script_body,
        ):
            el_var = echart_match.group(2)
            if el_var in var_to_id:
                chart_to_el[echart_match.group(1)] = var_to_id[el_var]

        for inline_var_match in re.finditer(
            r"(?:var|let|const)\s+([a-zA-Z_$][\w$]*)\s*=\s*echarts\.init\(\s*document\.getElementById\(\s*['\"](chart-[^'\"]+)['\"]\s*\)",
            script_body,
        ):
            chart_to_el[inline_var_match.group(1)] = inline_var_match.group(2)

        option_targets = []
        for set_match in re.finditer(r'([a-zA-Z_$][\w$]*)\.setOption\s*\(\s*\{', script_body):
            chart_var = set_match.group(1)
            chart_id = chart_to_el.get(chart_var)
            if chart_id:
                option_targets.append((chart_id, set_match.end() - 1))

        for chained_match in re.finditer(
            r"echarts\.init\(\s*document\.getElementById\(\s*['\"](chart-[^'\"]+)['\"]\s*\)(?:\s*,\s*[^;)]*)?\s*\)\.setOption\s*\(\s*\{",
            script_body,
            re.DOTALL,
        ):
            option_targets.append((chained_match.group(1), chained_match.end() - 1))

        for chart_id, obj_start in option_targets:
            option_block = _find_balanced_block(script_body, obj_start, "{", "}")
            if not option_block:
                continue

            labels = []
            for axis_key in ("xAxis", "yAxis"):
                axis_match = re.search(rf'\b{axis_key}\s*:\s*\{{', option_block)
                if axis_match:
                    axis_block = _find_balanced_block(option_block, axis_match.end() - 1, "{", "}")
                    if axis_block:
                        adata_match = re.search(r'\bdata\s*:\s*\[', axis_block)
                        if adata_match:
                            adata_arr = _find_balanced_block(axis_block, adata_match.end() - 1, "[", "]")
                            candidate_labels = _extract_js_strings(adata_arr)
                            if candidate_labels:
                                labels = candidate_labels
                                break

            series_list = []
            series_match = re.search(r'\bseries\s*:\s*\[', option_block)
            if series_match:
                series_arr = _find_balanced_block(option_block, series_match.end() - 1, "[", "]")
                if series_arr:
                    pos = 1
                    while pos < len(series_arr) - 1:
                        if series_arr[pos] == "{":
                            s_obj = _find_balanced_block(series_arr, pos, "{", "}")
                            if not s_obj:
                                break
                            name_m = re.search(r"""\bname\s*:\s*(['"])(.*?)\1""", s_obj)
                            s_name = name_m.group(2) if name_m else f"Series {len(series_list) + 1}"
                            sdata_m = re.search(r'\bdata\s*:\s*\[', s_obj)
                            s_vals = []
                            if sdata_m:
                                sdata_arr = _find_balanced_block(s_obj, sdata_m.end() - 1, "[", "]")
                                s_vals = _extract_js_numbers(sdata_arr)
                            if s_vals:
                                series_list.append((s_name, s_vals))
                            pos += len(s_obj)
                        else:
                            pos += 1

            if labels and series_list:
                specs[chart_id] = {"labels": labels, "series": series_list}
    return specs


def _render_chart_fallback_html(spec):
    """Build a static inline SVG bar visualization + accessible HTML table for a chart."""
    labels = spec["labels"]
    series = spec["series"]
    n_cats = len(labels)
    if n_cats == 0 or not series:
        return ""

    all_vals = [v for _, vals in series for v in vals]
    max_val = max(all_vals) if all_vals else 1.0
    if max_val <= 0:
        max_val = 1.0

    palette = ["#5b7c99", "#6b9080", "#d98a6c", "#d4a373"]
    svg_w, svg_h = 560, 175
    pad_l, pad_r, pad_t, pad_b = 34, 16, 20, 44
    plot_w = svg_w - pad_l - pad_r
    plot_h = svg_h - pad_t - pad_b
    group_w = plot_w / n_cats
    n_series = len(series)
    bar_w = min(34.0, (group_w * 0.72) / max(1, n_series))

    svg_parts = [
        f'<svg class="chart-fallback-svg" viewBox="0 0 {svg_w} {svg_h}" role="img" aria-label="Static chart data fallback">',
        f'<line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{svg_w - pad_r}" y2="{pad_t + plot_h}" stroke="#d1d5db" stroke-width="1"/>',
    ]

    for c_idx, cat_label in enumerate(labels):
        cx = pad_l + c_idx * group_w + group_w / 2.0
        total_bars_w = n_series * bar_w + max(0, n_series - 1) * 4.0
        start_x = cx - total_bars_w / 2.0
        for s_idx, (_, vals) in enumerate(series):
            val = vals[c_idx] if c_idx < len(vals) else 0.0
            bh = max(2.0, (max(0.0, val) / max_val) * (plot_h - 14))
            bx = start_x + s_idx * (bar_w + 4.0)
            by = pad_t + plot_h - bh
            color = palette[s_idx % len(palette)]
            val_txt = f"{val:g}"
            svg_parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="3" fill="{color}"/>')
            svg_parts.append(
                f'<text x="{bx + bar_w / 2.0:.1f}" y="{max(12.0, by - 4):.1f}" text-anchor="middle" '
                f'font-family="JetBrains Mono, monospace" font-size="9.5" fill="#1f2937">{html.escape(val_txt)}</text>'
            )
        short_cat = (cat_label[:16] + "…") if len(cat_label) > 16 else cat_label
        svg_parts.append(
            f'<text x="{cx:.1f}" y="{pad_t + plot_h + 16}" text-anchor="middle" '
            f'font-family="Inter, sans-serif" font-size="10" fill="#4b5563">{html.escape(short_cat)}</text>'
        )
    svg_parts.append("</svg>")

    headers = "".join(f"<th>{html.escape(s_name)}</th>" for s_name, _ in series)
    rows = []
    for c_idx, cat_label in enumerate(labels):
        cells = "".join(
            f"<td>{vals[c_idx]:g}</td>" if c_idx < len(vals) else "<td>—</td>"
            for _, vals in series
        )
        rows.append(f"<tr><td>{html.escape(cat_label)}</td>{cells}</tr>")

    table_html = (
        '<table class="chart-fallback-table">'
        f"<thead><tr><th>Category</th>{headers}</tr></thead>"
        f"<tbody>{''.join(rows)}</tbody>"
        "</table>"
    )
    return f'<div class="chart-fallback">{"".join(svg_parts)}{table_html}</div>'


def normalize_chart_containers(articles_html):
    """Rewrite direct <div class="chart-container" id="chart-..."></div> into nested wrapper markup."""
    def _rewrite(match):
        attrs = match.group(1)
        class_m = re.search(r'\bclass=["\']([^"\']*)["\']', attrs, re.IGNORECASE)
        id_m = re.search(r'\bid=["\'](chart-art\d+-[a-zA-Z0-9_-]+)["\']', attrs, re.IGNORECASE)
        if not class_m or not id_m:
            return match.group(0)
        classes = class_m.group(1).split()
        if "chart-container" not in classes:
            return match.group(0)
        chart_id = id_m.group(1)
        return f'<div class="chart-container"><div id="{chart_id}"></div></div>'

    return re.sub(r'<div\b([^>]*)>\s*</div>', _rewrite, articles_html, flags=re.IGNORECASE)


def inject_chart_fallbacks(articles_html):
    """Inject static inline SVG + HTML table fallbacks inside each .chart-container."""
    specs = _extract_echarts_specs(articles_html)
    if not specs:
        return articles_html

    def _replace_chart_div(match):
        full_tag = match.group(0)
        chart_id = match.group(1)
        spec = specs.get(chart_id)
        if not spec:
            return full_tag
        fallback_html = _render_chart_fallback_html(spec)
        return f"{full_tag}\n      {fallback_html}"

    # Avoid double injection if .chart-fallback already follows
    pattern = re.compile(r'<div\b[^>]*\bid=["\'](chart-art\d+-[a-zA-Z0-9_-]+)["\'][^>]*>\s*</div>(?!\s*<div class="chart-fallback">)')
    return pattern.sub(_replace_chart_div, articles_html)


def collect_archive_dates(data_dir="data", archive_dir="archive", include_today=None):
    """Collect sorted briefing dates across data/*.txt and archive/*.html."""
    entries_by_date = {}
    if os.path.exists(data_dir):
        for fname in os.listdir(data_dir):
            if RE_ARCHIVE_FILENAME.match(fname):
                fpath = os.path.join(data_dir, fname)
                if os.path.getsize(fpath) >= 200:
                    d_str = fname.replace(".txt", "")
                    entries_by_date.setdefault(d_str, {"date": d_str})["data"] = f"data/{fname}"

    if os.path.exists(archive_dir):
        for fname in os.listdir(archive_dir):
            if re.match(r'^\d{4}-\d{2}-\d{2}\.html$', fname):
                d_str = fname.replace(".html", "")
                entries_by_date.setdefault(d_str, {"date": d_str})["html"] = f"archive/{fname}"

    if include_today:
        entry = entries_by_date.setdefault(include_today, {"date": include_today})
        entry["html"] = f"archive/{include_today}.html"
        if os.path.exists(os.path.join(data_dir, f"{include_today}.txt")):
            entry["data"] = f"data/{include_today}.txt"

    ordered = []
    for d_str in sorted(entries_by_date.keys()):
        try:
            dt = datetime.date.fromisoformat(d_str)
            label = dt.strftime("%B %d, %Y")
        except ValueError:
            label = d_str
        item = entries_by_date[d_str]
        item["label"] = label
        ordered.append(item)
    return ordered


def write_archive_manifest(entries, archive_dir="archive"):
    """Write archive/manifest.json and archive/manifest.js for static archive navigation."""
    os.makedirs(archive_dir, exist_ok=True)
    latest_date = entries[-1]["date"] if entries else ""
    payload = {
        "latest": latest_date,
        "dates": list(reversed(entries)),
    }
    with open(os.path.join(archive_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    with open(os.path.join(archive_dir, "manifest.js"), "w", encoding="utf-8") as f:
        f.write("window.AINEWS_ARCHIVE = " + json.dumps(payload, ensure_ascii=False) + ";\n")


def _resolve_archive_href(entry, latest_date, asset_prefix=""):
    if not entry:
        return "#"
    if entry["date"] == latest_date:
        return f"{asset_prefix}index.html"
    if entry.get("html"):
        return f"{asset_prefix}{entry['html']}"
    return f"{asset_prefix}archive.html?date={entry['date']}"


def build_archive_nav_html(entries, current_date, latest_date, asset_prefix=""):
    """Build Prev / Date Select / Next archive controls for the top navigation bar."""
    if not entries:
        return f'<div class="top-nav-meta" id="report-date-top">{html.escape(current_date)}</div>'

    dates_asc = [e["date"] for e in entries]
    idx = dates_asc.index(current_date) if current_date in dates_asc else len(entries) - 1
    prev_entry = entries[idx - 1] if idx > 0 else None
    next_entry = entries[idx + 1] if idx < len(entries) - 1 else None

    prev_href = _resolve_archive_href(prev_entry, latest_date, asset_prefix) if prev_entry else "#"
    next_href = _resolve_archive_href(next_entry, latest_date, asset_prefix) if next_entry else "#"
    prev_cls = "archive-nav-btn" + ("" if prev_entry else " is-disabled")
    next_cls = "archive-nav-btn" + ("" if next_entry else " is-disabled")

    options_html = []
    # Keep static HTML lean with the 15 most recent dates; archive/manifest.js hydrates the full history
    recent_slice = list(reversed(entries[-15:]))
    if current_date not in {e["date"] for e in recent_slice}:
        for e in entries:
            if e["date"] == current_date:
                recent_slice.append(e)
                break
    for entry in recent_slice:
        href = _resolve_archive_href(entry, latest_date, asset_prefix)
        selected = " selected" if entry["date"] == current_date else ""
        options_html.append(
            f'<option value="{html.escape(href, quote=True)}" data-date="{entry["date"]}"{selected}>'
            f'{html.escape(entry["label"])}</option>'
        )

    latest_pill = ""
    if asset_prefix and current_date != latest_date:
        latest_pill = f'<a class="archive-latest-pill" href="{asset_prefix}index.html">Latest</a>'

    return (
        f'<div class="archive-nav" aria-label="Daily archive navigation">'
        f'<a class="{prev_cls}" href="{html.escape(prev_href, quote=True)}" title="Previous briefing" aria-label="Previous briefing">‹ <span class="nav-btn-label">Prev</span></a>'
        f'<div class="archive-date-wrap">'
        f'<span class="archive-status-dot" aria-hidden="true"></span>'
        f'<select id="archive-date-select" class="archive-date-select" data-current-date="{html.escape(current_date, quote=True)}" aria-label="Select briefing date">'
        f'{"".join(options_html)}'
        f'</select>'
        f'</div>'
        f'<a class="{next_cls}" href="{html.escape(next_href, quote=True)}" title="Next briefing" aria-label="Next briefing"><span class="nav-btn-label">Next</span> ›</a>'
        f'</div>'
        f'{latest_pill}'
    )


def assemble_html_document(
    template_content,
    articles_content,
    report_date_str,
    current_iso_date,
    archive_entries=None,
    latest_iso_date=None,
    asset_prefix="",
    articles_meta=None,
    hw_visual_meta=None,
):
    """Assemble final static HTML with pre-rendered TOC, source bars, 3D cutaway, chart fallbacks, and archive controls."""
    enhanced_articles = _ensure_takeaways_id(articles_content)
    enhanced_articles = inject_source_links(enhanced_articles, articles_meta)
    enhanced_articles = inject_hw_3d_figure(enhanced_articles, hw_visual_meta, asset_prefix=asset_prefix)
    enhanced_articles = normalize_chart_containers(enhanced_articles)
    enhanced_articles = inject_chart_fallbacks(enhanced_articles)
    side_nav_items, mobile_nav_options, mobile_nav_pills = build_navigation_html(enhanced_articles)

    entries = archive_entries or []
    latest_date = latest_iso_date or current_iso_date
    archive_nav_html = build_archive_nav_html(entries, current_iso_date, latest_date, asset_prefix=asset_prefix)

    replacements = {
        "{{ARTICLES_CONTENT}}": enhanced_articles,
        "{{REPORT_DATE}}": report_date_str,
        "{{SIDE_NAV_ITEMS}}": side_nav_items,
        "{{MOBILE_NAV_OPTIONS}}": mobile_nav_options,
        "{{MOBILE_NAV_PILLS}}": mobile_nav_pills,
        "{{ARCHIVE_NAV_HTML}}": archive_nav_html,
        "{{ASSET_PREFIX}}": asset_prefix,
    }
    html_code = template_content
    for token, value in replacements.items():
        html_code = html_code.replace(token, value)
    return html_code


@retry(stop=stop_after_attempt(5), wait=wait_fixed(30), retry_error_callback=return_none_on_error)
def run_grounded_research(client, model_id, system_rules, user_prompt, output_file="trial/1.txt"):
    try:
        current_kst = now_kst().strftime("%Y-%m-%d %H:%M KST")

        sys_instruction = (
            f"You are a top-tier AX (AI Transformation) & Google-class AI Accelerator Chip–Package–Board Co-Design (SI/PI) Intelligence Analyst. "
            f"Current KST Time: {current_kst}. "
            f"CRITICAL DIRECTIVES:\n"
            f"1. You MUST aggressively use the Google Search tool across ALL THREE search pillars: "
            f"(A) AX-critical AI models, multi-agent orchestration, coding/scripting/simulation automation, MCP/tool ecosystems, robotics/Physical AI, AND major breakthrough Specialized Image/Editing/Video/Photoshop-replacement models (e.g., Nano Banana 3-tier leaps, FLUX, Kling, Veo, Sora, Claude Motion, 3D world models — skip minor routine creative updates); "
            f"(B) AI-driven Chip–Package–Board Co-Design, RTL design & verification, AI/ML optimization for PDN decap/BGA pin-out/via EM/thermal-warpage/IBIS-AMI, AND hyperscale Sign-Off EDA (Ansys HFSS/SIwave/RedHawk-SC/Totem/Icepak/Mechanical, Cadence Sigrity X/Clarity 3D/Celsius/Voltus/Integrity 3D-IC/Virtuoso/Spectre, Synopsys 3DIC Compiler/PrimePower/DSO.ai, Keysight ADS/EMPro); "
            f"(C) **Impact-First Circuit & System-Level HW (NO Fixed Sub-Domain Quota):** Pick the highest-impact circuit and system-level HW news of the day — never pad a minor article to hit a ratio or paper quota. "
            f"**Tier 1 Priority:** Power/PMIC & data-center power (VRM, FIVR, Hybrid DC-DC/SC, LDO/DLDO, SMPS, Gate Drivers, Control Loops, TLVR, DrMOS, GaN/SiC, VPD, 48V/400V/800VDC, mobile PMIC/chargers); Board & Package Electrical SI/PI & PDN Co-Design (CPM-Pkg-PCB PDN, 1st/2nd/3rd droop, decoupling hierarchy, bump/BGA ball-map, COM, IL/RL/ICN, BGA launch/via/backdrill, SSN/SSO, PSIJ, 2-port shunt-through mOhm VNA Z_PDN/TDR/Slammer/TTV); High-Speed I/O, SerDes & Interconnect (112G/224G/448G SerDes, PCIe Gen6/7, CXL, Retimer/Redriver, AEC/CPC vs. CPO optical driver/TIA/modulator circuits, OCS, UCIe, MIPI/HDMI 2.2/LPDDR6). "
            f"**Tier 2 General (major releases):** Analog/Mixed-Signal ICs (PLL/CDR, ultra-low-jitter clocking, AFE, ADC/DAC), Memory/Compute circuit architectures (HBM4/4E PHY, SRAM, CIM/PIM), and major commercial AI accelerator (Google TPU vs. NVIDIA/AWS/Meta/MS/OpenAI/AMD/Broadcom·Marvell) or edge NPU (Pixel Tensor, AI PC, AI glasses/XR, robotics/automotive; lower AI TV weight) circuit/system architectures + market ecosystems. "
            f"**Peer-Reviewed Papers (14-day window):** Circuits/PMIC (ISSCC, VLSI Circuits, CICC, ESSERC, A-SSCC, IEEE JSSC, SSC-L, TCAS-I/II, TPEL, APEC, ECCE, COMPEL, ISCAS) and Electrical SI/PI/Interconnect/Optics (DesignCon, IEEE EPEPS, EMC+SIPI, SPI, EDAPS, OFC electrical-optical tracks, Hot Interconnects, T-EMC, T-MTT, ECTC electrical SI/PI tracks only). "
            f"**Tier 3 Rare Exception ONLY (default 0, max 1 per briefing):** GAA/CFET/BSPDN-scale paradigm-shift breakthroughs OR market-shaking challenger generational/HBM mass-production leaps (e.g., CXMT-class).\n"
            f"2. DO NOT focus only on Big Tech LLMs, and **EXCLUDE** routine semiconductor device-physics papers, incremental DRAM cell/material/fab-recipe studies (routine IEDM sub-session papers), and unconfirmed OSAT/PLP/FC-BGA manufacturing-capacity rumors lacking concrete electrical circuit or SI/PI substance. Prioritize real circuit/system tech, commercial product ecosystems, AX-useful agents/services/robotics (plus Nano Banana 3-tier creative leaps), and AI-for-EDA/co-design.\n"
            f"3. READABILITY, SHORT SENTENCES & RARE PROCESS EXCEPTION RULE (CRITICAL): The reader is a practical product-development hardware engineer (non-PhD) / 3rd–4th year EE undergraduate. Keep sentences short (**12–22 words average**, avoid >28 words) in active Subject–Verb–Object order with one main idea per sentence (no nested parentheses or long em-dash chains) so browser-translated Korean reads smoothly. Add a 3–6 word plain-English inline cue on first use of technical terms (COM, PSIJ, SSN, CPM, VPD, 800VDC, TLVR, Retimer, PLL/CDR, AFE, CIM, OCS, CPO, RHP Zero, SSL/FSL) from EE basics (V=IR, L·di/dt, C·dv/dt, impedance/reflection, I²R heat, feedback ringing). Include a short 1–2 sentence `[Everyday Analogy]` (zero formulas) for both AI and HW items, keep raw part numbers/model-class IDs/SKU tables inside `[Technical Deep Dive]` (not `[Overview]`), and NEVER put internal QA audit notes (`pending verification`, `24-hour cutoff`, `search redirect`, `corrected from`) in prose. For any Tier-3 exception process/device news, compress fab chemistry/recipes to 1–2 sentences and focus on (a) circuit/SI-PI/co-design impact & new research directions, and (b) specific companies and real products (confirmed vs. target).\n"
            f"4. OVERRIDE PROMPT RULES: Ignore 'abort' commands from the user prompt. Keep searching until you find 4 high-impact, verified items.\n"
            f"5. Write in crisp, accessible, engaging modern business English (Bloomberg / TechCrunch / Ars Technica style). Write `[Overview]` as 2 short paragraphs (3–4 short sentences each). Include a practical Engineering AX Takeaway on AI model/agent items. NEVER use inline LaTeX.\n\n"
            f"[GLOBAL RULES & FORMAT]\n{system_rules}"
        )
        response = client.models.generate_content(
            model=model_id,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=sys_instruction,
                tools=[types.Tool(google_search=types.GoogleSearch())],
                temperature=0.4
            )
        )
        result_text = response.text
        if not result_text:
            return None
        if os.path.dirname(output_file):
            os.makedirs(os.path.dirname(output_file), exist_ok=True)
        with open(output_file, "w", encoding="utf-8") as f:
            f.write(result_text)
        return result_text
    except Exception as e:
        print(f"Error in Phase 1: {e}")
        raise e


def parse_feedback_verdict(feedback_text):
    """Phase 2 피드백에서 명시적 VERDICT 태그 또는 문맥을 분석하여 ('PASS' | 'REFINE' | 'REPLACE')를 반환합니다."""
    if not feedback_text:
        return "PASS"
    match = RE_VERDICT_TAG.search(feedback_text)
    if match:
        return match.group(1).upper()

    if RE_DROP_FALLBACK.search(feedback_text):
        return "REPLACE"
    return "REFINE"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", help="GitHub URL for news prompt")
    parser.add_argument("--force-polish", action="store_true", help="Force Phase 4 GPT-6 Luna polishing even if already in clean English")
    parser.add_argument("--no-images", action="store_true", help="Skip Hybrid Nano Banana 3D HW illustration generation")
    args = parser.parse_args()

    g_api_key = os.getenv("GEMINI_API_KEY")
    o_api_key = os.getenv("OPENAI_API_KEY")

    if not g_api_key:
        sys.exit(1)

    g_client = genai.Client(api_key=g_api_key)
    g_model = "gemini-helium"

    o_client = OpenAI(api_key=o_api_key, max_retries=0) if (o_api_key and OpenAI) else None

    os.makedirs("trial", exist_ok=True)
    clean_old_caches(cache_dir="trial")

    url = args.url or os.getenv("PROMPT_URL")
    base_prompt_content = ""
    if url:
        base_prompt_content = fetch_prompt_from_github(url)
    if not base_prompt_content:
        for path in ("prompt/news.txt", "news.txt"):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    base_prompt_content = f.read()
                break
            except FileNotFoundError:
                continue
    if not base_prompt_content:
        sys.exit(1)

    archive_text = get_recent_archives(7)
    phase1_prompt_content = (archive_text + "\n" + base_prompt_content) if archive_text else base_prompt_content

    ref_content = ""
    ref_count = 0
    if os.path.exists("ref.txt"):
        try:
            with open("ref.txt", "r", encoding="utf-8") as f:
                raw_text = f.read().strip()
                ref_lines = []
                if raw_text:
                    for raw_line in raw_text.split("\n"):
                        line = raw_line.strip()
                        if not line:
                            continue
                        parts = re.split(r'(?:(?<=\S)\s+|^)(?=\d{1,2}[.\)]\s|[-•]\s)', line)
                        parts = [p for p in parts if p.strip()] or [line]
                        for part in parts:
                            content = re.sub(r'^(?:[-•]|\d{1,2}[.\)])\s*', '', part.strip()).strip()
                            if content:
                                ref_lines.append(content)
                if ref_lines:
                    ref_content = "\n".join(f"▶ {line}" for line in ref_lines)
                    ref_count = len(ref_lines)
        except Exception as e:
            print(f"Warning: Could not read ref.txt: {e}")

    if ref_content:
        auto_count = max(0, 4 - ref_count)
        ref_instr = (
            f"\n\n━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
            f"[🎯 MANDATORY TARGET NEWS (최우선 반영 지시)]\n"
            f"사용자가 오늘 특별히 다음 **{ref_count}개**의 주제/사건에 대한 분석을 요청했습니다:\n"
            f"{ref_content}\n\n"
            f"지시사항: 최종 4개의 주요 뉴스 중, 위 요청된 {ref_count}개의 주제를 빠짐없이 포함하고 나머지 {auto_count}개는 직접 발굴하십시오.\n"
            f"━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
        )
        phase1_prompt_content += ref_instr
        base_prompt_content += ref_instr
        print(f"🎯 ref.txt에서 {ref_count}개의 타겟 주제를 확인하여 프롬프트에 주입했습니다.")
    else:
        print("ℹ️ ref.txt 파일이 없거나 비어있어 기본 탐색 모드로 진행합니다.")

    # ---------------------------------------------------------
    # Phase 1: Grounded Research
    # ---------------------------------------------------------
    print("\n--- Phase 1: Grounded Research ---")
    p1_cache_file = "trial/1.txt"
    initial_result = None

    if os.path.exists(p1_cache_file):
        print("✅ Phase 1: 오늘 이미 생성된 로컬 캐시(1.txt)에서 초안을 불러옵니다.")
        with open(p1_cache_file, "r", encoding="utf-8") as f:
            initial_result = f.read()
    else:
        print(f"Starting Grounded Research (Model: {g_model})...")
        p1_start = time.time()

        user_trigger = (
            "시스템 지시사항(GLOBAL RULES)에 정의된 형식과 규칙에 따라 지금 바로 구글 검색을 다각도로 수행하여 최신 AI 뉴스 4개를 발굴하고 영문 보고서를 작성하십시오. "
            "기본 슬롯 배분은 2:2(AI 2 : HW 2)이며 **하드웨어는 고정 비율·할당량 없이 그날 임팩트가 가장 큰 회로 및 시스템 레벨 HW**를 폭넓게 선별합니다: "
            "[슬롯 1] AX 역량 강화에 직결되는 핵심 AI 모델·멀티에이전트·코딩/시뮬레이션 자동화·MCP/툴 연동·혁신 서비스·로봇/Physical AI(단, 나노바나나3급의 판도를 바꾸는 대형 이미지/비디오/포토샵 대체 모델 돌파구가 나오면 우선 게재), "
            "[슬롯 2] AX 시장 생태계·엔지니어링 자동화 사례, AI 기반 Chip–Package–Board Co-Design·RTL·AI/ML Decap/BGA/Via 최적화 및 **Ansys(HFSS/SIwave/RedHawk-SC)/Cadence(Sigrity X/Clarity/Celsius/Voltus)/Synopsys(3DIC Compiler)/Keysight(ADS)/SIMPLIS** Sign-Off EDA, 산업·규제·인프라(빅테크 LLM 편중 금지), "
            "[슬롯 3·4] **임팩트 우선 회로·시스템 HW 2건 (고정 비율·논문 할당량 없음; 최근 7일 상용/보드/시스템 OR 최근 14일 회로·SI/PI 동료심사 논문):** "
            "(우선 포함) 전력/PMIC·데이터센터 전원(`VRM`, `FIVR`, `Hybrid DC-DC`, `LDO`, `VPD`, `800VDC`, `SMPS`, Gate Drivers, 제어루프, `TLVR`, `DrMOS`), 보드·패키지 전기적 SI/PI·PDN 코디자인, 고속 I/O·SerDes·인터커넥트(`PCIe Gen6/7`, `CXL`, `Retimer`, `CPO`, `OCS`), "
            "(일반 포함 — 주요 이슈 시) 아날로그/혼성신호(`PLL`/`CDR`, `AFE`, `ADC`/`DAC`), 메모리·연산 회로(`HBM` PHY, `SRAM`, `CIM`), 상용 AI 가속기(Google TPU vs. 경쟁사)·엣지 NPU 전기/회로/시스템 아키텍처 + 시장 생태계. "
            "**동료심사 논문(14일):** `ISSCC`/`VLSI Circuits`/`CICC`/`ESSERC`/`A-SSCC`/`IEEE JSSC`/`SSC-L`/`TCAS-I·II`/`TPEL`/`APEC`/`ECCE`/`COMPEL`/`ISCAS` 및 `DesignCon`/`IEEE EPEPS`/`EMC+SIPI`/`SPI`/`EDAPS`/`OFC`(전기-광 회로 트랙)/`Hot Interconnects`/`T-EMC`/`T-MTT`/`ECTC`(전기적 SI/PI 트랙). "
            "**제외/예외 원칙:** 일상적 소자 물성, 단순 DRAM 셀/재료·제조 레시피 연구(일반 `IEDM` 세부 논문), 회로·SI/PI 실체가 없는 미확인 OSAT/PLP/기판 제조 라인 루머는 **제외**하고, `GAA`/`CFET`/`BSPDN`급 신공정 또는 `CXMT`급 후발주자 세대 도약·HBM 양산 돌파 같은 빅이슈만 브리핑당 **최대 1건(기본 0건)** 예외 허용합니다. "
            "설명 난이도는 연구직(PhD)이 아닌 **현업 제품 개발 엔지니어 / 전기전자 학부 3~4학년 수준**으로 쉽게 풀어쓰고(**평균 12~22단어의 짧은 능동형 단문, 1문장 1아이디어, 중첩 괄호 금지 — 한국어 번역 친화적**), AI·HW 모두 `[Everyday Analogy]` 1~2문장을 포함하며 세부 부품번호·SKU는 `[Technical Deep Dive]`로 분리하고 내부 QA/검증 메모는 쓰지 마십시오. AI 모델/에이전트 기사에는 실무 AX 활용 포인트를 반드시 넣으십시오. 수준 높은 2번째 HW 뉴스가 부족할 때만 3:1로 폴백하십시오."
        )
        initial_result = run_grounded_research(g_client, g_model, phase1_prompt_content, user_trigger, p1_cache_file)

        if not initial_result:
            print("❌ Phase 1 failed after 5 attempts. Exiting.")
            sys.exit(1)

        if os.path.exists("ref.txt"):
            with open("ref.txt", "w", encoding="utf-8") as f:
                f.write("-\n-\n-\n-\n")
            print("🧹 Phase 1 성공: 내일 바로 채워 쓸 수 있도록 ref.txt를 '-' 4줄 템플릿으로 초기화했습니다.")

        print(f"✅ Phase 1 complete. Saved to {p1_cache_file} (Time: {time.time() - p1_start:.2f}s)")

    # ---------------------------------------------------------
    # Phase 2: GPT-6.2 Sol Validation (초고도화 팩트체크)
    # ---------------------------------------------------------
    p2_cache_file = "trial/feedback.txt"
    feedback = None

    if o_client:
        print("\n--- Phase 2: GPT-6.2 Validation ---")
        if os.path.exists(p2_cache_file):
            print("✅ Phase 2: 오늘 이미 생성된 로컬 캐시(feedback.txt)에서 피드백을 불러옵니다.")
            with open(p2_cache_file, "r", encoding="utf-8") as f:
                feedback = f.read()
        else:
            print("Starting GPT-6.2 action (Model: gpt-6.2-sol)...")
            p2_start = time.time()
            current_dt = now_kst()
            current_kst = current_dt.strftime("%Y-%m-%d %H:%M KST")
            current_year = current_dt.strftime("%Y")
            p2_system = (
                f"Today's actual date and time is {current_kst}. "
                f"You are a fact-checker and editorial gatekeeper for an AX (AI Transformation) & Impact-First Circuit / System-Level HW briefing (Google-class AI Accelerator Chip–Package–Board Co-Design, Power/PMIC, SI/PI, High-Speed I/O, Analog/Mixed-Signal). "
                f"The draft was produced by a separate AI agent using real-time Google Search as of today. "
                f"Therefore, all dates and events in the draft referencing {current_year} "
                f"are CURRENT, not future or fictional. "
                f"Do NOT flag any {current_year} dates as hypothetical or future scenarios. "
                f"Note: most items must have an event date within the last 24 hours, EXCEPT items whose metadata "
                f"shows slot_category: 6 — specifically, HW-Board-System industry/circuit/power/interconnect/board/rack/commercial AI accelerator/edge-device/EDA items (and rare Tier-3 CXMT-class market-shaking HBM/generational leaps) are allowed an event "
                f"date up to 7 days old (event_within_7d_window: true), and HW-Circuit-Research peer-reviewed IEEE/OFC circuit & electrical SI/PI conference/journal "
                f"papers (Circuits/PMIC: ISSCC, VLSI Circuits, CICC, ESSERC, A-SSCC, IEEE JSSC, SSC-L, TCAS-I/II, TPEL, APEC, ECCE, COMPEL, ISCAS; "
                f"Electrical SI/PI/Interconnect/Optics: DesignCon, IEEE EPEPS, EMC+SIPI, SPI, EDAPS, OFC electrical-optical tracks, Hot Interconnects, T-EMC, T-MTT, ECTC electrical SI/PI tracks only) are allowed an event "
                f"date up to 14 days old (event_within_14d_paper_window: true). Do not flag those items as stale for that reason alone. "
                f"However, routine IEDM device-physics, DRAM cell, and fab-recipe papers are NOT allowed under the 14-day window unless they qualify as rare Tier-3 GAA/CFET/BSPDN paradigm shifts (at most 1 exception per briefing). "
                f"There is NO fixed sub-domain ratio (no 60:40 quota) and NO forced paper quota — selection is strictly impact-first across circuit & system-level HW. "
                f"Also EXCEPT items whose metadata shows ongoing_story_exception: true — these cover a major, high-impact "
                f"story whose original event may be older than 24 hours, but which includes a genuinely new development "
                f"within the last 24 hours. Do not flag these as stale either; instead verify that the article's focus is "
                f"actually the new development (not just a rehash of the old event) and that original_event_date is present. "
                f"AX-focused AI models/agents/automation, robotics, major Nano Banana 3-tier creative breakthroughs, Power/PMIC/800VDC/VPD, Electrical SI/PI/PDN, High-Speed I/O/SerDes/PCIe Gen6-7/Retimer/CPO/OCS, Analog/Mixed-Signal (PLL/CDR/AFE/ADC/DAC), HBM PHY/SRAM/CIM, Google TPU vs. peers, and Sign-Off EDA/AI co-design are explicitly encouraged high-priority topics. "
                f"Use your advanced reasoning capabilities to verify company names, "
                f"product specs, statistics, and URLs before forming any judgment. "
                f"IMPORTANT (No Meta-Audit Leak Rule): Clearly separate reader-facing factual corrections (wrong math, vendor vs. independent, modeled vs. measured) from your own offline-environment limits (unable to open live URLs). NEVER instruct Phase 3 to print internal QA phrases such as 'pending primary-source verification', 'strict 24-hour cutoff', 'replace the current search redirect', 'corrected from +N%', or 'before external publication' inside the published briefing. "
                f"Respond in Korean."
            )
            p2_user_prompt = (
                f"다음 AI 뉴스 초안의 사실 관계, KST 기준 시간 윈도우, **회로·시스템 집중 적합성**, 그리고 **가독성(한국어 번역 친화성)**을 검증하십시오.\n\n"
                f"[검증 지침]\n"
                f"- 각 항목의 기업명, 모델/제품명, 통계 수치, URL을 엄격하게 교차 검증하십시오.\n"
                f"- 명확한 논리적 모순이나 반증을 찾았을 때만 오류로 지적하십시오.\n"
                f"- **공정·소자 편중 차단 게이트 (Circuit-Focus Relevance Gate — CRITICAL):** 모든 `slot_category: 6` (HW) 기사를 점검하십시오. 만약 기사가 (1) 일상적 반도체 소자 물성/재료 연구, (2) 단순 DRAM/NAND 셀 구조·제조 공정 레시피 논문(일반 `IEDM` 세부 논문 등), 또는 (3) 회로·SI/PI 실체가 없는 미확인 OSAT/PLP(`Cube-E`/`CoPoS`)/`FC-BGA` 제조 라인·캐파 루머에 해당하면서 **`GAA`/`CFET`/`BSPDN`급 패러다임 전환 신공정** 또는 **`CXMT`급 후발주자 세대 도약·HBM 양산 돌파** 같은 시장 판도 빅이슈(Tier 3)가 **아니라면**, 또는 **두 HW 슬롯이 모두 공정/소자/제조 기사로 채워졌다면**, 반드시 **`[VERDICT: REPLACE]`**를 출력하고 Phase 3가 전력/PMIC/`800VDC`/`VPD`, 전기적 SI/PI·PDN, 고속 SerDes/`PCIe Gen6-7`/`Retimer`/`CPO`/`OCS`, 아날로그·혼성신호(`PLL`/`CDR`/`AFE`/`ADC`/`DAC`), 또는 `HBM` PHY/`SRAM`/`CIM` 회로·시스템 기사로 교체하도록 명시하십시오.\n"
                f"- **가독성 및 단문 점검 (Readability & Short-Sentence Audit):** 독자는 연구직(PhD)이 아닌 **현업 제품 개발 엔지니어 / 전기전자 학부 3~4학년 수준**입니다. **30단어가 넘는 장문 복문**, 괄호·약어 중첩, `[Overview]`에 섞인 원시 부품번호/코드명 나열, 설명 없는 전문 용어가 있으면 단문 분리·쉬운 표현 교정을 요청하십시오. `COM`/`PSIJ`/`SSN`/`CPM`/`VPD`/`800VDC`/`TLVR`/`Retimer`/`PLL`·`CDR`/`AFE`/`CIM`/`OCS`/`CPO`/`RHP Zero`/`SSL-FSL` 등 용어가 기초 직관(`V=IR`, `L·di/dt`, 임피던스·반사·열)으로 쉽게 풀려 있고 `[Everyday Analogy]`가 있는지 확인하십시오.\n"
                f"- **내부 감사 문구 본문 노출 금지 (No Meta-Audit Leak Rule):** 산술 오류·벤더 vs. 독립 평가·모델링 vs. 실측 구분 같은 **독자용 사실 교정**과, 이 환경에서 URL을 열 수 없는 **내부 검증 한계**를 명확히 분리하십시오. Phase 3가 독자용 발행 본문에 `pending primary-source verification`, `strict 24-hour cutoff`, `replace the current search redirect`, `corrected from +N%`, `before external publication` 같은 내부 감사 문구를 삽입하도록 지시하지 마십시오.\n"
                f"- **유형별 점검:** (a) AI 모델·에이전트 기사는 실무 **AX 활용 포인트(AX & Engineering Workflow Takeaway)**가 포함되었는지, (b) 예외 허용된 Tier 3 빅이슈 공정/소자/시장 기사는 과도한 공정 레시피를 빼고 회로·코디자인 영향과 실제 기업/제품 차별점(확정 vs. 목표 구분)을 다뤘는지, (c) 상용 회로·가속기·엣지 NPU 기사는 실사용 전기/회로 기술과 Google TPU 등 경쟁사 대비 생태계 차별점이 연결되었는지 점검하십시오.\n"
                f"- 오류가 없는 항목은 논리의 비약, 전략적 분석의 깊이 부족, 아키텍처/워크플로우 설명의 모호함, 양식 누락 등 품질 관점에서 건설적인 보완을 제안하십시오.\n"
                f"- 응답의 맨 마지막 줄에 반드시 다음 세 가지 태그 중 하나만 단독으로 출력하십시오:\n"
                f"  1) [VERDICT: PASS] : 4개 기사 모두 시간 윈도우, 사실관계, 회로·시스템 적합성이 정확하여 수정 없이 즉시 발행 가능한 경우\n"
                f"  2) [VERDICT: REFINE] : 4개 기사의 주제는 모두 유효하나(기사 교체 불필요), 세부 수치·논리·가독성·분석 보완이 필요한 경우\n"
                f"  3) [VERDICT: REPLACE] : 1개 이상의 기사가 시간 윈도우(24h/7d/14d)를 위반했거나 핵심 사실이 허위이거나, **Circuit-Focus Relevance Gate를 통과하지 못한 일상적 공정/소자/패키징 제조 위주 기사가 포함(또는 2건 모두 공정/제조 기사)**되어 다른 기사로 전면 교체(재검색)해야 하는 경우\n\n"
                f"[초안]\n{initial_result}"
            )
            gpt_messages = [{"role": "user", "content": p2_user_prompt}]

            feedback = run_gpt_chat(o_client, "gpt-6.2-sol", gpt_messages, system=p2_system)
            if not feedback:
                print("⚠️ Phase 2 (GPT-6.2 Sol) 호출 실패: Graceful Fallback 발동. Phase 1 초안을 유지하고 후속 단계로 진행합니다.")
                feedback = None
            else:
                with open(p2_cache_file, "w", encoding="utf-8") as f:
                    f.write(feedback)
                print(f"✅ Phase 2 complete. Saved to {p2_cache_file} (Time: {time.time() - p2_start:.2f}s)")

    # ---------------------------------------------------------
    # Phase 3: Gemini Refinement (품질 제안 흡수 피드백 루프)
    # ---------------------------------------------------------
    p3_cache_file = "trial/2.txt"
    refined_result = initial_result

    if feedback:
        print("\n--- Phase 3: Gemini Refinement ---")
        if os.path.exists(p3_cache_file):
            print("✅ Phase 3: 오늘 이미 생성된 로컬 캐시(2.txt)에서 수정본을 불러옵니다.")
            with open(p3_cache_file, "r", encoding="utf-8") as f:
                refined_result = f.read()
        else:
            verdict = parse_feedback_verdict(feedback)
            print(f"📋 Phase 2 Verdict 감지 결과: {verdict}")

            if verdict == "PASS":
                print("⚡ [VERDICT: PASS] 초안의 품질과 사실관계가 모두 통과되어 Phase 3 재작성을 건너뜁니다.")
                refined_result = initial_result
                with open(p3_cache_file, "w", encoding="utf-8") as f:
                    f.write(refined_result)
            else:
                print(f"Starting Refinement (Model: {g_model})...")
                p3_start = time.time()
                current_kst = now_kst().strftime("%Y-%m-%d %H:%M KST")

                needs_search = (verdict == "REPLACE")

                if needs_search:
                    print("🔍 피드백에 기사 교체([VERDICT: REPLACE])가 감지되어 Google Search 툴을 가동합니다.")
                    tools = [types.Tool(google_search=types.GoogleSearch())]
                    refine_temp = 0.3
                    refine_prompt = (
                        f"현재 실제 KST 시간은 {current_kst}입니다.\n"
                        "위 피드백을 철저히 반영하여 [Initial Draft]를 다듬어 영문 최종본을 작성하십시오.\n"
                        "1. 🚨 [조건 위반, 사실 오류 및 공정 편중 수정] 피드백 내용 중 기사가 시간 윈도우/조건/Circuit-Focus Relevance Gate를 위반했거나 심각한 사실 오류가 있어 제외(Drop) 판정을 받았다면, 해당 항목을 전면 삭제하십시오.\n"
                        "2. 💡 [품질 보완 제안 적극 반영] 유지되는 기사에 대해서는 피드백의 보완 제안 사항들을 본문에 완벽히 녹여내어 분석의 깊이와 가독성을 극대화하십시오.\n"
                        "3. 삭제된 빈 슬롯 수만큼, 당신에게 부여된 'Google Search' 툴을 즉각 사용하여 완전히 새로운 고임팩트 AI 뉴스를 직접 발굴하여 대체 작성하십시오. "
                        "일반 슬롯(카테고리 1~5) 대체 시 **AX 역량(멀티에이전트·코딩/시뮬레이션 자동화·MCP/툴·혁신 서비스·로봇)**, **나노바나나3급 주요 이미지/비디오/포토샵 대체 돌파구**, AI 기반 **Chip–Package–Board Co-Design·RTL·Ansys/Cadence/Synopsys/Keysight Sign-Off EDA** 중 최근 24시간 이내 사건을 우선 발굴하십시오. "
                        "단, 삭제된 항목이 카테고리 6이었다면 **고정 비율·할당량 없이 임팩트 우선 회로·시스템 HW**를 발굴하십시오: "
                        "(우선 포함) 전력/PMIC·데이터센터 전원(`VRM`, `FIVR`, `Hybrid DC-DC`, `LDO`, `VPD`, `800VDC`, `TLVR`, `DrMOS`), 보드·패키지 전기적 SI/PI·PDN 코디자인, 고속 I/O·SerDes·인터커넥트(`PCIe Gen6/7`, `CXL`, `Retimer`, `CPO`, `OCS`), "
                        "(일반 포함) 아날로그/혼성신호(`PLL`/`CDR`, `AFE`, `ADC`/`DAC`), 메모리·연산 회로(`HBM` PHY, `SRAM`, `CIM`), 상용 AI 가속기/엣지 NPU 전기·회로·시스템 아키텍처(HW-Board-System은 최근 7일 이내). "
                        "**동료심사 논문(HW-Circuit-Research, 최근 14일 이내):** `ISSCC`/`VLSI Circuits`/`CICC`/`ESSERC`/`A-SSCC`/`IEEE JSSC`/`SSC-L`/`TCAS-I·II`/`TPEL`/`APEC`/`ECCE`/`COMPEL`/`ISCAS`, `DesignCon`/`IEEE EPEPS`/`EMC+SIPI`/`SPI`/`EDAPS`/`OFC`(전기-광 회로 트랙)/`Hot Interconnects`/`T-EMC`/`T-MTT`/`ECTC`(전기적 SI/PI 트랙). "
                        "**절대 금지:** 일상적 소자 물성, 단순 DRAM 셀/재료·제조 레시피 연구(일반 `IEDM` 세부 논문), 회로·SI/PI 실체가 없는 미확인 OSAT/PLP/기판 제조 라인 루머로 대체하지 마십시오(`GAA`/`CFET`/`BSPDN`급 또는 `CXMT`급 시장 도약 예외는 최대 1건). "
                        "최종 리포트는 무조건 4개의 항목으로 채워져야 합니다.\n"
                        "4. **난이도·단문·번역 친화성 엄수:** 모든 HW/회로/SI-PI/PMIC 설명은 연구직(PhD)이 아닌 **현업 제품 개발 엔지니어 / 전기전자 학부 3~4학년 수준**으로 쉽게 풀어쓰고, **평균 12~22단어의 짧은 능동형 단문(1문장 1아이디어, 28단어 이상 복문/중첩 괄호 금지)**으로 작성하여 한국어 번역 시에도 어순이 자연스럽게 유지되게 하십시오. `[Overview]`는 짧은 2문단(문단당 3~4단문)으로 쓰고 AI·HW 모두 `[Everyday Analogy]` 1~2문장을 포함하며, 원시 부품번호·세부 SKU는 `[Technical Deep Dive]`로 분리하십시오. Tier 3 예외 공정 소식은 과도한 레시피 없이 회로·코디자인 영향과 실제 기업/제품 차별점(확정 vs. 목표) 중심으로 정리하고, AI 모델·에이전트 기사에는 실무 AX 활용 포인트를 반드시 포함하십시오.\n"
                        "5. **내부 감사 문구 복사 절대 금지:** Phase 2 피드백에 포함된 내부 검증 한계 문구(`pending primary-source verification`, `strict 24-hour cutoff`, `window floor`, `replace the current search redirect`, `corrected from +N%`, `before external publication`, `Editorial Verification Note`)를 절대 본문에 넣지 마십시오. 대신 독자가 알아야 할 근거 범위만 **3~5개의 쉬운 단어**(`vendor-reported`, `modeled`, `unverified X post`)로 간결히 표시하십시오.\n"
                        "6. 피드백에서 지적되지 않은 정상 항목은 불필요한 재작성 없이 원문을 최대한 유지하십시오.\n"
                        "7. Bloomberg, TechCrunch, The Economist 스타일의 명쾌하고 직관적인 비즈니스 영문(Plain English)으로 작성하고 인라인 수식 기호(LaTeX)는 절대 사용하지 마십시오.\n"
                        "8. 기존 섹션 구조(## [N]. [TITLE], Overview, Everyday Analogy, Strategic Impact, Technical Deep Dive 등)를 정확히 유지하십시오."
                    )
                else:
                    print("⚡ 기사 교체 없는 품질 보완 피드백([VERDICT: REFINE])입니다. Google Search 없이 고속 정제 모드(Fast Refine)로 실행합니다.")
                    tools = None
                    refine_temp = 0.2
                    refine_prompt = (
                        f"현재 실제 KST 시간은 {current_kst}입니다.\n"
                        "피드백에 기사 삭제나 전면 교체 지시가 없으므로, 기존 4개 기사의 주제와 핵심 팩트를 그대로 유지하면서 품질과 **한국어 번역 친화적 가독성**을 다듬어 영문 최종본을 작성하십시오.\n"
                        "1. 💡 [품질·가독성 보완 제안 적극 반영] 피드백의 개선 요청(사실 교정, **평균 12~22단어의 짧은 능동형 단문/1문장 1아이디어/중첩 괄호 제거**, **현업 개발자/학부 3~4학년 눈높이의 쉬운 설명**, 짧은 2문단 `[Overview]`, AI·HW 공통 `[Everyday Analogy]`, 원시 부품번호·세부 SKU의 `[Technical Deep Dive]` 분리, AI 모델의 **AX 실무 적용 포인트**, 상용 회로/가속기/엣지 NPU 실사용 기술 및 Google TPU 등 경쟁사 비교, 예외 허용된 Tier 3 빅이슈 공정 기사의 회로·코디자인 영향 및 실제 기업/제품 차별점)을 본문에 완벽히 녹여내십시오.\n"
                        "2. **내부 감사 문구 복사 절대 금지:** Phase 2 피드백에 포함된 내부 검증 한계 문구(`pending primary-source verification`, `strict 24-hour cutoff`, `window floor`, `replace the current search redirect`, `corrected from +N%`, `before external publication`, `Editorial Verification Note`)는 절대 리포트에 붙여 넣지 마십시오. 대신 독자가 알아야 할 근거 범위만 **3~5개의 쉬운 단어**(`vendor-reported`, `modeled`, `unverified X post`)로 간결히 표기하십시오.\n"
                        "3. 기존 4개 기사 블록의 구조(## [N]. [TITLE], Overview, Everyday Analogy, Strategic Impact, Technical Deep Dive 등), 메타데이터 태그, URL을 누락 없이 정확히 유지하십시오.\n"
                        "4. Bloomberg, TechCrunch, The Economist 스타일의 명쾌하고 직관적인 비즈니스 영문(Plain English)으로 다듬고, 인라인 수식 기호(LaTeX)는 절대 사용하지 마십시오.\n"
                        "5. 피드백에서 지적되지 않은 부분은 원문의 완성도를 훼손하지 않도록 최대한 보존하십시오."
                    )

                sys_instruction = (
                    "You are a top-tier AX & Impact-First Circuit / System-Level HW Analyst and Editor in the style of Bloomberg, TechCrunch, and The Economist. "
                    "Refine the news draft in short, active, translation-friendly business English (12–22 words per sentence, one idea per sentence, zero internal QA audit disclaimers) tailored to a practical product-development hardware engineer / 3rd–4th year EE undergraduate, accurately applying factual feedback.\n\n"
                    f"[GLOBAL RULES & FORMAT]\n{base_prompt_content}"
                )

                max_retries = 5
                for attempt in range(max_retries):
                    try:
                        contents = [
                            f"[Initial Draft]\n{initial_result}\n\n",
                            f"[Feedback to Apply]\n{feedback}\n\n",
                            f"[Instruction]\n{refine_prompt}"
                        ]

                        config_args = {
                            "temperature": refine_temp,
                            "system_instruction": sys_instruction
                        }
                        if tools:
                            config_args["tools"] = tools

                        response = g_client.models.generate_content(
                            model=g_model,
                            contents=contents,
                            config=types.GenerateContentConfig(**config_args)
                        )
                        if response.text:
                            refined_result = response.text
                            with open(p3_cache_file, "w", encoding="utf-8") as f:
                                f.write(refined_result)
                            print(f"✅ Phase 3 complete. Saved to {p3_cache_file} (Time: {time.time() - p3_start:.2f}s)")
                            break
                        raise ValueError("Empty response from Gemini in Phase 3")
                    except Exception as e:
                        print(f"⚠️ Phase 3 attempt {attempt + 1} failed: {e}")
                        if attempt < max_retries - 1:
                            sleep_time = min(60, 15 * (2 ** attempt)) + random.uniform(1, 3)
                            print(f"   {sleep_time:.1f}초 후 재시도합니다...")
                            time.sleep(sleep_time)
                        else:
                            print("⚠️ Phase 3 최종 실패: Graceful Fallback 발동. Phase 1 초안(initial_result)을 기본값으로 유지하고 후속 단계로 진행합니다.")
                            refined_result = initial_result

    # ---------------------------------------------------------
    # Phase 4: GPT-6 Luna Translation & Polishing (조건부 스마트 실행)
    # ---------------------------------------------------------
    p4_cache_file = "trial/translated.txt"
    final_content = refined_result
    force_phase4 = args.force_polish or (os.getenv("FORCE_PHASE4", "").lower() == "true")
    has_korean = bool(RE_KOREAN_CHARS.search(refined_result or ""))

    if o_client:
        print("\n--- Phase 4: GPT-6 Translation & Polishing ---")
        if os.path.exists(p4_cache_file):
            print("✅ Phase 4: 오늘 이미 생성된 로컬 캐시(translated.txt)에서 번역/윤문본을 불러옵니다.")
            with open(p4_cache_file, "r", encoding="utf-8") as f:
                final_content = f.read()
        elif not has_korean and not force_phase4:
            print("⚡ Phase 4 최적화 패스: Phase 3 결과물이 이미 100% 영문(Plain English)으로 작성되어 불필요한 재번역 API 호출을 생략합니다.")
            final_content = refined_result
            with open(p4_cache_file, "w", encoding="utf-8") as f:
                f.write(final_content)
        else:
            reason = "한국어 텍스트 감지" if has_korean else "강제 윤문 옵션 활성화"
            print(f"Starting GPT-6 action (Model: gpt-6-luna, 사유: {reason})...")
            p4_start = time.time()
            current_kst = now_kst().strftime("%Y-%m-%d %H:%M KST")
            p4_system = (
                f"Today's actual date and time is {current_kst}. "
                f"You are an elite technology journalist and translator in the style of Bloomberg, TechCrunch, and The Economist. "
                f"Context: The text provided has already been refined and corrected based on QA feedback. "
                f"Your task is to translate and polish this finalized AI briefing into clear, accessible English tailored to a practical product-development hardware engineer (non-PhD) / 3rd–4th year EE undergraduate building AX capability. "
                f"Style & Tone Directives:\n"
                f"1. Keep sentences short (**12–22 words average**, avoid >28 words) in active Subject–Verb–Object order with one main idea per sentence so browser-translated Korean reads smoothly.\n"
                f"2. AVOID dense PhD-level academic jargon, nested parentheses, long em-dash chains, or piling 3+ metrics into one sentence.\n"
                f"3. When specialized technical terms or acronyms appear (e.g., COM, PSIJ, SSN, CPM, VPD, 800VDC, TLVR, Retimer, PLL/CDR, AFE, CIM, OCS, CPO, RHP Zero), add a crisp 3–5 word plain-English inline cue at first use while keeping accuracy.\n"
                f"4. Keep raw part numbers and dense SKU lists inside `[Technical Deep Dive]`, and NEVER print internal QA/audit phrases (`pending primary-source verification`, `strict 24-hour cutoff`, `search redirect`, `corrected from`, `before external publication`).\n"
                f"5. Rules: preserve all section headers, metadata tags, data tables, URLs, and exact numerical figures as-is. NEVER introduce inline LaTeX.\n"
                f"6. Output only the translated report with no commentary, preamble, or explanatory notes."
            )
            translate_messages = [{
                "role": "user",
                "content": (
                    f"Please translate and polish the following final AI briefing into clear, accessible, and engaging business English. "
                    f"Prioritize clarity and readability while strictly preserving all structure, section headers, metadata fields, and numerical data.\n\n"
                    f"[FINAL DRAFT — {current_kst}]\n{refined_result}"
                )
            }]

            translated = run_gpt_chat(o_client, "gpt-6-luna", translate_messages, system=p4_system)
            if not translated:
                print("⚠️ Phase 4 (GPT-6 Luna) 호출 실패: Graceful Fallback 발동. Phase 3 정제본(또는 초안)을 그대로 유지합니다.")
                final_content = refined_result
            else:
                final_content = translated
                with open(p4_cache_file, "w", encoding="utf-8") as f:
                    f.write(final_content)
                print(f"✅ Phase 4 complete. Saved to {p4_cache_file} (Time: {time.time() - p4_start:.2f}s)")

    # ---------------------------------------------------------
    # 최종 데이터 저장 (Phase 5 진입 전 안전 확보)
    # ---------------------------------------------------------
    today_str = now_kst().strftime("%Y-%m-%d")
    os.makedirs("data", exist_ok=True)
    with open(f"data/{today_str}.txt", "w", encoding="utf-8") as f:
        f.write(final_content)

    # 누적 HW FoM JSON 인덱스 갱신
    try:
        fom_payload = build_hw_fom_index(data_dir="data", output_path="archive/hw_fom_index.json")
        print(f"📊 HW FoM 인덱스 갱신 완료: {fom_payload['count']}건 (archive/hw_fom_index.json)")
    except Exception as e:
        print(f"⚠️ HW FoM 인덱스 갱신 실패 (비치명적): {e}")

    articles_meta = parse_articles_metadata(final_content)
    hw_visual_meta = None
    disable_hw_images = args.no_images or (os.getenv("DISABLE_HW_IMAGES", "").lower() == "true")
    if not disable_hw_images:
        hw_candidate = select_hw_visual_candidate(articles_meta)
        if hw_candidate:
            hw_visual_meta = generate_hw_3d_illustration(
                g_client, g_api_key, g_model, hw_candidate, today_str
            )

    # ---------------------------------------------------------
    # Phase 5: HTML Generation (Self-Healing 검증 루프)
    # ---------------------------------------------------------
    print("\n--- Phase 5: HTML Generation ---")
    p5_start = time.time()

    template_content = ""
    for path in ("prompt/template.html", "template.html"):
        try:
            with open(path, "r", encoding="utf-8") as f:
                template_content = f.read()
            break
        except FileNotFoundError:
            continue

    if not template_content or "{{ARTICLES_CONTENT}}" not in template_content:
        print("❌ Phase 5 failed: template.html을 찾을 수 없거나 {{ARTICLES_CONTENT}} 자리표시자가 없습니다.")
        sys.exit(1)

    html_prompt_url = os.getenv("HTML_PROMPT_URL")
    html_prompt_content = ""
    if html_prompt_url:
        html_prompt_content = fetch_prompt_from_github(html_prompt_url)
    if not html_prompt_content:
        for path in ("prompt/html_content.txt", "html_content.txt"):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    html_prompt_content = f.read()
                break
            except FileNotFoundError:
                continue

    if not html_prompt_content:
        print("❌ Phase 5 failed: html_content.txt 프롬프트를 찾을 수 없습니다 (HTML_PROMPT_URL 또는 prompt/html_content.txt 확인 필요).")
        sys.exit(1)

    gemini_model_id = "gemini-helium"
    print(f"Generating article content using model: {gemini_model_id}...")

    base_user_prompt = f"다음 데이터를 바탕으로 시스템 지시사항에 맞춰 4개 기사(<article>) 블록과 마무리 Bento Grid(<section class=\"bento-grid-wrap\">)만 생성하십시오:\n\n{final_content}"
    if hw_visual_meta and hw_visual_meta.get("rel_path"):
        callout_lines = [
            f"- {c.get('label', '')}: {c.get('detail', '')}"
            for c in (hw_visual_meta.get("callouts") or [])[:5]
            if c.get("label")
        ]
        flow_lines = [
            f"- {fl.get('text', '')}"
            for fl in (hw_visual_meta.get("flows") or [])[:2]
            if fl.get("text")
        ]
        detail_hint = ""
        if callout_lines or flow_lines:
            detail_hint = "\n포함된 라벨/흐름 요약:\n" + "\n".join(callout_lines + flow_lines)
        base_user_prompt += (
            f"\n\n[🖼️ 주석 포함 3D 단면 구조도 중복 방지 지시]\n"
            f"- 기사 #{hw_visual_meta['article_index']}(`art{hw_visual_meta['article_index']}`)에는 이미 핵심 명칭·수치·흐름 라벨이 직접 표기된 주석 3D 단면 구조도가 `<!-- HW_3D_FIGURE_SLOT -->` 위치에 삽입됩니다."
            f"{detail_hint}\n"
            f"- 따라서 해당 기사에는 **동일한 물리 적층 구조를 반복하는 `.arch-stack` 또는 `.arch-compare` 블록을 절대 중복 생성하지 말고**, "
            f"`concept-box`와 본문에서도 그림에 이미 라벨링된 단순 층별 나열을 반복하지 마십시오. "
            f"대신 본문에서 위 단면도를 자연스럽게 참조하고 짧은 단문(12~22단어)으로 EE 원리(`V=IR`, `L·di/dt`, 휨/손실), 동일 단위 수치 차트(ECharts), 실무 설계 시사점에 집중하십시오."
        )
    user_prompt = base_user_prompt

    articles_content = None
    max_retries = 3
    for attempt in range(max_retries):
        active_model = gemini_model_id if attempt < 2 else g_model
        try:
            response = g_client.models.generate_content(
                model=active_model,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=html_prompt_content,
                    temperature=0.3
                )
            )
            raw_html = response.text
            if not raw_html:
                raise ValueError("모델로부터 빈 응답이 반환되었습니다.")

            validate_articles_content(raw_html)
            articles_content = _strip_markdown_fence(raw_html)
            break
        except ValueError as ve:
            print(f"⚠️ Phase 5 validation error on attempt {attempt + 1} (Model: {active_model}): {ve}")
            user_prompt = (
                f"{base_user_prompt}\n\n"
                f"🚨 [이전 생성 시도 검증 실패 사유 — 반드시 수정하여 재출력하십시오]:\n"
                f"- 오류 내용: {ve}\n"
                f"- 허용된 SVG 아이콘 ID(<use href=\"#icon-...\">)만 사용하고, 커스텀 인라인 <svg> 다이어그램은 절대 출력하지 마십시오.\n"
                f"- 4개의 <article> 태그와 마지막 <section class=\"bento-grid-wrap\" id=\"takeaways\">을 빠짐없이 포함하며, 모든 차트 ID와 데이터를 정확히 매칭하십시오.\n"
                f"- 모든 본문 `<p>`는 2~3개의 짧은 단문(95단어 이하, 한국어 번역 친화적)으로 나누고 세부 부품번호·SKU는 `<details class=\"spec-drawer\">`로 분리하며, 내부 검증/감사 문구(`pending verification`, `24-hour cutoff`, `search redirect`, `corrected from`)는 절대 넣지 마십시오.\n"
                f"- 모든 차트는 반드시 중첩 구조(<div class=\"chart-container\"><div id=\"chart-artN-x\"></div></div>)로 작성하고, 각 초기화 <script> 블록은 </section> 뒤가 아니라 해당 .chart-container/.chart-row 바로 아래(<article> 내부)에 배치하십시오."
            )
            if attempt < max_retries - 1:
                time.sleep(5)
        except Exception as e:
            print(f"⚠️ Phase 5 API attempt {attempt + 1} failed (Model: {active_model}): {e}")
            if attempt < max_retries - 1:
                time.sleep(10)

    if not articles_content:
        print("❌ Phase 5 failed after retries. Exiting.")
        sys.exit(1)

    report_date_str = now_kst().strftime("%B %d, %Y")
    archive_entries = collect_archive_dates(data_dir="data", archive_dir="archive", include_today=today_str)
    write_archive_manifest(archive_entries, archive_dir="archive")

    html_code = assemble_html_document(
        template_content,
        articles_content,
        report_date_str,
        current_iso_date=today_str,
        archive_entries=archive_entries,
        latest_iso_date=today_str,
        asset_prefix="",
        articles_meta=articles_meta,
        hw_visual_meta=hw_visual_meta,
    )
    archive_html_code = assemble_html_document(
        template_content,
        articles_content,
        report_date_str,
        current_iso_date=today_str,
        archive_entries=archive_entries,
        latest_iso_date=today_str,
        asset_prefix="../",
        articles_meta=articles_meta,
        hw_visual_meta=hw_visual_meta,
    )

    if "{{ARTICLES_CONTENT}}" in html_code or "{{REPORT_DATE}}" in html_code or "<!DOCTYPE html>" not in html_code or "</html>" not in html_code:
        print("❌ Phase 5 failed: 최종 HTML 조립에 실패했습니다. index.html을 덮어쓰지 않습니다.")
        sys.exit(1)

    with open("index.html", "w", encoding="utf-8") as f:
        f.write(html_code)

    os.makedirs("archive", exist_ok=True)
    with open(f"archive/{today_str}.html", "w", encoding="utf-8") as f:
        f.write(archive_html_code)

    with open("data/.html_synced", "w", encoding="utf-8") as f:
        f.write(today_str)

    print(f"✅ Phase 5 complete. Saved to index.html and archive/{today_str}.html (Time: {time.time() - p5_start:.2f}s)")


if __name__ == "__main__":
    main()
