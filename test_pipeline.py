import os
import sys
import tempfile
from main import (
    ALLOWED_ICONS,
    _extract_echarts_specs,
    _strip_markdown_fence,
    assemble_html_document,
    build_hw_fom_index,
    build_navigation_html,
    collect_archive_dates,
    get_recent_archives,
    inject_chart_fallbacks,
    inject_hw_3d_figure,
    inject_source_links,
    normalize_chart_containers,
    parse_articles_metadata,
    parse_feedback_verdict,
    select_hw_visual_candidate,
    validate_articles_content,
)


def run_smoke_tests():
    print("🚀 Running AI News Pipeline Smoke Tests...")

    # 1. 프롬프트, 템플릿 및 정적 에셋 검증
    for required_file in (
        "AGENTS.md",
        "prompt/news.txt",
        "prompt/html_content.txt",
        "prompt/template.html",
        "assets/style.css",
        "assets/app.js",
        "archive.html",
    ):
        if not os.path.exists(required_file):
            raise FileNotFoundError(f"필수 파일 누락: {required_file}")

    assert os.path.getsize("AGENTS.md") < 24000, "AGENTS.md가 규칙 파일 크기 제한(24KB)을 초과함"

    with open("prompt/news.txt", "r", encoding="utf-8") as f:
        news_prompt = f.read()
    assert "Specialized Image, Video, Creative & Open-Weight AI Labs" in news_prompt, "특화 모델 생태계 지침 누락"
    for required_phrase in (
        "Cadence",
        "Synopsys",
        "RTL",
        "SIMPLIS",
        "Virtuoso",
        "Control Loop",
        "Gate Drivers",
        "SEMICONDUCTOR & BOARD PROCESS TRANSLATION RULE",
        "commercial new products",
        "market ecosystem",
        "robotics",
        "EPEPS",
        "ECTC",
        "OFC",
        "SIwave",
        "HFSS",
        "Sigrity X",
        "COM",
        "PSIJ",
        "Google TPU",
        "OCS",
        "Retimer",
        "PLL",
        "CDR",
        "AFE",
        "ADC",
        "CIM",
        "800VDC",
        "GAA",
        "CFET",
        "BSPDN",
        "CXMT",
        "No Fixed Sub-Domain Quota",
        "AX",
        "undergraduate",
        "Everyday Analogy",
    ):
        assert required_phrase in news_prompt, f"prompt/news.txt 핵심 지침 누락: {required_phrase}"
    assert "60:40" not in news_prompt, "prompt/news.txt에 폐기된 60:40 고정 비율이 남아 있음"

    with open("AGENTS.md", "r", encoding="utf-8") as f:
        agents_md = f.read()
    assert "60:40" not in agents_md, "AGENTS.md에 폐기된 60:40 고정 비율이 남아 있음"
    for required_agent_phrase in ("GAA", "CFET", "BSPDN", "CXMT", "Retimer", "PLL", "CIM", "800VDC", "spec-drawer"):
        assert required_agent_phrase in agents_md, f"AGENTS.md 핵심 지침 누락: {required_agent_phrase}"

    with open("prompt/html_content.txt", "r", encoding="utf-8") as f:
        html_prompt = f.read()
    for required_html_phrase in ("CIRCUIT / PMIC", "track-pmic", "Retimer", "spec-drawer", "What Happened &amp; Why It Matters"):
        assert required_html_phrase in html_prompt, f"prompt/html_content.txt 핵심 지침 누락: {required_html_phrase}"

    with open("prompt/template.html", "r", encoding="utf-8") as f:
        template_html = f.read()
    for placeholder in (
        "{{ARTICLES_CONTENT}}",
        "{{REPORT_DATE}}",
        "{{SIDE_NAV_ITEMS}}",
        "{{MOBILE_NAV_OPTIONS}}",
        "{{MOBILE_NAV_PILLS}}",
        "{{ARCHIVE_NAV_HTML}}",
        "{{ASSET_PREFIX}}",
    ):
        assert placeholder in template_html, f"템플릿 자리표시자 누락: {placeholder}"

    assert "assets/style.css" in template_html and "assets/app.js" in template_html, "외부 CSS/JS 연결 누락"
    assert 'id="theme-toggle"' in template_html, "다크 모드 토글 버튼 누락"

    with open("assets/style.css", "r", encoding="utf-8") as f:
        style_css = f.read()
    for css_selector in (
        ".concept-box",
        ".spec-drawer",
        ".code-term",
        ".outlook-list",
        ".arch-diagram-wrap",
        ".mobile-toc-bar",
        ".chart-fallback",
        '[data-theme="dark"]',
        ".track-badge",
        ".source-link-btn",
        ".intuition-box",
        ".interactive-diagram",
        ".arch-stack",
        ".arch-compare",
        ".arch-flow",
        ".hw-3d-figure",
    ):
        assert css_selector in style_css, f"assets/style.css에 필수 CSS 클래스 누락: {css_selector}"

    for icon_id in ALLOWED_ICONS:
        symbol_id = f'id="{icon_id.lstrip("#")}"'
        assert symbol_id in template_html, f"template.html에 아이콘 심볼 누락: {symbol_id}"
    print("✅ 1. Prompt, AGENTS.md, Template & External Assets integrity verified.")

    # 2. 아카이브 요약 추출 & HW 메타데이터/FoM DB 검증
    archive_index = get_recent_archives(30)
    archive_entries = collect_archive_dates(data_dir="data", archive_dir="archive")
    assert len(archive_entries) > 0, "아카이브 날짜 목록 추출 실패"
    if os.path.exists("data/2026-12-22.txt"):
        assert "Anthropic" in archive_index or "IMECAS" in archive_index, "평문 [N]. 형식 아카이브 중복 방지 인덱스 추출 실패"

    sample_md = """
### [1]. Frontier Model Update
**Source:** Lab Blog
**Event Date:** 2026-10-17
**Primary URL:** https://example.com/model
#### [ITEM METADATA]
- slot_category: 1-5
- paradigm_shift_category: Model
- software_or_hardware_focus: SW

### [4]. 48V-to-0.8V Dual-Path Hybrid SC Converter for Vertical Power Delivery
**Source:** IEEE JSSC
**Event Date:** 2026-10-16
**Primary URL:** https://ieeexplore.ieee.org/document/9999999
#### [Technical Deep Dive]
Key specifications:
- Peak Efficiency: 94.2% at 15 A
- Current Density: 2.1 A/mm2
- Switching Frequency: 1.5 MHz
#### [ITEM METADATA]
- slot_category: 6
- paradigm_shift_category: HW-Circuit-Research
- software_or_hardware_focus: HW
"""
    parsed_meta = parse_articles_metadata(sample_md)
    assert len(parsed_meta) == 2, f"메타 파싱 오류: {len(parsed_meta)}"
    assert parsed_meta[1]["primary_url"] == "https://ieeexplore.ieee.org/document/9999999"
    assert "Peak Efficiency" in parsed_meta[1]["specs"]
    cand = select_hw_visual_candidate(parsed_meta)
    assert cand is not None and cand["index"] == 2, "HW 3D 시각화 후보 선정 실패"

    circuit_vs_pkg_meta = [
        {
            "index": 3,
            "title": "Unconfirmed Square-Panel Packaging Capacity Expansion Rumor",
            "slot_category": "6",
            "paradigm_shift_category": "HW-Board-System",
            "software_or_hardware_focus": "HW",
            "raw_block": "Fab-line packaging substrate sampling rumor without circuit specs.",
        },
        {
            "index": 4,
            "title": "800VDC Hybrid DC-DC VRM With PCIe Gen7 Retimer PDN Co-Design",
            "slot_category": "6",
            "paradigm_shift_category": "HW-Board-System",
            "software_or_hardware_focus": "HW",
            "raw_block": "TLVR DrMOS VRM, Retimer CTLE/DFE equalization, PLL/CDR clocking, and VNA PDN validation.",
        },
    ]
    circuit_cand = select_hw_visual_candidate(circuit_vs_pkg_meta)
    assert circuit_cand is not None and circuit_cand["index"] == 4, "회로/인터커넥트 기사가 패키징 제조 루머보다 우선 선정되지 않음"

    sample_bracket_md = """
[1]. Commercial Edge NPU Launch With Ecosystem SDK
Source: Vendor Newsroom
Event Date: 2026-12-21
Primary URL: https://example.com/npu
[Technical Deep Dive]
Key specifications:
- Peak Efficiency: 12 TOPS/W
- Power Budget: 5 W
[ITEM METADATA]
slot_category: 6
paradigm_shift_category: HW-Board-System
software_or_hardware_focus: HW

[2]. Another Story
Source: Example
Event Date: 2026-12-21
Primary URL: https://example.com/story2
[ITEM METADATA]
slot_category: 1-5
paradigm_shift_category: Ecosystem
software_or_hardware_focus: SW

[SUMMARY & FORWARD-LOOKING OUTLOOK]
1. **What changed today?** Should not be parsed as an article.
"""
    from main import extract_archive_summary
    parsed_bracket = parse_articles_metadata(sample_bracket_md)
    assert len(parsed_bracket) == 2, f"평문 [N]. 메타 파싱 오류: {len(parsed_bracket)}"
    assert "Peak Efficiency" in parsed_bracket[0]["specs"], "평문 [Technical Deep Dive] 스펙 파싱 실패"
    bracket_summaries = extract_archive_summary(sample_bracket_md, "2026-12-21")
    assert len(bracket_summaries) == 2, f"평문 [N]. 아카이브 요약 추출 오류: {len(bracket_summaries)}"

    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
        tmp_fom_path = tmp.name
    try:
        fom_payload = build_hw_fom_index(data_dir="data", output_path=tmp_fom_path)
        assert fom_payload["count"] > 0, "HW FoM 인덱스 추출 결과가 비어 있음"
    finally:
        if os.path.exists(tmp_fom_path):
            os.remove(tmp_fom_path)

    print(f"✅ 2. Archive & HW FoM DB verified ({len(archive_entries)} dates, {fom_payload['count']} HW entries).")

    # 3. Phase 2 -> Phase 3 Verdict 파서 검증
    assert parse_feedback_verdict("모든 항목 정상입니다.\n[VERDICT: PASS]") == "PASS"
    assert parse_feedback_verdict("일부 수치 보완 필요.\n[VERDICT: REFINE]") == "REFINE"
    assert parse_feedback_verdict("시간 윈도우 불충족.\n[VERDICT: REPLACE]") == "REPLACE"
    assert parse_feedback_verdict("전압 강하(voltage drop) 설명 보완 필요.") == "REFINE"
    assert parse_feedback_verdict("항목 1은 시간 요건 불충족으로 전면 삭제 및 대체 작성 필요.") == "REPLACE"
    print("✅ 3. Deterministic feedback verdict parser verified.")

    # 4. Phase 5 HTML 검증기, 인터랙티브 도식, 3D 삽입, 원문 링크 안전망 & 조립 테스트
    sample_valid_html = """
    <article class="paper-section" id="art1">
      <div class="article-eyebrow"><span class="track-badge track-ai">AI MODEL</span><span class="article-date">2026-10-17</span></div>
      <h2>Article One Architecture</h2>
      <div class="chart-container"><div id="chart-art1-a"></div></div>
      <script>
      (function(){
        var el = document.getElementById('chart-art1-a');
        if (el && window.echarts) {
          var c = echarts.init(el, null, {renderer: 'svg'});
          c.setOption({
            xAxis: { type: 'category', data: ['Alpha', 'Beta', 'Gamma'] },
            series: [{ name: 'Score', type: 'bar', data: [10, 25, 40] }]
          });
        }
      })();
      </script>
    </article>
    <article class="paper-section" id="art2">
      <div class="article-eyebrow"><span class="track-badge track-pmic">CIRCUIT / PMIC</span><span class="article-date">2026-10-16</span></div>
      <h2>Article Two Hybrid SC VPD</h2>
      <div class="intuition-box"><h4>Intuitive Physical Analogy</h4><p>Vertical delivery shortens the copper path.</p></div>
      <div class="concept-box"><h4>Key Hardware Concepts</h4><ul><li><strong>VPD:</strong> Vertical power delivery under the die.</li></ul></div>
      <!-- HW_3D_FIGURE_SLOT -->
      <h3 class="section-title">2. Architecture &amp; Performance</h3>
      <div class="interactive-diagram">
        <div class="diagram-tabs">
          <button type="button" class="diagram-tab-btn is-active" data-panel="art2-p1">Phase 1</button>
          <button type="button" class="diagram-tab-btn" data-panel="art2-p2">Phase 2</button>
        </div>
        <div class="diagram-panel is-active" id="art2-p1"><div class="arch-diagram-stage"><div class="arch-stack"><div class="arch-layer tone-peach"><span class="arch-layer-tag">Phase 1</span><div class="arch-layer-body"><strong>Charging</strong><span>Flying capacitors charge from input rail.</span></div></div></div></div></div>
        <div class="diagram-panel" id="art2-p2"><div class="arch-diagram-stage"><div class="arch-stack"><div class="arch-layer tone-green"><span class="arch-layer-tag">Phase 2</span><div class="arch-layer-body"><strong>Discharging</strong><span>Vertical current delivered under the die.</span></div></div></div></div></div>
      </div>
    </article>
    <article class="paper-section" id="art3"><h2>Article Three Code</h2><svg><use href="#icon-code"/></svg></article>
    <article class="paper-section" id="art4"><h2>Article Four Chiplet</h2><svg><use href="#icon-chip"/></svg></article>
    <section class="bento-grid-wrap"><h2 class="bento-grid-title">Key Strategic Takeaways</h2></section>
    """
    validate_articles_content(sample_valid_html)

    # Interactive diagram mismatch must fail
    broken_interactive = sample_valid_html.replace('id="art2-p2"', 'id="art2-wrong"')
    try:
        validate_articles_content(broken_interactive)
        raise AssertionError("깨진 interactive-diagram 검증 실패")
    except ValueError:
        pass

    # Custom inline SVG diagram must be rejected while sprite icon <use> stays allowed
    with_custom_svg = sample_valid_html.replace(
        '<div class="arch-stack"><div class="arch-layer tone-peach"><span class="arch-layer-tag">Phase 1</span><div class="arch-layer-body"><strong>Charging</strong><span>Flying capacitors charge from input rail.</span></div></div></div>',
        '<svg viewBox="0 0 720 180"><rect x="10" y="10" width="100" height="40"/></svg>',
    )
    try:
        validate_articles_content(with_custom_svg)
        raise AssertionError("커스텀 인라인 <svg> 차단 검증 실패")
    except ValueError:
        pass

    sample_meta = [
        {"index": 1, "source": "Lab Blog", "primary_url": "https://example.com/a1"},
        {"index": 2, "source": "IEEE JSSC", "primary_url": "https://ieeexplore.ieee.org/document/9999999"},
    ]
    sample_visual = {
        "article_index": 2,
        "rel_path": "archive/images/2026-10-17-art2.webp",
        "figure_title": "3D VPD Stack Cutaway",
        "caption": "Power flows vertically from underside VRM to silicon die.",
        "legend": [{"num": "1", "label": "Silicon Die", "detail": "Top compute die"}],
        "model": "gemini-nano-banana-3",
    }

    with_source = inject_source_links(sample_valid_html, sample_meta)
    assert "https://ieeexplore.ieee.org/document/9999999" in with_source, "원문 링크 안전망 삽입 실패"

    with_3d_root = inject_hw_3d_figure(with_source, sample_visual, asset_prefix="")
    with_3d_arch = inject_hw_3d_figure(with_source, sample_visual, asset_prefix="../")
    assert 'src="archive/images/2026-10-17-art2.webp"' in with_3d_root, "루트 3D 이미지 경로 오류"
    assert 'src="../archive/images/2026-10-17-art2.webp"' in with_3d_arch, "아카이브 3D 이미지 경로 오류"
    assert "HW_3D_FIGURE_SLOT" not in with_3d_root, "미사용 슬롯 주석 잔존"

    with_fallbacks = inject_chart_fallbacks(sample_valid_html)
    assert '<div class="chart-fallback">' in with_fallbacks, "차트 정적 폴백 생성 실패"
    assert "chart-fallback-table" in with_fallbacks, "차트 폴백 데이터 테이블 생성 실패"

    side_items, mob_opts, mob_pills = build_navigation_html(sample_valid_html)
    assert 'href="#art1"' in side_items and 'href="#art4"' in side_items, "정적 사이드바 목차 생성 실패"
    assert '<option value="#art1">' in mob_opts, "모바일 점프 옵션 생성 실패"
    assert 'href="#art1"' in mob_pills, "모바일 퀵 필 생성 실패"

    assembled = assemble_html_document(
        template_html,
        sample_valid_html,
        "November 13, 2026",
        current_iso_date="2026-11-13",
        archive_entries=archive_entries,
        latest_iso_date="2026-11-13",
        asset_prefix="../",
        articles_meta=sample_meta,
        hw_visual_meta=sample_visual,
    )
    assert "{{" not in assembled, "치환되지 않은 템플릿 자리표시자 잔존"
    assert 'id="takeaways"' in assembled, "takeaways 앵커 ID 자동 보정 실패"
    assert 'href="../assets/style.css"' in assembled, "상대 경로 에셋 치환 실패"
    assert 'src="../archive/images/2026-10-17-art2.webp"' in assembled, "조립된 아카이브 내 3D 이미지 경로 누락"

    # 5. 회귀 테스트: 스크립트 절단, 누락된 차트 스크립트, 중첩 정규화, 가로형 차트, .stat-val, index.html 검증
    assert ".stat-val" in style_css, "assets/style.css에 .stat-val 스타일 누락"
    assert ".img-lightbox" in style_css, "assets/style.css에 .img-lightbox 스타일 누락"

    annotated_visual = {
        "article_index": 2,
        "rel_path": "archive/images/2026-12-23-art2.webp",
        "figure_title": "Annotated 3D Stack Cutaway",
        "caption": "Maps specs directly onto the stack.",
        "annotated": True,
        "flows": [{"kind": "current", "text": "Power: 48V -> <1V"}],
        "legend": [],
        "model": "gemini-nano-banana-3",
    }
    with_annotated_3d = inject_hw_3d_figure(with_source, annotated_visual, asset_prefix="")
    assert "Nano Banana 3 · Annotated 3D" in with_annotated_3d, "Annotated 3D 배지 누락"
    assert 'data-zoomable="true"' in with_annotated_3d, "확대 보기 data-zoomable 속성 누락"
    assert "arch-flow-chip is-current" in with_annotated_3d, "흐름 칩(arch-flow-chip) 렌더링 누락"
    assert 'class="hw-3d-legend"' not in with_annotated_3d, "주석형(빈 legend)에서 불필요한 범례가 렌더링됨"

    slot_only_hw_html = (
        '<article class="paper-section" id="art1"><h2>A</h2></article>'
        '<article class="paper-section" id="art2"><h2>HW</h2>'
        '<div class="concept-box"><h4>Concepts</h4><ul><li><strong>VPD:</strong> Power.</li></ul></div>'
        '<!-- HW_3D_FIGURE_SLOT -->'
        '</article>'
        '<article class="paper-section" id="art3"><h2>C</h2></article>'
        '<article class="paper-section" id="art4"><h2>D</h2></article>'
        '<section class="bento-grid-wrap"><h2>Takeaways</h2></section>'
    )
    validate_articles_content(slot_only_hw_html)

    fenced_with_trailing_script = (
        "```html\n<article id=\"art1\"><h2>A</h2></article>\n"
        "<section class=\"bento-grid-wrap\"></section>\n"
        "<script>(function(){var e=document.getElementById('chart-art1-a');})();</script>\n"
        "trailing note after script\n```"
    )
    stripped_fenced = _strip_markdown_fence(fenced_with_trailing_script)
    assert "<script>" in stripped_fenced and "</script>" in stripped_fenced, "_strip_markdown_fence가 </section> 뒤 <script>를 절단함"
    assert "trailing note" not in stripped_fenced, "_strip_markdown_fence가 </script> 뒤 불필요한 텍스트를 제거하지 못함"

    missing_script_html = sample_valid_html.split("<script>")[0] + sample_valid_html.split("</script>", 1)[1]
    try:
        validate_articles_content(missing_script_html)
        raise AssertionError("차트 초기화 <script> 누락 차단 실패")
    except ValueError:
        pass

    no_init_script_html = sample_valid_html.replace("echarts.init(el, null, {renderer: 'svg'})", "void(el)")
    try:
        validate_articles_content(no_init_script_html)
        raise AssertionError("echarts.init 누락 스크립트 차단 실패")
    except ValueError:
        pass

    direct_chart_html = '<div class="chart-container" id="chart-art1-1" style="height: 290px;"></div>'
    normalized_chart = normalize_chart_containers(direct_chart_html)
    assert normalized_chart == '<div class="chart-container"><div id="chart-art1-1"></div></div>', f"차트 컨테이너 정규화 오류: {normalized_chart}"
    inline_chart_html = (
        normalized_chart
        + "<script>echarts.init(document.getElementById('chart-art1-1'), null, {renderer: 'svg'}).setOption({"
        + "yAxis: { type: 'category', data: ['Row A', 'Row B'] }, "
        + "xAxis: { type: 'value' }, "
        + "series: [{ name: 'Metric', type: 'bar', data: [12, 34] }]});</script>"
    )
    inline_specs = _extract_echarts_specs(inline_chart_html)
    assert "chart-art1-1" in inline_specs and inline_specs["chart-art1-1"]["labels"] == ["Row A", "Row B"], "가로 막대/인라인 echarts.init 파싱 실패"
    norm_with_fb = inject_chart_fallbacks(inline_chart_html)
    assert '<div class="chart-container"><div id="chart-art1-1"></div>\n      <div class="chart-fallback">' in norm_with_fb, "정규화 후 폴백이 .chart-container 내부에 삽입되지 않음"

    # QA-leak phrases must be rejected in reader-facing HTML
    for leak_phrase in (
        "pending primary-source verification",
        "strict 24-hour cutoff",
        "replace the current search redirect",
        "corrected from +22%",
    ):
        leaked_html = sample_valid_html.replace(
            "<h2>Article Three Code</h2>",
            f"<h2>Article Three Code</h2><p>Note: {leak_phrase}.</p>",
        )
        try:
            validate_articles_content(leaked_html)
            raise AssertionError(f"내부 감사 문구 차단 실패: {leak_phrase}")
        except ValueError:
            pass

    # Wall-of-text paragraph (>95 words outside .spec-drawer) must be rejected
    long_p_words = " ".join(["signal"] * 100)
    wall_of_text_html = sample_valid_html.replace(
        "<h2>Article Three Code</h2>",
        f"<h2>Article Three Code</h2><p>{long_p_words}.</p>",
    )
    try:
        validate_articles_content(wall_of_text_html)
        raise AssertionError("95단어 초과 장문 통문단 차단 실패")
    except ValueError:
        pass

    # Long reference content inside <details class="spec-drawer"> must be allowed
    drawer_html = sample_valid_html.replace(
        "<h2>Article Three Code</h2>",
        f'<h2>Article Three Code</h2><details class="spec-drawer"><summary>Specs</summary><div class="spec-drawer-body"><p>{long_p_words}.</p></div></details>',
    )
    validate_articles_content(drawer_html)

    import re as _re
    for live_path in ("index.html", "archive/2026-12-27.html"):
        if os.path.exists(live_path):
            with open(live_path, "r", encoding="utf-8") as f:
                live_doc = f.read()
            main_m = _re.search(r"<main>(.*?)</main>", live_doc, _re.DOTALL)
            assert main_m, f"{live_path}에서 <main> 태그를 찾을 수 없음"
            live_main = main_m.group(1)
            live_c_ids = _re.findall(r'id=["\'](chart-art\d+-[a-zA-Z0-9_-]+)["\']', live_main)
            live_fb_count = live_main.count('class="chart-fallback"')
            assert live_fb_count == len(live_c_ids), f"{live_path} 차트 수({len(live_c_ids)})와 폴백 수({live_fb_count}) 불일치"
            assert '<details class="spec-drawer">' in live_main, f"{live_path}에 <details class=\"spec-drawer\">가 누락됨"
            live_main_pre_fallback = _re.sub(
                r'<div\s+class="chart-fallback">.*?</table></div>',
                '',
                live_main,
                flags=_re.DOTALL,
            )
            validate_articles_content(live_main_pre_fallback)

    print("✅ 4. Phase 5 HTML validator, interactive diagrams, 3D figure injection, source bars & assembly verified.")
    print("✅ 5. Chart script truncation, missing-script, normalization, horizontal-bar, annotated 3D, QA-leak, readability, spec-drawer & live HTML regressions verified.")
    print("🎉 All smoke tests passed successfully!")


if __name__ == "__main__":
    try:
        run_smoke_tests()
    except Exception as exc:
        print(f"❌ Smoke test failed: {exc}")
        sys.exit(1)
