"""Build structured datasets (JSON, CSV, JSONL RAG chunks) from dist/ JS files."""

from __future__ import annotations

import csv
import json
import re
import subprocess
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ML_AGENT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ML_AGENT_DIR / "data"


def parse_js_sources() -> tuple[dict[str, Any], dict[str, Any]]:
    """Safely evaluate dist/schools-data.js and dist/exams-latex.js via Node vm."""
    node_script = r"""
    const fs = require('fs');
    const vm = require('vm');
    const path = require('path');
    const root = process.argv[1];
    const ctx = { window: {} };
    vm.runInNewContext(fs.readFileSync(path.join(root, 'dist', 'schools-data.js'), 'utf8'), ctx);
    vm.runInNewContext(fs.readFileSync(path.join(root, 'dist', 'exams-latex.js'), 'utf8'), ctx);
    process.stdout.write(JSON.stringify({
      data: ctx.window.STAT432_DATA,
      exams: ctx.window.STAT432_EXAMS_LATEX
    }));
    """
    proc = subprocess.run(
        ["node", "-e", node_script, str(PROJECT_ROOT)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    payload = json.loads(proc.stdout)
    return payload["data"], payload["exams"]


def parse_reexam_ratio(raw: str | None) -> float | None:
    if not raw or raw in {"暂无", "官方未公布"}:
        return None
    s = raw.strip().replace("：", ":")
    if "-" in s and "%" in s:
        nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", s)]
        if len(nums) >= 2:
            return round(sum(nums[:2]) / 2.0 / 100.0, 4)
    if ":" in s:
        parts = s.split(":")
        nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", parts[-1])]
        if nums:
            return round(nums[0], 4)
    if "%" in s:
        nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", s)]
        if nums:
            return round(nums[0] / 100.0, 4)
    nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", s)]
    return round(nums[0], 4) if nums else None


def parse_prelim_weight(raw: str | None) -> float | None:
    if not raw or raw in {"暂无", "官方未公布"}:
        return None
    s = raw.strip().replace("：", ":")
    if ":" in s:
        nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", s)]
        if len(nums) >= 2 and (nums[0] + nums[1]) > 0:
            return round(nums[0] / (nums[0] + nums[1]), 4)
    return None


def serialize_table(tbl: dict[str, Any] | None) -> str:
    if not tbl:
        return ""
    lines = []
    if tbl.get("caption"):
        lines.append(f"表格：{tbl['caption']}")
    headers = tbl.get("headers") or []
    rows = tbl.get("rows") or []
    if headers:
        lines.append("| " + " | ".join(str(h) for h in headers) + " |")
        lines.append("| " + " | ".join("---" for _ in headers) + " |")
    for r in rows:
        lines.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(lines)


def format_problem_text(school_names: list[str], exam_title: str, heading: str, prob: dict[str, Any]) -> str:
    parts = [
        f"真题来源：{' / '.join(school_names)}",
        f"试卷：{exam_title}",
        f"题型模块：{heading}",
        f"题号：{prob.get('no', '')}" + (f"（{prob['score']}）" if prob.get("score") else ""),
        f"题干：{prob.get('stem', '').strip()}",
    ]
    if prob.get("options"):
        parts.append("选项：\n" + "\n".join(str(o) for o in prob["options"]))
    if prob.get("table"):
        parts.append(serialize_table(prob["table"]))
    for t in prob.get("tables") or []:
        parts.append(serialize_table(t))
    if prob.get("subs"):
        sub_lines = []
        for sub in prob["subs"]:
            sc = f"（{sub['score']}）" if sub.get("score") else ""
            sub_lines.append(f"{sub.get('label', '')}{sc} {sub.get('text', '').strip()}")
            if sub.get("options"):
                sub_lines.append("\n".join("  " + str(o) for o in sub["options"]))
            if sub.get("table"):
                sub_lines.append(serialize_table(sub["table"]))
            for t in sub.get("tables") or []:
                sub_lines.append(serialize_table(t))
        parts.append("小题：\n" + "\n".join(sub_lines))
    return "\n".join(p for p in parts if p)


def build_all() -> dict[str, Any]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    raw_data, raw_exams = parse_js_sources()

    national_lines = raw_data.get("nationalLines", [])
    schools = raw_data.get("schools", [])

    display_to_id = {s["displayName"]: s["id"] for s in schools}
    exam_shared_users: dict[str, list[str]] = {k: [] for k in raw_exams}

    enriched_schools: list[dict[str, Any]] = []
    for s in schools:
        sid = s["id"]
        resolved_exam_id = None
        if sid in raw_exams:
            resolved_exam_id = sid
        elif s.get("examSharedFrom") and s["examSharedFrom"] in display_to_id:
            cand = display_to_id[s["examSharedFrom"]]
            if cand in raw_exams:
                resolved_exam_id = cand

        if resolved_exam_id and resolved_exam_id in exam_shared_users:
            exam_shared_users[resolved_exam_id].append(s["displayName"])

        st = s.get("stats2026") or {}
        cnt = st.get("count")
        adm_cnt = st.get("admittedCount")
        not_adm_cnt = st.get("notAdmittedCount")
        has_neg = bool(adm_cnt and not_adm_cnt and not_adm_cnt > 0)
        adm_rate = round(adm_cnt / cnt, 4) if (cnt and adm_cnt is not None and cnt > 0) else None

        enriched = {
            **s,
            "resolvedExamId": resolved_exam_id,
            "has2026Exam": resolved_exam_id is not None,
            "reexamRatioNum": parse_reexam_ratio(s.get("reexamRatio")),
            "prelimWeightNum": parse_prelim_weight(s.get("scoreWeight")),
            "hasNegativeLabels": has_neg,
            "cohortAdmittedRate": adm_rate,
        }
        enriched_schools.append(enriched)

    # Save national_lines.json and schools.json
    (DATA_DIR / "national_lines.json").write_text(
        json.dumps(national_lines, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (DATA_DIR / "schools.json").write_text(
        json.dumps(enriched_schools, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (DATA_DIR / "exams.json").write_text(
        json.dumps(raw_exams, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Build roster_samples.csv with leak-free pre-reexam features
    roster_rows: list[dict[str, Any]] = []
    skipped_waitlist = 0
    for s in enriched_schools:
        rt = s.get("rosterTable")
        st = s.get("stats2026")
        if not rt or not st or not rt.get("rows"):
            continue
        fmt = rt.get("format")
        list_type = rt.get("listType") or st.get("listType") or ""
        rows = rt["rows"]

        # Extract candidate totals first for empirical pre-reexam percentile ranking
        parsed_candidates = []
        for r in rows:
            status = r[-1]
            if status not in {"admitted", "not_admitted"}:
                if status == "waitlist":
                    skipped_waitlist += 1
                continue
            if fmt == "8col":
                seq, name_m, pol, eng, math_s, stat_s, total, _ = r
            elif fmt == "ecnu10":
                seq, name_m, pol, eng, math_s, stat_s, total, _re, _fin, _ = r
            elif fmt == "6col":
                seq, name_m, total, _re, _fin, _ = r
                pol = eng = math_s = stat_s = None
            else:
                continue
            parsed_candidates.append(
                {
                    "seq": seq,
                    "name_masked": name_m,
                    "pol": pol,
                    "eng": eng,
                    "math": math_s,
                    "stat432": stat_s,
                    "total": float(total),
                    "status": status,
                    "label": 1 if status == "admitted" else 0,
                }
            )

        if not parsed_candidates:
            continue

        totals_sorted = sorted(c["total"] for c in parsed_candidates)
        n_cand = len(parsed_candidates)
        c_min = float(st.get("minTotal") or totals_sorted[0])
        c_max = float(st.get("maxTotal") or totals_sorted[-1])
        c_med = float(st.get("medianTotal") or totals_sorted[n_cand // 2])
        c_avg = float(st.get("avgTotal") or sum(totals_sorted) / n_cand)
        c_avg_math = st.get("avgMath")
        c_avg_stat = st.get("avgStat432")
        span = max(c_max - c_min, 1.0)

        for c in parsed_candidates:
            tot = c["total"]
            # Pre-reexam percentile: fraction of reexam candidates strictly below or equal to tot
            rank_le = sum(1 for v in totals_sorted if v <= tot)
            pct_rank = round(rank_le / n_cand, 4)

            has_sub = 1 if (c["math"] is not None and c["stat432"] is not None and c_avg_math and c_avg_stat) else 0
            math_diff = round(float(c["math"]) - float(c_avg_math), 2) if has_sub else 0.0
            stat_diff = round(float(c["stat432"]) - float(c_avg_stat), 2) if has_sub else 0.0

            roster_rows.append(
                {
                    "school_id": s["id"],
                    "school_name": s["schoolName"],
                    "display_name": s["displayName"],
                    "region": s["region"],
                    "list_type": list_type,
                    "has_negative_labels": int(s["hasNegativeLabels"]),
                    "seq": c["seq"],
                    "name_masked": c["name_masked"],
                    "pol": c["pol"] if c["pol"] is not None else "",
                    "eng": c["eng"] if c["eng"] is not None else "",
                    "math": c["math"] if c["math"] is not None else "",
                    "stat432": c["stat432"] if c["stat432"] is not None else "",
                    "total": tot,
                    "status": c["status"],
                    "label": c["label"],
                    "cohort_min_total": c_min,
                    "cohort_max_total": c_max,
                    "cohort_median_total": c_med,
                    "cohort_avg_total": c_avg,
                    "cohort_count": st.get("count") or n_cand,
                    "cohort_admitted_count": st.get("admittedCount") or "",
                    "cohort_not_admitted_count": st.get("notAdmittedCount") or 0,
                    "cohort_adm_rate": s["cohortAdmittedRate"] if s["cohortAdmittedRate"] is not None else "",
                    "reexam_ratio_num": s["reexamRatioNum"] if s["reexamRatioNum"] is not None else 1.25,
                    "prelim_weight_num": s["prelimWeightNum"] if s["prelimWeightNum"] is not None else 0.6,
                    "is_math3": 1 if s.get("mathType") == "数三" else 0,
                    "is_eng1": 1 if s.get("englishType") == "英语一" else 0,
                    "delta_from_reexam_line": round(tot - c_min, 2),
                    "delta_from_median": round(tot - c_med, 2),
                    "delta_from_avg": round(tot - c_avg, 2),
                    "delta_from_max": round(tot - c_max, 2),
                    "norm_position_in_cohort": round((tot - c_min) / span, 4),
                    "cohort_percentile_rank": pct_rank,
                    "has_subscores": has_sub,
                    "math_diff_from_avg": math_diff,
                    "stat432_diff_from_avg": stat_diff,
                }
            )

    csv_path = DATA_DIR / "roster_samples.csv"
    if roster_rows:
        with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(roster_rows[0].keys()))
            writer.writeheader()
            writer.writerows(roster_rows)

    # Build RAG chunks (JSONL)
    chunks: list[dict[str, Any]] = []

    # 1. National lines overview chunk
    nl_lines = [
        f"{x['year']}年：A区总分线 {x['aTotal']}（单科100分线 {x['aSingle100']} / 150分线 {x['aSingle150']}），"
        f"B区总分线 {x['bTotal']}（单科100分线 {x['bSingle100']} / 150分线 {x['bSingle150']}）"
        for x in national_lines
    ]
    chunks.append(
        {
            "chunk_id": "national_lines_2019_2026",
            "chunk_type": "national_line",
            "school_id": "national",
            "school_name": "全国国家线",
            "display_name": "应用统计专硕（025200）历年国家线",
            "title": "2019-2026 年应用统计专硕国家线",
            "text": "2019-2026年经济学/应用统计专业学位国家线：\n" + "\n".join(nl_lines),
        }
    )

    # 2. School profile & style/strategy chunks
    for s in enriched_schools:
        st = s.get("stats2026") or {}
        cs = s.get("chartSeries") or {}
        line_s = cs.get("line") or {}
        bar_s = cs.get("bar") or {}
        hist_str = ""
        if line_s.get("years"):
            pairs = [
                f"{y}: 复试线{r}/录取最低{a if a is not None else '-'}"
                for y, r, a in zip(line_s["years"], line_s.get("reexam", []), line_s.get("admMin", []))
            ]
            hist_str += "历年分数线趋势：" + "；".join(pairs) + "\n"
        if bar_s.get("years"):
            bpairs = [
                f"{y}: 进复试{r}人/一志愿录取{f}人"
                for y, r, f in zip(bar_s["years"], bar_s.get("reexam", []), bar_s.get("first", []))
            ]
            hist_str += "历年人数趋势：" + "；".join(bpairs) + "\n"

        st_str = (
            f"2026招生统计（{st.get('listType', '暂无')}）："
            f"进入复试/名单人数 {st.get('count', '暂无')}，拟录取 {st.get('admittedCount', '暂无')}，"
            f"未录取 {st.get('notAdmittedCount', '暂无')}，复试最低分 {st.get('minTotal', '暂无')}，"
            f"拟录取最低分 {st.get('admittedMinTotal', '暂无')}，拟录取中位分 {st.get('admittedMedianTotal', '暂无')}，"
            f"平均分 {st.get('avgTotal', '暂无')}，最高分 {st.get('maxTotal', '暂无')}，"
            f"数学均分 {st.get('avgMath', '暂无')}，432均分 {st.get('avgStat432', '暂无')}。"
        ) if st else "2026招生统计：暂无公开名单数据。"

        profile_text = (
            f"院校方向：{s['displayName']}（{s['schoolName']}，地区：{s['region']}，学制：{s['duration']}，学费：{s['tuition']}，住宿：{s['dorm']}）\n"
            f"初试科目：{s['subjects']}（数学：{s['mathType']}，英语：{s['englishType']}）\n"
            f"初试参考书目：{s.get('prelimBooks', '暂无')}\n"
            f"复试比例与权重：复试比例 {s.get('reexamRatio', '暂无')}，初复试成绩占比 {s.get('scoreWeight', '暂无')}\n"
            f"复试科目：{s.get('reexamSubjects', '暂无')}\n"
            f"复试参考书：{s.get('reexamBooks', '暂无')}\n"
            f"{st_str}\n{hist_str}"
            f"真题覆盖情况：{'2026年真题已收录' if s['has2026Exam'] else '暂未收录2026年真题'}"
            + (f"（与{s['examSharedFrom']}共用试卷）" if s.get("examSharedFrom") else "")
        )
        chunks.append(
            {
                "chunk_id": f"profile_{s['id']}",
                "chunk_type": "school_profile",
                "school_id": s["id"],
                "school_name": s["schoolName"],
                "display_name": s["displayName"],
                "title": f"{s['displayName']} 报考信息与录取数据",
                "text": profile_text.strip(),
            }
        )

        style = (s.get("styleSummary") or "").strip()
        if style:
            diff_label = f"真题难度评分：{s['difficultyScore']}/100。" if s.get("difficultyScore") else ""
            chunks.append(
                {
                    "chunk_id": f"style_{s['id']}",
                    "chunk_type": "style_strategy",
                    "school_id": s["id"],
                    "school_name": s["schoolName"],
                    "display_name": s["displayName"],
                    "title": f"{s['displayName']} 真题风格与2027备考策略",
                    "text": f"院校：{s['displayName']}\n{diff_label}\n{style}",
                }
            )

    # 3. 2026 LaTeX exam problem-level chunks
    for eid, exam in raw_exams.items():
        users = exam_shared_users.get(eid) or [eid]
        title = exam.get("title", "")
        for sec_idx, sec in enumerate(exam.get("sections") or []):
            heading = sec.get("heading", "")
            for p_idx, prob in enumerate(sec.get("problems") or []):
                text = format_problem_text(users, title, heading, prob)
                chunks.append(
                    {
                        "chunk_id": f"exam_{eid}_s{sec_idx}_p{p_idx}",
                        "chunk_type": "exam_problem",
                        "school_id": eid,
                        "school_name": users[0].split(" · ")[0],
                        "display_name": " / ".join(users),
                        "shared_schools": users,
                        "title": f"{title} - {heading} 第{prob.get('no', p_idx + 1)}题",
                        "text": text,
                    }
                )

    chunks_path = DATA_DIR / "rag_chunks.jsonl"
    with chunks_path.open("w", encoding="utf-8") as f:
        for ch in chunks:
            f.write(json.dumps(ch, ensure_ascii=False) + "\n")

    summary = {
        "schools_count": len(enriched_schools),
        "schools_with_2026_exam": sum(1 for s in enriched_schools if s["has2026Exam"]),
        "unique_exams_count": len(raw_exams),
        "roster_rows_total": len(roster_rows),
        "roster_rows_competitive_30schools": sum(1 for r in roster_rows if r["has_negative_labels"] == 1),
        "skipped_waitlist_rows": skipped_waitlist,
        "rag_chunks_total": len(chunks),
        "rag_chunks_by_type": {
            t: sum(1 for c in chunks if c["chunk_type"] == t)
            for t in ["national_line", "school_profile", "style_strategy", "exam_problem"]
        },
    }
    (DATA_DIR / "dataset_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    info = build_all()
    print(json.dumps(info, ensure_ascii=False, indent=2))
