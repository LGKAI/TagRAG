"""Rebuild Step 5.1 tables and figures from the frozen Kaggle run, offline."""

import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import stage4_evaluate as ev

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
EVAL = OUT / "evaluation"
DEST = OUT / "analysis"
JUDGES = ("qwen14b", "aya8b")
OVERALL = "Overall Winner"
NAMES = {
    "tagrag_full": "Full", "naiverag": "NaiveRAG", "lightrag": "LightRAG",
    "zeroshot": "Zero-shot", "tagrag_wo_chain": "w/o Chain",
    "tagrag_wo_fusion": "w/o Fusion", "tagrag_v1": "v1", "tagrag_v2": "v2",
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def load_votes(questions, methods, summary):
    models = summary["judge_models"]
    check(set(models) == set(JUDGES) and len(set(models.values())) == 2, "Judge models")
    votes = {}
    for pid, a, b in ev.DEFAULT_PAIRS:
        votes[pid] = {}
        for tag in JUDGES:
            path = EVAL / f"judge_{tag}_{pid}.jsonl"
            rows = ev.load_jsonl(path)
            by_id = {r["qid"]: r for r in rows}
            check(len(rows) == len(questions) and by_id.keys() == questions.keys(), path.name)
            for qid, q in questions.items():
                r = by_id[qid]
                expected = dict(pair_id=pid, method_a=a, method_b=b, judge_tag=tag,
                                judge_model=models[tag], group=q["group"], scope=q["scope"])
                check(all(r[k] == v for k, v in expected.items()), (path.name, qid))
                key = ev.checkpoint_key(q, methods, a, b, models[tag], 3800)
                check(key == r["input_hash"], f"Changed inputs: {pid}/{qid}")
                for side in ("forward", "backward"):
                    check(all(r[side][c]["Winner"] in ("Answer 1", "Answer 2")
                              for c in ev.CRITERIA), (pid, qid, side))
                check(ev._combine_swapped(r["forward"], r["backward"], a, b) == r["combined"],
                      f"Invalid ballot: {tag}/{pid}/{qid}")
            votes[pid][tag] = by_id
    return votes


def slices(questions):
    books = {r["doc_id"]: r["book_id"] for r in ev.load_jsonl(ROOT / "data/processed/corpus_docs.jsonl")}
    groups = {"all": list(questions)}
    for qid, q in questions.items():
        latest = max(books[doc] for doc in q["source_doc_ids"])
        check(latest in ("VPO_01", "VPO_02", "VPO_03"), qid)
        for name in ("group_" + q["group"], "scope_" + q["scope"], "latest_" + latest):
            groups.setdefault(name, []).append(qid)
    return groups


def pair_tables(votes, groups, summary):
    results = {}
    disagreements = []
    labels = {tag: [] for tag in JUDGES}
    for pid, a, b in ev.DEFAULT_PAIRS:
        expected = summary["layer2_pairwise_judge"][pid]
        results[pid] = {}
        for name, ids in groups.items():
            table = {}
            for tag in (*JUDGES, "pooled"):
                selected = JUDGES if tag == "pooled" else [tag]
                rows = [votes[pid][j][qid] for j in selected for qid in ids]
                stats = ev._summarize_judge_rows(rows, a, b)
                source = (expected["combined_across_judges"] if tag == "pooled"
                          else expected["per_judge"][tag])
                if not name.startswith("latest_"):
                    check(stats == source[name], (pid, name, tag))
                c = stats["criteria"][OVERALL]
                table[tag] = dict(n=len(rows), wins=c["strict_a_wins"], ties=c["ties_or_split"],
                                  losses=c["strict_b_wins"], score=c[f"{a}_win_pct"])
            results[pid][name] = table
        roles = {a: "A", b: "B", "Tie": "Tie"}
        for qid in groups["all"]:
            decisions = {}
            for tag in JUDGES:
                choice = votes[pid][tag][qid]["combined"][OVERALL]["decision"]
                labels[tag].append(roles[choice])
                decisions[tag] = choice
            if len(set(decisions.values())) > 1:
                disagreements.append(dict(pair=pid, qid=qid, **decisions))
    agreement = ev.compute_cohens_kappa(*labels.values())
    check(agreement == summary["global_inter_judge_agreement"][OVERALL], "Agreement drift")
    return results, disagreements


def fact_audit(questions, methods, auto):
    grounded = {qid: q for qid, q in questions.items() if q["group"] == "B"}
    audit = []
    for name, answers in methods.items():
        stats = auto[name]
        rows = {r["qid"]: r for r in stats["per_question"]}
        check(rows.keys() == grounded.keys() and len(stats["per_question"]) == 24, name)
        for qid, q in grounded.items():
            hits = 0
            for index, fact in enumerate(q["key_facts"], 1):
                score = ev.score_key_fact_lexical(fact, answers[qid]["answer"])
                hits += score["matched"]
                if name in ("naiverag", "tagrag_full"):
                    context = answers[qid]["retrieved_context"]
                    audit.append(dict(method=name, qid=qid, fact=index, **score,
                                      context_hit=ev.score_key_fact_lexical(fact, context)["matched"]))
            check(hits == rows[qid]["key_fact_lex_hits"], (name, qid))
        check(sum(r["key_fact_lex_hits"] for r in rows.values()) == stats["key_fact_lexical_hits"], name)
    return audit


def plot(pairs, auto, costs):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    teal, gold, navy = "#087F79", "#BA571B", "#193657"
    fig, ax = plt.subplots(figsize=(8, 4.1), layout="constrained")
    ax.axvline(50, color="#84909A", linestyle="--", linewidth=1)
    for i, (pid, a, b) in enumerate(ev.DEFAULT_PAIRS):
        row = pairs[pid]["all"]
        ax.plot([row[tag]["score"] for tag in JUDGES], [i, i], color="#BBC9D4", lw=3)
        for tag, label, color, mark in zip((*JUDGES, "pooled"), ("Qwen", "Aya", "Mean"),
                                           (teal, gold, navy), ("o", "s", "D")):
            ax.scatter(row[tag]["score"], i, color=color, marker=mark, label=label if i == 0 else None, zorder=3)
        ax.text(89, i, f"{row['pooled']['score']:.2f}%", va="center", color=navy)
    ax.set_yticks(range(7), [f"{NAMES[a]} vs {NAMES[b]}" for _, a, b in ev.DEFAULT_PAIRS])
    ax.invert_yaxis()
    ax.set_xlim(35, 100)
    ax.set_xlabel("Overall score of the first method (%) · 84 questions · split votes count as ½")
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1), ncol=3, frameon=False)
    fig.savefig(DEST / "judge_scores.png", dpi=300)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 4.4), sharey=True, layout="constrained")
    plot_order = [
        ("tagrag_hybrid_v2", "Hybrid v2", "#6531A6"),
        ("tagrag_hybrid", "Hybrid v1", "#C26D27"),
        ("tagrag_full", "Full", teal),
        ("naiverag", "NaiveRAG", navy),
        ("lightrag", "LightRAG", navy),
        ("zeroshot", "Zero-shot", navy),
        ("tagrag_wo_chain", "w/o Chain", navy),
        ("tagrag_wo_fusion", "w/o Fusion", navy),
        ("tagrag_v1", "v1", navy),
        ("tagrag_v2", "v2", navy),
    ]
    extra_stats: dict[str, dict] = {}
    for k, fname in (
        ("tagrag_hybrid", "tagrag_hybrid_stats.json"),
        ("tagrag_hybrid_v2", "tagrag_hybrid_v2_stats.json"),
    ):
        p = OUT / "inference" / fname
        if p.exists():
            extra_stats[k] = read(p)
    active = [(k, lbl, col) for k, lbl, col in plot_order if k in auto and (k in costs or k in extra_stats)]
    labels = [lbl for _, lbl, _ in active]
    colors = [col for _, _, col in active]

    def _idx_hours(k: str) -> float:
        if k in extra_stats:
            return (costs["tagrag_full"]["index_elapsed_sec"] + costs["naiverag"]["index_elapsed_sec"]) / 3600.0
        return costs[k]["index_elapsed_sec"] / 3600.0

    def _wall_sec(k: str) -> float:
        if k in extra_stats:
            return float(extra_stats[k]["wall_elapsed_sec"])
        return float(costs[k]["query_wall_elapsed_sec"])

    for ax, title, values, fmt in zip(
        axes,
        ["Lexical hits / 99", "Index time (h)", "Query wall-time (84q, s)"],
        [
            [auto[k]["key_fact_lexical_hits"] for k, _, _ in active],
            [_idx_hours(k) for k, _, _ in active],
            [_wall_sec(k) for k, _, _ in active],
        ],
        ["%.0f", "%.3g", "%.0f"],
    ):
        bars = ax.barh(labels, values, color=colors, height=.58)
        ax.bar_label(bars, fmt=fmt, padding=4)
        ax.set_xlim(0, max(values) * 1.28)
        ax.set_title(title, fontsize=11)
    axes[0].invert_yaxis()
    fig.savefig(DEST / "coverage_cost.png", dpi=300)
    plt.close(fig)


def report(pairs, auto, efficiency, audit, votes, disagreements):
    lines = ["# Step 5.1 — Kết quả định lượng trên ngữ liệu Hán–Việt", "",
             "## Độ phủ dữ kiện và chi phí", "",
             "24 câu B có 99 ý tham chiếu. Chi phí truy vấn tính trên cả 84 câu. Full là TagRAG v3.",
             "", "![Độ phủ và chi phí](coverage_cost.png)", "",
             "| Phương pháp | ROUGE-L F1 | BERTScore F1 | Cosine | KFR từ khóa /99 | KFR ngữ nghĩa /99 |",
             "|---|---:|---:|---:|---:|---:|"]
    for m, label in NAMES.items():
        r = auto[m]
        lines.append(f"| {label} | {r['rouge_l']['f1']:.4f} | {r['bertscore']['f1']:.4f} | "
                     f"{r['bge_m3_ref_cosine']:.4f} | {r['key_fact_lexical_hits']} | {r['key_fact_semantic_hits']} |")
    facts = {(r["method"], r["qid"], r["fact"]): r for r in audit}
    only = Counter()
    exclusive_context = Counter()
    for r in audit:
        other = "tagrag_full" if r["method"] == "naiverag" else "naiverag"
        if r["matched"] and not facts[other, r["qid"], r["fact"]]["matched"]:
            only[r["method"]] += 1
            exclusive_context[r["method"]] += r["context_hit"]
    shared = auto["naiverag"]["key_fact_lexical_hits"] - only["naiverag"]
    lines.extend(["", f"NaiveRAG và Full cùng khớp {shared} ý. NaiveRAG khớp riêng {only['naiverag']} ý, "
                  f"Full khớp riêng {only['tagrag_full']} ý. Cả hai cùng bỏ qua {99-shared-sum(only.values())} ý theo phép đo từ khóa.",
                  "", "Áp dụng cùng quy tắc từ khóa cho ngữ cảnh và câu trả lời của từng phương pháp.",
                  "", "| Phương pháp | Khớp cả hai | Chỉ ngữ cảnh | Chỉ câu trả lời | Không khớp |",
                  "|---|---:|---:|---:|---:|"])
    for m in ("naiverag", "tagrag_full"):
        counts = Counter((r["context_hit"], r["matched"]) for r in audit if r["method"] == m)
        lines.append(f"| {NAMES[m]} | {counts[1,1]} | {counts[1,0]} | {counts[0,1]} | {counts[0,0]} |")
    lines.extend(["", f"Trong {only['naiverag']} ý chỉ NaiveRAG khớp ở câu trả lời, "
                  f"{exclusive_context['naiverag']} ý cũng khớp trong ngữ cảnh của nó. "
                  "Chênh lệch đã xuất hiện ở dữ liệu đưa vào mô hình. Cần so sánh đoạn gốc với bản tóm tắt để xác định nguyên nhân.",
                  "", "Ngưỡng khớp là 45% từ khóa và tối thiểu một nửa số liệu nếu có. "
                  "Ngữ cảnh dài có thể khớp nhờ các từ nằm rải rác. Cần đọc nguồn để xác nhận nội dung, nhất là tên riêng và phủ định.",
                  "", "## Điểm Overall sau đảo vị trí", "", "![Điểm theo giám khảo](judge_scores.png)", "",
                  "Mỗi ô giám khảo ghi số thắng/hòa/thua của phương pháp đầu và điểm %. "
                  "Thắng đòi hỏi được chọn ở cả hai thứ tự. Hòa được 0,5 điểm. Mỗi cặp có 84 câu và 168 phiếu.",
                  "", "| Cặp | Qwen | Aya | Gộp | Thắng cả hai lượt | A (60) | B (24) | CROSS (24) |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for pid, a, b in ev.DEFAULT_PAIRS:
        row = pairs[pid]
        cells = [f"{NAMES[a]} vs {NAMES[b]}"]
        for tag in (*JUDGES, "pooled"):
            v = row["all"][tag]
            cells.append(f"{v['wins']}/{v['ties']}/{v['losses']} · {v['score']:.2f}%")
        cells.append(f"{100*v['wins']/v['n']:.2f}%")
        cells.extend(f"{row[k]['pooled']['score']:.2f}%" for k in ("group_A", "group_B", "scope_CROSS"))
        lines.append("| " + " | ".join(cells) + " |")
    chain = pairs["tagrag_full_vs_wo_chain"]["all"]
    fusion = pairs["tagrag_full_vs_wo_fusion"]["all"]
    lines.extend(["", "CROSS gồm câu liên sách thuộc cả A và B. Các cột nhóm đều là điểm gộp.",
                  "", f"Trước w/o Fusion, cả Qwen ({fusion['qwen14b']['score']}%) và Aya ({fusion['aya8b']['score']}%) "
                  f"đều cho Full trên 50%. Trước w/o Chain, Qwen ({chain['qwen14b']['score']}%) và Aya "
                  f"({chain['aya8b']['score']}%) nằm hai phía mốc 50%. Tác dụng của Chain còn chưa rõ. "
                  "Độ dài ngữ cảnh cũng thay đổi giữa các cấu hình nên khó quy chênh lệch cho riêng cấu trúc đồ thị.",
                  "", "## Độ nhạy với giám khảo", "",
                  "| Judge | Chọn vị trí 2 /1176 | Thiếu giải thích /1176 | Hòa /588 |",
                  "|---|---:|---:|---:|"])
    for tag in JUDGES:
        ballots = [r for pair in votes.values() for r in pair[tag].values()]
        raw = [r[side][OVERALL] for r in ballots for side in ("forward", "backward")]
        second = sum(r["Winner"] == "Answer 2" for r in raw)
        missing = sum(not r["Explanation"].strip() for r in raw)
        ties = sum(r["combined"][OVERALL]["decision"] == "Tie" for r in ballots)
        lines.append(f"| {tag} | {second} ({second/len(raw):.2%}) | {missing} | {ties} |")
    opposite = [r for r in disagreements if "Tie" not in (r["qwen14b"], r["aya8b"])]
    agreement = read(EVAL / "eval_summary.json")["global_inter_judge_agreement"][OVERALL]
    lines.extend(["", f"Đồng thuận Overall đạt {agreement['raw_agreement_pct']}% trên {agreement['n']} cặp câu hỏi và phương pháp "
                  f"(Cohen’s κ = {agreement['cohens_kappa']}). Aya thường chọn vị trí thứ hai nên khi đảo thứ tự, "
                  "nhiều phiếu cho mỗi bên nửa điểm. Vì hai lượt có thể chọn hai hệ thống khác nhau, hòa chưa chứng minh hai câu trả lời có chất lượng tương đương.",
                  "", f"Trong {len(disagreements)} bất đồng, {len(opposite)} trường hợp hai judge chọn hai phương pháp đối lập, "
                  f"{len(disagreements)-len(opposite)} trường hợp chỉ một judge hòa.",
                  "", "## Cập nhật tăng dần", "",
                  "Phân nhóm theo phiên bản đầu tiên chứa đủ tài liệu được gắn trong source_doc_ids. "
                  "Mỗi ô so sánh là điểm Overall của phiên bản mới hơn.",
                  "", "| Đủ nguồn từ | Câu | v2 vs v1 | v3 vs v2 |", "|---|---:|---:|---:|"])
    for i in range(1, 4):
        key = f"latest_VPO_0{i}"
        x = pairs["tagrag_v2_vs_v1"][key]["pooled"]
        y = pairs["tagrag_full_vs_v2"][key]["pooled"]
        lines.append(f"| v{i} | {x['n']//2} | {x['score']:.2f}% | {y['score']:.2f}% |")
    lines.extend(["", "VPO_01 là tập chung có thể so cả ba phiên bản. Với câu cần v3, cả v1 và v2 đều thiếu nguồn. "
                  "Tập tài liệu gắn nhãn chỉ mô tả nguồn tham chiếu, chưa chứng minh hệ thống đã lấy được chúng.",
                  "", "## Hiệu năng", "",
                  "| Phương pháp | Index (s) | Gọi LLM khi index | Token ngữ cảnh ước tính | TB (s/câu) | P95 (s) | Cả lô (s) |",
                  "|---|---:|---:|---:|---:|---:|---:|"])
    for m, label in NAMES.items():
        r = efficiency["methods"][m]
        lines.append(f"| {label} | {r['index_elapsed_sec']:.1f} | {r['index_llm_calls']} | "
                     f"{r['avg_context_est_tokens']:.0f} | {r['query_latency_avg_sec']:.2f} | "
                     f"{r['query_latency_p95_sec']:.2f} | {r['query_wall_elapsed_sec']:.1f} |")
    full = efficiency["methods"]["tagrag_full"]
    light = efficiency["methods"]["lightrag"]
    lines.extend(["", f"LightRAG cần {light['index_elapsed_sec']/full['index_elapsed_sec']:.2f} lần thời gian xây chỉ mục của Full. "
                  f"Ở bước truy vấn, độ trễ trung bình của Full cao hơn LightRAG {full['query_latency_avg_sec']-light['query_latency_avg_sec']:.2f} giây/câu.",
                  "", "Thời gian index của v3 cộng dồn ba vòng. Hai biến thể dùng lại index của Full. "
                  "Thời gian cả lô phụ thuộc số truy vấn chạy song song. TB và P95 đo độ trễ từng câu.",
                  "", "## Các phiếu cần đọc ở Step 5.2", ""])
    lines.extend(["- q_061 và q_082 · kiểm tra vì sao NaiveRAG khớp thêm ba ý ở mỗi câu.",
                  "- q_075 · cả hai giám khảo ưu tiên NaiveRAG nhưng Full khớp nhiều hơn một ý theo từ khóa.",
                  "- q_078 · kiểm tra bằng chứng Full bổ sung được khi mở rộng chuỗi nhãn.",
                  "- q_007 · đối chiếu tên Nguyễn Du với văn bản gốc và nhật ký gộp nhãn.",
                  "", "Các cặp có lựa chọn đối lập trực tiếp được liệt kê dưới đây. Ưu tiên q_080 vì hai cặp cùng bất đồng.", ""])
    for r in opposite:
        lines.append(f"- {r['qid']} · {r['pair']} · Qwen chọn {r['qwen14b']}, Aya chọn {r['aya8b']}.")
    return "\n".join(lines) + "\n"


def main():
    rows = ev.load_questions(ROOT / "data/eval/eval_questions.jsonl")
    methods = ev.discover_method_outputs(OUT)
    ev.validate_stage4_inputs(rows, methods)
    questions = {q["qid"]: q for q in rows}
    summary = read(EVAL / "eval_summary.json")
    metrics = read(EVAL / "eval_auto_metrics.json")
    efficiency = read(OUT / "efficiency/efficiency_comparison.json")
    check(metrics == summary["layer1_auto_metrics"], "Layer 1 mismatch")
    auto = metrics["methods"]
    check(set(NAMES).issubset(auto.keys()) and set(NAMES).issubset(methods.keys()) and set(NAMES).issubset(efficiency["methods"].keys()), "Core methods missing")
    votes = load_votes(questions, methods, summary)
    pairs, disagreements = pair_tables(votes, slices(questions), summary)
    audit = fact_audit(questions, methods, auto)
    markdown = report(pairs, auto, efficiency, audit, votes, disagreements)
    DEST.mkdir(exist_ok=True)
    plot(pairs, auto, efficiency["methods"])
    data = dict(pairs=pairs, disagreements=disagreements, facts=audit)
    (DEST / "quantitative.json").write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (DEST / "quantitative.md").write_text(markdown, encoding="utf-8")
    print(f"Verified {len(questions)} questions, {len(methods)} methods, {len(pairs)} pairs. Saved to {DEST}")


if __name__ == "__main__":
    main()
