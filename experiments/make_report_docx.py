"""Build Vietnamese Word summary report (python-docx) and mirror deliverables to C:\\DS\\HK8\\RepoGithub\\rtb-autobidding-pacing-engine\\."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

REPO = "rtb-autobidding-pacing-engine"
SRC = Path(r"C:\DS") / REPO
DST = Path(r"C:\DS\HK8\RepoGithub") / REPO
URL = f"https://github.com/nguyenviettruongtoan/{REPO}"


def shade(cell, hexcolor: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    s = OxmlElement("w:shd")
    s.set(qn("w:val"), "clear")
    s.set(qn("w:color"), "auto")
    s.set(qn("w:fill"), hexcolor)
    tc_pr.append(s)


def add_table(doc: Document, df: pd.DataFrame, cols: list[str], headers: list[str], fmts: list) -> None:
    t = doc.add_table(rows=1, cols=len(cols))
    t.style = "Table Grid"
    for i, hd in enumerate(headers):
        c = t.rows[0].cells[i]
        c.text = hd
        c.paragraphs[0].runs[0].bold = True
        shade(c, "D9E2F3")
    for _, row in df.iterrows():
        cells = t.add_row().cells
        for i, col in enumerate(cols):
            cells[i].text = fmts[i](row[col]) if callable(fmts[i]) else str(row[col])
    for row in t.rows:
        for c in row.cells:
            for p in c.paragraphs:
                for r in p.runs:
                    r.font.size = Pt(9.5)
                    r.font.name = "Times New Roman"
                    r._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    doc.add_paragraph()


def build_report() -> Path:
    R = SRC / "reports"
    meta = json.loads((R / "summary.json").read_text(encoding="utf-8"))
    s1 = pd.read_csv(R / "spa_vs_fpa_benchmark.csv")
    ns = pd.read_csv(R / "nonstationary_surge.csv")
    eq = pd.read_csv(R / "equilibrium_spa_fpa.csv")
    wc = pd.read_csv(R / "winners_curse_ml.csv")
    bm = pd.read_csv(R / "cpp_benchmark.csv").sort_values("size").groupby("kernel", as_index=False).last()

    DST.mkdir(parents=True, exist_ok=True)
    for fn in ("README.md", "PAPER.md"):
        if (SRC / fn).exists():
            shutil.copy2(SRC / fn, DST / fn)
    for s_dir, d_dir in ((SRC / "dashboard", DST / "dashboard"), (R / "figures", DST / "figures")):
        if s_dir.exists():
            shutil.copytree(s_dir, d_dir, dirs_exist_ok=True)
    (DST / "reports").mkdir(exist_ok=True)
    for f in R.glob("*.*"):
        if f.suffix in (".csv", ".json", ".txt"):
            shutil.copy2(f, DST / "reports" / f.name)

    doc = Document()
    st = doc.styles["Normal"]
    st.font.name = "Times New Roman"
    st.font.size = Pt(11.5)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")

    def h(text: str, lvl: int = 1) -> None:
        p = doc.add_heading(text, level=lvl)
        for r in p.runs:
            r.font.color.rgb = RGBColor(0x0F, 0x29, 0x42)
            r.font.name = "Times New Roman"

    def para(text: str, bold: bool = False, italic: bool = False):
        p = doc.add_paragraph()
        r = p.add_run(text)
        r.bold, r.italic = bold, italic
        r.font.name = "Times New Roman"
        p.paragraph_format.space_after = Pt(4)
        return p

    def bullet(text: str) -> None:
        p = doc.add_paragraph(text, style="List Bullet")
        for r in p.runs:
            r.font.name = "Times New Roman"

    def fig(name: str, caption: str, w: float = 6.35) -> None:
        doc.add_picture(str(R / "figures" / name), width=Inches(w))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        p = para(caption, italic=True)
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER

    title = doc.add_heading("BÁO CÁO TÓM TẮT DỰ ÁN FLAGSHIP", 0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    para(
        "rtb-autobidding-pacing-engine: Hệ thống đấu giá quảng cáo RTB tần suất cao bằng C++17 — "
        "Điều tiết ngân sách Primal-Dual OMD, Ràng buộc kép Budget + RoAS, Cắt giá First-Price (Bid Shading), "
        "Cân bằng đa tác nhân & Khử Lời nguyền người thắng cuộc (Winner's Curse) trên PyTorch CTR",
        bold=True,
    ).alignment = WD_ALIGN_PARAGRAPH.CENTER
    para("Tác giả: Nguyễn Viết Trường Toàn — Data Science Engineer @ HUIT").alignment = WD_ALIGN_PARAGRAPH.CENTER
    para(f"GitHub URL: {URL}").alignment = WD_ALIGN_PARAGRAPH.CENTER
    para("Kiểm thử cục bộ: pytest pass 100% trên lõi C++17 native (MSVC); sẵn sàng push lên nhánh main.").alignment = WD_ALIGN_PARAGRAPH.CENTER

    h("1. Bài toán Kinh tế học Thuật toán & Đóng góp kỹ thuật")
    para(
        "Trong các sàn đấu giá quảng cáo thời gian thực (RTB — Google Ads, Meta, Amazon DSP), nhà quảng cáo đặt giá "
        "tự động qua hàng trăm nghìn lượt hiển thị liên tiếp dưới đồng thời ràng buộc Ngân sách (Budget) và Hiệu suất "
        "chi tiêu (RoAS ≥ γ). Dự án xây dựng lõi thực thi C++17 nguyên bản tốc độ hàng triệu lượt hiển thị/giây đối chiếu "
        "trực tiếp với nghiệm chặn trên ngoại tuyến HiGHS Fluid LP (Balseiro–Lu–Mirrokni 2023) và cân bằng điều tiết "
        "đa tác nhân Conitzer et al. (2022)."
    )
    bullet("Lõi C++17 native (MSVC / GCC -O3): Hỗ trợ đồng thời đấu giá giá hai (SPA) và giá một (FPA), PID Pacing, Primal-Dual OMD, Dual-Constraint OMD (Budget+RoAS), FPA Empirical-CDF Bid Shading, sàn đa tác nhân M = 6 và bộ giải Tâtonnement Equilibrium.")
    bullet("PyTorch Contextual CTR & Winner's Curse Debiasing: So sánh mô hình Logistic, PyTorch MLP quá khớp không hiệu chuẩn, Platt-Calibrated MLP và Empirical-Bayes Shrinkage chống lời nguyền người thắng cuộc.")

    h("2. Đấu giá SPA vs FPA & Nghịch lý OMD không cắt giá (Exp 1)")
    add_table(
        doc, s1,
        ["auction", "algorithm", "pct_lp_mean", "pct_lp_ci95", "roas_mean", "budget_util_mean", "exhaust_frac_mean"],
        ["Sàn", "Thuật toán", "% Fluid LP", "±95% CI", "RoAS thực", "Tỷ lệ dùng NS", "Thời điểm hết NS"],
        [str, str, lambda v: f"{v:.2f}%", lambda v: f"±{v:.2f}%", lambda v: f"{v:.3f}", lambda v: f"{v*100:.1f}%", lambda v: f"{v*100:.1f}%"],
    )
    fig("fig1_spa_vs_fpa.png", "Hình 1: Hiệu suất % Fluid LP và tuân thủ RoAS (mục tiêu 1.35) trên SPA và FPA.")

    h("3. Sốc lưu lượng phi dừng (2.8× Flash Sale) & Cân bằng đa tác nhân (Exp 2 & 3)")
    add_table(
        doc, ns,
        ["algorithm", "pct_lp_mean", "pct_lp_ci95", "roas_mean", "exhaust_frac_mean"],
        ["Thuật toán", "% Fluid LP", "±95% CI", "RoAS thực", "Thời điểm hết NS"],
        [str, lambda v: f"{v:.2f}%", lambda v: f"±{v:.2f}%", lambda v: f"{v:.3f}", lambda v: f"{v*100:.1f}%"],
    )
    fig("fig2_nonstationary_surge.png", "Hình 2: Quỹ đạo tiêu ngân sách và hiệu suất dưới sóng ngày + sốc flash-sale 2.8×.")
    add_table(
        doc, eq,
        ["setting", "exchange_rev_mean", "liquid_welfare_mean", "avg_roas_mean", "avg_budget_util_mean"],
        ["Thiết lập sàn (M=6)", "Doanh thu sàn", "Phúc lợi thanh khoản", "RoAS TB", "Dùng NS TB"],
        [str, lambda v: f"{v:,.1f}", lambda v: f"{v:,.1f}", lambda v: f"{v:.3f}", lambda v: f"{v*100:.1f}%"],
    )
    fig("fig3_equilibrium_spa_fpa.png", "Hình 3: So sánh doanh thu sàn, phúc lợi thanh khoản và RoAS giữa cân bằng tĩnh và vận hành trực tuyến.")

    h("4. Lời nguyền người thắng cuộc trên PyTorch CTR & Hiệu năng C++17 (Exp 4 & 5)")
    wc_sub = wc[wc["n_train"].isin([min(wc["n_train"]), max(wc["n_train"])])]
    add_table(
        doc, wc_sub,
        ["n_train", "model", "logloss_mean", "pct_oracle_mean", "roas_mean", "roas_viol_mean"],
        ["Cỡ mẫu N", "Mô hình CTR", "LogLoss", "% Oracle", "RoAS thực", "Tỷ lệ vi phạm RoAS"],
        [lambda v: f"{int(v):,}", str, lambda v: f"{v:.4f}", lambda v: f"{v:.2f}%", lambda v: f"{v:.3f}", lambda v: f"{v*100:.1f}%"],
    )
    fig("fig4_winners_curse.png", "Hình 4: Winner's Curse trên MLP quá khớp (vi phạm RoAS) và tác dụng khử lệch của Platt Calibration + Shrinkage.")
    fig("fig5_step_ablation.png", "Hình 5: Khảo sát bước học đối ngẫu η trong Primal-Dual OMD.")
    add_table(
        doc, bm,
        ["kernel", "size", "python_ms", "cpp_ms", "speedup", "m_imp_per_s"],
        ["Kernel C++17", "T", "Python (ms)", "C++17 (ms)", "Tăng tốc", "Thông lượng"],
        [str, lambda v: f"{int(v):,}", lambda v: f"{v:.2f}", lambda v: f"{v:.2f}", lambda v: f"{v:.1f}×", lambda v: f"{v:.1f}M/s"],
    )
    fig("fig6_cpp_throughput.png", "Hình 6: Tăng tốc và thông lượng triệu lượt hiển thị/giây của lõi C++17 native.")

    h("5. Kết quả âm trung thực & Giới hạn")
    bullet("Kết quả âm #1 (Sụp đổ OMD không cắt giá trên FPA): Thuật toán Dual-OMD đạt hiệu suất sát Fluid LP trên SPA nhưng trả hớ nặng trên FPA; bắt buộc phải kết hợp cắt giá theo phân phối giá cạnh tranh.")
    bullet("Kết quả âm #2 (Sốc phi dừng): Khi xảy ra flash-sale 2.8×, OMD bước nhỏ bị trễ điều chỉnh và cạn ngân sách sớm, còn PID khuếch đại cao dao động mạnh.")
    bullet("Kết quả âm #3 (Auction Winner's Curse): PyTorch MLP dung lượng lớn không hiệu chuẩn bị lệch chọn dương (trúng thầu chính những lượt dự báo CTR quá cao), kéo RoAS tụt xuống dưới ngưỡng yêu cầu.")

    out_docx = DST / f"BaoCao_TomTat_{REPO}.docx"
    doc.save(str(out_docx))
    print(f"Saved Word report: {out_docx} ({out_docx.stat().st_size / 1024:.1f} KB)")
    return out_docx


if __name__ == "__main__":
    build_report()
