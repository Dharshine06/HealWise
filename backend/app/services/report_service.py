import json
from datetime import datetime
from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable

REPORTS_DIR = Path("reports")
REPORTS_DIR.mkdir(exist_ok=True)

BLUE = colors.HexColor("#3B82F6")
GREEN = colors.HexColor("#22C55E")
PURPLE = colors.HexColor("#8B5CF6")
LIGHT = colors.HexColor("#F3F4F6")
ORANGE = colors.HexColor("#F97316")


def generate_health_report(user_name: str, user_email: str, health_type: str,
                            analysis: dict, session_id: int) -> str:
    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    filename = f"healwise_report_{session_id}_{ts}.pdf"
    filepath = REPORTS_DIR / filename
    doc = SimpleDocTemplate(str(filepath), pagesize=A4,
                             rightMargin=2*cm, leftMargin=2*cm, topMargin=2*cm, bottomMargin=2*cm)
    styles = getSampleStyleSheet()
    story = []

    title_style = ParagraphStyle("T", parent=styles["Title"], fontSize=22, textColor=BLUE, spaceAfter=4)
    sub_style = ParagraphStyle("S", parent=styles["Normal"], fontSize=10, textColor=colors.grey, spaceAfter=10)
    story.append(Paragraph("HealWise Health Report", title_style))
    story.append(Paragraph("AI-Powered Mental & Physical Health Companion", sub_style))
    story.append(HRFlowable(width="100%", thickness=2, color=BLUE, spaceAfter=10))

    info = [
        ["Patient", user_name, "Date", datetime.utcnow().strftime("%d %b %Y")],
        ["Email", user_email, "Session ID", f"#{session_id}"],
        ["Health Type", health_type.capitalize() + " Health", "By", "HealWise AI"],
    ]
    t = Table(info, colWidths=[3.5*cm, 6*cm, 3.5*cm, 5*cm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (0,-1), LIGHT), ("BACKGROUND", (2,0), (2,-1), LIGHT),
        ("FONTNAME", (0,0), (0,-1), "Helvetica-Bold"), ("FONTNAME", (2,0), (2,-1), "Helvetica-Bold"),
        ("FONTSIZE", (0,0), (-1,-1), 9), ("GRID", (0,0), (-1,-1), 0.5, colors.lightgrey),
        ("PADDING", (0,0), (-1,-1), 6),
    ]))
    story.append(t)
    story.append(Spacer(1, 0.4*cm))

    def section(text, colour):
        story.append(Paragraph(text, ParagraphStyle("H", parent=styles["Heading2"],
                                                     textColor=colour, fontSize=12, spaceBefore=10, spaceAfter=5)))

    def bullets(items):
        for item in items:
            story.append(Paragraph(f"• {item}",
                         ParagraphStyle("B", parent=styles["Normal"], fontSize=9, leftIndent=10, spaceAfter=3)))
        story.append(Spacer(1, 0.2*cm))

    section("Diagnosis Summary", BLUE)
    sev_col = {"mild": GREEN, "moderate": ORANGE, "severe": colors.red}.get(analysis.get("severity","mild"), GREEN)
    diag = [["Condition", analysis.get("condition","—")], ["Confidence", f"{analysis.get('confidence',0)}%"],
            ["Severity", analysis.get("severity","—").upper()]]
    if analysis.get("gad7_score") is not None:
        diag.append(["GAD-7", str(analysis["gad7_score"])])
    if analysis.get("phq_score") is not None:
        diag.append(["PHQ-9", str(analysis["phq_score"])])
    dt = Table(diag, colWidths=[4*cm, 13*cm])
    dt.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (0,-1), LIGHT), ("FONTNAME", (0,0), (0,-1), "Helvetica-Bold"),
        ("FONTSIZE", (0,0), (-1,-1), 9), ("GRID", (0,0), (-1,-1), 0.5, colors.lightgrey),
        ("PADDING", (0,0), (-1,-1), 6), ("TEXTCOLOR", (1,2), (1,2), sev_col),
    ]))
    story.append(dt)
    story.append(Spacer(1, 0.3*cm))
    story.append(Paragraph(analysis.get("description",""), styles["Normal"]))

    if analysis.get("warning"):
        story.append(Paragraph(f"WARNING: {analysis['warning']}",
                     ParagraphStyle("W", parent=styles["Normal"], textColor=colors.red,
                                    fontSize=9, spaceBefore=8)))

    def load(f): return json.loads(f) if isinstance(f, str) else (f or [])

    section("Identified Symptoms", PURPLE)
    bullets(load(analysis.get("symptoms")))
    section("Recommendations", BLUE)
    bullets(load(analysis.get("recommendations")))
    section("Home & Ayurvedic Remedies", GREEN)
    bullets(load(analysis.get("home_remedies")))
    section("Dietary Suggestions", ORANGE)
    bullets(load(analysis.get("diet_suggestions")))
    section("Emergency Contacts (India)", colors.red)
    bullets(["108 – Medical Emergency", "9152987821 – iCall Mental Health", "1800-599-0019 – Vandrevala (24x7)"])

    story.append(Spacer(1, 0.5*cm))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.lightgrey))
    story.append(Paragraph("Disclaimer: HealWise is informational only and does NOT replace professional medical advice.",
                            ParagraphStyle("D", parent=styles["Normal"], fontSize=7, textColor=colors.grey)))

    doc.build(story)
    return str(filepath)
