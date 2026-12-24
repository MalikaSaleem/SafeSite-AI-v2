
import json
from groq import Groq

MODEL_NAME = "openai/gpt-oss-20b"


def generate_safety_report(inspection_data, language="English", api_key=None):

    def fallback_report():
        return (
            "SAFETY INSPECTION REPORT\n\n"
            "Groq AI report generation is unavailable.\n"
            "Inspection information:\n"
            + json.dumps(inspection_data, indent=2, ensure_ascii=False)
            + "\n\nPlease review uncertain and unassessed items manually."
        )

    if not api_key:
        return fallback_report()

    try:
        client = Groq(api_key=api_key)

        prompt = f"""
Create a professional construction safety inspection report.

Inspection data:
{json.dumps(inspection_data, ensure_ascii=False, indent=2)}

Report language: {language}

Include:
1. Inspection summary
2. Detected safety equipment
3. Missing equipment, only if explicitly confirmed
4. Uncertain or unassessed equipment
5. Safety warnings
6. Practical recommendations

Rules:
- Use only the supplied information.
- Never invent detections.
- Never treat uncertain or unassessed items as missing.
- Never assume an item is missing only because it was not detected.
- Clearly mention visual inspection limitations.
- Use simple professional language.
- If language is Urdu, write in Urdu script.
"""

        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {
                    "role": "system",
                    "content": "You are a responsible construction safety reporting assistant."
                },
                {"role": "user", "content": prompt}
            ],
            temperature=0.2,
            max_completion_tokens=1200
        )

        return response.choices[0].message.content
    except Exception as error:
        return f"Groq API Error: {str(error)}"
def generate_safety_guidance(inspection_data):

    ppe_guidance = {
        "helmet": (
            "Head injury risk.",
            "Verify that suitable safety helmets are worn."
        ),
        "safety_vest": (
            "Workers may be less visible to vehicles or machinery.",
            "Ensure workers wear reflective safety vests."
        ),
        "gloves": (
            "Hands may be exposed to cuts or abrasions.",
            "Check that suitable protective gloves are worn."
        ),
        "safety_shoes": (
            "Feet may be exposed to impact or sharp-object hazards.",
            "Verify appropriate protective footwear."
        ),
        "face_shield": (
            "Face may be exposed to sparks or flying particles.",
            "Check that a face shield is worn for this task."
        ),
        "goggles": (
            "Eyes may be exposed to dust or flying particles.",
            "Check whether suitable protective goggles are required."
        ),
        "ear_protection": (
            "Workers may be exposed to harmful noise.",
            "Assess noise levels and provide hearing protection when required."
        ),
        "safety_harness": (
            "Falls may be a risk when working at height.",
            "Assess work-at-height requirements and suitable fall protection."
        ),
        "safety_mask": (
            "Workers may be exposed to dust or airborne particles.",
            "Assess respiratory hazards and suitable respiratory protection."
        )
    }

    warnings = []
    recommendations = []
    uncertain = []
    unassessed = []

    aliases = {
        "vest": "safety_vest",
        "shoes": "safety_shoes",
        "harness": "safety_harness",
        "mask/respirator": "safety_mask"
    }

    for item, status in inspection_data.items():

        key = item.lower().replace(" ", "_")
        key = aliases.get(key, key)
        status = str(status).strip().lower()

        if key not in ppe_guidance:
            continue

        warning, recommendation = ppe_guidance[key]

        if status in ["missing", "absent", "partially missing", "potentially missing"]:
            warnings.append(f"{item}: {warning}")
            recommendations.append(f"{item}: {recommendation}")

        elif status in ["uncertain", "not detected"]:
            uncertain.append(item)

        elif status in ["not assessed", "unassessed"]:
            unassessed.append(item)

    return {
        "warnings": warnings,
        "recommendations": recommendations,
        "uncertain_items": uncertain,
        "unassessed_items": unassessed
    }


def save_report_as_txt(report, filename="safety_inspection_report.txt"):

    with open(filename, "w", encoding="utf-8") as file:
        file.write(report)

    return filename


def save_report_as_pdf(report, filename="safety_inspection_report.pdf"):

    from reportlab.lib.pagesizes import A4
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import inch
    from xml.sax.saxutils import escape

    document = SimpleDocTemplate(
        filename,
        pagesize=A4,
        rightMargin=50,
        leftMargin=50,
        topMargin=50,
        bottomMargin=50
    )

    styles = getSampleStyleSheet()
    story = []

    for line in report.split("\n"):
        if line.strip():
            story.append(Paragraph(escape(line), styles["Normal"]))
        else:
            story.append(Spacer(1, 0.15 * inch))

    document.build(story)

    return filename

import re

def save_report_as_pdf(report, filename="safety_inspection_report.pdf"):
    document = SimpleDocTemplate(
        filename,
        pagesize=A4,
        rightMargin=50,
        leftMargin=50,
        topMargin=50,
        bottomMargin=50
    )

    styles = getSampleStyleSheet()
    story = []

    for line in report.split("\n"):
        line = line.strip()

        if not line:
            story.append(Spacer(1, 0.12 * inch))
            continue

        line = re.sub(r'\*\*(.*?)\*\*', r'\1', line)

        if line.startswith("#"):
            line = re.sub(r'^#+\s*', '', line)
            story.append(Paragraph(escape(line), styles["Heading2"]))

        elif line.startswith("- "):
            bullet_text = "• " + line[2:]
            story.append(Paragraph(escape(bullet_text), styles["Normal"]))

        else:
            story.append(Paragraph(escape(line), styles["Normal"]))

    document.build(story)
    return filename
