from typing import Optional

from pydantic import BaseModel, Field


class ReportSummary(BaseModel):
    """A lab report the patient already has, as text.

    The caller sends only what is relevant to the question being asked, not
    everything on file: a patient with forty reports does not want all of
    them weighed against a sore throat, and the endpoints stay stateless
    either way.
    """

    name: str = Field(..., max_length=200)
    date: Optional[str] = Field(None, max_length=40)
    # Whatever is readable: the doctor's notes on it, or text extracted from
    # the file. The model is told this may be partial.
    text: str = Field(..., max_length=4000)
    status: Optional[str] = Field(None, max_length=40)


class DoctorNote(BaseModel):
    """A note a doctor wrote on this patient's record."""

    title: str = Field(..., max_length=200)
    date: Optional[str] = Field(None, max_length=40)
    note: str = Field(..., max_length=4000)
    doctor_name: Optional[str] = Field(None, max_length=200)


_LABELS = {
    "en": {
        "reports": "Lab reports already on this patient's record:",
        "notes": "Notes written by doctors who have seen this patient:",
        "status": "status",
        "partial": (
            "These are extracts, not whole documents, and the patient may "
            "have others that are not listed. Treat them as background. "
            "Never state a value that does not appear above, and if "
            "something here matters, say which report or note it came from."
        ),
    },
    "ar": {
        "reports": "تحاليل موجودة بالفعل في سجل هذا المريض:",
        "notes": "ملاحظات كتبها أطباء عاينوا هذا المريض:",
        "status": "الحالة",
        "partial": (
            "هذه مقتطفات وليست مستندات كاملة، وقد يكون لدى المريض غيرها غير "
            "مذكور هنا. تعامل معها كخلفية. لا تذكر أي قيمة لا تظهر أعلاه، "
            "وإذا كان شيء منها مهماً فقل من أي تحليل أو ملاحظة جاء."
        ),
    },
}


def render(
    reports: Optional[list[ReportSummary]],
    notes: Optional[list[DoctorNote]],
    language: str = "en",
) -> str:
    """The records as text for the model, or an empty string when there are
    none."""
    reports = reports or []
    notes = notes or []
    if not reports and not notes:
        return ""

    labels = _LABELS.get(language, _LABELS["en"])
    lines: list[str] = []

    if reports:
        lines.append(labels["reports"])
        for r in reports:
            head = r.name
            if r.date:
                head += f" ({r.date})"
            if r.status:
                head += f" — {labels['status']}: {r.status}"
            lines.append(f"- {head}")
            lines.append(f"  {r.text.strip()}")

    if notes:
        if lines:
            lines.append("")
        lines.append(labels["notes"])
        for n in notes:
            head = n.title
            if n.date:
                head += f" ({n.date})"
            if n.doctor_name:
                head += f" — {n.doctor_name}"
            lines.append(f"- {head}")
            lines.append(f"  {n.note.strip()}")

    lines.append("")
    lines.append(labels["partial"])
    return "\n".join(lines)
