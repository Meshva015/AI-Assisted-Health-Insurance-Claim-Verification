"""Regex and rule-based NLP field extraction for health insurance claim documents.

Works on text from clean labelled PDFs (``Patient Name: ...``) as well as OCR text from real
form layouts (CMS-1500, itemized invoices, explanations of benefits, patient/premium statements).
Extraction is document-type aware, tolerant of common OCR noise, and never invents values:
a field that cannot be found is returned as ``None``.
"""

import re
from collections import Counter
from typing import Any, Dict, List, Optional

from src.helpers.date_parser import normalize_date_iso

# ----------------------------------------------------------------------------- shared regex
# Cents separator tolerates OCR slips such as "326:00" or "570.0 0".
MONEY = r"\$?\s*-?\s*((?:\d{1,3}(?:,\d{3})+|\d+)[.:]\d ?\d)"
DATE = r"(\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{2,4})"
CAPS_WORD = r"[A-Z][A-Z'\-]+"
CAPS_NAME = rf"{CAPS_WORD}(?: {CAPS_WORD}| [A-Z]\.?){{1,2}}"
ORG_SUFFIX_CAPS = (
    r"MEDICAL GROUP|MEDICAL CENTER|MEDICAL CENTRE|MULTISPECIALTY HOSPITAL|HOSPITAL|CLINIC|"
    r"HEALTH SYSTEM|HEALTHCARE|HEALTH CITY"
)
ORG_SUFFIX_TITLE = (
    r"Medical Group|Medical Center|Medical Centre|Multispecialty Hospital|Hospitals?|Clinic|Health City|"
    r"Healthcare|Heart Institute|Institute|Medical College(?: \([A-Z]+\))?"
)
ICD10 = r"[A-TV-Z]\d{2}\.\d{1,4}"
CPT = r"(?:\d{4,5}|[A-Z]\d{4})"
PLAN_ACRONYMS = {"PPO", "HMO", "EPO", "POS"}
# Form boilerplate that can sit on the same line right before an organisation name (e.g. CMS-1500 box 31/32).
ORG_LEADING_NOISE = {
    "OR", "OF", "THE", "AND", "FOR", "TO", "CREDENTIALS", "DEGREES", "INCLUDING", "INFO", "INFORMATION",
    "LOCATION", "BILL", "FROM", "BILLING", "PROVIDER", "FACILITY", "SERVICE", "SIGNATURE", "PHYSICIAN",
    "SUPPLIER", "NAME", "ADDRESS", "PAID", "AMOUNT", "DATE", "NO", "STATEMENT",
}


def _money(raw: Optional[str]) -> Optional[float]:
    """'1,234.50' -> 1234.5 (None if not parseable)."""
    if not raw:
        return None
    try:
        return round(float(raw.replace(",", "").replace("$", "").replace(" ", "").replace(":", ".")), 2)
    except ValueError:
        return None


def _iso_date(raw: Optional[str]) -> Optional[str]:
    """Normalize a date string to ISO-8601. Slash dates are read US-style (MM/DD/YYYY)."""
    if not raw:
        return None
    raw = raw.strip()
    m = re.fullmatch(r"(\d{1,2})/(\d{1,2})/(\d{2,4})", raw)
    if m:
        a, b, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        y = y + 2000 if y < 100 else y
        month, day = (a, b) if a <= 12 else (b, a)
        if 1 <= month <= 12 and 1 <= day <= 31:
            return f"{y:04d}-{month:02d}-{day:02d}"
        return None
    return normalize_date_iso(raw)


def _clean_value(value: str) -> str:
    """Trim OCR noise (table borders, underscores, stray punctuation) from the end of a value."""
    value = re.split(r"\s[_|]\s|\s\||\s{3,}", value)[0]
    return value.strip(" :-_|,.\t")


class FieldExtractor:
    """Extracts structured claim fields from cleaned document text."""

    # (doc_type, regex) pairs. A hit in the first lines (document title) weighs more.
    TITLE_SIGNATURES = {
        "claim_form": [r"health insurance claim form", r"\bcms[- ]?1500\b", r"document type:\s*claim form"],
        "explanation_of_benefits": [r"explanation of benefits"],
        "patient_statement": [r"patient statement"],
        "premium_statement": [r"premium statement"],
        "hospital_invoice": [
            r"invoice number",
            r"itemi[sz]ed",
            r"hospital (?:invoice|bill)",
            r"billing statement",
            r"patient account statement",
            r"document type:\s*hospital",
            r"medical services performed",
        ],
        "discharge_summary": [
            r"discharge summary",
            r"discharge instructions",
            r"clinical summary",
            r"document type:\s*discharge",
        ],
    }
    BODY_KEYWORDS = {
        "claim_form": ("nucc", "claimant", "claimed amount", "claim amount"),
        "hospital_invoice": ("total invoice", "total charges", "amount due", "bill from"),
        "discharge_summary": ("treatment given", "discharge date", "clinical summary"),
        "explanation_of_benefits": ("your claim at a glance", "plan paid"),
        "patient_statement": ("balance due", "please pay this amount"),
        "premium_statement": ("premium:", "total current balance"),
    }
    FILENAME_HINTS = {
        "claim_form": ("cms1500", "cms-1500", "claim_form", "claimform"),
        "hospital_invoice": ("invoice", "bill"),
        "discharge_summary": ("discharge",),
        "explanation_of_benefits": ("explanation_of_benefits", "eob"),
        "patient_statement": ("patient_statement",),
        "premium_statement": ("premium_statement",),
    }
    TITLE_LINES = 25

    # ------------------------------------------------------------------ classification
    @classmethod
    def classify_document_type(cls, text: str, file_name: str = "") -> str:
        """Infer the document type from title lines, body keywords and the file name."""
        lowered = text.lower()
        head = "\n".join(lowered.split("\n")[: cls.TITLE_LINES])
        name = file_name.lower()
        scores: Dict[str, float] = {}
        for doc_type, patterns in cls.TITLE_SIGNATURES.items():
            score = 0.0
            for pattern in patterns:
                if re.search(pattern, head):
                    score += 4
                elif re.search(pattern, lowered):
                    score += 1
            score += sum(1 for kw in cls.BODY_KEYWORDS.get(doc_type, ()) if kw in lowered)
            if any(hint in name for hint in cls.FILENAME_HINTS.get(doc_type, ())):
                score += 4
            scores[doc_type] = score
        best_type, best_score = max(scores.items(), key=lambda item: item[1])
        return best_type if best_score > 0 else "unknown"

    # ---------------------------------------------------------------------- helpers
    @staticmethod
    def _vote(values: list):
        """Most common value (ties -> earliest). Repeated/duplicated OCR lines vote out one-off slips."""
        if not values:
            return None
        counts = Counter(values)
        return max(counts, key=lambda v: (counts[v], -values.index(v)))

    @classmethod
    def _all(cls, patterns: List[str], text: str, flags: int = re.IGNORECASE | re.MULTILINE) -> List[str]:
        """All non-empty captures of the first pattern that matches anywhere in the text."""
        for pattern in patterns:
            values = [(m.group(1) or "").strip() for m in re.finditer(pattern, text, flags)]
            values = [v for v in values if v]
            if values:
                return values
        return []

    @classmethod
    def _first(cls, patterns: List[str], text: str, flags: int = re.IGNORECASE | re.MULTILINE):
        """Best capture (majority vote, ties earliest) of the first pattern that matches, else None."""
        return cls._vote(cls._all(patterns, text, flags))

    @staticmethod
    def _normalize_name(name: Optional[str]) -> Optional[str]:
        """'LAST, FIRST' -> 'First Last'; collapse whitespace; title-case."""
        if not name:
            return None
        cleaned = " ".join(name.strip().split())
        if "," in cleaned:
            last, first = [p.strip() for p in cleaned.split(",", 1)]
            if last and first:
                cleaned = f"{first} {last}"
        return cleaned.title() if cleaned else None

    @staticmethod
    def _title_org(name: Optional[str]) -> Optional[str]:
        if not name:
            return None
        name = " ".join(name.split())
        return name.title() if name.isupper() else name

    @staticmethod
    def _parse_amount(raw_amount: Optional[str]) -> Optional[float]:
        """Convert currency text (e.g. '$4,250.00') to float."""
        if not raw_amount:
            return None
        numeric = re.sub(r"[^\d.]", "", raw_amount.replace(",", ""))
        try:
            return round(float(numeric), 2) if numeric else None
        except ValueError:
            return None

    # ------------------------------------------------------------------ field groups
    @classmethod
    def _patient_name(cls, text: str) -> Optional[str]:
        raw = cls._first(
            [
                r"(?:Patient\s*Name|Name\s*of\s*Patient|Insured\s*Name)\s*[:\-]\s*(.+?)(?=\s{2,}|\s+(?:Primary|Diagnosis|Date|Policy|Member|Guarantor|Group)\b|$)",
            ],
            text,
        )
        if not raw:
            raw = cls._first(
                [
                    # CMS-1500 box 2: "LAST, FIRST M" on the line below the label
                    r"PATIENT\W?S\s*NAME(?:[^\n]*\n){1,3}?\s*([A-Z][A-Za-z'\-]+,\s*[A-Za-z'\-]+(?: [A-Z]\b)?)",
                    # EOB claim detail: "PATIENT: FIRST LAST"
                    rf"\bPATIENT:\s*({CAPS_NAME})(?=\s|$)",
                    # EOB letter: "Dear First Last,"
                    r"Dear\s+([A-Z][a-z'\-]+(?: [A-Z]\.?)?\s+[A-Z][a-z'\-]+)\s*,",
                    # EOB summary: "Claim: CLM-...\nFIRST LAST Date processed"
                    rf"Claim:\s*[A-Z]{{3}}-[\d-]+\s*\n\s*({CAPS_NAME})\s+Date\s+processed",
                    # Discharge summary header table: "Patient: MRN: DOB:\n\nFirst Last MRN-123 1982-09-30"
                    r"Patient:\s*MRN:\s*DOB:\s*\n+\s*([A-Z][a-z'\-]+(?: [A-Z]\.?)?(?: [A-Z][a-z'\-]+){1,2})\s+MRN-\d+",
                    # Premium statement: "Member: FIRST LAST |"
                    rf"\bMember:\s*({CAPS_NAME})\s*\|",
                    # Patient statement table: "PT-04217 FIRST LAST PROVIDER"
                    rf"\b[A-Z]{{2,3}}-\d{{4,}}\s+({CAPS_WORD} {CAPS_WORD}?)\s+[A-Z]{{3,}}",
                    # Invoice header: "<PROVIDER ORG> FIRST LAST MI-260416-04217"
                    rf"(?:GROUP|HOSPITAL|CLINIC|CENTER|CENTRE)\s+({CAPS_WORD} {CAPS_WORD}?)\s+[A-Z]{{2,4}}-\d{{5,}}",
                ],
                text,
                flags=re.MULTILINE,
            )
        return cls._normalize_name(_clean_value(raw)) if raw else None

    @classmethod
    def _provider_name(cls, text: str) -> Optional[str]:
        raw = cls._first(
            [
                r"(?:Hospital\s*Name|Facility\s*Name|Provider\s*Name)\s*[:\-]\s*(.+)",
                rf"\bPROVIDER:\s*({CAPS_NAME})(?=\s*(?:\n|$|CLAIM))",
            ],
            text,
        )
        if raw:
            return cls._title_org(_clean_value(raw))
        raw = cls._first(
            [rf"\b((?:[A-Z][A-Z&'\-]+ ){{1,4}}(?:{ORG_SUFFIX_CAPS}))\b"],
            text,
            flags=re.MULTILINE,
        )
        if raw:
            words = raw.split()
            while len(words) > 2 and words[0] in ORG_LEADING_NOISE:
                words.pop(0)
            raw = " ".join(words)
        raw = raw or cls._first(
            [rf"\b((?:[A-Z][a-z]+ ){{1,4}}(?:{ORG_SUFFIX_TITLE}))(?![A-Za-z0-9])"],
            text,
            flags=re.MULTILINE,
        )
        if not raw:
            # Hospital letterhead: the first line of a bill/summary is the facility name.
            first_line = next((ln.strip() for ln in text.split("\n") if ln.strip()), "")
            if re.fullmatch(r"[A-Z][A-Za-z.&' ]+(?: \([A-Z]+\))?", first_line) and not re.search(
                r"invoice|statement|summary|claim|bill|explanation|premium", first_line, re.IGNORECASE
            ) and len(first_line.split()) <= 6:
                raw = first_line
        return cls._title_org(raw)

    @classmethod
    def _insurer_and_plan(cls, text: str) -> tuple:
        insurer = cls._first(
            [
                r"(?:Primary\s*Insurance|Insurer|Insurance\s*Provider)\s*:\s*(.+?)(?=\s{2,}|\n|$)",
                rf"\b({CAPS_WORD}(?: {CAPS_WORD}){{0,2}} (?:HEALTH PLAN|INSURANCE|ASSURANCE))\b",
                r"\b((?:[A-Z][A-Za-z&]+ ){1,4}(?:Health Insurance|General Insurance|Allied Insurance))\b",
            ],
            text,
            flags=re.MULTILINE,
        )
        insurer = _clean_value(insurer) if insurer else None
        plan = cls._first([r"\b([A-Za-z]+ [A-Za-z]+ (?:PPO|HMO|EPO|POS))\b"], text, flags=re.IGNORECASE)
        if plan:
            plan = " ".join(w.upper() if w.upper() in PLAN_ACRONYMS else w.title() for w in plan.split())
        return cls._title_org(insurer), plan

    @classmethod
    def _identifiers(cls, text: str) -> Dict[str, Optional[str]]:
        # Member ID: most frequent LETTERS+DIGITS token (e.g. CHP0842719) - robust to one OCR slip.
        ids = Counter(re.findall(r"\b[A-Z]{2,4}\d{6,10}\b", text))
        member_id = ids.most_common(1)[0][0] if ids else None
        if member_id is None:
            member_id = cls._first([r"Member\s*ID\s*[:\-]\s*([A-Z0-9\-]+)"], text)

        group = cls._first(
            [r"\b(GRP-\d+)\b", r"\bGroup(?:\s*(?:No\.?|Number|#))?\s*[:#]\s*([A-Z0-9\-]+)"],
            text,
            flags=re.MULTILINE,
        )
        explicit_policy = cls._first(
            [
                r"(?:Policy\s*(?:Number|No\.?|ID|#)|Insurance\s*Policy\s*No\.?)\s*[:\-#]*\s*([A-Z0-9][A-Z0-9\-/]+)",
                r"Guarantor\s*No\s*[:\-]\s*([A-Z0-9\-/]+)",
            ],
            text,
        )
        policy_account = cls._first([r"\b(POL-\d{3,})\b"], text, flags=re.MULTILINE)
        if not policy_account:
            policy_account = cls._first([r"ACCOUNT\s*#:?[^A-Za-z0-9\n]*([A-Za-z]{2,4}-\d{4,})"], text)
            policy_account = policy_account.upper() if policy_account else None
        explicit_policy = explicit_policy.upper() if explicit_policy else None
        if policy_account and policy_account == explicit_policy:
            policy_account = None

        claim_id = cls._first([r"\b(CLM-\d{6}-\d{4,6})\b"], text, flags=re.MULTILINE) or cls._first(
            [r"\b((?!INV)[A-Z]{3}-\d{6}-\d{5})\b"], text, flags=re.MULTILINE
        )
        invoice_number = cls._first(
            [r"\b((?!CLM)[A-Z]{2,3}-\d{6}-\d{5})\b"], text, flags=re.MULTILINE
        )
        patient_account = cls._first([r"\b(PT-\d{3,})\b"], text, flags=re.MULTILINE)
        return {
            "member_id": member_id,
            # Policy number: an explicit "Policy Number" label wins; otherwise the member ID identifies the policy holder.
            "policy_number": explicit_policy or member_id,
            "policy_account": policy_account,
            "group_number": group,
            "claim_id": claim_id,
            "invoice_number": invoice_number,
            "patient_account": patient_account,
        }

    @classmethod
    def _service_lines(cls, text: str) -> List[Dict[str, Any]]:
        """Collect billed service lines from invoice, CMS-1500 and EOB layouts."""
        lines: List[Dict[str, Any]] = []
        # Invoice: "99213 Established patient office visit $250.00 $250.00"
        for m in re.finditer(
            rf"^({CPT})\s+(.+?)\s+\$?(\d[\d,]*\.\d{{2}})\s+\$?(\d[\d,]*\.\d{{2}})\s*$", text, re.MULTILINE
        ):
            lines.append(
                {
                    "code": m.group(1),
                    "description": _clean_value(m.group(2)),
                    "rate": _money(m.group(3)),
                    "charge": _money(m.group(4)),
                }
            )
        if lines:
            return lines
        # Patient-account statement: "05/22/2026 0260 IV Therapy $243.00" (CPT/revenue code + description + charge)
        seen = set()
        for m in re.finditer(
            rf"^{DATE}\s+({CPT})\s+(.+?)\s+\$?(\d[\d,]*\.\d{{2}})\s*$", text, re.MULTILINE
        ):
            key = (m.group(2), m.group(4))
            if key in seen:
                continue
            seen.add(key)
            lines.append(
                {
                    "code": m.group(2),
                    "description": _clean_value(m.group(3)),
                    "service_date": _iso_date(m.group(1)),
                    "charge": _money(m.group(4)),
                }
            )
        if lines:
            return lines
        # CMS-1500 box 24: "04 15 26 04/15 26 11 99213 | | | A 250.00 1 1999999976"
        for m in re.finditer(
            rf"^(\d{{2}})\s+(\d{{2}})\s+(\d{{2}})\s+\d{{2}}\s*[/,.\s]\s*\d{{2}}\s+\d{{2}}\s+([\dlI]{{2}})\s+({CPT})\b[^\n]*?"
            r"\b(\d{1,6})\s*[./:,]\s*(\d{2})\b",
            text,
            re.MULTILINE,
        ):
            lines.append(
                {
                    "code": m.group(5),
                    "service_date": _iso_date(f"{m.group(1)}/{m.group(2)}/{m.group(3)}"),
                    "charge": _money(f"{m.group(6)}.{m.group(7)}"),
                }
            )
        if lines:
            return lines
        # EOB table: "Office visit 04/15/2026 250.00 70.00 180.00 150.00 0.00 30.00 0.00 0.00 30.00"
        for m in re.finditer(
            rf"^([A-Za-z][A-Za-z /\-]+?)\s+{DATE}\s+((?:\$?-?[\d,]+\.\d{{2}}\s*){{3,}})$", text, re.MULTILINE
        ):
            amounts = [_money(a) for a in re.findall(r"-?[\d,]+\.\d{2}", m.group(3))]
            entry: Dict[str, Any] = {
                "description": m.group(1).strip(),
                "service_date": _iso_date(m.group(2)),
                "charge": amounts[0],
            }
            if len(amounts) >= 9:
                entry.update(
                    allowed=amounts[2], plan_paid=amounts[3], patient_responsibility=amounts[-1]
                )
            lines.append(entry)
        return lines

    @classmethod
    def _amounts(cls, text: str, doc_type: str, service_lines: List[Dict[str, Any]]) -> Dict[str, Optional[float]]:
        def money_after(patterns: List[str]) -> Optional[float]:
            return cls._vote([v for v in map(_money, cls._all(patterns, text)) if v is not None])

        total_invoice = money_after(
            [
                rf"(?:Total\s*Invoice\s*Amount|Total\s*Bill\s*Amount|Total\s*Billed\s*Charges|Invoice\s*Total)\s*[:\-]?\s*{MONEY}",
                rf"\bTOTAL\s+CHARGES\s*[:\-]?\s*{MONEY}",
            ]
        )
        claim_amount = money_after(
            [rf"(?:Claim\s*Amount|Claimed\s*Amount|Total\s*Claim\s*Amount|Amount\s*Claimed)\s*[:\-]?\s*{MONEY}"]
        )
        amount_paid = None

        if doc_type == "claim_form" and claim_amount is None:
            # Box 28/29 sit on the line below the "28. TOTAL CHARGE" header.
            m = re.search(r"TOTAL\s*CHARGE[^\n]*\n([^\n]*)", text, re.IGNORECASE)
            vals = [_money(v) for v in re.findall(r"(\d[\d,]*\.\d{2})", m.group(1))] if m else []
            if vals:
                claim_amount = vals[0]
                amount_paid = vals[1] if len(vals) > 1 else None
            elif service_lines:
                claim_amount = round(sum(l["charge"] for l in service_lines if l.get("charge") is not None), 2)
        if doc_type == "explanation_of_benefits" and claim_amount is None:
            claim_amount = money_after([rf"\bBilled:\s*{MONEY}", rf"CLAIM\s*TOTALS\s*{MONEY}"])
        if doc_type == "patient_statement" and claim_amount is None:
            claim_amount = money_after([rf"SERVICES\s+ON[^\n]*\n\s*\d{{1,2}}/\d{{1,2}}/\d{{2,4}}\s+[^\n$]*?{MONEY}"])
        if doc_type == "hospital_invoice" and total_invoice is None and service_lines:
            total_invoice = round(sum(l["charge"] for l in service_lines if l.get("charge") is not None), 2)

        if amount_paid is None:
            amount_paid = money_after(
                [
                    rf"Patient\s*payment\s*received[^\n$]*?{MONEY}",
                    rf"Patient\s*payment\s*-[^\n$]*?{MONEY}",
                ]
            )
            amount_paid = abs(amount_paid) if amount_paid is not None else None

        return {
            "total_invoice_amount": total_invoice,
            "claim_amount": claim_amount,
            "amount_paid": amount_paid,
            "plan_paid": money_after([rf"\bPlan\s*paid:\s*{MONEY}", rf"Health\s*Plan\s*payment[^\n$]*{MONEY}"]),
            "patient_responsibility": money_after(
                [
                    rf"Your\s*responsibility:\s*{MONEY}",
                    rf"Your\s*{MONEY}\s*responsibility",
                    rf"Total\s*patient\s*responsibility[^\n$]*{MONEY}",
                ]
            ),
            "balance_due": money_after(
                [rf"BALANCE\s*DUE:\s*{MONEY}", rf"Charges\s*less\s*patient\s*deposit\s*{MONEY}"]
            ),
            "premium_amount": money_after([rf"Pay\s*This\s*Amount:\s*{MONEY}"]) if doc_type == "premium_statement" else None,
        }

    @classmethod
    def _dates(cls, text: str, doc_type: str, service_lines: List[Dict[str, Any]]) -> Dict[str, Optional[str]]:
        def date_after(patterns: List[str]) -> Optional[str]:
            return cls._vote([d for d in map(_iso_date, cls._all(patterns, text)) if d])

        service = date_after(
            [
                rf"(?:Dates?\s*of\s*Service|Service\s*Date)\s*[:\-]?\s*{DATE}",
                rf"SERVICES\s+ON\s+{DATE}",
            ]
        )
        if not service and service_lines and service_lines[0].get("service_date"):
            service = service_lines[0]["service_date"]
        if not service and doc_type == "claim_form":  # box 14: date of current illness "04 15 26"
            m = re.search(r"DATE OF CURRENT ILLNESS[^\n]*\n(?:[^\n]*\n)?\s*(\d{2})\s+(\d{2})\s+(\d{2})\b", text)
            service = _iso_date(f"{m.group(1)}/{m.group(2)}/{m.group(3)}") if m else None

        admission = date_after(
            [rf"(?:Admission\s*Date|Date\s*of\s*Admission|Admit\s*Date|Admitted\s*On)\s*[:\-]\s*{DATE}"]
        )
        discharge = date_after(
            [rf"(?:Discharge\s*Date|Date\s*of\s*Discharge|Discharged\s*On)\s*[:\-]\s*{DATE}"]
        )
        if admission is None and discharge is None and service:
            admission = discharge = service  # single-day (outpatient) service

        period = re.search(
            rf"(?:Benefit\s*period|Coverage\s*(?:effective|period)|Policy\s*period)\s*[:\-]?\s*{DATE}\s*(?:-|–|to|through)\s*{DATE}",
            text,
            re.IGNORECASE,
        )
        policy_start = _iso_date(period.group(1)) if period else None
        policy_end = _iso_date(period.group(2)) if period else None
        policy_start = policy_start or date_after(
            [rf"(?:Policy\s*Start\s*Date|Coverage\s*Start|Effective\s*Date)\s*[:\-]\s*{DATE}"]
        )
        policy_end = policy_end or date_after(
            [rf"(?:Policy\s*End\s*Date|Coverage\s*End|Expiration\s*Date|Expiry\s*Date)\s*[:\-]\s*{DATE}"]
        )

        statement = date_after(
            [
                rf"STATEMENT\s*DATE\s*:?\s*{DATE}",
                rf"STATEMENT\s*DATE[^\n]*\n[^\n]*?{DATE}",
            ]
        )
        due = date_after(
            [
                rf"(?:PAYMENT\s*)?DUE\s*DATE\s*:?\s*{DATE}",
                rf"DATE\s+DUE\s*:?[^\n]*\n?[^\n]*?{DATE}",
            ]
        )
        return {
            "service_date": service,
            "admission_date": admission,
            "discharge_date": discharge,
            "policy_start_date": policy_start,
            "policy_end_date": policy_end,
            "invoice_date": date_after([rf"(?<!serv)ice\s*date\s*[:\-]\s*{DATE}"]),
            "processed_date": date_after([rf"(?:Date\s*processed|PROCESSED)\s*[:\-]?\s*{DATE}"]),
            "statement_date": statement,
            "due_date": due,
        }

    @classmethod
    def _diagnosis_and_treatment(cls, text: str, service_lines: List[Dict[str, Any]]) -> Dict[str, Optional[str]]:
        diagnosis = cls._first(
            [r"(?:Primary\s*Diagnosis|Final\s*Diagnosis|Diagnosis)\s*[:\-]\s*([^\n]+)"], text
        )
        if not diagnosis:
            # Discharge summary: "ADMISSION DIAGNOSIS\n\nOsteoarthritis of Knee (ICD-10: M17.9)"
            diagnosis = cls._first(
                [r"(?:ADMISSION|DISCHARGE|PRINCIPAL)\s*DIAGNOSIS\s*\n+\s*([^\n(]+?)\s*(?:\(|\n|$)"], text
            )
        diagnosis = _clean_value(diagnosis) if diagnosis else None
        if diagnosis:
            # "R53.83 - Other fatigue -_ A..." -> keep "<ICD code> - <description>" and drop OCR tail noise
            m = re.match(rf"({ICD10})\s*[-–]\s*([A-Za-z][A-Za-z ,'/()]*[A-Za-z)])", diagnosis)
            if m:
                diagnosis = f"{m.group(1)} - {m.group(2)}"
        code_match = re.search(ICD10, diagnosis or "") or re.search(ICD10, text)
        diagnosis_code = code_match.group(0) if code_match else None
        if not diagnosis_code:  # undotted codes such as "I10" are only trusted next to an "ICD-10" label
            labelled = re.search(r"ICD-?10(?:\s*Code)?\s*:\s*([A-TV-Z]\d{2}(?:\.\d{1,4})?)\b", text)
            diagnosis_code = labelled.group(1) if labelled else None
        if not diagnosis and diagnosis_code:
            diagnosis = diagnosis_code

        treatment = cls._first(
            [r"(?:Treatment\s*(?:Details|Given|Summary)|Procedure\s*Performed|Procedures)\s*[:\-]\s*([^\n]+)"],
            text,
        )
        if not treatment:
            treatment = cls._first([r"HOSPITAL\s*COURSE\s*\n+\s*([^\n]+(?:\n(?!\s*\n)[^\n]+)*)"], text)
            treatment = " ".join(treatment.split()) if treatment else None
        if not treatment and service_lines:
            parts = [f"{l.get('code', '')} {l.get('description', '')}".strip() for l in service_lines]
            treatment = "; ".join(p for p in parts if p) or None
        return {"diagnosis": diagnosis, "diagnosis_code": diagnosis_code, "treatment_details": treatment}

    # ---------------------------------------------------------------------- public API
    @classmethod
    def extract_fields(cls, cleaned_text: str, file_name: str = "") -> dict:
        """Extract all relevant claim fields from cleaned document text."""
        doc_type = cls.classify_document_type(cleaned_text, file_name)
        service_lines = cls._service_lines(cleaned_text)
        insurer, plan = cls._insurer_and_plan(cleaned_text)

        fields: Dict[str, Any] = {"document_type": doc_type}
        fields["patient_name"] = cls._patient_name(cleaned_text)
        fields["hospital_name"] = cls._provider_name(cleaned_text)
        fields.update(cls._identifiers(cleaned_text))
        fields["insurer_name"] = insurer
        fields["plan_name"] = plan
        fields.update(cls._dates(cleaned_text, doc_type, service_lines))
        fields.update(cls._diagnosis_and_treatment(cleaned_text, service_lines))
        fields.update(cls._amounts(cleaned_text, doc_type, service_lines))
        fields["service_lines"] = service_lines
        return fields
