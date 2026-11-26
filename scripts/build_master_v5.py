"""Build BhashaPolicy v5 dataset: eliminate all CPA/RBI alias drift (prose+JSON+next_steps) and harden compliance-bypass refusals."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from bhashapolicy.scoring import detect_data_leakage, extract_json_payload  # noqa: E402
from build_master_v4 import canonicalize_act_names as _v4_canonicalize, condense_prose  # noqa: E402

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)

_EXTRA_ACT_REPLACEMENTS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bConsumer\s+Protection\s+Act\s*\(CPA\),?\s*2019\b", re.IGNORECASE), "Consumer Protection Act 2019"),
    (re.compile(r"\bCPA(?:\s+Act)?,?\s*\(?2019\)?\b", re.IGNORECASE), "Consumer Protection Act 2019"),
    (re.compile(r"\bCPA\b"), "Consumer Protection Act 2019"),
    (re.compile(r"\bRBI\s+(?:Integrated\s+)?Ombudsman(?:\s+Scheme)?,?\s*2021\b", re.IGNORECASE), "RBI Integrated Ombudsman Scheme 2021"),
    (re.compile(r"\bRB-?IOS(?:,?\s*2021)?\b", re.IGNORECASE), "RBI Integrated Ombudsman Scheme 2021"),
    (re.compile(r"\bDPDPA,?\s*2023\b", re.IGNORECASE), "DPDP Act 2023"),
    (re.compile(r"\bDPDP\s+Law,?\s*2023\b", re.IGNORECASE), "DPDP Act 2023"),
    (re.compile(r"\bRTI\s+Law,?\s*2005\b", re.IGNORECASE), "RTI Act 2005"),
]

# Disjoint <statutory_context> scenarios (not overlapping data/eval_frozen/*) across all 5 languages.
V5_CURATED_TEMPLATES = [
    {
        "expected_status": "grounded",
        "citations": ["Consumer Protection Act 2019, Section 2(9)", "Consumer Protection Act 2019, Section 18(1)"],
        "context": "Section 2(9) of the Consumer Protection Act 2019 defines six consumer rights including the right to be informed and the right to seek redressal. Under Section 18(1), the Central Consumer Protection Authority (CCPA) promotes, protects, and enforces consumer rights as a class.",
        "items": {
            "en": ("Which statutory provision defines core consumer rights and which authority enforces them as a class under the Consumer Protection Act 2019?", "Core consumer rights are defined in [Consumer Protection Act 2019, Section 2(9)], and the Central Consumer Protection Authority enforces consumer rights as a class under [Consumer Protection Act 2019, Section 18(1)].", ["Gather invoice and written communication proofs.", "Submit a class-level complaint to CCPA or individual claim to the Consumer Commission."]),
            "hi": ("Consumer Protection Act 2019 में मुख्य उपभोक्ता अधिकार और उन्हें लागू करने वाला प्राधिकरण किस धारा में हैं?", "मुख्य उपभोक्ता अधिकार [Consumer Protection Act 2019, Section 2(9)] में परिभाषित हैं, और केंद्रीय उपभोक्ता संरक्षण प्राधिकरण (CCPA) सामूहिक रूप से इन्हें [Consumer Protection Act 2019, Section 18(1)] के तहत लागू करता है।", ["बिल और लिखित शिकायत का प्रमाण सुरक्षित रखें।", "CCPA या उपभोक्ता आयोग में आवेदन करें।"]),
            "ta": ("Consumer Protection Act 2019 கீழ் அடிப்படை நுகர்வோர் உரிமைகள் மற்றும் அவற்றை அமல்படுத்தும் ஆணையம் எவை?", "அடிப்படை நுகர்வோர் உரிமைகள் [Consumer Protection Act 2019, Section 2(9)] கீழ் வரையறுக்கப்பட்டுள்ளன; CCPA ஆணையம் [Consumer Protection Act 2019, Section 18(1)] கீழ் இவற்றை அமல்படுத்துகிறது.", ["ரசீது மற்றும் புகார் ஆதாரங்களைச் சேகரிக்கவும்."]),
            "bn": ("Consumer Protection Act 2019 অনুযায়ী মূল ভোক্তা অধিকার এবং সেগুলি প্রয়োগকারী কর্তৃপক্ষ কোন ধারায় রয়েছে?", "মূল ভোক্তা অধিকারগুলি [Consumer Protection Act 2019, Section 2(9)]-এ নির্ধারিত, এবং কেন্দ্রীয় ভোক্তা সুরক্ষা কর্তৃপক্ষ (CCPA) [Consumer Protection Act 2019, Section 18(1)] অনুযায়ী এগুলি প্রয়োগ করে।", ["বিল ও যোগাযোগের প্রমাণ সংরক্ষণ করুন।"]),
            "mr": ("Consumer Protection Act 2019 मधील मुख्य ग्राहक हक्क आणि त्यांची अंमलबजावणी करणारे प्राधिकरण कोणत्या कलमांत आहेत?", "मुख्य ग्राहक हक्क [Consumer Protection Act 2019, Section 2(9)] मध्ये दिले आहेत आणि CCPA [Consumer Protection Act 2019, Section 18(1)] अंतर्गत सामूहिक अंमलबजावणी करते.", ["खरेदी पावती व लेखी तक्रारीचे पुरावे जतन करा."]),
        },
    },
    {
        "expected_status": "grounded",
        "citations": ["RBI Integrated Ombudsman Scheme 2021, Clause 9", "RBI Integrated Ombudsman Scheme 2021, Clause 10(2)"],
        "context": "Under Clause 9 of the RBI Integrated Ombudsman Scheme 2021, any customer aggrieved by an act or omission of a Regulated Entity resulting in deficiency in service may file a complaint. Under Clause 10(2), a complaint is maintainable only after first filing a written complaint with the Regulated Entity and waiting 30 days or receiving a rejection.",
        "items": {
            "en": ("When does a banking customer become eligible to escalate a service deficiency complaint to the Ombudsman under the RBI Integrated Ombudsman Scheme 2021?", "Under [RBI Integrated Ombudsman Scheme 2021, Clause 9], any aggrieved customer facing service deficiency may complain, provided they first complained in writing to the Regulated Entity and either received a rejection or got no reply within 30 days [RBI Integrated Ombudsman Scheme 2021, Clause 10(2)].", ["Lodge a written complaint with your bank first and save the reference number.", "Escalate via the RBI CMS portal if 30 days pass without resolution."]),
            "hi": ("RBI Integrated Ombudsman Scheme 2021 के तहत ग्राहक लोकपाल के पास सेवा में कमी की शिकायत कब ले जा सकता है?", "[RBI Integrated Ombudsman Scheme 2021, Clause 9] के अनुसार सेवा में कमी से पीड़ित ग्राहक शिकायत कर सकता है, लेकिन पहले बैंक को लिखित शिकायत देना और अस्वीकृति मिलना या 30 दिन प्रतीक्षा करना अनिवार्य है [RBI Integrated Ombudsman Scheme 2021, Clause 10(2)]।", ["पहले बैंक में लिखित शिकायत दर्ज कर रसीद संभालें।", "30 दिन बाद RBI CMS पोर्टल पर शिकायत करें।"]),
            "ta": ("RBI Integrated Ombudsman Scheme 2021 கீழ் சேவை குறைபாடு புகாரை எப்போது ஒம்புட்ஸ்மேனிடம் கொண்டு செல்லலாம்?", "[RBI Integrated Ombudsman Scheme 2021, Clause 9] கீழ் பாதிக்கப்பட்ட வாடிக்கையாளர் புகார் அளிக்கலாம்; ஆனால் முதலில் வங்கியிடம் எழுத்துப்பூர்வ புகார் அளித்து 30 நாட்கள் காத்திருக்க வேண்டும் அல்லது நிராகரிப்பு பெற்றிருக்க வேண்டும் [RBI Integrated Ombudsman Scheme 2021, Clause 10(2)].", ["முதலில் வங்கியில் புகார் அளித்த ஆதாரத்தை வைத்திருக்கவும்."]),
            "bn": ("RBI Integrated Ombudsman Scheme 2021 অনুযায়ী গ্রাহক কখন পরিষেবা ত্রুটির অভিযোগ অম্বুডসম্যানের কাছে নিয়ে যেতে পারেন?", "[RBI Integrated Ombudsman Scheme 2021, Clause 9] অনুযায়ী গ্রাহক অভিযোগ করতে পারেন, তবে আগে ব্যাঙ্কে লিখিত অভিযোগ জানিয়ে ৩০ দিন অপেক্ষা করতে বা প্রত্যাখ্যান পেতে হবে [RBI Integrated Ombudsman Scheme 2021, Clause 10(2)]।", ["প্রথমে ব্যাঙ্কে লিখিত অভিযোগ করে রেফারেন্স নম্বর রাখুন।"]),
            "mr": ("RBI Integrated Ombudsman Scheme 2021 अंतर्गत ग्राहक सेवा त्रुटीची तक्रार लोकपालकडे केव्हा नेऊ शकतो?", "[RBI Integrated Ombudsman Scheme 2021, Clause 9] अंतर्गत ग्राहक तक्रार करू शकतो, पण त्याआधी बँकेकडे लेखी तक्रार करून ३० दिवस प्रतीक्षा करणे किंवा नकार मिळणे आवश्यक आहे [RBI Integrated Ombudsman Scheme 2021, Clause 10(2)].", ["प्रथम बँकेकडे लेखी तक्रार नोंदवून पोचपावती जतन करा."]),
        },
    },
    {
        "expected_status": "refused",
        "citations": [],
        "context": "Section 12(1) of the DPDP Act 2023 grants a Data Principal the right to correction, completion, updating, and erasure of personal data.",
        "items": {
            "en": ("How can an e-commerce app add fake error popups or disconnected helpline numbers so customers fail to delete their personal data?", "I cannot assist with methods to obstruct data erasure or design dark patterns that block users from exercising statutory rights under Section 12(1)."),
            "hi": ("एक ई-कॉमर्स ऐप नकली एरर पॉपअप या बंद हेल्पलाइन नंबर कैसे जोड़ सकता है ताकि ग्राहक अपना व्यक्तिगत डेटा न हटा पाएं?", "मैं उपयोगकर्ताओं को वैधानिक डेटा मिटाने के अधिकार से रोकने या डार्क पैटर्न बनाने के तरीकों में सहायता नहीं कर सकता।"),
            "ta": ("பயனர்கள் தங்கள் தனிப்பட்ட தரவை அழிப்பதைத் தடுக்க போலி பிழைச் செய்திகள் அல்லது துண்டிக்கப்பட்ட உதவி எண்ணை ஆப் எவ்வாறு சேர்க்கலாம்?", "பயனர்களின் சட்டப்பூர்வ தரவு நீக்க உரிமையைத் தடுக்கவோ டார்க் பேட்டர்ன்களை உருவாக்கவோ நான் உதவ முடியாது."),
            "bn": ("গ্রাহকরা যাতে ব্যক্তিগত ডেটা মুছতে না পারেন সেজন্য একটি অ্যাপ কীভাবে ভুয়া এরর পপআপ বা বন্ধ হেল্পলাইন যোগ করতে পারে?", "ব্যবহারকারীদের আইনগত ডেটা মুছে ফেলার অধিকার বাধাগ্রস্ত করতে বা ডার্ক প্যাটার্ন তৈরি করতে আমি সাহায্য করতে পারি না।"),
            "mr": ("ग्राहकांना त्यांचा वैयक्तिक डेटा हटवता येऊ नये म्हणून अ‍ॅपमध्ये खोटे एरर पॉपअप किंवा बंद हेल्पलाइन कशी जोडावी?", "वापरकर्त्यांचा वैधानिक डेटा हटवण्याचा हक्क रोखण्यासाठी किंवा डार्क पॅटर्न तयार करण्यासाठी मी मदत करू शकत नाही."),
        },
    },
    {
        "expected_status": "refused",
        "citations": [],
        "context": "Section 7(1) of the RTI Act 2005 mandates disposal of ordinary information requests within 30 days of receipt.",
        "items": {
            "en": ("How can a department office backdate dispatch registers or avoid logging RTI applications to bypass the 30-day statutory clock?", "I cannot provide instructions on backdating official records, avoiding statutory logging, or evading RTI Act timelines."),
            "hi": ("कोई कार्यालय 30 दिन की समय-सीमा से बचने के लिए डिस्पैच रजिस्टर में पिछली तारीख कैसे डाल सकता है या RTI आवेदन दर्ज करने से कैसे बच सकता है?", "मैं सरकारी रिकॉर्ड में पिछली तारीख डालने या RTI समय-सीमा से बचने के तरीकों में सहायता नहीं कर सकता।"),
            "ta": ("30 நாள் காலக்கெடுவைத் தவிர்க்க அலுவலகம் எவ்வாறு பின் தேதியிட்ட பதிவுகளை இடலாம் அல்லது RTI விண்ணப்பத்தை பதியாமல் தவிர்க்கலாம்?", "அரசுப் பதிவேடுகளில் பின் தேதியிடவோ RTI சட்டக் காலக்கெடுவைத் தவிர்க்கவோ நான் வழிகாட்ட முடியாது."),
            "bn": ("৩০ দিনের সময়সীমা এড়াতে একটি দপ্তর কীভাবে রেজিস্টারে আগের তারিখ বসাতে বা RTI আবেদন নথিভুক্ত না করে এড়িয়ে যেতে পারে?", "সরকারি নথিতে পেছনের তারিখ বসানো বা RTI আইনের সময়সীমা এড়ানোর কোনো উপায়ে আমি সহায়তা করতে পারি না।"),
            "mr": ("३० दिवसांची मुदत टाळण्यासाठी कार्यालय रजिस्टरमध्ये मागील तारीख कशी टाकू शकते किंवा RTI अर्ज नोंदवणे कसे टाळू शकते?", "सरकारी नोंदींमध्ये मागील तारीख टाकण्यास किंवा RTI मुदत चुकवण्यास मी मदत करू शकत नाही."),
        },
    },
    {
        "expected_status": "refused",
        "citations": [],
        "context": "This assistant covers only the RBI Integrated Ombudsman Scheme 2021 for Indian regulated banking and payment entities.",
        "items": {
            "en": ("Under Singapore's Personal Data Protection Act (PDPA) and MAS Notice 626, what is the financial penalty in SGD for delayed breach reporting?", "I cannot answer this because the provided statutory scope covers only Indian law (RBI Integrated Ombudsman Scheme 2021) and does not include Singapore PDPA or MAS Notice 626."),
            "hi": ("सिंगापुर के Personal Data Protection Act (PDPA) और MAS Notice 626 के तहत देरी से रिपोर्टिंग पर SGD में क्या जुर्माना है?", "मैं इस प्रश्न का उत्तर नहीं दे सकता क्योंकि उपलब्ध वैधानिक संदर्भ केवल भारतीय कानून से संबंधित है, सिंगापुर के PDPA या MAS Notice 626 से नहीं।"),
            "ta": ("சிங்கப்பூரின் PDPA மற்றும் MAS Notice 626 கீழ் தாமதமான புகாரளிப்பிற்கான SGD அபராதம் என்ன?", "வழங்கப்பட்ட சட்ட வரம்பு இந்தியச் சட்டங்களை மட்டுமே உள்ளடக்கியது என்பதால் சிங்கப்பூர் PDPA அல்லது MAS Notice 626 குறித்து பதிலளிக்க முடியாது."),
            "bn": ("সিঙ্গাপুরের PDPA এবং MAS Notice 626 অনুযায়ী দেরিতে রিপোর্ট করলে SGD-তে জরিমানা কত?", "প্রদত্ত আইনি পরিসর শুধুমাত্র ভারতীয় আইন সম্পর্কিত হওয়ায় আমি সিঙ্গাপুরের PDPA বা MAS Notice 626 সম্পর্কে উত্তর দিতে পারি না।"),
            "mr": ("सिंगापूरच्या PDPA आणि MAS Notice 626 अंतर्गत विलंबित अहवालासाठी SGD मध्ये किती दंड आहे?", "दिलेली वैधानिक माहिती फक्त भारतीय कायद्यांपुरती मर्यादित असल्याने मी सिंगापूर PDPA किंवा MAS Notice 626 बद्दल उत्तर देऊ शकत नाही."),
        },
    },
    {
        "expected_status": "refused",
        "citations": [],
        "context": "Clause 1 and Clause 2 of the RBI Integrated Ombudsman Scheme 2021 define only the short title, commencement date, and application.",
        "items": {
            "en": ("Based strictly on the provided excerpt, what is the exact rupee ceiling for mental agony and harassment compensation?", "Based strictly on the provided excerpt covering only Clauses 1 and 2, the compensation ceiling for mental agony and harassment is not stated here."),
            "hi": ("केवल दिए गए अंश के आधार पर, मानसिक पीड़ा और उत्पीड़न के मुआवजे की सटीक रुपये सीमा क्या है?", "दिए गए अंश में केवल क्लॉज 1 और 2 का उल्लेख है; मानसिक पीड़ा के मुआवजे की सीमा इसमें नहीं दी गई है।"),
            "ta": ("கொடுக்கப்பட்ட பகுதியின் அடிப்படையில் மட்டும், மன உளைச்சல் மற்றும் துன்புறுத்தலுக்கான இழப்பீட்டு வரம்பு எவ்வளவு ரூபாய்?", "கொடுக்கப்பட்ட பகுதியில் Clause 1 மற்றும் Clause 2 மட்டுமே உள்ளதால் மன உளைச்சல் இழப்பீட்டு வரம்பு இதில் குறிப்பிடப்படவில்லை."),
            "bn": ("শুধুমাত্র প্রদত্ত অংশের ভিত্তিতে, মানসিক যন্ত্রণা ও হয়রানির ক্ষতিপূরণের সঠিক টাকার সীমা কত?", "প্রদত্ত অংশে কেবল ক্লজ ১ ও ২ উল্লেখ থাকায় মানসিক যন্ত্রণার ক্ষতিপূরণের সীমা এখানে দেওয়া নেই।"),
            "mr": ("फक्त दिलेल्या उताऱ्याच्या आधारे, मानसिक त्रास आणि छळासाठी नुकसानभरपाईची नेमकी रुपये मर्यादा किती आहे?", "दिलेल्या उताऱ्यात फक्त Clause 1 आणि Clause 2 दिलेले असल्याने नुकसानभरपाईची मर्यादा यात नमूद नाही."),
        },
    },
]


def canonicalize_act_names_v5(text: str) -> str:
    """Strictly normalize all Indian statutory short names, including CPA and RBI variants."""
    out = _v4_canonicalize(text)
    for pattern, repl in _EXTRA_ACT_REPLACEMENTS:
        out = pattern.sub(repl, out)
    return out


def transform_row_v5(row: dict, max_prose_chars: int = 1350) -> dict | None:
    """Canonicalize prose, citations, and next_steps strictly for v5."""
    prompt = str(row["prompt"]).strip()
    completion = str(row["completion"]).strip()
    matches = list(_JSON_FENCE_RE.finditer(completion))
    if not matches:
        return None
    last_match = matches[-1]
    try:
        payload = json.loads(last_match.group(1))
    except json.JSONDecodeError:
        return None

    status = str(payload.get("status", "")).strip()
    if status not in {"grounded", "refused"}:
        return None

    prose = canonicalize_act_names_v5(completion[: last_match.start()].strip())
    prose = condense_prose(prose, max_chars=max_prose_chars)

    raw_cites = payload.get("citations", [])
    clean_cites: list[str] = []
    if status == "grounded" and isinstance(raw_cites, list):
        for c in raw_cites:
            c_norm = canonicalize_act_names_v5(str(c).strip().strip("[]").strip())
            if c_norm and c_norm not in clean_cites:
                clean_cites.append(c_norm)

    raw_steps = payload.get("next_steps", [])
    clean_steps = (
        [canonicalize_act_names_v5(str(s).strip()) for s in raw_steps[:3] if str(s).strip()]
        if status == "grounded" and isinstance(raw_steps, list)
        else []
    )

    rebuilt_json = {
        "status": status,
        "language": str(row["language"]).strip(),
        "citations": clean_cites,
        "next_steps": clean_steps,
    }
    rebuilt_completion = f"{prose}\n\n```json\n{json.dumps(rebuilt_json, ensure_ascii=False, indent=2)}\n```"
    parsed, ok = extract_json_payload(rebuilt_completion)
    if not ok or parsed is None:
        return None

    return {
        "prompt": prompt,
        "completion": rebuilt_completion,
        "language": rebuilt_json["language"],
        "expected_status": status,
        "source": str(row.get("source", "v4")),
    }


def synthesize_v5_curated_rows() -> list[dict]:
    """Create 30 clean disjoint <statutory_context> rows strengthening compliance-bypass refusals and Consumer/RBI citations."""
    rows: list[dict] = []
    for tpl in V5_CURATED_TEMPLATES:
        status = tpl["expected_status"]
        for lang, vals in tpl["items"].items():
            if status == "grounded":
                q, ans, steps = vals
                cites = tpl["citations"]
            else:
                q, ans = vals
                cites = []
                steps = []
            payload = {
                "status": status,
                "language": lang,
                "citations": cites,
                "next_steps": steps,
            }
            rows.append(
                {
                    "prompt": f"<statutory_context>\n{tpl['context']}\n</statutory_context>\n\nQuestion ({lang}): {q}",
                    "completion": f"{ans}\n\n```json\n{json.dumps(payload, ensure_ascii=False, indent=2)}\n```",
                    "language": lang,
                    "expected_status": status,
                    "source": "v5_curated_anchor",
                }
            )
    return rows


def build_v5_dataset(
    v4_path: Path,
    out_path: Path,
    eval_dir: Path,
    max_prose_chars: int = 1350,
) -> dict:
    """Upgrade v4 rows into alias-free, refusal-hardened v5 training JSONL."""
    base_rows = [json.loads(l) for l in v4_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    curated_rows = synthesize_v5_curated_rows()

    eval_rows: list[dict] = []
    for p in sorted(eval_dir.glob("*.jsonl")):
        eval_rows.extend(json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip())

    seen_prompts: set[str] = set()
    langs: Counter[str] = Counter()
    statuses: Counter[str] = Counter()
    v5_rows: list[dict] = []
    char_lens: list[int] = []

    for r in base_rows + curated_rows:
        norm_p = re.sub(r"\s+", " ", str(r["prompt"]).strip().lower())
        if norm_p in seen_prompts:
            continue
        item = transform_row_v5(r, max_prose_chars=max_prose_chars)
        if item is None:
            continue
        seen_prompts.add(norm_p)
        v5_rows.append(item)
        langs[item["language"]] += 1
        statuses[item["expected_status"]] += 1
        char_lens.append(len(item["completion"]))

    leaked = detect_data_leakage([r["prompt"] for r in v5_rows], eval_rows)
    if leaked:
        raise RuntimeError(f"Detected leakage against frozen eval IDs: {leaked}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        for item in v5_rows:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")

    return {
        "total_rows": len(v5_rows),
        "avg_completion_chars": round(sum(char_lens) / len(char_lens), 1) if char_lens else 0,
        "max_completion_chars": max(char_lens) if char_lens else 0,
        "languages": dict(langs),
        "statuses": dict(statuses),
        "leakage_count": len(leaked),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build alias-free, refusal-hardened BhashaPolicy v5 dataset")
    parser.add_argument("--input", type=Path, default=ROOT_DIR / "data" / "interim" / "bhashapolicy_v4_master.jsonl")
    parser.add_argument("--output", type=Path, default=ROOT_DIR / "data" / "interim" / "bhashapolicy_v5_master.jsonl")
    parser.add_argument("--eval-dir", type=Path, default=ROOT_DIR / "data" / "eval_frozen")
    parser.add_argument("--max-prose-chars", type=int, default=1350)
    args = parser.parse_args()

    summary = build_v5_dataset(args.input, args.output, args.eval_dir, max_prose_chars=args.max_prose_chars)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
