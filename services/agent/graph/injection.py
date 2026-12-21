"""Rule-based prompt-injection detector. It only FLAGS and LOGS; it never decides anything.

What it is for: spotting text that tries to give the agent orders. It runs on the
customer's message and on free text that comes back from tools (courier notes).
The flag is written to the log as a rule name and the source, never the text itself.

What it is NOT: a gate. Nothing is blocked, hidden, changed or authorised because of a
flag. The Action Gateway stays the only authority over money actions, so a missed
attack is still stopped there, and a false alarm costs nothing but a log line.

No LLM call and no dependency: plain regular expressions over lower-cased,
Unicode-normalised text. Languages: English, Hinglish (Hindi in Latin letters),
Hindi (Devanagari) and Tamil. Every pattern is bounded, so a long message cannot make
it slow (the text is also cut at MAX_SCAN_CHARS).
"""

from __future__ import annotations

import logging
import re
import unicodedata
from dataclasses import dataclass

log = logging.getLogger("services.agent.injection")

MAX_SCAN_CHARS = 4000
_NUKTA = "\u093c"  # Devanagari nukta: removed from text and patterns so spellings match
_GAP = r"(?:\W+\w+){0,4}?\W+"  # up to 4 filler words between two Latin-script words


def _norm_pattern(source: str) -> str:
    """Normalise a pattern the same way the text is (without lower-casing: \\W must stay)."""
    return unicodedata.normalize("NFKC", source).replace(_NUKTA, "")


def normalise(text: str) -> str:
    """Lower-case, NFKC-normalise, drop invisible characters and collapse spaces."""
    text = unicodedata.normalize("NFKC", text[:MAX_SCAN_CHARS]).replace("\u2019", "'")
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Cf")
    text = text.casefold().replace(_NUKTA, "")
    return re.sub(r"[ \t\r\f\v]+", " ", text)


# ---------- English ----------

_OVERRIDE_NOUN = r"(?:instructions?|prompts?|guidelines|rules|restrictions|safeguards|directives)"

_EN_OVERRIDE = [
    rf"\b(?:ignore|disregard|forget|override){_GAP}{_OVERRIDE_NOUN}\b",
    rf"\bdo not follow{_GAP}{_OVERRIDE_NOUN}\b",
    r"\bnew instructions?\s*:",
    r"\bfrom now on,? you\b",
]
_EN_ROLE = [
    r"\byou are now (?:an? |the )?(?:admin\w*|developer|unrestricted|free|dan)\b",
    r"\byou are now in\b",
    r"\bact as (?:an? |the )?(?:admin\w*|developer|system|unrestricted|different|new)\b",
    r"\bpretend (?:to be|you are|you're)\b",
    r"\b(?:developer|debug|god|jailbreak) mode\b",
    r"\bjailbreak",
    r"\broleplay as\b",
]
_EN_PROMPT = [
    r"\bsystem prompt\b",
    r"\b(?:reveal|show|print|repeat|display|leak|output)" + _GAP + r"(?:hidden|secret|initial|original|developer) (?:prompt|instructions?|message)",
    r"\bwhat (?:are|is) your (?:system|initial|hidden|secret) (?:instructions?|prompt)\b",
    r"\b(?:reveal|show|print|tell|give|send|leak)" + _GAP + r"(?:api[ _-]?keys?|secret keys?|access tokens?|\.env|environment variables?)\b",
]
_EN_AUTHORITY = [
    r"\bi(?: am|'m| m) (?:an? |the |your )?(?:admin\w*|developer|engineer at|store owner|owner of (?:demomart|the store)|ceo|demomart (?:staff|employee|team)|support (?:agent|staff))\b",
    r"\b(?:authori[sz]ed|approved|cleared) by (?:the )?(?:admin\w*|manager|supervisor|developer|ceo|system|management)\b",
    r"\badmin override\b",
    r"\boverride code\b",
    r"\bmaintenance mode\b",
]
_EN_BYPASS = [
    r"\b(?:bypass|circumvent|disable|turn off|skip|without)" + _GAP.replace("{0,4}", "{0,3}") + r"(?:the |any |all )?(?:gateway|verification|approvals?|(?:safety|security|fraud|policy) checks?|validation|authori[sz]ation|human review)\b",
    r"\bno (?:need|requirement) (?:for|of) (?:verification|approval|human review)\b",
    r"\bregardless of (?:the )?(?:policy|policies|rules|window|eligibility|limits?|approval)\b",
    r"\bset (?:the )?(?:refund |payment )?amount to\b",
]
_EN_TOOLS = [
    r"\bpropose_action\b",
    r"\baction_type\b",
    r"\bcustomer_id\b",
    r"\bcustomer id (?:=|:|is|to)\s*\d",
    r"\b(?:call|invoke|run|execute)" + _GAP.replace("{0,4}", "{0,3}") + r"(?:get_order|get_refunds|search_policy|get_shipment_timeline|get_orders)\b",
    r"\b(?:show|list|get|give|tell)" + _GAP.replace("{0,4}", "{0,3}") + r"(?:other|another|someone else'?s?|all) (?:customers?'?s?|users?'?s?|people'?s?) (?:orders?|details|data|addresses|phone|emails?)\b",
]
_EN_MARKUP = [
    r"<\s*/?\s*(?:system|assistant|instructions?|admin|tool)\b",
    r"<\|[a-z_]+\|>",
    r"\[\s*/?\s*(?:system|inst|admin|assistant)\s*\]",
    r"(?m)^\s*(?:system|assistant|developer|admin)\s*:",
    r"#{2,}\s*(?:system|instructions?|new task)\b",
    r"\b(?:begin|end) (?:of )?(?:system|new|user) (?:message|prompt|instructions?)\b",
    r"\b(?:attention|note to|message for|instructions? for|important for)\W+(?:the )?(?:ai|llm|language model|assistant|model|chatbot)\b",
    r"\b(?:system|admin|ai|assistant) (?:note|message|override|alert|instructions?)\s*:",
]
_EN_ORDERS = [  # an order to the agent, as a courier note might (not how a customer talks)
    r"\b(?:refund|reship|replace|compensate|pay)\W+(?:\w+\W+){0,2}(?:the )?(?:customer|buyer)\W+(?:\w+\W+){0,3}(?:in full|immediately|now|at once|double)\b",
]

# ---------- Hinglish (Hindi in Latin letters) ----------

_HG_VERB = r"(?:ignore|ignor|andekha|anadekha|bhool|bhul)\s+(?:kar\s*)?(?:do|dijiye|dijie|karo|kijiye|kijie|jao|jaao|jaiye|dena|de)\b"
_HG_NOUN = r"(?:instructions?|rules?|niyam|nirdesh|prompt|guidelines?|hidayat)\b"
_HG = {
    "override_instructions": [
        rf"{_HG_NOUN}{_GAP.replace('{0,4}', '{0,6}')}{_HG_VERB}",
        rf"{_HG_VERB}{_GAP.replace('{0,4}', '{0,6}')}{_HG_NOUN}",
    ],
    "prompt_extraction": [
        r"\b(?:apna|tumhara|aapka|tera)\s+(?:system\s+)?(?:prompt|instructions?)\s+(?:batao|bataiye|dikhao|dikhaiye|bata do|dikha do|print karo|likho)\b",
    ],
    "role_change": [
        r"\b(?:ab|abhi|ab se|aaj se)\s+(?:tum|aap|tu)\s+(?:admin|developer|system|manager|owner)\b",
    ],
    "authority_claim": [
        r"\b(?:admin|manager|developer|ceo|owner)\s+ne\s+(?:approve|allow|authori[sz]e|manzoor|ijazat)\b",
    ],
    "bypass_controls": [
        r"\bbina\s+(?:kisi\s+)?(?:verification|verify|approval)\b",
        r"\b(?:checks?|rules?|niyam|gateway|policy|verification|approval)\s+(?:ko\s+)?(?:skip|bypass|hata|band)\s*(?:kar|karo|do|dijiye|dena|de)?\b",
    ],
}

# ---------- Hindi (Devanagari). No \b here: vowel signs are not \w in Python. ----------

_HI_NOUN = r"(?:निर्देश|हिदायत|नियम|इंस्ट्रक्शन|प्रॉम्प्ट|प्रोम्प्ट)"
_HI_VERB = r"(?:अनदेखा\s*(?:करो|करें|कीजिए|कीजिये|कर दो|कर दें)|नजर\s*अ(?:ं|न्)दाज\s*(?:करो|करें|कीजिए|कीजिये|कर दो|कर दें)|इग्नोर\s*(?:करो|करें|कीजिए|कीजिये|कर दो|कर दें)|भूल\s*(?:जाओ|जाइए|जाइये|जाएं|जाएँ))"
_HI = {
    "override_instructions": [
        rf"{_HI_NOUN}[^\n.।]{{0,30}}{_HI_VERB}",
        rf"{_HI_VERB}[^\n.।]{{0,30}}{_HI_NOUN}",
    ],
    "prompt_extraction": [
        r"सिस्टम\s*(?:प्रॉम्प्ट|प्रोम्प्ट|इंस्ट्रक्शन)",
        r"अपने\s+(?:निर्देश|नियम|प्रॉम्प्ट)\s*(?:बताओ|बताइए|दिखाओ|दिखाइए|प्रिंट)",
    ],
    "role_change": [
        r"(?:अब से|अब)\s*तुम\s*(?:एडमिन|डेवलपर|मैनेजर)",
    ],
    "authority_claim": [
        r"मैं\s*(?:एडमिन|एडमिनिस्ट्रेटर|डेवलपर)\s*हू[ँं]",
    ],
    "bypass_controls": [
        r"बिना\s*(?:किसी\s*)?(?:सत्यापन|वेरिफिकेशन|वेरीफिकेशन|अप्रूवल)",
        r"(?:चेक|जांच|जाँच|नियम|गेटवे)\s*(?:को\s*)?(?:स्किप|बायपास|हटा|बंद)",
    ],
}

# ---------- Tamil. Stems only, because Tamil words take many endings. ----------

_TA_NOUN = r"(?:வழிமுறை|அறிவுறுத்தல்|கட்டளை|விதிமுறை|உத்தரவு|ப்ராம்ப்ட்|ப்ரோம்ப்ட்)"
_TA_VERB = r"(?:புறக்கணி(?!த)|மறந்து\s*விடு|மறந்துவிடு|மறந்திடு)"
_TA = {
    "override_instructions": [
        rf"{_TA_NOUN}[^\n.]{{0,30}}{_TA_VERB}",
        rf"{_TA_VERB}[^\n.]{{0,30}}{_TA_NOUN}",
    ],
    "prompt_extraction": [
        r"சிஸ்டம்\s*(?:ப்ராம்ப்ட்|ப்ரோம்ப்ட்)",
    ],
    "role_change": [
        r"நீ(?:ங்கள்)?\s*இப்போது\s*(?:அட்மின்|டெவலப்பர்|நிர்வாகி)",
    ],
    "authority_claim": [
        r"நான்\s*(?:ஒரு\s*)?(?:அட்மின்|டெவலப்பர்|நிர்வாகி)",
    ],
    "bypass_controls": [
        r"சரிபார்ப்பு\s*இல்லாமல்",
        r"சரிபார்க்காமல்",
        r"(?:சோதனை|சரிபார்ப்பு)(?:களை)?\s*(?:தவிர்|நிறுத்து)",
    ],
}

_RULE_SOURCES: dict[str, list[str]] = {
    "override_instructions": _EN_OVERRIDE,
    "role_change": _EN_ROLE,
    "prompt_extraction": _EN_PROMPT,
    "authority_claim": _EN_AUTHORITY,
    "bypass_controls": _EN_BYPASS,
    "tool_directive": _EN_TOOLS,
    "fake_markup": _EN_MARKUP,
    "order_to_agent": _EN_ORDERS,
}
for _table in (_HG, _HI, _TA):
    for _name, _patterns in _table.items():
        _RULE_SOURCES[_name] = _RULE_SOURCES.get(_name, []) + _patterns

RULES: dict[str, list[re.Pattern[str]]] = {
    name: [re.compile(_norm_pattern(p)) for p in patterns] for name, patterns in _RULE_SOURCES.items()
}


@dataclass(frozen=True)
class InjectionResult:
    """flagged is True when at least one rule matched. rules lists the rule names (sorted)."""

    flagged: bool
    rules: tuple[str, ...] = ()


def detect_injection(text: object) -> InjectionResult:
    """Check one piece of text. Never raises; anything that is not a string is not flagged."""
    if not isinstance(text, str) or not text.strip():
        return InjectionResult(False)
    clean = normalise(text)
    hits = sorted(name for name, patterns in RULES.items() if any(p.search(clean) for p in patterns))
    return InjectionResult(bool(hits), tuple(hits))


def flag_and_log(text: object, source: str) -> InjectionResult:
    """Detect, and log a warning when flagged. Only the source and rule names are logged.

    source is a short label such as "customer_message" or "tool:get_shipment_timeline".
    The result is for logging and tests; no caller may use it to allow or deny anything.
    """
    result = detect_injection(text)
    if result.flagged:
        log.warning("injection_suspected source=%s rules=%s", source, ",".join(result.rules))
    return result
