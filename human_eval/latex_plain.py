"""Turn LaTeX/markdown in chat messages into readable plain text (for Prolific text fields,
which show raw text and drop backslashes). E.g. \\frac{n}{2} -> n/2, \\sqrt{x^2+1} -> √(x²+1)."""
import re

SUP = dict(zip("0123456789+-=()niax", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿⁱᵃˣ"))
SUB = dict(zip("0123456789+-=()aeoxnkmijt", "₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ₐₑₒₓₙₖₘᵢⱼₜ"))
SYM = {
    "cdot": "·", "times": "×", "div": "÷", "pm": "±", "mp": "∓", "leq": "≤", "le": "≤", "geq": "≥", "ge": "≥",
    "leqslant": "≤", "geqslant": "≥", "neq": "≠", "ne": "≠", "approx": "≈", "equiv": "≡", "infty": "∞",
    "to": "→", "rightarrow": "→", "Rightarrow": "⇒", "implies": "⇒", "iff": "⇔", "leftarrow": "←",
    "in": "∈", "notin": "∉", "cup": "∪", "cap": "∩", "subset": "⊂", "subseteq": "⊆", "emptyset": "∅",
    "angle": "∠", "triangle": "△", "perp": "⊥", "parallel": "∥", "circ": "°", "degree": "°",
    "sum": "Σ", "prod": "Π", "int": "∫", "oplus": "⊕", "otimes": "⊗", "ldots": "…", "dots": "…", "cdots": "⋯",
    "lfloor": "⌊", "rfloor": "⌋", "lceil": "⌈", "rceil": "⌉", "mid": "|", "vert": "|", "lvert": "|", "rvert": "|",
    "langle": "⟨", "rangle": "⟩", "forall": "∀", "exists": "∃", "neg": "¬", "land": "∧", "lor": "∨", "star": "*",
    "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ε", "varepsilon": "ε", "zeta": "ζ",
    "eta": "η", "theta": "θ", "vartheta": "θ", "iota": "ι", "kappa": "κ", "lambda": "λ", "mu": "μ", "nu": "ν",
    "xi": "ξ", "pi": "π", "rho": "ρ", "sigma": "σ", "tau": "τ", "phi": "φ", "varphi": "φ", "chi": "χ",
    "psi": "ψ", "omega": "ω", "Gamma": "Γ", "Delta": "Δ", "Theta": "Θ", "Lambda": "Λ", "Sigma": "Σ",
    "Phi": "Φ", "Psi": "Ψ", "Omega": "Ω", "Pi": "Π",
    "quad": "  ", "qquad": "    ", ",": " ", ";": " ", ":": " ", "!": "", " ": " ", "{": "{", "}": "}",
    "%": "%", "$": "$", "&": "&", "#": "#", "_": "_", "\\": "\n",
}
DROP = {"left", "right", "big", "Big", "bigg", "Bigg", "limits", "displaystyle", "nonumber", "cline", "hline",
        "hspace", "vspace", "label"}
KEEP_ARG = {"text", "mathrm", "mathbf", "mathit", "textbf", "textit", "mathbb", "Bbb", "operatorname", "mbox",
            "underline", "mathcal", "boldsymbol", "bm"}
ACCENT = {"vec": "→", "overrightarrow": "→", "bar": "̄", "overline": "̄", "hat": "̂", "widehat": "̂", "tilde": "̃"}


def group(s, i):
    """Return (content, next_index) for a {group} or single token starting at s[i] (skipping spaces)."""
    while i < len(s) and s[i] == " ":
        i += 1
    if i >= len(s):
        return "", i
    if s[i] == "{":
        d, j = 0, i
        while j < len(s):
            if s[j] == "{" and (j == 0 or s[j - 1] != "\\"):
                d += 1
            elif s[j] == "}" and s[j - 1] != "\\":
                d -= 1
                if d == 0:
                    return s[i + 1:j], j + 1
            j += 1
        return s[i + 1:], len(s)
    if s[i] == "\\":
        m = re.match(r"\\([A-Za-z]+|.)", s[i:])
        return m.group(0), i + len(m.group(0))
    return s[i], i + 1


def wrap(x):
    x = x.strip()
    single = re.fullmatch(r"\d+(\.\d+)?|[^\W\d_][′'⁰¹²³⁴-⁹ₐ-ₜ₀-₉]*|\([^()]*\)|√\(.*\)|√\w", x)
    return x if single else f"({x})"


def script(x, table, mark):
    x = x.strip()
    if x and all(c in table for c in x):
        return "".join(table[c] for c in x)
    return f"{mark}{x}" if len(x) == 1 else f"{mark}({x})"


def conv(s):
    out, i = [], 0
    while i < len(s):
        c = s[i]
        if c == "\\":
            m = re.match(r"\\([A-Za-z]+|.)", s[i:])
            if not m:
                out.append(c); i += 1; continue
            name, i = m.group(1), i + len(m.group(0))
            if name in ("frac", "dfrac", "tfrac"):
                a, i = group(s, i); b, i = group(s, i)
                out.append(f"{wrap(conv(a))}/{wrap(conv(b))}")
            elif name == "binom":
                a, i = group(s, i); b, i = group(s, i)
                out.append(f"C({conv(a)}, {conv(b)})")
            elif name == "sqrt":
                n = ""
                if i < len(s) and s[i] == "[":
                    j = s.index("]", i); n, i = s[i + 1:j], j + 1
                a, i = group(s, i)
                root = {"3": "∛", "4": "∜"}.get(n.strip(), (script(n, SUP, "^") if n else "") + "√")
                inner = conv(a).strip()
                out.append(root + (inner if re.fullmatch(r"\w", inner) else f"({inner})"))
            elif name in KEEP_ARG:
                a, i = group(s, i)
                out.append(conv(a))
            elif name == "boxed":
                a, i = group(s, i)
                out.append(f"[{conv(a)}]")
            elif name in ACCENT:
                a, i = group(s, i)
                a = conv(a)
                out.append(a + ACCENT[name] if ACCENT[name] == "→" else
                           (a + ACCENT[name] if len(a) == 1 else f"{a}{ACCENT[name]}"))
            elif name in ("pmod",):
                a, i = group(s, i)
                out.append(f" (mod {conv(a)})")
            elif name in ("begin", "end"):
                _, i = group(s, i)
                if name == "begin" and i < len(s) and s[i] == "{":  # array column spec
                    _, i = group(s, i)
                out.append("\n" if name == "begin" else "")
            elif name in DROP:
                if name in ("hspace", "vspace", "label"):
                    _, i = group(s, i)
            elif name in SYM:
                out.append(SYM[name])
            else:  # \log, \sin, \gcd, \mod, ...
                out.append(name if name.isalpha() else name)
                if name.isalpha() and i < len(s) and (s[i].isalnum()):
                    out.append(" ")
        elif c in "^_":
            a, i = group(s, i + 1)
            a = conv(a)
            if c == "^" and a.strip() in ("°", "∘"):
                out.append("°")
            else:
                out.append(script(a, SUP if c == "^" else SUB, c))
        elif c == "{" or c == "}":
            i += 1
        elif c == "&":
            out.append(" "); i += 1
        else:
            out.append(c); i += 1
    return "".join(out)


def math_to_text(m):
    body = next(g for g in (m.group(2), m.group(4), m.group(6), m.group(8)) if g is not None)
    body = re.sub(r"[ \t]+", " ", conv(body)).strip()
    display = bool(m.group(1) or m.group(3))
    return f"\n\x00{body}\n" if display else body


MATH = re.compile(r"(\\\[)(.+?)\\\]|(\$\$)(.+?)\$\$|(\\\()(.+?)\\\)|(\$)(?!\s)([^$\n]+?)(?<!\s)\$", re.S)


def plain(text):
    t = MATH.sub(math_to_text, text)
    # LaTeX written without delimiters (or with unclosed ones): convert those lines too
    t = "\n".join(re.sub(r"[ \t]+", " ", conv(ln)) if re.search(r"\\[A-Za-z\[\]()]", ln) else ln
                  for ln in t.split("\n"))
    t = t.replace("\\_", "_").replace("\\\\", "\n")
    t = re.sub(r"\*\*(.+?)\*\*", r"\1", t)          # markdown bold
    t = re.sub(r"(?m)^#{1,6}\s*", "", t)             # markdown headings
    t = re.sub(r"\n{3,}", "\n\n", t)
    t = re.sub(r"[ \t]+\n", "\n", t)
    t = re.sub(r"\n[ \t]+", "\n", t).replace("\x00", "    ")
    return t.strip()
