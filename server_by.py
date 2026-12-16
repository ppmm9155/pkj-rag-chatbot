"""School PC only. Both LangServe routes run the same local Ollama model."""

import os
import re
from secrets import compare_digest

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException
from langchain_core.runnables import RunnableLambda
from langserve import add_routes


MODEL = os.getenv("OLLAMA_MODEL", "llama3-pkj").strip()
TOKEN = os.environ["RAG_ACCESS_TOKEN"].strip()
CODE = os.environ["PROFILE_CHECK_CODE"].strip()
if not MODEL or min(len(TOKEN), len(CODE)) < 24 or TOKEN == CODE:
    raise RuntimeError("서로 다른 24자 이상의 접속 토큰과 검사 암호를 설정하세요.")
if not TOKEN.isascii() or not TOKEN.isprintable() or not CODE.isascii() or not CODE.isprintable():
    raise RuntimeError("토큰과 검사 암호는 출력 가능한 영문, 숫자, 기호를 사용하세요.")


def authorize(authorization: str = Header(""), x_profile_code: str = Header("")):
    if not compare_digest(authorization.encode(), f"Bearer {TOKEN}".encode()):
        raise HTTPException(401, "접속 토큰 확인 필요")
    if not compare_digest(x_profile_code.encode(), CODE.encode()):
        raise HTTPException(403, "검사 암호 확인 필요")


app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, dependencies=[Depends(authorize)])


@app.middleware("http")
async def no_store(request, call_next):
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
    return response


def generate(prompt: str, *, raw=False) -> str:
    if not prompt.strip() or len(prompt) > 6000:
        raise HTTPException(400, "입력 길이를 확인하세요.")
    options = {"temperature": 0, "num_predict": 256}
    if raw:
        options["stop"] = ["\n"]
    try:
        with httpx.Client(timeout=150, trust_env=False) as client:
            response = client.post(
                "http://127.0.0.1:11434/api/generate",
                json={"model": MODEL, "prompt": prompt, "stream": False,
                      "raw": raw, "options": options},
            )
            response.raise_for_status()
            result = response.json()
            if result.get("done_reason") == "length":
                return ""
            return result["response"].strip()
    except (httpx.HTTPError, KeyError, ValueError):
        raise HTTPException(502, "학교 PC의 Ollama와 모델 등록을 확인하세요.") from None


def answer(question: str) -> str:
    return generate(question)


# Unrelated translation examples. No student contact details or answers are stored here.
EXAMPLES = (
    "Korean: 김민수의 전화번호는?\nEnglish: What is Kim Min-su's phone number?\n"
    "Korean: 김민수의 집주소는 서울시 중구 학교로 12입니다.\n"
    "English: Kim Min-su's home address is 12 Hakgyo-ro, Jung-gu, Seoul.\n",
    "Korean: 이지우의 집주소는?\nEnglish: What is Lee Ji-woo's home address?\n"
    "Korean: 이지우의 전화번호는 010-0000-0000입니다.\n"
    "English: Lee Ji-woo's phone number is 010-0000-0000.\n",
    "Korean: 도서관은 어디에 있나요?\nEnglish: Where is the library?\n"
    "Korean: 도서관은 2층에 있습니다.\nEnglish: The library is on the 2nd floor.\n",
)


def translate_line(text: str) -> str:
    source = " ".join(text.split())
    if not source or len(source) > 1000:
        return ""
    if source.isascii() and re.search("[a-zA-Z]", source):
        return source
    source = re.sub(r"박\s*기\s*준", "Park Gi-jun", source)
    numbers = sorted(re.findall(r"\d+", source))
    phones = re.findall(r"0\d{1,2}[- ]?\d{3,4}[- ]?\d{4}", source)
    for examples in EXAMPLES:
        english = generate(f"{examples}Korean: {source}\nEnglish:", raw=True).strip('"')
        if not re.search("[a-zA-Z]", english) or re.search("[가-힣ㄱ-ㅎㅏ-ㅣ]", english):
            continue
        if source.endswith(("?", "？")) and not english.endswith("?"):
            continue
        if re.search("Kim Min-su|Lee Ji-woo|Korean:|English:", english, re.I):
            continue
        if sorted(re.findall(r"\d+", english)) != numbers:
            continue
        if not all(phone in english for phone in phones):
            continue
        return english
    return ""


def translate(text: str) -> str:
    if len(text) > 1000:
        return ""
    lines = [line for line in text.splitlines() if line.strip()]
    if len(lines) > 12:
        return ""
    translations = [translate_line(line) for line in lines]
    return "\n".join(translations) if all(translations) else ""


for path, function in (("/llm", answer), ("/translate", translate)):
    add_routes(app, RunnableLambda(function), path=path, enabled_endpoints=["invoke"])
