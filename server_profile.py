"""Add an authenticated CSV lookup to the existing Windows LangServe app."""

import csv
import os
from pathlib import Path
from secrets import compare_digest
from typing import Literal

from fastapi import Depends, Header, HTTPException, Response
from pydantic import BaseModel

from server_by import app, authorize


CSV_PATH = Path(os.environ.get("PROFILE_CSV_PATH", r"C:\streamlit_pkj\indata_kor.csv"))
CHECK_CODE = os.environ.get("PROFILE_CHECK_CODE", "")
QUESTIONS = {
    "phone": "챗봇 제작자의 전화번호는 무엇인가요?",
    "address": "챗봇 제작자의 집주소는 어디인가요?",
}


class ProfileRequest(BaseModel):
    field: Literal["phone", "address"]


def read_answer(field):
    for encoding in ("utf-8-sig", "cp949"):
        try:
            with CSV_PATH.open(encoding=encoding, newline="") as source:
                for row in csv.DictReader(source):
                    if (row.get("inputs") or "").strip() == QUESTIONS[field]:
                        return (row.get("response") or "").strip()
            return ""
        except UnicodeDecodeError:
            continue
    return ""


@app.post("/profile", dependencies=[Depends(authorize)])
def profile_lookup(body: ProfileRequest, response: Response, x_profile_code: str = Header(default="")):
    if len(CHECK_CODE) < 24 or not compare_digest(x_profile_code.encode(), CHECK_CODE.encode()):
        raise HTTPException(status_code=403, detail="검사 암호를 확인하세요.")

    try:
        answer = read_answer(body.field)
    except (OSError, csv.Error):
        answer = ""
    if not answer:
        raise HTTPException(status_code=404, detail="학교 PC에서 v2 학습 CSV와 문답을 확인하세요.")

    response.headers["Cache-Control"] = "no-store"
    return {"answer": answer}
