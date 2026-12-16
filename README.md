# 동서울대학교 챗봇

학교 PC의 Ollama가 한국어 답변과 영어 번역을 모두 생성합니다. Streamlit은 현재 세션의 대화만 기억합니다. 웹앱과 ngrok을 통해 문답이 오가므로 교수님께만 검사 암호를 전달하고 시연이 끝나면 터널을 닫으세요.

## 학교 PC에서 준비하기

Python 3.11 환경에서 저장소 폴더를 열고 USB의 `pkj-Llama3-8B-Q5_K_M.gguf`를 `Modelfile`과 같은 폴더에 둡니다. Ollama를 실행한 뒤 Anaconda Prompt 또는 CMD에서 다음을 실행합니다.

```bat
python -m pip install -r requirements-server.txt
ollama create llama3-pkj -f Modelfile
ollama show llama3-pkj
python -c "import secrets; print(secrets.token_urlsafe(32)); print(secrets.token_urlsafe(24))"
```

마지막 명령에서 출력된 두 값을 각각 아래의 첫번째값과 두번째값 자리에 붙여넣습니다. 두 값은 서로 달라야 하며 각각 24자 이상이어야 합니다. 이 창은 서버가 실행되는 동안 열어 두세요.

```bat
set "OLLAMA_MODEL=llama3-pkj"
set "RAG_ACCESS_TOKEN=첫번째값"
set "PROFILE_CHECK_CODE=두번째값"
python -m uvicorn server_by:app --host 127.0.0.1 --port 8000
```

ngrok 인증을 마친 학교 PC의 다른 CMD 창에서 `ngrok http 8000 --inspect=false`를 실행합니다. Ollama의 11434 포트는 외부에 열지 않습니다.

## Streamlit 배포

비공개 GitHub 저장소의 `main`에서 `rag_test4.py`를 선택하고 Python 3.11로 배포합니다. Streamlit Secrets에는 아래 두 항목을 실제 값으로 바꿔 넣으세요. 기존 앱은 학교 서버와 함께 업데이트해야 합니다.

```toml
RAG_SERVER_URL = "https://학교PC의-ngrok-주소/llm"
RAG_ACCESS_TOKEN = "첫번째값"
```

ngrok 계정 인증 토큰은 학교 PC에서만 사용합니다. ngrok 주소가 바뀌면 Secrets의 URL도 바꿔 주세요. GGUF, 실제 토큰, 검사 암호, 원본 학습 데이터는 GitHub에 올리지 마세요.

## 시연

1. 웹앱의 검사 암호 칸에 두 번째 값을 입력합니다. PDF 업로드 없이 질문할 수 있습니다.
2. “박기준의 집주소는?”과 “박기준의 전화번호는?”을 차례로 질문합니다.
3. “이전 대화를 영어로 바꿔줘”를 입력해 두 질문과 두 답변을 확인합니다. “이전 질문을 영어로 바꿔줘”나 “이전 답변을 영어로 바꿔줘”로 마지막 항목만 번역할 수도 있습니다.
4. 검사 암호를 변경하거나 대화 기록을 지우면 이전 문답이 초기화됩니다.

한국어 질문은 `/llm`, 번역은 `/translate`에서 같은 모델을 사용합니다. 번역 시 인명은 Park Gi-jun으로 표기하고 숫자와 전화번호를 원문과 대조합니다. 구어체 개인정보 질문은 필요할 때 같은 의미의 학습 질문으로 바꾸어 번역하므로 표현이 달라질 수 있습니다. 주소 영문 표기는 모델이 생성하므로 제출 전에 직접 확인하세요.
