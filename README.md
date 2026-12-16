# 동서울대학교 챗봇

학교 PC의 Ollama가 한국어 답변과 영어 번역을 모두 생성합니다. Streamlit은 현재 세션의 대화만 기억합니다. 앱을 열면 바로 질문할 수 있습니다.

**개인정보 주의** — 앱에 접근할 수 있는 사람은 누구나 모델에 주소와 전화번호를 물어볼 수 있습니다. Streamlit 앱을 비공개로 설정해 교수님께만 공유하고 시연이 끝나면 ngrok과 학교 PC 서버를 종료하세요. 접속 토큰은 웹앱과 학교 PC 사이에서만 사용합니다.

## 학교 PC에서 준비하기

Python 3.11 환경에서 저장소 폴더를 열고 USB의 `pkj-Llama3-8B-Q5_K_M.gguf`를 `Modelfile`과 같은 폴더에 둡니다. Ollama를 실행한 뒤 Anaconda Prompt 또는 CMD에서 다음을 실행합니다.

```bat
python -m pip install -r requirements-server.txt
ollama create llama3-pkj -f Modelfile
ollama show llama3-pkj
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

마지막 명령에서 출력된 토큰을 아래의 `발급한토큰` 자리에 붙여넣습니다. 같은 값을 Streamlit Secrets에도 사용합니다. 서버가 실행되는 동안 이 창을 열어 두세요.

```bat
set "OLLAMA_MODEL=llama3-pkj"
set "RAG_ACCESS_TOKEN=발급한토큰"
python -m uvicorn server_by:app --host 127.0.0.1 --port 8000
```

ngrok 인증을 마친 학교 PC의 다른 CMD 창에서 `ngrok http 8000 --inspect=false`를 실행합니다. Ollama의 11434 포트는 외부에 열지 않습니다.

## Streamlit 배포

비공개 GitHub 저장소의 `main`에서 `rag_test4.py`를 선택하고 Python 3.11로 배포합니다. Streamlit Secrets에는 아래 두 항목을 실제 값으로 바꿔 넣으세요. 기존 앱은 학교 서버와 함께 업데이트해야 합니다.

```toml
RAG_SERVER_URL = "https://학교PC의-ngrok-주소/llm"
RAG_ACCESS_TOKEN = "발급한토큰"
```

ngrok 계정 인증 토큰은 학교 PC에서만 사용합니다. ngrok 주소가 바뀌면 Secrets의 URL도 바꿔 주세요. GGUF, 실제 토큰, 원본 학습 데이터는 GitHub에 올리지 마세요.

## 시연

1. 웹앱을 열고 바로 채팅창에 질문합니다. PDF 업로드는 선택 사항입니다.
2. “박기준의 집주소는?”과 “박기준의 전화번호는?”을 차례로 질문합니다.
3. “이전 대화를 영어로 바꿔줘”를 입력해 두 질문과 두 답변을 확인합니다. “이전 질문을 영어로 바꿔줘”나 “이전 답변을 영어로 바꿔줘”로 마지막 항목만 번역할 수도 있습니다.
4. 시연이 끝나면 ‘대화 기록 지우기’를 눌러 이전 문답을 초기화합니다.

한국어 질문은 `/llm`, 번역은 `/translate`에서 같은 모델을 사용합니다. 번역 시 인명은 Park Gi-jun으로 표기하고 숫자와 전화번호를 원문과 대조합니다. 구어체 개인정보 질문은 필요할 때 같은 의미의 학습 질문으로 바꾸어 번역하므로 표현이 달라질 수 있습니다. 주소 영문 표기는 모델이 생성하므로 제출 전에 직접 확인하세요.
