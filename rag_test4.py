import os
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile
from threading import Timer
from typing import NamedTuple

import httpx
import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langserve import RemoteRunnable
from streamlit.errors import StreamlitSecretNotFoundError
from transformers import AutoTokenizer

EMBEDDING_MODEL = "jhgan/ko-sroberta-multitask"
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3-pkj")
MAX_ANSWER_CHARS = 800
LOCAL_PROFILE_FLAG = "PKJ_LOCAL_PROFILE"
FACULTY_ROW = re.compile(r"^\s*([가-힣]{2,4}) {2,}([가-힣]{2,4})(?= {2,}|$)")
CLUB_NAME = re.compile(r"(?<![A-Za-z0-9])(?:SWAP|Logic|JIP|SM)(?![A-Za-z0-9])", re.IGNORECASE)
BUILDING_NAME = re.compile(r"([가-힣]{1,12}관)(?:은|는|이|가|의)?(?=[\s?!.,]|$)")
LOCATION_REQUEST = re.compile(r"어디|위치|찾아|가는\s*길")
STUDENT_CONTACT = re.compile(
    r"(?:박\s*기준|학생|챗봇을\s*만든\s*(?:사람|분)).{0,24}"
    r"(?:전화\s*(?:번호)?|휴대폰|핸드폰|연락처|이메일)"
)
CREATOR_PROFILE = re.compile(
    r"(?:박\s*기준|제작자|챗봇을\s*만든\s*(?:사람|학생|분)|(?<!\w)(?:내|제)\s+)"
    r".{0,24}(?:전화\s*(?:번호)?|휴대\s*폰|핸드폰|연락처|집\s*주소|자택\s*주소|거주지|사는\s*곳|어디\s*(?:에\s*)?살)"
)
CLARIFY_REQUEST = re.compile(
    r"(?:좀\s*(?:더\s*)?|더\s*)?(?:정확하게|정확히|구체적으로|자세히)"
    r"\s*(?:(?:다시\s*)?(?:알려\s*줘|답해\s*줘|말해\s*줘))?[.!?]*"
)
ONE_SENTENCE_SUMMARY = re.compile(r"한\s*문장(?:으로|만).*요약|한\s*줄(?:로|만).*요약")
STUDENT_QUESTION = re.compile(
    r"(?:챗봇|챗 봇|너|넌|당신).{0,20}(?:누구|만들|제작|개발|이름|학생|전공|학년|성별|학교|학번)"
    r"|(?:학생|재학생).{0,16}(?:누구|이름|소개|학년|전공|성별|학번)"
    r"|(?:만든|제작한|개발한)\s*(?:사람|학생)|몇\s*학년|학번|성별|무슨\s*전공"
)
SCHOOL_QUESTION = re.compile(
    r"동서울대|컴퓨터\s*소프트웨어\s*(?:학)?과|학과|학교|캠퍼스|교수|동아리"
    r"|\b(?:SWAP|Logic|JIP|SM)\b|교육\s*(?:과정|목표|방침)|커리큘럼"
    r"|전공\s*심화|교육\s*트랙|취업\s*(?:률|현황|분포)|졸업\s*후\s*진로|자격증",
    re.IGNORECASE,
)
HISTORY_REFERENCE = re.compile(
    r"(?:위(?:의|에)?|이전(?:에)?|직전|앞선|방금|아까|앞에서|전에)\s*"
    r"(?:답변|대답|질문|문장|내용|말|걸|꺼|것)"
    r"|(?:그|이)\s*(?:답변|대답|질문|문장|내용)"
    r"|그걸|그거|그것|내가\s*(?:(?:방금|이전에|아까|앞에서|전에)\s*)?(?:질문한|물어본)"
    r"|previous\s+(?:answer|question|sentence|response)",
    re.IGNORECASE,
)
QUESTION_REFERENCE = re.compile(
    r"질문|물어본|previous\s+question", re.IGNORECASE
)
ENGLISH_REQUEST = re.compile(r"영어로|영문으로|영어\s*번역|in English|to English", re.IGNORECASE)
ANSWER_REFERENCE = re.compile(r"(?:질문(?:한|의|에\s*대한)|물어본)\s*(?:답|대답)|(?:답변|대답)\s*을")
TRANSLATION_ECHO = re.compile(
    r"\b(?:the\s+)?(?:above|following|given|previous|next|original)\s+"
    r"(?:sentence|text|phrase|answer)\b[^.!?\n]*\b(?:english|translat\w*)\b"
    r"|\b(?:translate|write|return|provide|give|output)\s+(?:only\s+)?"
    r"(?:it\s+|the\s+)?(?:following|above|translation|english|into\s+english)\b"
    r"|\b(?:translation result|in one line)\b",
    re.IGNORECASE,
)
ENGLISH_QUESTION_START = re.compile(
    r"^(?:what|who|whom|whose|which|where|when|why|how|is|are|am|was|were|do|does|did"
    r"|can|could|may|might|will|would|should|shall|has|have|had|must)\b",
    re.IGNORECASE,
)


class SchoolDocument(NamedTuple):
    retriever: object
    faculty_names: list[str]
    faculty_sources: list[str]
    clubs: dict[str, tuple[str, str, int]]
    page_text: str


@st.cache_resource
def embedding_tools():
    tokenizer = AutoTokenizer.from_pretrained(EMBEDDING_MODEL)
    splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
        tokenizer, chunk_size=110, chunk_overlap=20
    )
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    return splitter, embeddings


def process_pdf(pdf_bytes):
    with TemporaryDirectory() as temp:
        pdf_path = Path(temp) / "document.pdf"
        pdf_path.write_bytes(pdf_bytes)
        pages = PyPDFLoader(
            str(pdf_path), mode="page", extraction_mode="layout"
        ).load()

    pages = [page for page in pages if page.page_content.strip()]
    if not pages:
        raise ValueError("PDF에서 글자를 추출할 수 없어요.")

    faculty_names = []
    faculty_sources = []
    clubs = {}
    for page in pages:
        lines = [line.rstrip() for line in page.page_content.splitlines() if line.strip()]
        page_number = page.metadata["page"] + 1
        names = []
        if "DONG SEOUL UNIVERSITY" in page.page_content and "컴퓨터소프트웨어학과" in page.page_content:
            for i, line in enumerate(lines):
                match = FACULTY_ROW.match(line)
                if match and any(text.count("@") == 2 for text in lines[i + 1:i + 5]):
                    names.extend(match.groups())
        if "전공동아리" in page.page_content:
            for heading, detail in zip(lines, lines[1:]):
                name = re.split(r" {2,}", heading.strip(), maxsplit=1)[0]
                description = re.split(r" {2,}", detail.strip(), maxsplit=1)[0]
                if CLUB_NAME.fullmatch(name) and "동아리" in description:
                    clubs[name.casefold()] = (name, description, page_number)
        if len(names) >= 4:
            faculty_names.extend(names)
            faculty_sources.append(
                f"[PDF {page_number}쪽] 교수진 연락처 영역에 나온 이름: "
                + ", ".join(names)
            )
        page.page_content = "\n".join(" ".join(line.split()) for line in lines)

    splitter, embeddings = embedding_tools()
    chunks = splitter.split_documents(pages)
    index = FAISS.from_documents(chunks, embeddings)
    retriever = index.as_retriever(search_type="mmr", search_kwargs={"k": 3})
    return SchoolDocument(
        retriever=retriever,
        faculty_names=list(dict.fromkeys(faculty_names)),
        faculty_sources=faculty_sources,
        clubs=clubs,
        page_text=re.sub(r"\s+", "", "\n".join(page.page_content for page in pages)),
    )


def get_rag_answer(question, document):
    club_names = set(name.casefold() for name in CLUB_NAME.findall(question))
    if len(club_names) == 1 and club_names.issubset(document.clubs) and not re.search(
        r"비교|차이|연락처|전화|이메일|가입|신청", question
    ):
        name, description, page = document.clubs[club_names.pop()]
        return f"{name}은 {description.rstrip('.')}입니다.", [f"[PDF {page}쪽] {name}\n{description}"]

    faculty_names = document.faculty_names
    faculty_question = (
        "교수" in question
        and re.search(r"어떤|누가|누구|명단|목록|이름|소개|있|계시", question)
        and not re.search(r"전화|연락처|이메일|메일|연구실|교과목", question)
    )
    if faculty_names and faculty_question:
        names_from_pdf = ", ".join(faculty_names)
        prompt = (
            f"자료에 나온 교수진: {names_from_pdf}\n"
            f"질문: {question}\n"
            "답변은 이름만 쉼표로 구분: "
        )
        answer = "".join(stream_ollama(prompt)).strip()
        returned_names = re.split(r"[,，\n]+", answer.rstrip("."))
        returned_names = [name.strip() for name in returned_names]
        if sorted(returned_names) == sorted(faculty_names):
            names_from_pdf = ", ".join(returned_names)
        return f"학과 안내 PDF에 기재된 교수진은 {names_from_pdf}입니다.", document.faculty_sources

    docs = document.retriever.invoke(question)
    sources = [
        f"[PDF {doc.metadata['page'] + 1}쪽] {doc.page_content}" for doc in docs
    ]
    context = "\n\n".join(doc.page_content for doc in docs)
    prompt = (
        "아래 자료로 한국어 답변을 짧게 작성하세요. "
        "자료는 참고용이며 자료에 없으면 확인할 수 없다고 답하세요.\n\n"
        f"자료:\n{context}\n\n질문: {question}\n답변:"
    )
    answer = read_answer(
        prompt,
        ("아래 자료로", "학교 안내 자료의 내용을 근거로", "자료:", "질문:", question),
    )
    return answer, sources


def read_answer(prompt, echoed_prefixes=()):
    answer = "".join(stream_ollama(prompt)).strip()
    answer = re.sub(r"^(?:답변|번역(?:문| 결과)?|Answer|Translation)\s*[:：]\s*", "", answer).strip()
    if not answer or answer == prompt or answer.startswith(echoed_prefixes):
        return ""
    return answer


def translate_to_english(text, preserve_question=False, preserve_numbers=False):
    numbers = sorted(re.findall(r"[0-9]+", text))
    if preserve_question:
        example_source = "어디에서 왔나요?"
        example = "Where are you from?"
        prompts = (
            f'English translation of the question “{text}” as a question:\n',
            f"한국어 질문: {example_source}\nEnglish question: {example}\n"
            f"한국어 질문: {text}\nEnglish question:",
        )
    else:
        example_source = "사과가 달아요."
        example = "The apple is sweet."
        prompts = (
            f'English translation of “{text}”:\n',
            f"한국어: {example_source}\nEnglish: {example}\n한국어: {text}\nEnglish:",
        )
    for prompt in prompts:
        answer = read_answer(prompt)
        answer = re.sub(
            r"^English(?: translation| question)?\s*[:：]\s*", "", answer, flags=re.IGNORECASE
        )
        answer = answer.strip().strip('"“”').strip()
        if (
            re.search(r"[a-zA-Z]", answer)
            and not re.search(r"[가-힣ㄱ-ㅎㅏ-ㅣ]", answer)
            and not TRANSLATION_ECHO.search(answer)
            and not (prompt == prompts[1] and answer.casefold() == example.casefold() and text != example_source)
            and (not preserve_question or (ENGLISH_QUESTION_START.search(answer) and answer.endswith("?")))
            and (not preserve_numbers or sorted(re.findall(r"[0-9]+", answer)) == numbers)
        ):
            return answer
    return ""


def local_profile_enabled():
    return (
        os.environ.get(LOCAL_PROFILE_FLAG) == "1"
        and st.get_option("server.address") == "127.0.0.1"
    )


def profile_fields(question):
    standalone = re.match(r"^(?:전화\s*번호|집\s*주소|자택\s*주소|연락처)\s*(?:[은는이가를?]|$)", question)
    if not (CREATOR_PROFILE.search(question) or standalone):
        return []
    fields = []
    if re.search(r"전화|휴대\s*폰|핸드폰|연락처", question):
        fields.append("phone")
    if re.search(r"집\s*주소|자택|거주지|사는\s*곳|어디\s*(?:에\s*)?살", question):
        fields.append("address")
    return fields


def web_profile_answer(fields, code):
    if not code:
        return "왼쪽에 검사 암호를 입력한 뒤 다시 질문해 주세요."
    url, token = rag_connection_settings()
    if not url.startswith("https://") or not url.rstrip("/").endswith("/llm") or not token:
        return "웹앱의 HTTPS LangServe 연결 설정을 확인해 주세요."
    endpoint = url.rstrip("/").removesuffix("/llm") + "/profile"
    headers = {
        "Authorization": f"Bearer {token}",
        "X-Profile-Code": code,
        "ngrok-skip-browser-warning": "true",
    }
    answers = []
    try:
        with httpx.Client(timeout=12.0) as client:
            for field in fields:
                response = client.post(endpoint, json={"field": field}, headers=headers)
                if response.status_code == 403:
                    return "검사 암호가 일치하는지 확인해 주세요."
                if response.status_code == 401:
                    return "학교 PC와 웹앱의 RAG 접속 설정을 확인해 주세요."
                if response.status_code == 404:
                    return "학교 PC에서 검사 서버와 CSV 문답을 확인해 주세요."
                response.raise_for_status()
                answers.append(response.json()["answer"])
    except (httpx.HTTPError, ValueError, KeyError):
        return "학교 PC의 검사 서버에 연결하지 못했어요."
    return "\n\n".join(answers)


def answer_question(question, previous_turn, document, use_rag=True):
    """Return the answer and any PDF excerpts used for this question."""
    if STUDENT_CONTACT.search(question) and not CREATOR_PROFILE.search(question):
        return "학생의 개인 연락처는 확인할 수 없어요.", []

    clarify = CLARIFY_REQUEST.fullmatch(question)
    refers_back = clarify or HISTORY_REFERENCE.search(question) or re.match(
        r"^(?:이거\s*)?(?:영어로|영문으로|영어\s*번역|다시\s*요약해|더\s*짧게)", question
    )
    if refers_back:
        if previous_turn is None:
            return "이 채팅에서 먼저 질문하고 답변을 받아 주세요.", []

        previous_question, previous_answer = previous_turn
        if clarify:
            question = previous_question
        if ENGLISH_REQUEST.search(question):
            use_previous_question = QUESTION_REFERENCE.search(question) and not ANSWER_REFERENCE.search(question)
            text = previous_question if use_previous_question else previous_answer
            preserve_question = bool(use_previous_question and text.endswith(("?", "？")))
            preserve_numbers = bool(CREATOR_PROFILE.search(previous_question))
            return translate_to_english(
                text, preserve_question=preserve_question, preserve_numbers=preserve_numbers
            ), []

        if not clarify:
            if (
                len(previous_answer) <= 100
                and ONE_SENTENCE_SUMMARY.search(question)
                and not re.search(r"[.?!]\s|\n", previous_answer.strip())
            ):
                return previous_answer, []
            prompt = (
                f"이전 질문: {previous_question}\n이전 답변: {previous_answer}\n\n"
                f"후속 질문: {question}\n답변:"
            )
            return read_answer(prompt, ("이전 질문:", "이전 답변:", "후속 질문:")), []

    if CREATOR_PROFILE.search(question):
        return read_answer(question), []

    if use_rag and document is not None and not STUDENT_QUESTION.search(question):
        building = BUILDING_NAME.search(question) if LOCATION_REQUEST.search(question) else None
        if building and building[1] not in document.page_text:
            return f"업로드한 PDF에서 {building[1]}의 위치를 확인할 수 없어요.", []
        if building or SCHOOL_QUESTION.search(question) or CLUB_NAME.search(question):
            return get_rag_answer(question, document)
    return read_answer(question), []


def rag_connection_settings():
    try:
        url = st.secrets.get("RAG_SERVER_URL", "").strip()
        token = st.secrets.get("RAG_ACCESS_TOKEN", "")
    except StreamlitSecretNotFoundError:
        url, token = "", ""
    url = os.environ.get("RAG_SERVER_URL", url).strip()
    token = os.environ.get("RAG_ACCESS_TOKEN", token)
    return url, token


def stream_ollama(prompt):
    if local_profile_enabled():
        yield from stream_local_ollama(prompt)
        return

    url, token = rag_connection_settings()
    if url:
        if not token:
            raise RuntimeError("Streamlit Secrets에 RAG_ACCESS_TOKEN을 설정해 주세요.")
        remote = connect_langserve(url, token)
        try:
            answer = remote.invoke(prompt)
        except httpx.HTTPStatusError as error:
            if error.response.status_code == 401:
                raise RuntimeError("Streamlit Secrets와 로컬 LangServe의 접속 암호가 일치하는지 확인해 주세요.") from error
            raise RuntimeError("ngrok 주소와 로컬 Ollama·LangServe 실행 상태를 확인해 주세요.") from error
        except httpx.RequestError as error:
            raise RuntimeError("로컬 모델 서버에 연결할 수 없어요. ngrok과 LangServe를 확인해 주세요.") from error
        if not isinstance(answer, str):
            raise RuntimeError("로컬 모델 서버가 예상과 다른 형식으로 응답했어요.")
        yield answer[:MAX_ANSWER_CHARS]
    else:
        yield from stream_local_ollama(prompt)


@st.cache_resource
def connect_langserve(url, token):
    return RemoteRunnable(
        url.rstrip("/") + "/",
        headers={
            "Authorization": f"Bearer {token}",
            "ngrok-skip-browser-warning": "true",
        },
        timeout=180.0,
    )


def stream_local_ollama(prompt):
    env = {**os.environ, "OLLAMA_HOST": "127.0.0.1:11434"}
    listed = subprocess.run(
        ["ollama", "list"], env=env, capture_output=True, encoding="utf-8",
        errors="replace", timeout=15, check=True,
    )
    names = {
        row.split(maxsplit=1)[0]
        for row in listed.stdout.splitlines()[1:]
        if row.strip()
    }
    if OLLAMA_MODEL not in names and f"{OLLAMA_MODEL}:latest" not in names:
        raise RuntimeError(f"로컬 Ollama에 등록된 모델 이름을 확인해 주세요. 현재 설정은 {OLLAMA_MODEL}입니다.")

    with TemporaryFile() as prompt_file, TemporaryFile() as error_file:
        prompt_file.write(prompt.encode("utf-8"))
        prompt_file.seek(0)
        with subprocess.Popen(
            ["ollama", "run", OLLAMA_MODEL],
            env=env,
            stdin=prompt_file,
            stdout=subprocess.PIPE,
            stderr=error_file,
            encoding="utf-8",
            errors="replace",
        ) as process:
            timer = Timer(180, process.kill)
            timer.daemon = True
            timer.start()
            try:
                remaining = MAX_ANSWER_CHARS
                for chunk in iter(lambda: process.stdout.read(16), ""):
                    yield chunk[:remaining]
                    remaining -= len(chunk)
                    if remaining <= 0:
                        return
                if process.wait() != 0:
                    error_file.seek(0)
                    detail = error_file.read().decode("utf-8", errors="replace").strip()
                    raise RuntimeError(detail or "Ollama가 답변을 끝내지 못했어요.")
            finally:
                timer.cancel()
                if process.poll() is None:
                    process.kill()


def render_sources(sources):
    if sources:
        with st.expander("검색한 PDF 문단"):
            for source in sources:
                st.text(source)


def reset_pdf():
    st.session_state.retriever = None


def clear_conversation():
    st.session_state.messages.clear()
    st.session_state.previous_turn = None


def main():
    st.title("동서울대학교 챗봇")
    if os.environ.get(LOCAL_PROFILE_FLAG) == "1" and not local_profile_enabled():
        st.error("개인정보 검사용 실행은 --server.address 127.0.0.1로 시작하세요.")
        return

    state = st.session_state
    state.setdefault("messages", [])
    state.setdefault("retriever", None)
    state.setdefault("previous_turn", None)

    with st.sidebar:
        profile_code = ""
        if not local_profile_enabled():
            profile_code = st.text_input(
                "검사 암호", type="password", max_chars=128, on_change=clear_conversation
            ).strip()
        pdf = st.file_uploader("안내 PDF 올리기", type=["pdf"], on_change=reset_pdf)
        if st.button("Process", disabled=pdf is None):
            state.retriever = None
            with st.spinner("PDF에서 글을 추출하고 검색을 준비하는 중…"):
                try:
                    state.retriever = process_pdf(pdf.getvalue())
                except ValueError as error:
                    st.error(str(error))
                except Exception:
                    st.error("PDF를 처리하지 못했어요. 파일을 열 수 있는지와 인터넷 연결을 확인해 주세요.")
        if state.retriever is not None:
            st.success("PDF 검색 준비 완료")
        use_rag = st.checkbox(
            "문서 검색 사용", value=True, disabled=state.retriever is None
        )
        if st.button("대화 기록 지우기"):
            clear_conversation()

    for role, content, sources in state.messages:
        with st.chat_message(role):
            st.write(content)
            render_sources(sources)

    question = st.chat_input("메시지를 입력해 주세요.", max_chars=800)
    if not question or not question.strip():
        return
    question = question.strip()

    sources = []
    state.messages.append(("user", question, []))
    with st.chat_message("user"):
        st.write(question)

    fields = profile_fields(question) if not local_profile_enabled() else []
    if fields:
        with st.chat_message("assistant"):
            answer = web_profile_answer(fields, profile_code)
            st.text(answer)
        state.previous_turn = None
        state.messages.append(("assistant", answer, []))
        return

    with st.chat_message("assistant"):
        try:
            with st.spinner("답변을 준비하는 중…"):
                answer, sources = answer_question(
                    question, state.previous_turn, state.retriever, use_rag=use_rag
                )
        except (OSError, subprocess.SubprocessError, RuntimeError) as error:
            sources = []
            answer = f"Ollama 실행을 확인해 주세요. {error}"
            st.error(answer)
        else:
            if answer == "이 채팅에서 먼저 질문하고 답변을 받아 주세요.":
                st.info(answer)
            elif answer:
                if CLARIFY_REQUEST.fullmatch(question) and state.previous_turn:
                    state.previous_turn = (state.previous_turn[0], answer)
                else:
                    state.previous_turn = (question, answer)
                st.write(answer)
            else:
                if ENGLISH_REQUEST.search(question) and state.previous_turn is not None:
                    answer = "모델에서 번역을 가져오지 못했어요. 앞서 받은 답변으로 다시 번역을 요청할 수 있어요."
                else:
                    answer = "모델에서 답변을 가져오지 못했어요. 질문을 다시 입력해 주세요."
                st.warning(answer)
            render_sources(sources)
    state.messages.append(("assistant", answer, sources))


if __name__ == "__main__":
    main()

