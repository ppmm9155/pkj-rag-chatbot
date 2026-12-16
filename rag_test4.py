import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

import httpx
import streamlit as st
from langserve import RemoteRunnable
from streamlit.errors import StreamlitSecretNotFoundError

EMBEDDING_MODEL = "jhgan/ko-sroberta-multitask"
MAX_ANSWER_CHARS = 800
FACULTY_ROW = re.compile(r"^\s*([가-힣]{2,4}) {2,}([가-힣]{2,4})(?= {2,}|$)")
CLUB_NAME = re.compile(r"(?<![A-Za-z0-9])(?:SWAP|Logic|JIP|SM)(?![A-Za-z0-9])", re.IGNORECASE)
BUILDING_NAME = re.compile(r"([가-힣]{1,12}관)(?:은|는|이|가|의)?(?=[\s?!.,]|$)")
LOCATION_REQUEST = re.compile(r"어디|위치|찾아|가는\s*길")
PROFILE_SUBJECT = re.compile(r"박\s*기준|제작자|개발자|챗봇.*(?:만든|제작)|(?:내|제)\s")
PHONE = re.compile(r"전화|휴대\s*폰|핸드폰|연락처")
ADDRESS = re.compile(r"집\s*주소|자택|거주지|사는\s*곳|어디\s*(?:에\s*)?살")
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
ENGLISH_REQUEST = re.compile(r"영어\s*로|영문\s*으로|영어\s*번역|in English|to English", re.IGNORECASE)
ANSWER_REFERENCE = re.compile(r"(?:질문(?:한|의|에\s*대한)|물어본)\s*(?:답|대답)|(?:답변|대답)\s*을")
CONVERSATION = re.compile(r"대화|문답|채팅|질문.*(?:답변|대답)|conversation|chat history", re.I)


class SchoolDocument(NamedTuple):
    retriever: object
    faculty_names: list[str]
    faculty_sources: list[str]
    clubs: dict[str, tuple[str, str, int]]
    page_text: str


@st.cache_resource
def embedding_tools():
    from langchain_huggingface import HuggingFaceEmbeddings
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from transformers import AutoTokenizer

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
    from langchain_community.document_loaders import PyPDFLoader
    from langchain_community.vectorstores import FAISS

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
        answer = invoke_model(prompt)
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
    answer = invoke_model(prompt)
    answer = re.sub(r"^(?:답변|번역(?:문| 결과)?|Answer|Translation)\s*[:：]\s*", "", answer).strip()
    if not answer or answer == prompt or answer.startswith(echoed_prefixes):
        return ""
    return answer


def invoke_model(text, *, translate=False):
    url, token = rag_connection_settings()
    code = st.session_state.get("profile_code", "").strip()
    url = url.rstrip("/")
    if not url.startswith(("https://", "http://127.0.0.1:", "http://localhost:")) or not url.endswith("/llm"):
        raise RuntimeError("RAG_SERVER_URL에 학교 서버의 HTTPS 주소와 /llm을 입력하세요.")
    if not token or not code or not code.isascii() or not code.isprintable():
        raise RuntimeError("서버 접속 설정과 검사 암호를 확인해 주세요.")
    if translate:
        url = url.removesuffix("/llm") + "/translate"
    # Each session supplies its own code. Never cache authenticated clients across visitors.
    try:
        remote = RemoteRunnable(
            url + "/",
            headers={"Authorization": f"Bearer {token}", "X-Profile-Code": code,
                     "ngrok-skip-browser-warning": "true"},
            timeout=180.0,
        )
        result = remote.invoke(text)
    except httpx.HTTPStatusError as error:
        if error.response.status_code == 403:
            raise RuntimeError("검사 암호를 확인해 주세요.") from None
        if error.response.status_code == 401:
            raise RuntimeError("학교 PC와 Streamlit의 접속 토큰을 확인해 주세요.") from None
        raise RuntimeError("학교 PC의 LangServe와 Ollama 실행 상태를 확인해 주세요.") from None
    except (httpx.HTTPError, ValueError, KeyError):
        raise RuntimeError("ngrok 주소와 학교 PC의 서버 연결을 확인해 주세요.") from None
    if not isinstance(result, str):
        raise RuntimeError("모델 응답 형식을 확인해 주세요.")
    return result.strip()[:MAX_ANSWER_CHARS]


def translation_requested(question):
    return ENGLISH_REQUEST.search(question) and (
        CONVERSATION.search(question) or HISTORY_REFERENCE.search(question)
        or re.match(r"^(?:이거\s*)?(?:영어로|영문으로|영어\s*번역)", question)
    )


def translate_question(question):
    result = invoke_model(question, translate=True)
    prompts = profile_prompts(question)
    if not prompts or (result.endswith("?") and
                       (not PHONE.search(question) or re.search("phone|contact", result, re.I)) and
                       ("주소" not in question or "address" in result.lower())):
        return result
    # Retry colloquial profile questions using the equivalent training wording.
    parts = [invoke_model(prompt, translate=True) for prompt in prompts]
    return " ".join(parts) if all(parts) else ""


def translate_history(question, turns):
    if not turns:
        return ""
    if CONVERSATION.search(question):
        selected = turns[-1:] if re.search(r"직전|방금|마지막", question) else turns
        lines = []
        for number, (user, assistant) in enumerate(selected, 1):
            for role, text in (("Q", user), ("A", assistant)):
                translated = translate_question(text) if role == "Q" else invoke_model(text, translate=True)
                if not translated:
                    raise RuntimeError(f"{number}번째 {role} 번역을 검증하지 못했습니다. 원문은 유지됩니다.")
                lines.append(f"{role}{number}. {translated}")
        return "\n\n".join(lines)
    use_question = QUESTION_REFERENCE.search(question) and not ANSWER_REFERENCE.search(question)
    if use_question:
        return translate_question(turns[-1][0])
    return invoke_model(turns[-1][1], translate=True)


def profile_prompts(question):
    # Normalize wording to the questions used in training. Answers come only from Ollama.
    subject = PROFILE_SUBJECT.search(question)
    if not subject and not re.match(r"^(?:전화\s*번호|(?:집\s*|자택\s*)?주소|연락처)", question):
        return []
    if not subject and SCHOOL_QUESTION.search(question):
        return []
    prompts = []
    if ADDRESS.search(question) or ("주소" in question and "홈페이지" not in question):
        prompts.append("박기준의 집주소는?")
    if PHONE.search(question):
        prompts.append("박기준의 전화번호는?")
    return prompts


def answer_question(question, previous_turn, document, use_rag=True):
    """Return the answer and any PDF excerpts used for this question."""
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

    prompts = profile_prompts(question)
    if prompts:
        answers = [read_answer(prompt) for prompt in prompts]
        return ("\n".join(answers) if all(answers) else ""), []
    if not PROFILE_SUBJECT.search(question) and "학생" in question and PHONE.search(question):
        return "다른 학생의 개인 연락처는 확인할 수 없어요.", []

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


def render_sources(sources):
    if sources:
        with st.expander("검색한 PDF 문단"):
            for source in sources:
                st.text(source)


def reset_pdf():
    st.session_state.retriever = None


def clear_conversation():
    st.session_state.messages.clear()
    st.session_state.turns.clear()


def main():
    st.title("동서울대학교 챗봇")
    state = st.session_state
    state.setdefault("messages", [])
    state.setdefault("retriever", None)
    state.setdefault("turns", [])

    with st.sidebar:
        st.text_input("검사 암호", type="password", key="profile_code",
                      max_chars=128, on_change=clear_conversation)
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
            st.text(content)
            render_sources(sources)

    if not state.profile_code.strip():
        st.info("왼쪽에 검사 암호를 입력한 뒤 질문해 주세요.")
        return
    question = st.chat_input("메시지를 입력해 주세요.", max_chars=800)
    if not question or not question.strip():
        return
    question = question.strip()
    state.messages.append(("user", question, []))
    with st.chat_message("user"):
        st.text(question)

    with st.chat_message("assistant"):
        sources = []
        translating = translation_requested(question)
        previous = state.turns[-1] if state.turns else None
        try:
            with st.spinner("대화를 번역하는 중…" if translating else "답변을 준비하는 중…"):
                if translating:
                    if not previous:
                        raise RuntimeError("이 채팅에서 먼저 질문하고 답변을 받아 주세요.")
                    answer = translate_history(question, state.turns)
                else:
                    answer, sources = answer_question(question, previous, state.retriever, use_rag)
                if not answer:
                    raise RuntimeError("모델 응답을 확인하지 못했습니다. 원문을 유지합니다.")
        except RuntimeError as error:
            st.warning(str(error))
            return
        if not translating:
            original = previous[0] if previous and CLARIFY_REQUEST.fullmatch(question) else question
            state.turns.append((original, answer))
        state.messages.append(("assistant", answer, sources))
        st.text(answer)
        render_sources(sources)


if __name__ == "__main__":
    main()
