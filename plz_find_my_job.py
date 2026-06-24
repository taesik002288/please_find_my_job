import os
import sys
import io
import streamlit as st
import docx
import pdfplumber

from crewai import Agent, Task, Crew, Process
from crewai_tools import SerperDevTool

# Fix encoding issues for terminal
sys.stdout.reconfigure(encoding='utf-8')

# ==================================================
# Streamlit Configuration
# ==================================================

st.set_page_config(
    page_title="국가 취업 지원 Agent",
    layout="wide"
)

st.title("국가 취업 지원 Agent")
st.write("CrewAI 기반 채용 분석 및 직무 추천 서비스")

# ==================================================
# API KEY Input
# ==================================================

with st.sidebar:
    st.header("API Configuration")

    openai_api_key = st.text_input(
        "OpenAI API Key",
        type="password"
    )

    serper_api_key = st.text_input(
        "Serper API Key",
        type="password"
    )

if openai_api_key:
    os.environ["OPENAI_API_KEY"] = openai_api_key

if serper_api_key:
    os.environ["SERPER_API_KEY"] = serper_api_key

# ==================================================
# User Input
# ==================================================

st.subheader("원하는 직무를 입력해주세요")

target_job = st.text_input(
    "원하는 직무",
    value="예) AI 엔지니어"
)

target_industry = st.text_input(
    "원하는 산업군",
    value="예) IT, 금융, 제조"
)

resume_file = st.file_uploader(
    "이력서 파일 업로드 (PDF 또는 Word)",
    type=["pdf", "docx"],
    help=".pdf 또는 .docx 형식의 이력서 파일을 업로드하세요."
)

# 파일에서 텍스트 추출
resume_text = ""
if resume_file is not None:
    if resume_file.type == "application/pdf":
        with pdfplumber.open(resume_file) as pdf:
            for page in pdf.pages:
                text = page.extract_text()
                if text:
                    resume_text += text + "\n"
    elif resume_file.type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
        doc = docx.Document(io.BytesIO(resume_file.read()))
        for para in doc.paragraphs:
            if para.text.strip():
                resume_text += para.text + "\n"

    if resume_text.strip():
        with st.expander("📄 추출된 이력서 내용 미리보기"):
            st.text(resume_text[:2000] + ("..." if len(resume_text) > 2000 else ""))
    else:
        st.warning("파일에서 텍스트를 추출할 수 없습니다. 파일 내용을 확인해 주세요.")

# ==================================================
# Execution
# ==================================================

if st.button("Start Career Analysis"):

    if not openai_api_key:
        st.error("Please enter your OpenAI API Key.")
        st.stop()

    if not serper_api_key:
        st.error("Please enter your Serper API Key.")
        st.stop()

    if not resume_file:
        st.error("이력서 파일을 업로드해주세요.")
        st.stop()

    if not resume_text.strip():
        st.error("파일에서 텍스트를 읽을 수 없습니다. 다른 파일을 업로드해주세요.")
        st.stop()

    with st.spinner("Analyzing with CrewAI..."):

        # ==================================================
        # Tool
        # ==================================================

        search_tool = SerperDevTool()

        # ==================================================
        # Output Rule
        # ==================================================

        OUTPUT_RULE = """
        IMPORTANT:

        Think and reason in English.

        Search in English when necessary.

        However, ALL final outputs MUST be written in Korean.

        Requirements:

        1. All explanations must be written in Korean.
        2. Do not use English titles.
        3. Company names may remain in English.
        4. Use Markdown formatting.
        5. Use Markdown tables when possible.
        6. Explain recommendations in Korean.
        7. Create a Korean career roadmap.
        """

        # ==================================================
        # Manager Agent
        # ==================================================

        planner_agent = Agent(
            role="Job Support Manager",
            goal=f"""
            Coordinate all agents and ensure the quality of the final report.

            {OUTPUT_RULE}
            """,
            backstory=f"""
            You are a senior employment consultant.

            {OUTPUT_RULE}
            """,
            llm="openai/gpt-4o-mini",
            allow_delegation=True,
            verbose=True
        )

        # ==================================================
        # Job Search Agent
        # ==================================================

        job_search_agent = Agent(
            role="Recruitment Analysis Specialist",
            goal=f"""
            Collect and analyze recent recruitment postings.

            {OUTPUT_RULE}
            """,
            backstory=f"""
            You are a former HR executive with 40 years of experience.

            {OUTPUT_RULE}
            """,
            tools=[search_tool],
            llm="openai/gpt-4o-mini",
            allow_delegation=False,
            verbose=True
        )

        # ==================================================
        # Resume Agent
        # ==================================================

        resume_agent = Agent(
            role="Resume Analysis Specialist",
            goal=f"""
            Analyze resumes and identify strengths and weaknesses.

            {OUTPUT_RULE}
            """,
            backstory=f"""
            You are an experienced headhunter.

            {OUTPUT_RULE}
            """,
            llm="openai/gpt-4o-mini",
            allow_delegation=False,
            verbose=True
        )

        # ==================================================
        # Matching Agent
        # ==================================================

        matching_agent = Agent(
            role="Career Matching Specialist",
            goal=f"""
            Match job postings with candidate qualifications.

            {OUTPUT_RULE}
            """,
            backstory=f"""
            You are a professional career consultant.

            {OUTPUT_RULE}
            """,
            llm="openai/gpt-4o-mini",
            allow_delegation=False,
            verbose=True
        )

        # ==================================================
        # Tasks
        # ==================================================

        job_search_task = Task(
            description=f"""
            Analyze recent recruitment postings.

            Target Job:
            {target_job}

            Target Industry:
            {target_industry}

            Focus primarily on Korean companies.

            Analyze:

            1. Company Name
            2. Position
            3. Main Responsibilities
            4. Required Skills
            5. Preferred Qualifications
            6. Technology Stack
            7. Recruitment Trends

            {OUTPUT_RULE}
            """,
            expected_output="""
            한국어 채용공고 분석 보고서

            Markdown 표 포함
            """,
            agent=job_search_agent
        )

        resume_analysis_task = Task(
            description=f"""
            Analyze the following resume.

            Resume:

            {resume_text}

            Evaluate:

            1. Education
            2. Experience
            3. Projects
            4. Technical Skills
            5. Certifications
            6. Strengths
            7. Skill Gaps

            {OUTPUT_RULE}
            """,
            expected_output="""
            한국어 이력서 분석 보고서
            """,
            agent=resume_agent
        )

        matching_task = Task(
            description=f"""
            Compare recruitment postings and candidate qualifications.

            Create:

            1. Top 10 Recommended Companies
            2. Top 10 Recommended Positions
            3. Suitability Score (0~100)
            4. Recommendation Reasons
            5. Skill Gap Analysis
            6. Employment Preparation Roadmap

            Prioritize Korean companies such as:

            - Samsung Electronics
            - LG Electronics
            - Hyundai Motor
            - SK Hynix
            - Naver
            - Kakao
            - Coupang
            - Nexon
            - NCSoft

            {OUTPUT_RULE}
            """,
            expected_output="""
            한국어 취업 추천 보고서

            포함 내용:

            - 추천 기업 TOP 10
            - 추천 직무 TOP 10
            - 적합도 점수
            - 부족 역량 분석
            - 취업 준비 로드맵

            모든 내용은 한국어로 작성
            """,
            agent=matching_agent,
            context=[job_search_task, resume_analysis_task]
        )

        # ==================================================
        # Crew
        # ==================================================

        crew = Crew(
            agents=[
                job_search_agent,
                resume_agent,
                matching_agent
            ],
            tasks=[
                job_search_task,
                resume_analysis_task,
                matching_task
            ],
            process=Process.hierarchical,
            manager_agent=planner_agent,
            verbose=True
        )

        # ==================================================
        # 실행
        # ==================================================

        result = crew.kickoff()

        st.success("취업 분석 완료!")

        st.markdown("## 📗 최종 취업 분석 결과")
        st.markdown(str(result))