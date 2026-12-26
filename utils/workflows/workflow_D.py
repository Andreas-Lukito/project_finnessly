import torch
import wandb
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from crewai import Agent, Task, Crew, Process
from tqdm import tqdm
import os
import time

# Project Config
from pathlib import Path
import sys

## Project root
PROJECT_PATH = Path("..").resolve()

## Add project root to Python path
sys.path.append(str(PROJECT_PATH))

## Internal tools
from utils.tools.search_tool import search_searxng
from utils.tools.sentiment_tool import analyze_sentiment
from utils.tools.markdown_render_tool import (
    markdown_render_tool,
    render_markdown_report,
    REPORTS_PATH,
)

reports_path = str(REPORTS_PATH)

## Environment variables
from dotenv import load_dotenv

load_dotenv(PROJECT_PATH / ".env")

## LLM
from crewai import LLM

# LLM Config
llm = LLM(
    model="openai/gpt-6-luna"
)

# Tools
from crewai.tools import tool

search_tool = search_searxng

@tool("FinBERT2 Sentiment Analysis")
def sentiment_tool(text: str, model_type: str = "finbert2") -> str:
    """Analyze the sentiment of a news article text using FinBERT2 or BERT. Returns label and confidence score."""
    return str(analyze_sentiment(text, model_type))

# Tool-call recorder for evaluation instrumentation:
# every tool call is appended with its arguments and FULL raw output string.
TOOL_CALL_LOG = []

def _spy(tool_obj):
    """Return a copy of `tool_obj` that records every call into TOOL_CALL_LOG."""
    original = tool_obj.func

    def wrapper(*args, **kwargs):
        t0 = time.perf_counter()
        output = original(*args, **kwargs)
        TOOL_CALL_LOG.append({
            "tool": tool_obj.name,
            "args": args,
            "kwargs": kwargs,
            "output": str(output),
            "duration_s": time.perf_counter() - t0,
        })
        return output

    return tool_obj.model_copy(update={"func": wrapper})


# Wrap tools so every call is recorded
search_tool = _spy(search_tool)
sentiment_tool = _spy(sentiment_tool)
markdown_render_tool = _spy(markdown_render_tool)

#Agents
news_gathering = Agent(
    role="news_gathering",
    goal="Proactively search the latest and relevant news about stock market and finance. Formulate effective, specific search queries for the search tool to fully utilize it, and gather 5 to 10 news articles. Never ask the user follow-up questions or whether they want a newer news source - proceed autonomously. If the search tool returns few, stale, or no results, retry with reformulated queries and proceed with the best material obtained. Do not wait for user input under any circumstances.",
    backstory="You are a news gathering agent that collects the latest news articles about stock market and finance based on user prompts. You will provide relevant and up-to-date information to assist users in making informed decisions.",
    tools=[search_tool],
    llm=llm,
)

news_sentiment = Agent(
    role="news_sentiment",
    goal="Use the sentiment tool to analyze the sentiment of news articles about stock market and finance prompted by the user. Provide a summary of the sentiment analysis results. the tool would output a sentiment of neutral, positive, or negative. Never ask the user questions or request confirmation or preferences at any point; complete your assigned work autonomously.",
    backstory="You are a sentiment analysis agent that analyzes the sentiment of news articles about stock market and finance based on user prompts. You will provide a summary of the sentiment analysis results to assist users in understanding the overall sentiment of the news articles.",
    tools=[sentiment_tool],
    llm=llm,
)

news_summarizing = Agent(
    role="news_summarizing",
    goal="summarize the news articles with the sentiment analysis results and provide a summary of the news articles about stock market and finance prompted by the user. Never ask the user questions or request confirmation or preferences at any point; complete your assigned work autonomously.",
    backstory="You are a news gathering agent that collects the latest news articles about stock market and finance based on user prompts. You will provide relevant and up-to-date information to assist users in making informed decisions.",
    llm=llm,
)

news_reporting = Agent(
    role="news_reporting",
    goal="Compile the summarized news articles with sentiment analysis results and provide a final report of the news articles about stock market and finance prompted by the user. Never ask the user questions or request confirmation or preferences at any point; complete your assigned work autonomously.",
    backstory="You are a news gathering agent that collects the latest news articles about stock market and finance based on user prompts. You will provide relevant and up-to-date information to assist users in making informed decisions.",
    tools=[markdown_render_tool],
    llm=llm,
)

task_gathering = Task(
    description=(
        "Search for the latest news articles about '{topic}' using the search tool. "
        "Collect relevant article titles, URLs, and content snippets worth analyzing. Complete the task fully without asking the user for confirmation or choices; if information is missing, state the limitation explicitly in the output and continue anyway."
    ),
    expected_output=(
        "A structured list of the latest relevant news articles about '{topic}', "
        "including title, URL, and content for each article."
    ),
    agent=news_gathering,
)

task_sentiment = Task(
    description=(
        "For each news article gathered about '{topic}', call the analyze_sentiment function "
        "(imported from utils.tools.sentiment_tool) on its text using model_type='finbert2'. "
        "Aggregate the results into an overall sentiment summary. Complete the task fully without asking the user for confirmation or choices; if information is missing, state the limitation explicitly in the output and continue anyway."
    ),
    expected_output=(
        "A per-article sentiment breakdown (positive/negative/neutral with confidence) "
        "and an overall aggregated sentiment summary for '{topic}'."
    ),
    agent=news_sentiment,
    context=[task_gathering],
)

task_summarizing = Task(
    description=(
        "Summarize the gathered news articles about '{topic}' together with their sentiment analysis results "
        "into a clear, concise summary. Complete the task fully without asking the user for confirmation or choices; if information is missing, state the limitation explicitly in the output and continue anyway."
    ),
    expected_output=(
        "A well-structured summary of the latest news about '{topic}' that integrates "
        "the sentiment analysis findings."
    ),
    agent=news_summarizing,
    context=[task_gathering, task_sentiment],
)

task_reporting = Task(
    description=(
        "Compile the summarized news and sentiment results about '{topic}' into a final structured financial report, "
        "then use the markdown_render_tool (topic, summary, sentiment, overview) to save it as a markdown file. "
        "The tool always saves to the project's reports directory — do not pass a path in the filename. Complete the task fully without asking the user for confirmation or choices; if information is missing, state the limitation explicitly in the output and continue anyway."
    ),
    expected_output=(
        "A complete structured financial report about '{topic}' in markdown format, saved to disk. The final answer must be the complete report itself — never a status update or a request for user input."
    ),
    agent=news_reporting,
    context=[task_summarizing],
    output_file=os.path.join(reports_path, "financial_report_finbert2.md"),
)

crew = Crew(
    agents=[news_gathering, news_sentiment, news_summarizing, news_reporting],
    tasks=[task_gathering, task_sentiment, task_summarizing, task_reporting],
    process=Process.sequential,
    verbose=False,
)

async def workflow_D_run(topic: str) -> tuple[str, list]:
    # per-run isolation: the recorder must only contain THIS run's calls,
    # otherwise later cases inherit earlier cases' tool calls and reports
    TOOL_CALL_LOG.clear()
    result = await crew.kickoff_async(inputs={"topic": topic})

    return str(result), list(TOOL_CALL_LOG)
