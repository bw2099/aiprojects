import os
import re
import json
import duckdb
import pandas as pd
import gradio as gr
import requests
from io import StringIO
from textwrap import dedent

# ----------------------------
# Config
# ----------------------------
HF_TOKEN = os.getenv("HF_TOKEN", "").strip()
# You can use any Llama 3 instruct model hosted on HF Inference API.
# Popular choice: "meta-llama/Meta-Llama-3-8B-Instruct" (requires HF access).
MODEL_ID = os.getenv("HF_MODEL_ID", "meta-llama/Meta-Llama-3-8B-Instruct").strip()

if not HF_TOKEN:
    print("WARNING: HF_TOKEN not set. Please set HF_TOKEN environment variable or .env file.")

HF_API_URL = f"https://api-inference.huggingface.co/models/{MODEL_ID}"
HF_HEADERS = {"Authorization": f"Bearer {HF_TOKEN}"}

# ----------------------------
# Helper: prompt template to get pure SQL back
# ----------------------------
SQL_SYSTEM_INSTRUCTIONS = dedent("""
You are a helpful data analyst that ONLY writes SQL for DuckDB to answer questions about a single table named data.
Rules you MUST follow:
- Output ONLY a SQL SELECT query and nothing else.
- Do NOT include markdown, explanation, backticks, or surrounding text.
- The table name is exactly: data
- Use DuckDB SQL dialect.
- READ-ONLY: Never use INSERT, UPDATE, DELETE, CREATE, ALTER, DROP, ATTACH, COPY, PRAGMA, or statements other than SELECT.
- If the user asks for general info like "what columns exist?", return a simple SELECT listing columns from duckdb's pragma table functions:
    SELECT column_name, data_type FROM information_schema.columns WHERE table_name = 'data';
- If the user doesn't specify a limit and the result could be large, include an appropriate LIMIT (e.g., 50).
- Strings use single quotes.
- For case-sensitive column names, use "double quotes".
- Today's task is ONLY to return the SQL; do not summarize or restate.
""").strip()


def build_schema(df: pd.DataFrame) -> str:
    lines = []
    for col, dtype in df.dtypes.items():
        lines.append(f"- {col}: {str(dtype)}")
    return "\n".join(lines)


def build_few_shot_examples():
    return dedent("""
    Examples:
    Q: Show the total number of rows.
    SELECT COUNT(*) AS row_count FROM data;

    Q: Average "price" by "category", highest first, top 20.
    SELECT "category", AVG("price") AS avg_price
    FROM data
    GROUP BY "category"
    ORDER BY avg_price DESC
    LIMIT 20;

    Q: What columns exist?
    SELECT column_name, data_type FROM information_schema.columns WHERE table_name = 'data';
    """).strip()


def make_prompt(user_question: str, df: pd.DataFrame) -> str:
    schema = build_schema(df)
    sample = df.head(5).to_csv(index=False)
    prompt = dedent(f"""
    {SQL_SYSTEM_INSTRUCTIONS}

    Table name: data

    Columns (name: dtype):
    {schema}

    Sample rows (CSV head):
    {sample}

    {build_few_shot_examples()}

    Now write ONLY the SQL (a single SELECT) to answer:
    {user_question}
    """).strip()
    return prompt


def call_llama_for_sql(prompt: str) -> str:
    """
    Calls HF Inference API (text-generation) and returns raw generated text.
    We explicitly request short, deterministic output.
    """
    payload = {
        "inputs": prompt,
        "parameters": {
            "max_new_tokens": 300,
            "temperature": 0.0,
            "top_p": 1.0,
            "return_full_text": False,
            # Some Llama builds benefit from this; API will ignore if unsupported:
            "stop": ["\n\n", "\nQ:", "```"]
        }
    }
    r = requests.post(HF_API_URL, headers=HF_HEADERS, json=payload, timeout=60)
    r.raise_for_status()
    data = r.json()
    # HF Inference most commonly returns a list of dicts with "generated_text"
    if isinstance(data, list) and data and "generated_text" in data[0]:
        return data[0]["generated_text"].strip()
    # Some models return dict with "generated_text"
    if isinstance(data, dict) and "generated_text" in data:
        return data["generated_text"].strip()
    # Or raw text
    if isinstance(data, str):
        return data.strip()
    return json.dumps(data)


FORBIDDEN = re.compile(
    r"\b(INSERT|UPDATE|DELETE|CREATE|ALTER|DROP|ATTACH|COPY|PRAGMA)\b",
    re.IGNORECASE
)

def extract_select_sql(text: str) -> str:
    """
    Extract the first SELECT ... ; (optional semicolon) and sanitize.
    """
    # Remove code fences/backticks if model added any
    text = text.strip().strip("`").strip()
    # Find first SELECT
    m = re.search(r"(?is)\bSELECT\b.*", text)
    if not m:
        return ""
    candidate = m.group(0).strip()
    # Truncate at first standalone backticks or extraneous explanation
    candidate = candidate.split("```")[0].strip()
    # If multiple statements, keep only up to the first semicolon
    if ";" in candidate:
        candidate = candidate.split(";")[0] + ";"

    # Basic safety: forbid DDL/DML/etc
    if FORBIDDEN.search(candidate):
        return ""

    # Must start with SELECT
    if not re.match(r"(?is)^\s*SELECT\b", candidate):
        return ""

    return candidate


# ----------------------------
# Core app state
# ----------------------------
class CSVChatState:
    def __init__(self):
        self.df = None
        self.duck = None
        self.loaded_info = ""

    def load_csv(self, file_obj) -> str:
        # Accepts UploadedFile or path
        if hasattr(file_obj, "name"):
            path = file_obj.name
        else:
            path = str(file_obj)

        df = pd.read_csv(path)
        self.df = df
        self.duck = duckdb.connect(database=":memory:")
        # Register as a view "data"
        # duckdb can directly register pandas DataFrame:
        self.duck.register("data", df)

        info = dedent(f"""
        ✅ Loaded CSV: {os.path.basename(path)}
        Rows: {len(df):,} | Columns: {len(df.columns)}
        Columns: {", ".join(df.columns.astype(str).tolist())}
        """).strip()
        self.loaded_info = info
        return info

    def ask(self, question: str) -> tuple[str, str]:
        """
        Returns (assistant_response, sql_used)
        """
        if self.df is None:
            return ("Please upload a CSV first.", ""), ""

        # Build prompt & ask LLM for SQL
        prompt = make_prompt(question, self.df)
        try:
            raw = call_llama_for_sql(prompt)
        except Exception as e:
            return (f"LLM call failed: {e}", ""), ""

        sql = extract_select_sql(raw)
        if not sql:
            # Fallback: show columns/help
            fallback = (
                "I couldn't reliably generate a safe SELECT.\n\n"
                "Try rephrasing the question, or start with:\n"
                "- \"What columns exist?\"\n"
                "- \"Show 5 random rows\"\n"
                "- \"Count rows where <condition>\"\n"
            )
            return (fallback, f"(raw)\n{raw}"), ""

        # If the query might be huge and lacks LIMIT, add a safety LIMIT
        if re.search(r"(?is)\bLIMIT\b", sql) is None:
            sql = sql.rstrip(";") + " LIMIT 200;"

        # Execute SQL safely (DuckDB is in-memory, table is read-only)
        try:
            result_df = self.duck.execute(sql).fetchdf()
        except Exception as e:
            return (f"SQL execution error:\n{e}\n\nSQL was:\n{sql}", sql)

        # Format a nice response
        if result_df.empty:
            reply = f"(No rows)\n\nSQL:\n{sql}"
        else:
            # Trim very wide outputs
            with pd.option_context("display.max_rows", 50, "display.max_columns", 20, "display.width", 120):
                table_str = result_df.to_string(index=False)
            reply = f"{table_str}\n\nSQL:\n{sql}"

        return reply, sql


# ----------------------------
# Gradio UI
# ----------------------------
state = CSVChatState()

def on_file_upload(file):
    info = state.load_csv(file)
    return gr.update(visible=True), info, None  # show chat area

def on_ask(message, history):
    # history is [(user, assistant), ...] not needed here
    answer, _ = state.ask(message)
    return answer

with gr.Blocks(title="CSV Chat (Llama 3 + DuckDB)") as demo:
    gr.Markdown("# 🗂️ CSV Chatbot (Gradio + Llama 3 + DuckDB)\nUpload a CSV, then ask questions in plain English.")
    with gr.Row():
        file_input = gr.File(label="Upload CSV", file_types=[".csv"])
    load_info = gr.Markdown(visible=True)

    # Chat appears after file upload
    chat = gr.ChatInterface(
        fn=on_ask,
        type="messages",
        chatbot=gr.Chatbot(height=420, label="Chat"),
        textbox=gr.Textbox(placeholder="e.g., average price by category", container=True, scale=1),
        additional_inputs=None,
        retry_btn=None, undo_btn=None, clear_btn=True
    )
    chat_wrapper = chat  # for potential visibility control (kept always visible here)

    file_input.change(fn=on_file_upload, inputs=file_input, outputs=[chat_wrapper, load_info,])

if __name__ == "__main__":
    # If using a .env file, allow it silently
    try:
        from dotenv import load_dotenv; load_dotenv()
    except Exception:
        pass

    if not HF_TOKEN:
        print("\n[NOTE] Set HF_TOKEN before asking questions so the model can translate NL -> SQL.\n")

    demo.launch()
