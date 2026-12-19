import os
import re
import pandas as pd
from functools import wraps
from flask import Flask, render_template, request, jsonify, session, redirect, url_for
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

load_dotenv(override=True)

app = Flask(__name__)
app.secret_key = "sahyadri-finops-enterprise-key-2026"

# Enterprise Auditor Credentials
VALID_USERS = {
    "admin@sahyadri.com": "Sahyadri@2026",
    "auditor@sahyadri.com": "Audit@123"
}

def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if "user" not in session:
            return redirect(url_for("login"))
        return f(*args, **kwargs)
    return decorated

# 1. Load PDF & Parse Structured DataFrame
PDF_PATH = "test_supplier_invoices_100.pdf"
PERSIST_DIR = "./chroma_invoices_db"

loader = PyPDFLoader(PDF_PATH)
invoice_docs = loader.load()

def parse_invoices_to_df(docs):
    records = []
    known_suppliers = [
        "Shree Ganesh Office Supplies", "Bharat Steel Traders",
        "Sahyadri Packaging Pvt Ltd", "Tech Nova Solutions",
        "Om Sai Electricals", "Kaveri Logistics & Freight",
        "Aarav Cloud Services", "Deccan Chemicals Ltd",
        "Mangal Printing Press", "Fresh Harvest Foods",
        "Raj Industrial Tools", "BlueWave Telecom",
        "Vishwa Cleaning Services", "Prime Auto Spares",
        "Nirmal Furniture Works"
    ]
    for doc in docs:
        text = doc.page_content
        page_num = doc.metadata.get("page", 0) + 1
        supplier = "Unknown"
        for s in known_suppliers:
            if s.lower() in text.lower():
                supplier = s
                break

        cat_match = re.search(r"Category:\s*(.+)", text)
        inv_match = re.search(r"Invoice No:\s*\n?\s*\|?\s*([A-Z0-9&/]+)", text)
        date_match = re.search(r"Invoice Date:\s*\n?\s*\|?\s*([0-9A-Za-z-]+)", text)
        due_match = re.search(r"Due Date:\s*\n?\s*\|?\s*([0-9A-Za-z-]+)", text)
        total_match = re.search(r"GRAND\s*TOTAL\s*\(INR\):\s*\n?\s*\|?\s*([\d,]+\.\d{2})", text)
        status_match = re.search(r"Payment Status:\s*(Paid|Overdue|Partially Paid|Unpaid)", text)

        records.append({
            "Page": page_num,
            "Supplier": supplier,
            "Category": cat_match.group(1).strip() if cat_match else "Unknown",
            "Invoice_No": inv_match.group(1).strip() if inv_match else "Unknown",
            "Invoice_Date": date_match.group(1).strip() if date_match else "Unknown",
            "Due_Date": due_match.group(1).strip() if due_match else "Unknown",
            "Grand_Total_INR": float(total_match.group(1).replace(",", "")) if total_match else 0.0,
            "Payment_Status": status_match.group(1).strip() if status_match else "Unknown"
        })
    return pd.DataFrame(records)

df_invoices = parse_invoices_to_df(invoice_docs)

# 2. Vector Store & Retriever
embeddings = OpenAIEmbeddings(model="text-embedding-3-large")
if os.path.exists(PERSIST_DIR):
    vectorstore = Chroma(
        persist_directory=PERSIST_DIR,
        embedding_function=embeddings,
        collection_name="supplier_invoices"
    )
else:
    vectorstore = Chroma.from_documents(
        documents=invoice_docs,
        embedding=embeddings,
        persist_directory=PERSIST_DIR,
        collection_name="supplier_invoices"
    )

retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 8})

def format_docs(docs):
    return "\n\n---\n\n".join(
        f"[Page {d.metadata.get('page', 0) + 1}]\n{d.page_content}" for d in docs
    )

# 3. Hybrid Tools (Pandas + ChromaDB)
@tool
def query_invoice_dataframe(pandas_expression: str) -> str:
    """
    Use for exact math, aggregations, totals, averages, counts, or filtering across ALL 100 invoices.
    Columns: ['Page', 'Supplier', 'Category', 'Invoice_No', 'Invoice_Date', 'Due_Date', 'Grand_Total_INR', 'Payment_Status']
    """
    try:
        result = eval(pandas_expression, {"df": df_invoices, "pd": pd})
        return str(result)
    except Exception as e:
        return f"Error evaluating expression: {e}"

@tool
def search_invoice_details(search_query: str) -> str:
    """
    Use to find specific line-item details, product rates, quantities, GST splits, PO numbers, or bank details.
    """
    docs = retriever.invoke(search_query)
    return format_docs(docs)

llm = ChatOpenAI(model="gpt-6-luna")
tools = [query_invoice_dataframe, search_invoice_details]
tool_map = {t.name: t for t in tools}
llm_with_tools = llm.bind_tools(tools)

def extract_clean_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            b["text"] for b in content if isinstance(b, dict) and b.get("type") == "text"
        )
    return str(content)

def ask_hybrid_rag(question: str):
    messages = [
        SystemMessage(content=(
            "You are an enterprise financial audit assistant for Sahyadri Manufacturing Pvt Ltd. "
            "Use `query_invoice_dataframe` for totals, sums, counts, or full-dataset comparisons across all 100 invoices. "
            "Use `search_invoice_details` for specific items, rates, quantities, GST splits, or individual invoice details. "
            "Format tables cleanly using Markdown and display currency in INR (₹)."
        )),
        HumanMessage(content=question)
    ]
    response = llm_with_tools.invoke(messages)
    messages.append(response)

    route_used = "Direct Reasoning"
    while response.tool_calls:
        for tc in response.tool_calls:
            route_used = "Pandas Analytics" if tc["name"] == "query_invoice_dataframe" else "ChromaDB Vector Search"
            tool_output = tool_map[tc["name"]].invoke(tc["args"])
            messages.append(ToolMessage(content=str(tool_output), tool_call_id=tc["id"]))
        response = llm_with_tools.invoke(messages)
        messages.append(response)

    return extract_clean_text(response.content), route_used

# 4. Routes
@app.route("/login", methods=["GET", "POST"])
def login():
    if "user" in session:
        return redirect(url_for("dashboard"))
    error = None
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "").strip()
        if email in VALID_USERS and VALID_USERS[email] == password:
            session["user"] = email
            return redirect(url_for("dashboard"))
        error = "Invalid credentials. Click the demo box below to auto-fill."
    return render_template("login.html", error=error)

@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))

@app.route("/")
@login_required
def dashboard():
    overdue_df = df_invoices[df_invoices["Payment_Status"] == "Overdue"]
    sup_overdue = overdue_df.groupby("Supplier")["Grand_Total_INR"].sum().sort_values(ascending=False)
    cat_spend = df_invoices.groupby("Category")["Grand_Total_INR"].sum().sort_values(ascending=False)
    top_overdue_bills = overdue_df.sort_values(by="Grand_Total_INR", ascending=False).head(3).to_dict(orient="records")

    stats = {
        "user": session["user"],
        "total_invoices": len(df_invoices),
        "total_spend": f"₹{df_invoices['Grand_Total_INR'].sum():,.2f}",
        "paid_amount": f"₹{df_invoices[df_invoices['Payment_Status'] == 'Paid']['Grand_Total_INR'].sum():,.2f}",
        "overdue_count": int(len(overdue_df)),
        "overdue_amount": f"₹{overdue_df['Grand_Total_INR'].sum():,.2f}",
        "chart_suppliers": [s[:14] + ".." if len(s) > 14 else s for s in sup_overdue.index[:7]],
        "full_suppliers": list(sup_overdue.index),
        "chart_overdue_vals": [round(x, 2) for x in sup_overdue.values[:7]],
        "all_overdue_vals": [round(x, 2) for x in sup_overdue.values],
        "chart_categories": list(cat_spend.index),
        "chart_category_vals": [round(x, 2) for x in cat_spend.values],
        "critical_actions": top_overdue_bills,
        "all_invoices": df_invoices.to_dict(orient="records")
    }
    return render_template("index.html", stats=stats)

@app.route("/ask", methods=["POST"])
@login_required
def ask():
    data = request.get_json()
    question = data.get("question", "").strip()
    if not question:
        return jsonify({"error": "Please enter a question."}), 400
    try:
        answer, route = ask_hybrid_rag(question)
        return jsonify({"answer": answer, "route": route})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True, port=5000)