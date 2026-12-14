
"""
BizInsight.AI
Universal Data Intelligence Platform

Pandas performs all numerical analysis.
Gemini interprets the calculated results.
The platform remains usable without Gemini.
"""

import io
import os
import re
import json
import traceback
import warnings
from collections import Counter

import httpx
import pandas as pd
from dotenv import load_dotenv
from flask import Flask, jsonify, request, send_from_directory

load_dotenv()
warnings.filterwarnings("ignore", category=UserWarning)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "datasets")
TEMPLATE_DIR = os.path.join(BASE_DIR, "templates")
STATIC_DIR = os.path.join(BASE_DIR, "static")

API_KEY = (
    os.environ.get("GEMINI_API_KEY")
    or os.environ.get("LLM_API_KEY")
    or ""
).strip()

MODEL = os.environ.get("LLM_MODEL", "gemini-3.8-flash").strip()
GEMINI_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    f"{MODEL}:generateContent"
)

VALUE_HINTS = (
    "revenue", "sales", "amount", "total", "profit",
    "income", "salary", "fee", "price", "cost",
    "expense", "payment", "marks", "score", "rating",
    "balance", "duration", "visits", "attendance"
)

QTY_HINTS = (
    "quantity", "qty", "units", "count",
    "hours", "days", "number", "sessions"
)

DATE_HINTS = (
    "date", "time", "month", "year",
    "created", "updated", "timestamp"
)

GROUP_HINTS = (
    "category", "department", "product", "service",
    "subject", "course", "class", "region", "city",
    "type", "status", "name", "project", "speciality",
    "specialty", "industry", "student", "customer"
)


# ---------------------------------------------------------
# CSV READING
# ---------------------------------------------------------

def read_csv(file):
    raw = file.read()

    if not raw:
        raise ValueError("The uploaded file is empty.")

    df = None
    last_error = None

    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            df = pd.read_csv(io.BytesIO(raw), encoding=encoding)
            break
        except Exception as error:
            last_error = error

    if df is None:
        raise ValueError(
            "This file could not be read as a CSV. "
            "Please open it in Excel and save it as CSV UTF-8."
        ) from last_error

    df.columns = [str(c).strip() for c in df.columns]
    df = df.dropna(how="all").dropna(axis=1, how="all")

    if df.empty:
        raise ValueError("The CSV contains no usable records.")

    if len(df) > 100000:
        raise ValueError("The maximum supported dataset size is 100,000 rows.")

    counts = Counter()
    unique_columns = []

    for column in df.columns:
        counts[column] += 1
        unique_columns.append(
            f"{column}_{counts[column]}" if counts[column] > 1 else column
        )

    df.columns = unique_columns
    return df


def to_number(series):
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")

    cleaned = (
        series.astype(str)
        .str.replace(r"[,\s₹$€£%]", "", regex=True)
        .str.strip()
        .replace({"": None, "nan": None, "None": None})
    )
    return pd.to_numeric(cleaned, errors="coerce")


def to_date(series):
    if pd.api.types.is_numeric_dtype(series):
        return None

    text = series.dropna().astype(str)
    if text.empty:
        return None

    date_ratio = text.str.contains(
        r"[-/]|[A-Za-z]{3}", regex=True
    ).mean()

    if date_ratio < 0.7:
        return None

    try:
        parsed = pd.to_datetime(series, errors="coerce", format="mixed")
    except (TypeError, ValueError):
        parsed = pd.to_datetime(series, errors="coerce")

    if parsed.notna().mean() >= 0.7:
        return parsed

    return None


def looks_like_id(name, series):
    name = name.lower().strip()

    if re.search(
        r"(^|[_\s])id$|^id([_\s]|$)|number|^no\.?$|^sr|serial",
        name
    ):
        return True

    values = series.dropna()

    if len(values) > 5 and values.nunique() == len(values):
        if pd.api.types.is_integer_dtype(series):
            return True

    return False


# ---------------------------------------------------------
# COLUMN DETECTION
# ---------------------------------------------------------

def detect_columns(df):
    numbers, dates, groups, ignored = [], [], [], []

    for column in df.columns:
        series = df[column]
        parsed_date = to_date(series)

        if parsed_date is not None:
            dates.append(column)
            continue

        numeric = to_number(series)

        if numeric.notna().mean() >= 0.7:
            if looks_like_id(column, series):
                ignored.append(column)
            else:
                numbers.append(column)
            continue

        unique_count = series.nunique(dropna=True)

        if 2 <= unique_count <= 40 and unique_count < len(df):
            groups.append(column)

    def choose(options, hints):
        for hint in hints:
            for column in options:
                if hint in column.lower():
                    return column
        return options[0] if options else ""

    value = choose(numbers, VALUE_HINTS)
    group = choose(groups, GROUP_HINTS)
    date = choose(dates, DATE_HINTS)

    if not date and dates:
        date = dates[0]

    multiply = ""

    if value and any(
        hint in value.lower()
        for hint in ("price", "rate", "fee", "cost")
    ):
        multiply = next(
            (
                c for c in numbers
                if c != value and any(
                    hint in c.lower() for hint in QTY_HINTS
                )
            ),
            ""
        )

    return {
        "numbers": numbers,
        "dates": dates,
        "groups": groups,
        "ignored": ignored,
        "value": value,
        "multiply": multiply,
        "date": date,
        "group": group,
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "preview": {
            "cols": [str(c) for c in df.columns],
            "rows": df.head(8).fillna("").astype(str).values.tolist()
        }
    }


# ---------------------------------------------------------
# STATISTICS
# ---------------------------------------------------------

def clean_num(value):
    if value is None or pd.isna(value):
        return None
    return round(float(value), 2)


def get_data_quality(df):
    empty_cells = int(df.isna().sum().sum())
    total_cells = int(df.size)

    return {
        "empty_cells": empty_cells,
        "duplicate_rows": int(df.duplicated().sum()),
        "completeness": round(
            100 * (total_cells - empty_cells) / max(total_cells, 1), 2
        ),
        "unusable_values": 0
    }


def calculate_outliers(series):
    values = series.dropna()

    if len(values) < 5:
        return {
            "count": 0,
            "percentage": 0,
            "lower_bound": None,
            "upper_bound": None
        }

    q1, q3 = values.quantile(0.25), values.quantile(0.75)
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    count = int(((values < lower) | (values > upper)).sum())

    return {
        "count": count,
        "percentage": round(count / len(values) * 100, 2),
        "lower_bound": clean_num(lower),
        "upper_bound": clean_num(upper)
    }


def calculate_trend(df, date_column, values):
    if not date_column:
        return [], None

    dates = to_date(df[date_column])
    if dates is None:
        return [], None

    temp = pd.DataFrame({
        "date": dates,
        "value": values
    }).dropna()

    if len(temp) < 4:
        return [], None

    temp = temp.sort_values("date")
    span = (temp["date"].max() - temp["date"].min()).days
    frequency = "ME" if span > 120 else "D"

    try:
        temp["period"] = temp["date"].dt.to_period(
            "M" if frequency == "ME" else "D"
        )
    except Exception:
        temp["period"] = temp["date"].dt.to_period("D")

    trend = temp.groupby("period")["value"].sum().tail(60)

    trend_data = [
        [str(period), clean_num(value)]
        for period, value in trend.items()
    ]

    midpoint = (
        temp["date"].min()
        + (temp["date"].max() - temp["date"].min()) / 2
    )

    early = temp[temp["date"] <= midpoint]["value"].sum()
    late = temp[temp["date"] > midpoint]["value"].sum()

    change = None
    if early != 0:
        change = round((late - early) / abs(early) * 100, 2)

    return trend_data, change


def group_breakdown(df, column, values):
    if not column:
        return []

    temp = pd.DataFrame({
        "group": df[column].fillna("Unknown").astype(str),
        "value": values
    })

    result = (
        temp.groupby("group")["value"]
        .sum()
        .sort_values(ascending=False)
        .head(10)
    )

    return [
        [str(name), clean_num(value)]
        for name, value in result.items()
    ]


def weekday_breakdown(df, date_column, values):
    if not date_column:
        return []

    dates = to_date(df[date_column])
    if dates is None:
        return []

    temp = pd.DataFrame({
        "weekday": dates.dt.day_name(),
        "value": values
    }).dropna()

    order = [
        "Monday", "Tuesday", "Wednesday", "Thursday",
        "Friday", "Saturday", "Sunday"
    ]

    result = temp.groupby("weekday")["value"].sum()
    return [
        [day, clean_num(result[day])]
        for day in order if day in result.index
    ]


def hour_breakdown(df, date_column, values):
    if not date_column:
        return []

    dates = to_date(df[date_column])
    if dates is None:
        return []

    if not (dates.dt.hour.ne(0).any()):
        return []

    temp = pd.DataFrame({
        "hour": dates.dt.hour,
        "value": values
    }).dropna()

    result = temp.groupby("hour")["value"].sum().sort_index()

    return [
        [f"{int(hour):02d}:00", clean_num(value)]
        for hour, value in result.items()
    ]


# ---------------------------------------------------------
# MAIN ANALYTICAL ENGINE
# ---------------------------------------------------------

def build_summary(df, value="", multiply="", date="", group=""):
    detected = detect_columns(df)
    columns = set(df.columns)

    value = value if value in columns else detected["value"]
    multiply = multiply if multiply in columns else detected["multiply"]
    date = date if date in columns else detected["date"]
    group = group if group in columns else detected["group"]

    if value:
        values = to_number(df[value])
        metric_label = value.replace("_", " ")

        if multiply:
            values = values * to_number(df[multiply])
            metric_label += " × " + multiply.replace("_", " ")
    else:
        values = pd.Series(1.0, index=df.index)
        metric_label = "Records"

    valid = values.notna()
    if not valid.any():
        raise ValueError(
            "No usable numerical values were found. "
            "Choose a different metric or check your CSV."
        )

    clean_values = values[valid]

    total = clean_num(clean_values.sum())
    average = clean_num(clean_values.mean())
    highest = clean_num(clean_values.max())
    lowest = clean_num(clean_values.min())
    median = clean_num(clean_values.median())

    metric_profiles = {}

    for column in detected["numbers"]:
        numeric = to_number(df[column]).dropna()
        if numeric.empty:
            continue

        metric_profiles[column] = {
            "total": clean_num(numeric.sum()),
            "average": clean_num(numeric.mean()),
            "minimum": clean_num(numeric.min()),
            "maximum": clean_num(numeric.max()),
            "median": clean_num(numeric.median())
        }

    group_results = {}

    for column in detected["groups"][:5]:
        result = group_breakdown(df, column, values)
        if result:
            group_results[column] = result

    trend, change = calculate_trend(df, date, values)

    primary_group = group_results.get(group, []) if group else []

    split = None
    for column, result in group_results.items():
        if column != group:
            split = {"name": column, "items": result}
            break

    quality = get_data_quality(df)
    quality["unusable_values"] = int((~valid).sum())

    outliers = calculate_outliers(clean_values)

    correlations = {}
    if len(detected["numbers"]) >= 2:
        numeric_df = pd.DataFrame({
            c: to_number(df[c]) for c in detected["numbers"]
        })
        correlations = (
            numeric_df.corr().round(2).fillna(0).to_dict()
        )

    charts = []
    if trend:
        charts.append({
            "title": f"{metric_label} over time",
            "type": "line",
            "labels": [x[0] for x in trend],
            "values": [x[1] for x in trend]
        })

    for column, result in group_results.items():
        charts.append({
            "title": f"{metric_label} by {column}",
            "type": "bar",
            "labels": [x[0] for x in result],
            "values": [x[1] for x in result]
        })

    facts = [
        f"The dataset contains {len(df)} records and {len(df.columns)} columns.",
        f"The calculated {metric_label} total is {total}.",
        f"The average {metric_label} value is {average}.",
        f"The highest {metric_label} value is {highest}.",
        f"The lowest {metric_label} value is {lowest}.",
        f"Data completeness is {quality['completeness']}%."
    ]

    if change is not None:
        facts.append(
            f"The later half differs from the earlier half by {change}%."
        )

    if outliers["count"]:
        facts.append(
            f"{outliers['count']} potential outliers were detected."
        )

    summary = {
        "metric": metric_label,
        "label": metric_label,
        "total": total,
        "average": average,
        "highest": highest,
        "lowest": lowest,
        "median": median,
        "rows": int(len(df)),
        "valid_rows": int(valid.sum()),
        "change": change,
        "trend": trend,
        "groups": primary_group,
        "group_name": group or "",
        "split": split,
        "weekdays": weekday_breakdown(df, date, values),
        "hours": hour_breakdown(df, date, values),
        "facts": facts,
        "group_breakdowns": group_results,
        "numeric_profiles": metric_profiles,
        "charts": charts,
        "outliers": outliers,
        "correlations": correlations,
        "health": quality,
        "detected_columns": detected
    }

    return summary


# ---------------------------------------------------------
# GEMINI AI
# ---------------------------------------------------------

def call_gemini(prompt):
    if not API_KEY:
        raise RuntimeError("Gemini API key is not configured.")

    payload = {
        "systemInstruction": {
            "parts": [{
                "text": (
                    "You are BizInsight.AI, a professional data "
                    "intelligence assistant. Use only supplied "
                    "calculated facts. Never invent statistics. "
                    "Be specific, practical and evidence-based."
                )
            }]
        },
        "contents": [{
            "role": "user",
            "parts": [{"text": prompt}]
        }],
        "generationConfig": {
            "temperature": 0.3,
            "responseMimeType": "application/json"
        }
    }

    response = httpx.post(
        GEMINI_URL,
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": API_KEY
        },
        json=payload,
        timeout=45
    )

    response.raise_for_status()
    data = response.json()

    candidates = data.get("candidates", [])
    if not candidates:
        raise RuntimeError("Gemini returned no response.")

    parts = candidates[0].get("content", {}).get("parts", [])
    text = "".join(part.get("text", "") for part in parts).strip()

    if not text:
        raise RuntimeError("Gemini returned an empty response.")

    return text


def extract_json(raw):
    raw = re.sub(
        r"^```(?:json)?|```$",
        "",
        raw.strip(),
        flags=re.IGNORECASE | re.MULTILINE
    ).strip()

    start = raw.find("{")
    end = raw.rfind("}")

    if start < 0 or end < start:
        raise ValueError("Gemini did not return valid JSON.")

    return json.loads(raw[start:end + 1])


def facts_block(summary, field, df):
    return f"""
Dataset context: {field or "Not specified"}
Columns: {list(df.columns)}
Rows: {len(df)}
Calculated results:
{json.dumps(summary, ensure_ascii=False, default=str)}
Sample records:
{df.head(6).to_csv(index=False)}
"""


def ai_advice(summary, field, df):
    prompt = f"""
Analyse this dataset for BizInsight.AI.

{facts_block(summary, field, df)}

Explain overall performance, meaningful patterns, possible risks,
and practical next steps.

Rules:
- Use plain professional English.
- Never invent figures.
- Do not assume the dataset belongs to a restaurant or any one industry.
- Tailor recommendations to the actual columns.
- Separate facts from possible explanations.
- Avoid generic advice.

Return only JSON in this format:
{{
  "headline": "A concise executive summary",
  "recommendations": [
    {{
      "title": "Short recommendation title",
      "why": "Evidence from the dataset",
      "action": "A practical action",
      "impact": "Expected benefit"
    }}
  ]
}}

Provide exactly four useful recommendations.
"""

    result = extract_json(call_gemini(prompt))
    recommendations = result.get("recommendations", [])

    if not isinstance(recommendations, list):
        recommendations = []

    clean_recommendations = []

    for item in recommendations[:4]:
        if not isinstance(item, dict):
            continue
        clean_recommendations.append({
            "title": str(item.get("title", "Recommendation")),
            "why": str(item.get("why", "")),
            "action": str(item.get("action", "")),
            "impact": str(item.get("impact", ""))
        })

    return {
        "headline": str(result.get("headline", "")),
        "recommendations": clean_recommendations
    }


# ---------------------------------------------------------
# BUILT-IN RECOMMENDATIONS
# ---------------------------------------------------------

def fallback_advice(summary):
    recommendations = []
    groups = summary.get("groups", [])
    change = summary.get("change")
    health = summary.get("health", {})
    outliers = summary.get("outliers", {})

    if groups:
        best = groups[0]
        group_total = sum((item[1] or 0) for item in groups) or 1
        share = round((best[1] or 0) / group_total * 100, 1)

        recommendations.append({
            "title": f"Study the strongest segment: {best[0]}",
            "why": f"{best[0]} represents {share}% of the displayed group total.",
            "action": "Review the records in this segment to understand which factors may explain its performance.",
            "impact": "Can help identify practices worth repeating."
        })

        if len(groups) > 1:
            weakest = groups[-1]
            recommendations.append({
                "title": f"Review the {weakest[0]} segment",
                "why": "It has the lowest total among the displayed groups.",
                "action": "Inspect its underlying records before deciding whether action is needed.",
                "impact": "May reveal areas that deserve closer attention."
            })

    if change is not None:
        direction = "increased" if change > 0 else "decreased"
        recommendations.append({
            "title": "Investigate the period-to-period change",
            "why": f"The later half of the dataset {direction} by {abs(change)}% compared with the earlier half.",
            "action": "Compare the records across both periods and look for factors associated with the difference.",
            "impact": "Supports more informed planning."
        })

    if outliers.get("count", 0):
        recommendations.append({
            "title": "Check unusual observations",
            "why": f"{outliers['count']} potential outliers were detected using the IQR method.",
            "action": "Verify whether these values are errors or genuine unusual events.",
            "impact": "Helps prevent unusual records from being misunderstood."
        })

    if (
        health.get("empty_cells", 0)
        or health.get("duplicate_rows", 0)
        or health.get("unusable_values", 0)
    ):
        recommendations.append({
            "title": "Improve dataset quality",
            "why": f"There are {health.get('empty_cells', 0)} empty cells, {health.get('duplicate_rows', 0)} duplicate rows and {health.get('unusable_values', 0)} unusable metric values.",
            "action": "Review missing, repeated and invalid records before preparing formal reports.",
            "impact": "Makes future analysis more dependable."
        })

    if not recommendations:
        recommendations.append({
            "title": "Explore another dataset dimension",
            "why": "The available data provides limited group or time comparisons.",
            "action": "Consider collecting relevant dates, categories or additional performance indicators.",
            "impact": "Enables more detailed analysis."
        })

    return {
        "headline": "Your dataset has been analysed using the BizInsight.AI analytical engine.",
        "recommendations": recommendations[:4]
    }


# ---------------------------------------------------------
# REQUEST HELPERS
# ---------------------------------------------------------

def get_df():
    uploaded = request.files.get("csv_file")

    if not uploaded:
        raise ValueError("Please upload a CSV file.")

    if not uploaded.filename.lower().endswith(".csv"):
        raise ValueError("Only .csv files are supported.")

    return read_csv(uploaded)


def form_args():
    return (
        request.form.get("value", ""),
        request.form.get("multiply", ""),
        request.form.get("date", ""),
        request.form.get("group", "")
    )


def analyse_uploaded_file():
    df = get_df()
    summary = build_summary(df, *form_args())
    return df, summary


def prepare_response(summary, advice, ai_available):
    return {
        "summary": summary,
        "ai": advice,
        "ai_error": None if ai_available else "Gemini is unavailable. Built-in recommendations are being shown.",
        "meta": {
            "product": "BizInsight.AI",
            "analysis_engine": "Pandas",
            "ai_available": ai_available
        }
    }


# ---------------------------------------------------------
# ROUTES
# ---------------------------------------------------------

@app.route("/")
def index():
    return send_from_directory(TEMPLATE_DIR, "index.html")


@app.route("/static/<path:filename>")
def static_files(filename):
    return send_from_directory(STATIC_DIR, filename)


@app.route("/health")
def health():
    return jsonify({
        "status": "ok",
        "product": "BizInsight.AI",
        "ai_key_loaded": bool(API_KEY),
        "model": MODEL if API_KEY else None,
        "dataset_folder_exists": os.path.isdir(DATASET_DIR)
    })


@app.route("/samples")
def samples():
    names = ["cafe", "clinic", "school", "freelancer"]

    available = []
    for name in names:
        filename = name + ".csv"
        if os.path.isfile(os.path.join(DATASET_DIR, filename)):
            available.append({
                "name": filename,
                "label": name.title(),
                "url": f"/sample/{name}"
            })

    return jsonify({"samples": available})


@app.route("/sample/<sample_name>")
def sample_file(sample_name):
    allowed = {"cafe", "clinic", "school", "freelancer"}

    if sample_name not in allowed:
        return jsonify({"error": "Sample dataset not found."}), 404

    filename = sample_name + ".csv"
    path = os.path.join(DATASET_DIR, filename)

    if not os.path.isfile(path):
        return jsonify({"error": f"{filename} is missing from the datasets folder."}), 404

    return send_from_directory(DATASET_DIR, filename, mimetype="text/csv")


@app.route("/columns", methods=["POST"])
def columns():
    try:
        return jsonify(detect_columns(get_df()))
    except ValueError as error:
        return jsonify({"error": str(error)}), 400
    except Exception:
        traceback.print_exc()
        return jsonify({"error": "Unable to inspect this dataset."}), 500


@app.route("/analyze", methods=["POST"])
def analyze():
    try:
        df, summary = analyse_uploaded_file()
    except ValueError as error:
        return jsonify({"error": str(error)}), 400
    except Exception:
        traceback.print_exc()
        return jsonify({"error": "The dataset could not be analysed."}), 500

    field = request.form.get("field", "").strip()

    try:
        advice = ai_advice(summary, field, df)
        return jsonify(prepare_response(summary, advice, True))
    except Exception as error:
        print("[GEMINI FALLBACK]", str(error))
        advice = fallback_advice(summary)
        return jsonify(prepare_response(summary, advice, False))


@app.route("/ask", methods=["POST"])
def ask():
    question = request.form.get("question", "").strip()

    if not question:
        return jsonify({"error": "Please enter a question."}), 400

    try:
        df, summary = analyse_uploaded_file()
    except ValueError as error:
        return jsonify({"error": str(error)}), 400
    except Exception:
        traceback.print_exc()
        return jsonify({"error": "Unable to analyse the dataset."}), 500

    field = request.form.get("field", "").strip()

    prompt = f"""
You are BizInsight.AI, a data analysis assistant.

{facts_block(summary, field, df)}

User question: {question}

Answer in 3 to 6 sentences.
Use actual calculated values only.
Do not invent figures.
If the dataset cannot answer the question, explain why.
Use clear, professional English.
"""

    try:
        return jsonify({
            "answer": call_gemini(prompt),
            "source": "gemini"
        })
    except Exception as error:
        print("[ASK FALLBACK]", str(error))
        return jsonify({
            "answer": (
                "The AI assistant is temporarily unavailable, "
                "but your numerical analysis is ready. "
                f"The dataset contains {summary['rows']} records. "
                f"The calculated {summary['metric']} total is {summary['total']}."
            ),
            "source": "built_in"
        })


@app.errorhandler(413)
def file_too_large(error):
    return jsonify({
        "error": "File is too large. Maximum upload size is 10 MB."
    }), 413


@app.errorhandler(404)
def not_found(error):
    return jsonify({"error": "The requested resource was not found."}), 404


@app.errorhandler(Exception)
def handle_exception(error):
    traceback.print_exc()
    code = getattr(error, "code", 500)
    return jsonify({
        "error": str(error) if code != 500 else "An unexpected server error occurred."
    }), code


if __name__ == "__main__":
    print("\n" + "=" * 48)
    print("             BizInsight.AI")
    print("       DATA INTELLIGENCE PLATFORM")
    print("=" * 48)
    print("Gemini:", "Configured" if API_KEY else "Not configured")
    print("Model:", MODEL)
    print("Datasets:", DATASET_DIR)
    print("Open: http://127.0.0.1:5000")
    print("=" * 48 + "\n")

    app.run(host="127.0.0.1", port=5000, debug=False)
