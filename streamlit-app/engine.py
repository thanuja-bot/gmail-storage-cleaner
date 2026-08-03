import os
import re
import ssl
import sqlite3
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional, Callable

import pandas as pd
from google.oauth2.credentials import Credentials
from google.auth.transport.requests import Request
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from google import genai

# SSL bypass for antivirus/proxy networks
ssl._create_default_https_context = ssl._create_unverified_context
os.environ["PYTHONHTTPSVERIFY"] = "0"
os.environ["CURL_CA_BUNDLE"] = ""
os.environ["REQUESTS_CA_BUNDLE"] = ""

SCOPES = [
    "https://www.googleapis.com/auth/gmail.readonly",
    "https://www.googleapis.com/auth/gmail.modify",
]
TOKEN_FILE = "token.json"
CREDENTIALS_FILE = "credentials.json"
DB_FILE = "gmail_meta.db"

BULK_SENDER_PATTERNS = re.compile(
    r"(noreply|no-reply|donotreply|do-not-reply|newsletter|notifications?|"
    r"updates?|alerts?|mailer|bounce|digest|promo|marketing|support-noreply|"
    r"automated|system|info@.*\.(com|org|net)|news@|team@.*\.(io|com))",
    re.IGNORECASE,
)

_resolved_model: Optional[str] = None


def authenticate():
    """Run this ONCE from terminal before starting Streamlit.
    Usage: python -c "from engine import authenticate; authenticate()"
    """
    if not os.path.exists(CREDENTIALS_FILE):
        raise FileNotFoundError(
            "credentials.json not found. Download it from Google Cloud Console "
            "(APIs & Services -> Credentials -> OAuth 2.0 Client ID -> Desktop app)."
        )
    flow = InstalledAppFlow.from_client_secrets_file(CREDENTIALS_FILE, SCOPES)
    creds = flow.run_local_server(port=0, open_browser=True)
    with open(TOKEN_FILE, "w") as f:
        f.write(creds.to_json())
    print("✅ Authenticated successfully! Now run: streamlit run main.py")


def get_gmail_service():
    creds: Optional[Credentials] = None
    if os.path.exists(TOKEN_FILE):
        try:
            creds = Credentials.from_authorized_user_file(TOKEN_FILE, SCOPES)
        except Exception:
            creds = None

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            try:
                creds.refresh(Request())
                with open(TOKEN_FILE, "w") as f:
                    f.write(creds.to_json())
                return build("gmail", "v1", credentials=creds)
            except Exception:
                pass
        raise RuntimeError(
            "NOT_AUTHENTICATED: No valid token found. "
            "Please run this in your terminal first:\n"
            "python -c \"from engine import authenticate; authenticate()\""
        )

    return build("gmail", "v1", credentials=creds)


def get_connected_email() -> Optional[str]:
    if not os.path.exists(TOKEN_FILE):
        return None
    try:
        service = get_gmail_service()
        profile = service.users().getProfile(userId="me").execute()
        return profile.get("emailAddress")
    except Exception:
        return None


def logout() -> None:
    for f in [TOKEN_FILE, DB_FILE]:
        if os.path.exists(f):
            try:
                os.remove(f)
            except Exception as e:
                print(f"[engine] Could not delete {f}: {e}")
    print("[engine] Logged out — token and cache cleared.")


def setup_database() -> None:
    conn = sqlite3.connect(DB_FILE)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS emails (
            id         TEXT PRIMARY KEY,
            threadId   TEXT,
            sender     TEXT,
            subject    TEXT,
            date       TEXT,
            size_bytes INTEGER
        )
        """
    )
    conn.commit()
    conn.close()


def fetch_gmail_metadata(
    max_messages: int = 200,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> int:
    service = get_gmail_service()
    setup_database()

    fetched_ids: list[str] = []
    next_page_token = None

    try:
        while len(fetched_ids) < max_messages:
            batch = min(500, max_messages - len(fetched_ids))
            params: dict = {"userId": "me", "maxResults": batch}
            if next_page_token:
                params["pageToken"] = next_page_token
            result = service.users().messages().list(**params).execute()
            msgs = result.get("messages", [])
            if not msgs:
                break
            fetched_ids.extend(m["id"] for m in msgs)
            next_page_token = result.get("nextPageToken")
            if not next_page_token:
                break
    except Exception as e:
        if fetched_ids:
            print(f"[engine] List interrupted ({e}), continuing with {len(fetched_ids)} fetched so far.")
        else:
            raise RuntimeError(f"Could not connect to Gmail API: {e}")

    if not fetched_ids:
        return 0

    total = len(fetched_ids)
    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()
    inserted = 0
    done = 0

    def fetch_one(msg_id: str):
        return (
            service.users()
            .messages()
            .get(userId="me", id=msg_id, format="metadata",
                 metadataHeaders=["From", "Subject", "Date"])
            .execute()
        )

    with ThreadPoolExecutor(max_workers=1) as pool:
        futures = {pool.submit(fetch_one, mid): mid for mid in fetched_ids}
        for future in as_completed(futures):
            done += 1
            if progress_cb:
                progress_cb(done, total)
            try:
                detail = future.result()
                thread_id = detail.get("threadId", "")
                size_bytes = detail.get("sizeEstimate", 0)
                hdrs = {
                    h["name"]: h["value"]
                    for h in detail.get("payload", {}).get("headers", [])
                }
                cursor.execute(
                    "INSERT OR IGNORE INTO emails "
                    "(id, threadId, sender, subject, date, size_bytes) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (
                        futures[future],
                        thread_id,
                        hdrs.get("From", "Unknown"),
                        hdrs.get("Subject", "(no subject)"),
                        hdrs.get("Date", ""),
                        size_bytes,
                    ),
                )
                inserted += cursor.rowcount
            except Exception as e:
                print(f"[engine] Skipping {futures[future]}: {e}")
                traceback.print_exc()

    conn.commit()
    conn.close()
    return inserted


def _sender_domain(sender: str) -> str:
    m = re.search(r"@([\w.\-]+)", sender)
    return m.group(1).lower() if m else ""


def get_clustered_data(num_clusters: int = 5) -> pd.DataFrame:
    conn = sqlite3.connect(DB_FILE)
    df = pd.read_sql_query("SELECT * FROM emails", conn)
    conn.close()

    if df.empty:
        return df

    num_clusters = min(num_clusters, len(df))
    df["subject"] = df["subject"].fillna("(no subject)")
    df["domain"] = df["sender"].apply(_sender_domain)
    df["text_input"] = df["subject"] + " " + df["domain"]

    vectorizer = TfidfVectorizer(stop_words="english", max_features=800, ngram_range=(1, 2))
    X = vectorizer.fit_transform(df["text_input"])

    km = KMeans(n_clusters=num_clusters, random_state=42, n_init="auto")
    df["cluster"] = km.fit_predict(X)

    def _bulk_ratio(sub_df: pd.DataFrame) -> float:
        bulk = sub_df["sender"].apply(
            lambda s: bool(BULK_SENDER_PATTERNS.search(s))
        ).sum()
        return bulk / max(len(sub_df), 1)

    df["bulk_ratio"] = df["cluster"].map(
        {cid: _bulk_ratio(df[df["cluster"] == cid]) for cid in df["cluster"].unique()}
    )
    return df


def trash_cluster_emails(
    msg_ids: list[str],
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> tuple[int, list[str]]:
    service = get_gmail_service()
    CHUNK = 1000
    success = 0
    failed: list[str] = []
    total = len(msg_ids)
    done = 0

    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()

    for i in range(0, total, CHUNK):
        chunk = msg_ids[i: i + CHUNK]
        try:
            service.users().messages().batchModify(
                userId="me",
                body={
                    "ids": chunk,
                    "addLabelIds": ["TRASH"],
                    "removeLabelIds": ["INBOX", "UNREAD"],
                },
            ).execute()
            for mid in chunk:
                cursor.execute("DELETE FROM emails WHERE id = ?", (mid,))
            success += len(chunk)
        except HttpError as e:
            print(f"[engine] batchModify failed: {e}. Falling back one-by-one.")
            for mid in chunk:
                try:
                    service.users().messages().trash(userId="me", id=mid).execute()
                    cursor.execute("DELETE FROM emails WHERE id = ?", (mid,))
                    success += 1
                except HttpError as e2:
                    print(f"[engine] Failed to trash {mid}: {e2}")
                    failed.append(mid)
        done += len(chunk)
        if progress_cb:
            progress_cb(done, total)

    conn.commit()
    conn.close()
    print(f"[engine] Trashed {success}/{total}. Failed: {len(failed)}")
    return success, failed


def _resolve_model(api_key: str) -> str:
    global _resolved_model
    if _resolved_model:
        return _resolved_model
    # Use a stable, current production model directly — avoids dynamic lookup failures
    _resolved_model = "gemini-2.5-flash"
    print(f"[engine] Using model: {_resolved_model}")
    return _resolved_model


def _build_prompt(cluster_id: int, cluster_df: pd.DataFrame, bulk_ratio: float) -> str:
    total = len(cluster_df)
    total_mb = round(cluster_df["size_bytes"].sum() / (1024 * 1024), 2)
    top_senders = cluster_df["sender"].value_counts().head(5).index.tolist()
    sample_subjects = cluster_df["subject"].dropna().sample(
        min(10, len(cluster_df)), random_state=42
    ).tolist()
    unique_senders = cluster_df["sender"].nunique()
    oldest = cluster_df["date"].dropna().min() or "unknown"
    newest = cluster_df["date"].dropna().max() or "unknown"

    bulk_hint = (
        f"\n⚠️ {round(bulk_ratio * 100)}% of senders match bulk/noreply patterns."
        if bulk_ratio > 0.5 else ""
    )

    return f"""You are an expert email triage assistant. Analyze the cluster below and respond in EXACTLY this format:
"Summary: [1-sentence description] | Action: [PURGE, REVIEW, or KEEP]"

Cluster {cluster_id} Statistics:
- Emails: {total} | Size: {total_mb} MB | Unique senders: {unique_senders}
- Date range: {oldest} → {newest}{bulk_hint}
- Top senders: {', '.join(top_senders) if top_senders else 'N/A'}
- Sample subjects:
{chr(10).join(f'  • {s}' for s in sample_subjects)}

Classification rules (apply strictly):
- PURGE: newsletters, promotions, job alerts, course ads, noreply/automated bulk mail, OTPs/alerts no longer needed
- REVIEW: receipts, order confirmations, calendar invites, bank statements, mixed personal + bulk content
- KEEP: real personal conversations, work emails from real named people, important documents

Return ONLY the formatted string. No explanation, no markdown.
"""


def generate_cluster_summary(cluster_id: int, cluster_df: pd.DataFrame) -> str:
    import time

    api_key = os.environ.get("GEMINI_API_KEY", "")
    if not api_key:
        return "Summary: Gemini API key not set. | Action: REVIEW"

    bulk_ratio = cluster_df["bulk_ratio"].iloc[0] if "bulk_ratio" in cluster_df.columns else 0.0
    mb = round(cluster_df["size_bytes"].sum() / (1024 * 1024), 2)

    # Auto-PURGE: high bulk ratio (lowered threshold from 90% → 60%)
    if bulk_ratio >= 0.60:
        return (
            f"Summary: Cluster of {len(cluster_df)} automated bulk/noreply emails ({mb} MB) "
            f"— {round(bulk_ratio * 100)}% from mass-mail senders. | Action: PURGE"
        )

    # Rule-based keyword classification as primary fallback
    PURGE_KEYWORDS = [
        "unsubscribe", "newsletter", "promotion", "offer", "deal", "sale",
        "discount", "coupon", "job alert", "hiring", "apply now", "recruitment",
        "noreply", "no-reply", "donotreply", "notification", "alert", "otp",
        "verify", "verification", "confirm your", "activate", "course", "webinar",
        "free trial", "limited time", "click here", "open now", "don't miss",
        "flipkart", "amazon", "swiggy", "zomato", "paytm", "phonepe",
        "linkedin", "indeed", "naukri", "internshala", "edx", "coursera", "udemy",
    ]
    all_text = " ".join(
        cluster_df["subject"].fillna("").str.lower().tolist()
        + cluster_df["sender"].fillna("").str.lower().tolist()
    )
    keyword_hits = sum(1 for kw in PURGE_KEYWORDS if kw in all_text)
    if keyword_hits >= 3:
        return (
            f"Summary: Cluster of {len(cluster_df)} emails ({mb} MB) — "
            f"detected {keyword_hits} promotional/automated keyword patterns. | Action: PURGE"
        )

    # Try Gemini AI for ambiguous clusters
    client = genai.Client(api_key=api_key)
    model_name = _resolve_model(api_key)
    prompt = _build_prompt(cluster_id, cluster_df, bulk_ratio)

    # Retry with exponential backoff for transient network/rate-limit errors
    for attempt in range(4):
        try:
            response = client.models.generate_content(model=model_name, contents=prompt)
            text = response.text.strip()
            if "Summary:" in text and "Action:" in text:
                return text
            break
        except Exception as e:
            err = str(e)
            print(f"[engine] Gemini attempt {attempt + 1} failed for cluster {cluster_id}: {e}")
            traceback.print_exc()
            if attempt < 3 and ("429" in err or "quota" in err.lower() or "timeout" in err.lower() or "503" in err):
                wait = 2 ** attempt  # 1s, 2s, 4s
                print(f"[engine] Retrying in {wait}s…")
                time.sleep(wait)
            else:
                break

    return f"Summary: Cluster {cluster_id} — {len(cluster_df)} emails ({mb} MB), mixed content. | Action: REVIEW"


def generate_all_summaries(df: pd.DataFrame) -> dict[int, str]:
    cluster_ids = sorted(df["cluster"].unique())

    def _run(cid):
        return cid, generate_cluster_summary(cid, df[df["cluster"] == cid])

    results: dict[int, str] = {}
    # max_workers=1 prevents API rate-limit (429) errors and thread-related crashes on Windows
    with ThreadPoolExecutor(max_workers=1) as pool:
        futures = {pool.submit(_run, cid): cid for cid in cluster_ids}
        for future in as_completed(futures):
            cid, summary = future.result()
            results[cid] = summary

    return results
